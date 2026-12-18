# ======================
# stage03_start_point.py
# ======================
"""
Stage 3 — power source selection + start point(s) (+ road snap anchor(s) in RESPECT_INFRA).

Outputs (backward compatible + extended):
- 01_intermediate_layers/start_pt.shp          (FIRST start point; always written)
- 01_intermediate_layers/start_anch.shp        (FIRST anchor; only if plan_mode=RESPECT_INFRA)
- 01_intermediate_layers/start_pts.shp         (ALL start points; written when K>1 or provided)
- 01_intermediate_layers/start_anchs.shp       (ALL anchors; only if plan_mode=RESPECT_INFRA and K>1 or provided)

Key fixes implemented:
1) Stage 13 responsibility: user prompting/interaction.
   - If multiple source polygons exist, Stage 3 does NOT prompt.
   - Stage 3 returns NEED_USER_INPUT with candidates; Stage 13 should set either:
       * ctx["src_id_used"] (preferred), OR
       * ctx["src_choice_idx"] (legacy)
     then rerun Stage 3.

2) Deterministic source selection:
   - Prefer ctx["src_id_used"] if provided and matches src_id in layer.
   - Else use ctx["src_choice_idx"] (1-based).
   - Else if only one polygon: use it.
   - Else NEED_USER_INPUT.

3) Multi-root support (backward compatible):
   - Stage 3 supports one or more supply origin points (start_pts[]).
   - Deterministic determination:
       a) USER PROVIDED (no prompting here):
          - ctx["start_pts_coords"] = [{"x":..., "y":...}, ...]  (in run EPSG metres)
          - or ctx["start_pts_shp"] = <path to point shapefile>
       b) AUTO (deterministic):
          - ctx["start_pts_k"] (int, default=1)
          - Candidates are boundary vertices + midpoints.
          - Ranking metric:
              * RESPECT_INFRA: distance to nearest road geometry (smaller is better)
              * else: distance to customer centroid (smaller is better)
          - Tie-breakers: (x,y) ascending
          - Enforces minimum separation between chosen start points (ctx["start_pts_min_sep_m"], default=5m)

4) Start point uses point-on-surface / representative-point (safe inside polygon) with validity guards.
   - No silent fallback to (0,0): if a valid finite point cannot be computed -> FAIL.

IMPORTANT COMPATIBILITY AMENDMENTS (THIS VERSION):
- Does NOT rely on Stage1 helper functions (U._nearest_geom / U._build_spatial_index / U._ensure_customers_points_by_centroid).
  Uses Shapely STRtree for nearest-road queries with safe fallbacks.

Mode B (RESPECT_INFRA):
- Additionally snaps each start point to nearest road segment (anchor point),
  and logs snap distances.

USER TRUNK AMENDMENT (THIS VERSION):
- If ctx["user_trunk_enabled"]==1 AND no user start points were provided, derive start point from user trunk line:
  choose the trunk endpoint closest to the chosen source polygon.

CLI:
  python stage03_start_point.py --run_settings "<path_to_run_settings.json>"
"""

from __future__ import annotations

import argparse
import math
import os
import numbers
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
from shapely.geometry import MultiPoint, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

import stage01_setup_and_params as U
from gridplanner_core import network_truth as NTRUTH


# -----------------------------
# Geometry helpers
# -----------------------------

def _is_finite_point(p: Point) -> bool:
    try:
        return (
            p is not None
            and (not p.is_empty)
            and math.isfinite(float(p.x))
            and math.isfinite(float(p.y))
        )
    except Exception:
        return False


def _as_point(g: BaseGeometry) -> Point:
    if g is None or getattr(g, "is_empty", True):
        return Point(float("nan"), float("nan"))
    if isinstance(g, Point):
        return g
    rp = g.representative_point()
    return Point(float(rp.x), float(rp.y))


def _iter_points(g: BaseGeometry) -> List[Point]:
    if g is None or getattr(g, "is_empty", True):
        return []
    if isinstance(g, Point):
        return [Point(float(g.x), float(g.y))]
    if isinstance(g, MultiPoint):
        out: List[Point] = []
        for part in getattr(g, "geoms", []):
            if isinstance(part, Point) and _is_finite_point(part):
                out.append(Point(float(part.x), float(part.y)))
        return out
    p = _as_point(g)
    return [p] if _is_finite_point(p) else []


def _get_plan_mode(ctx: Dict[str, Any], params: Dict[str, Any]) -> str:
    pm = (ctx.get("plan_mode") or params.get("plan_mode") or "CROW_FLIES")
    pm = U._normalize_plan_mode(pm)
    return "RESPECT_INFRA" if pm == "RESPECT_ROADS" else "CROW_FLIES"


def _ensure_src_id(src: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    src = src.copy()
    if "src_id" not in src.columns or src["src_id"].isna().all():
        src["src_id"] = [f"S{i+1:04d}" for i in range(len(src))]
    else:
        src["src_id"] = src["src_id"].astype(str)
        bad = src["src_id"].isna() | (src["src_id"].str.strip() == "") | src["src_id"].duplicated()
        if bad.any():
            src["src_id"] = [f"S{i+1:04d}" for i in range(len(src))]
    return src


def _safe_point_inside(poly: BaseGeometry) -> Optional[Point]:
    """
    Prefer a point guaranteed inside polygon. Guards against invalid geometry.
    Returns None if cannot compute a finite point.
    """
    g = poly
    try:
        if hasattr(g, "is_valid") and (not g.is_valid):
            g = g.buffer(0)
    except Exception:
        pass

    try:
        p = g.point_on_surface()
        if _is_finite_point(p):
            return p
    except Exception:
        pass

    try:
        p = g.representative_point()
        if _is_finite_point(p):
            return p
    except Exception:
        pass

    try:
        p = g.centroid
        if _is_finite_point(p):
            return p
    except Exception:
        pass

    return None


def _unique_points(points: List[Point], tol: float = 0.001) -> List[Point]:
    seen = set()
    out: List[Point] = []
    for p in points:
        if not _is_finite_point(p):
            continue
        k = (round(float(p.x) / tol) * tol, round(float(p.y) / tol) * tol)
        if k in seen:
            continue
        seen.add(k)
        out.append(Point(float(p.x), float(p.y)))
    # deterministic
    out.sort(key=lambda q: (float(q.x), float(q.y)))
    return out


def _boundary_candidates(poly: BaseGeometry) -> List[Point]:
    """
    Deterministic candidate points from polygon boundary:
      - exterior vertices
      - midpoints between consecutive vertices
    (for MultiPolygon, uses largest part by area for determinism)
    """
    g = poly
    try:
        if hasattr(g, "is_valid") and (not g.is_valid):
            g = g.buffer(0)
    except Exception:
        pass

    try:
        if getattr(g, "geom_type", "").lower() == "multipolygon":
            parts = list(getattr(g, "geoms", []))
            if parts:
                parts = sorted(parts, key=lambda x: float(getattr(x, "area", 0.0)), reverse=True)
                g = parts[0]
    except Exception:
        pass

    pts: List[Point] = []
    try:
        ext = getattr(g, "exterior", None)
        if ext is None:
            return []
        coords = list(ext.coords)
        if len(coords) < 2:
            return []
        for x, y in coords:
            pts.append(Point(float(x), float(y)))
        for i in range(len(coords) - 1):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]
            pts.append(Point((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0))
    except Exception:
        return []

    return _unique_points(pts, tol=0.001)


def _min_sep_filter(sorted_pts: List[Tuple[float, Point]], min_sep_m: float) -> List[Point]:
    chosen: List[Point] = []
    for _, p in sorted_pts:
        ok = True
        for q in chosen:
            try:
                if float(p.distance(q)) < float(min_sep_m):
                    ok = False
                    break
            except Exception:
                ok = False
                break
        if ok:
            chosen.append(p)
    return chosen


def _ensure_power_source_polygon_by_buffer_1m(
    src: gpd.GeoDataFrame,
    epsg: int,
    ctx: Dict[str, Any],
) -> Tuple[gpd.GeoDataFrame, Optional[str]]:
    """
    Ensures power source is polygon geometry.

    If input is Point/MultiPoint, buffers each feature by 1 metre (in run EPSG metres),
    writes a working polygon shapefile into inter_dir, updates ctx['src_shp'] to that path,
    and returns (polygon_gdf, written_path).

    If already Polygon/MultiPolygon, returns as-is with written_path=None.

    If mixed/unsupported types, returns (src, None) and lets caller fail deterministically.
    """
    # Normalize and filter null geometries
    src = src.copy()
    src = src[src.geometry.notna()].copy()
    if src.empty:
        return src, None

    # Reproject to run EPSG BEFORE buffering (buffer distance must be metres)
    if src.crs is None or src.crs.to_epsg() != epsg:
        src = U._reproject_to_epsg(src, epsg, ctx, "power_source")

    gtypes = [str(t).lower() for t in src.geom_type.unique().tolist()]

    if any(gt.startswith("poly") for gt in gtypes):
        # Already polygonal (may still contain multipolygons)
        return src, None

    if all(gt.startswith("point") for gt in gtypes):
        # Buffer points into tiny polygons
        try:
            buffered = src.copy()
            buffered["geometry"] = [
                (g.buffer(1.0) if g is not None and (not getattr(g, "is_empty", True)) else None)
                for g in buffered.geometry
            ]
            buffered = buffered[buffered.geometry.notna()].copy()
            if buffered.empty:
                return buffered, None

            out_path = os.path.join(str(ctx["inter_dir"]), "power_source_poly_auto.shp")
            U._write_shp(buffered, out_path)

            # Persist pointer for downstream stages and for resumes
            ctx["src_shp"] = out_path

            return buffered, out_path
        except Exception:
            return src, None

    # Mixed/unsupported types
    return src, None


# -----------------------------
# Nearest geometry via STRtree (no Stage1 dependency)
# -----------------------------

def _build_geom_index(geoms: List[BaseGeometry]):
    """
    Returns (tree, id_to_orig, valid_geoms, valid_idx) or (None, {}, [], []).
    """
    valid_idx = [i for i, g in enumerate(geoms) if g is not None and (not getattr(g, "is_empty", True))]
    if not valid_idx:
        return None, {}, [], []
    valid_geoms = [geoms[i] for i in valid_idx]
    try:
        from shapely.strtree import STRtree
        tree = STRtree(valid_geoms)
        id_to_orig = {id(g): oi for g, oi in zip(valid_geoms, valid_idx)}
        return tree, id_to_orig, valid_geoms, valid_idx
    except Exception:
        return None, {}, [], []


def _nearest_geom_distance(pt: Point, geoms: List[BaseGeometry], idx_pack) -> Tuple[int, float]:
    """
    Returns (index_in_geoms, distance) or (-1, inf).
    Handles Shapely 2 STRtree.nearest returning integer or geometry.
    """
    if not _is_finite_point(pt) or not geoms:
        return -1, float("inf")

    tree, id_to_orig, _valid_geoms, valid_idx = idx_pack

    if tree is not None:
        try:
            ng = tree.nearest(pt)

            if isinstance(ng, numbers.Integral):
                vi = int(ng)
                if 0 <= vi < len(valid_idx):
                    oi = int(valid_idx[vi])
                    try:
                        d = float(pt.distance(geoms[oi]))
                    except Exception:
                        d = float("inf")
                    return oi, float(d)
                return -1, float("inf")

            oi = id_to_orig.get(id(ng))
            if oi is not None:
                try:
                    d = float(pt.distance(geoms[int(oi)]))
                except Exception:
                    d = float("inf")
                return int(oi), float(d)
        except Exception:
            pass

    # brute force
    best_i = -1
    best_d = float("inf")
    for i, g in enumerate(geoms):
        if g is None or getattr(g, "is_empty", True):
            continue
        try:
            d = float(pt.distance(g))
        except Exception:
            d = float("inf")
        if d < best_d:
            best_d = d
            best_i = i
            if best_d <= 0:
                break
    return int(best_i), float(best_d)


# -----------------------------
# Data loaders (avoid Stage1 extras)
# -----------------------------

def _load_customers_centroid(ctx: Dict[str, Any], epsg: int) -> Optional[Point]:
    """
    Loads customers points (prefer Stage2 standardized; else cust_shp) and returns centroid.
    """
    cand = []
    if ctx.get("customers_std_shp"):
        cand.append(str(ctx["customers_std_shp"]))
    if ctx.get("cust_shp"):
        cand.append(str(ctx["cust_shp"]))
    cust_shp = next((p for p in cand if p and os.path.exists(p)), "")
    if not cust_shp:
        return None

    try:
        cust = gpd.read_file(cust_shp)
        if cust.empty:
            return None
        # Ensure point geometry (if not, representative points)
        if not any(str(t).lower().startswith("point") for t in cust.geom_type.unique()):
            cust = cust.copy()
            cust["geometry"] = [g.representative_point() if g is not None and (not g.is_empty) else None for g in cust.geometry]
            cust = cust[cust.geometry.notna()].copy()
            if cust.empty:
                return None

        # Always reproject to run EPSG
        if cust.crs is None or cust.crs.to_epsg() != epsg:
            cust = U._reproject_to_epsg(cust, epsg, ctx, "customers")

        u = cust.geometry.unary_union
        if u is None or getattr(u, "is_empty", True):
            return None
        cen = u.centroid
        return cen if isinstance(cen, Point) and _is_finite_point(cen) else None
    except Exception:
        return None


def _load_roads_geoms(ctx: Dict[str, Any], epsg: int) -> Optional[List[BaseGeometry]]:
    roads_shp = ctx.get("roads_shp")
    if not roads_shp or not os.path.exists(str(roads_shp)):
        return None
    try:
        roads = gpd.read_file(str(roads_shp))
        if roads.empty:
            return None
        # Reproject to run EPSG
        if roads.crs is None or roads.crs.to_epsg() != epsg:
            roads = U._reproject_to_epsg(roads, epsg, ctx, "roads")
        rgeoms = [g for g in roads.geometry.tolist() if g is not None and (not g.is_empty)]
        return rgeoms or None
    except Exception:
        return None


def _load_user_trunk_endpoints(ctx: Dict[str, Any], epsg: int) -> List[Point]:
    """
    USER TRUNK helper:
    - reads ctx["user_trunk_path"]
    - reprojects to epsg if needed
    - extracts endpoints from the longest merged line geometry
    Returns [] if not possible.
    """
    pth = str(ctx.get("user_trunk_path") or "").strip()
    if not pth or not os.path.exists(pth):
        return []
    try:
        gdf = gpd.read_file(pth)
        if gdf.empty:
            return []
        if not any(str(t).lower().startswith("line") for t in gdf.geom_type.unique()):
            return []
        if gdf.crs is None or gdf.crs.to_epsg() != epsg:
            gdf = U._reproject_to_epsg(gdf, epsg, ctx, "user_trunk_line")
        u = gdf.geometry.unary_union
        if u is None or getattr(u, "is_empty", True):
            return []
        # If MultiLineString, select longest for determinism
        gt = str(getattr(u, "geom_type", "")).lower()
        geom = u
        if gt == "multilinestring":
            try:
                parts = list(getattr(u, "geoms", []))
                if not parts:
                    return []
                parts = sorted(parts, key=lambda x: float(getattr(x, "length", 0.0)), reverse=True)
                geom = parts[0]
            except Exception:
                geom = u
        # Extract endpoints
        try:
            coords = list(getattr(geom, "coords", []))
            if len(coords) < 2:
                return []
            p0 = Point(float(coords[0][0]), float(coords[0][1]))
            p1 = Point(float(coords[-1][0]), float(coords[-1][1]))
            out = []
            if _is_finite_point(p0):
                out.append(p0)
            if _is_finite_point(p1):
                out.append(p1)
            return _unique_points(out, tol=0.001)
        except Exception:
            return []
    except Exception:
        return []


def _choose_trunk_start_endpoint(endpoints: List[Point], source_poly: BaseGeometry) -> Optional[Point]:
    """
    Pick the trunk endpoint closest to the source polygon.
    Tie-breaker: (x,y) ascending.
    """
    if not endpoints or source_poly is None or getattr(source_poly, "is_empty", True):
        return None
    ranked: List[Tuple[float, float, float, Point]] = []
    for p in endpoints:
        if not _is_finite_point(p):
            continue
        try:
            d = float(p.distance(source_poly))
        except Exception:
            d = float("inf")
        ranked.append((d, float(p.x), float(p.y), p))
    if not ranked:
        return None
    ranked.sort(key=lambda t: (t[0], t[1], t[2]))
    return ranked[0][3]


# -----------------------------
# Stage 3 core
# -----------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; Stage 13 must provide EPSG.")

        if not ctx.get("inter_dir"):
            return U._fail(ctx, "Missing inter_dir; run Stage 1 first.")

        if not ctx.get("run_settings_path"):
            ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        src_shp = ctx.get("src_shp")
        if not src_shp or not os.path.exists(str(src_shp)):
            return U._fail(ctx, "Missing power source shapefile path (src_shp).")

        src = gpd.read_file(str(src_shp))
        if src.empty:
            return U._fail(ctx, "Power source layer is empty.")

        # Reproject to run EPSG (always, for determinism) BEFORE any type enforcement/buffering
        if src.crs is None or src.crs.to_epsg() != epsg:
            src = U._reproject_to_epsg(src, epsg, ctx, "power_source")

        # FIX: accept Point/MultiPoint by buffering to Polygon in this stage as a safety net
        # (Stage 1 already does this, but Stage 3 must be robust to resume/old run_settings paths.)
        src, written_src_poly = _ensure_power_source_polygon_by_buffer_1m(src, epsg, ctx)
        if src.empty:
            return U._fail(ctx, "Power source layer is empty (after filtering invalid geometries).")

        if not any(str(t).lower().startswith("poly") for t in src.geom_type.unique()):
            return U._fail(ctx, f"Power source must be Polygon. Got {src.geom_type.unique().tolist()}")

        if written_src_poly:
            U._log(ctx, f"Stage3: power source was Point; buffered to polygon and wrote: {written_src_poly}")

        src = _ensure_src_id(src)

        # -------------------------
        # Source selection (Stage 13 chooses; Stage 3 executes)
        # -------------------------
        chosen: Optional[gpd.GeoDataFrame] = None

        src_id_used = str(ctx.get("src_id_used") or "").strip()
        if src_id_used:
            hits = src[src["src_id"].astype(str) == src_id_used]
            if len(hits) == 1:
                chosen = hits.copy()
            else:
                return U._fail(ctx, f"src_id_used='{src_id_used}' not found uniquely in power source layer.")

        if chosen is None:
            if len(src) == 1:
                chosen = src.iloc[[0]].copy()
            else:
                choice_idx = ctx.get("src_choice_idx")
                if choice_idx is not None:
                    try:
                        choice_idx = int(choice_idx)
                    except Exception:
                        return U._fail(ctx, f"Invalid src_choice_idx (must be int): {choice_idx}")
                    if choice_idx < 1 or choice_idx > len(src):
                        return U._fail(ctx, f"src_choice_idx out of range: {choice_idx} (n={len(src)})")
                    chosen = src.iloc[[choice_idx - 1]].copy()

        if chosen is None:
            cands: List[Dict[str, Any]] = []
            for i in range(len(src)):
                geom = src.geometry.iloc[i]
                area = float(getattr(geom, "area", 0.0)) if geom is not None else 0.0
                sid = str(src["src_id"].iloc[i])
                cands.append({"idx": i + 1, "src_id": sid, "label": f"{sid} (area={area:.1f} m^2)"})
            return U._need_user_input(
                ctx,
                "SELECT_SOURCE_POLYGON",
                "Multiple power source polygons detected. Stage 13 must choose one and set ctx['src_id_used'] (preferred) "
                "or ctx['src_choice_idx'] (legacy), then rerun Stage 3.",
                {"candidates": cands},
            )

        chosen_id = str(chosen["src_id"].iloc[0])
        chosen_poly = chosen.geometry.iloc[0]

        # -------------------------
        # Determine start point(s) (USER-provided or USER TRUNK or AUTO)
        # -------------------------
        start_pts: List[Point] = []
        start_pts_source = "AUTO"

        # USER-PROVIDED via shapefile
        start_pts_shp = ctx.get("start_pts_shp")
        if start_pts_shp:
            sp = os.path.abspath(os.path.expanduser(str(start_pts_shp)))
            if not os.path.exists(sp):
                return U._fail(ctx, f"start_pts_shp provided but does not exist: {sp}")
            try:
                spg = gpd.read_file(sp)
                if spg.empty:
                    return U._fail(ctx, f"start_pts_shp is empty: {sp}")
                point_types = {str(t).strip().lower() for t in spg.geom_type.unique().tolist()}
                if not point_types.issubset({"point", "multipoint"}):
                    return U._fail(ctx, f"start_pts_shp must be Point/MultiPoint geometry. Got {spg.geom_type.unique().tolist()}")
                if spg.crs is None or spg.crs.to_epsg() != epsg:
                    spg = U._reproject_to_epsg(spg, epsg, ctx, "start_pts_shp")
                for g in spg.geometry.tolist():
                    start_pts.extend(_iter_points(g))
                start_pts = _unique_points(start_pts, tol=0.001)
                if start_pts:
                    start_pts_source = "USER_POINTS"
            except Exception as e:
                return U._fail(ctx, f"Failed reading start_pts_shp: {e}")

        # USER-PROVIDED via coords
        if (not start_pts) and ctx.get("start_pts_coords"):
            raw = ctx.get("start_pts_coords")
            if not isinstance(raw, list):
                return U._fail(ctx, "start_pts_coords must be a list of {x,y} objects.")
            tmp: List[Point] = []
            for item in raw:
                if not isinstance(item, dict):
                    continue
                try:
                    x = float(item.get("x"))
                    y = float(item.get("y"))
                    p = Point(x, y)
                    if _is_finite_point(p):
                        tmp.append(p)
                except Exception:
                    continue
            start_pts = _unique_points(tmp, tol=0.001)
            if start_pts:
                start_pts_source = "USER_POINTS"

        # USER TRUNK (only if no user-provided start points)
        if (not start_pts) and int(ctx.get("user_trunk_enabled") or 0) == 1:
            endpoints = _load_user_trunk_endpoints(ctx, epsg)
            p0 = _choose_trunk_start_endpoint(endpoints, chosen_poly)
            if p0 is not None and _is_finite_point(p0):
                start_pts = [p0]
                start_pts_source = "USER_TRUNK"
                ctx["start_pt_from_trunk"] = 1
                U._log(ctx, f"Stage3: start point derived from user trunk endpoint: {p0.x:.3f},{p0.y:.3f}")
            else:
                # trunk enabled but couldn't derive -> fail (better than silent AUTO mismatch)
                return U._fail(ctx, "user_trunk_enabled=1 but could not derive a valid start point from user_trunk_path.")

        # AUTO (default)
        if not start_pts:
            k = int(ctx.get("start_pts_k", 1) or 1)
            if k < 1:
                k = 1

            min_sep = float(ctx.get("start_pts_min_sep_m", 5.0) or 5.0)
            if min_sep < 0:
                min_sep = 0.0

            cands = _boundary_candidates(chosen_poly)
            if not cands:
                p0 = _safe_point_inside(chosen_poly)
                if p0 is None:
                    return U._fail(ctx, "Could not compute any candidate start point from source polygon geometry.")
                cands = [p0]

            pm = _get_plan_mode(ctx, params)
            ranked: List[Tuple[float, Point]] = []

            if pm == "RESPECT_INFRA":
                rgeoms = _load_roads_geoms(ctx, epsg)
                if not rgeoms:
                    ranked = [(0.0, p) for p in cands]
                    ranked.sort(key=lambda t: (t[1].x, t[1].y))
                else:
                    ridx = _build_geom_index(rgeoms)
                    for p in cands:
                        _, d = _nearest_geom_distance(p, rgeoms, ridx)
                        ranked.append((float(d), p))
                    ranked.sort(key=lambda t: (t[0], t[1].x, t[1].y))
            else:
                cen = _load_customers_centroid(ctx, epsg)
                if cen is None:
                    ranked = [(0.0, p) for p in cands]
                    ranked.sort(key=lambda t: (t[1].x, t[1].y))
                else:
                    for p in cands:
                        try:
                            d = float(p.distance(cen))
                        except Exception:
                            d = float("inf")
                        ranked.append((d, p))
                    ranked.sort(key=lambda t: (t[0], t[1].x, t[1].y))

            chosen_pts = _min_sep_filter(ranked, min_sep_m=min_sep)
            start_pts = chosen_pts[:k] if len(chosen_pts) >= k else chosen_pts

            if not start_pts:
                return U._fail(ctx, "Auto start point selection produced zero points (unexpected).")

        start_pts = [p for p in start_pts if _is_finite_point(p)]
        if not start_pts:
            return U._fail(ctx, "Computed start point(s) have non-finite coordinates (check source polygon geometry).")

        # -------------------------
        # Persist outputs (deterministic names)
        # -------------------------
        out_start = os.path.join(ctx["inter_dir"], "start_pt.shp")
        start_pt = gpd.GeoDataFrame(
            {"src_id": [chosen_id], "root_i": [1], "src_mode": [start_pts_source]},
            geometry=[start_pts[0]],
            crs=f"EPSG:{epsg}",
        )
        U._write_shp(start_pt, out_start)
        U._log(ctx, f"Stage3: selected src_id={chosen_id}; start_pt[1]={start_pts[0].x:.3f},{start_pts[0].y:.3f} (mode={start_pts_source})")

        out_starts = ""
        if len(start_pts) > 1:
            out_starts = os.path.join(ctx["inter_dir"], "start_pts.shp")
            gdf = gpd.GeoDataFrame(
                {"src_id": [chosen_id] * len(start_pts), "root_i": list(range(1, len(start_pts) + 1)), "src_mode": [start_pts_source] * len(start_pts)},
                geometry=start_pts,
                crs=f"EPSG:{epsg}",
            )
            U._write_shp(gdf, out_starts)
            U._log(ctx, f"Stage3: wrote start_pts.shp (n={len(start_pts)})")

        # -------------------------
        # RESPECT_INFRA anchor(s): nearest point on roads
        # -------------------------
        out_anch = ""
        out_anchs = ""
        snap_distances: List[float] = []

        pm = _get_plan_mode(ctx, params)
        if pm == "RESPECT_INFRA":
            rgeoms = _load_roads_geoms(ctx, epsg)
            if not rgeoms:
                return U._fail(ctx, "No valid road geometries found for start anchor(s).")

            ridx = _build_geom_index(rgeoms)

            anch_pts: List[Point] = []
            anch_d: List[float] = []
            for p in start_pts:
                ni, d = _nearest_geom_distance(p, rgeoms, ridx)
                if ni < 0 or not math.isfinite(float(d)):
                    return U._fail(ctx, "Could not find nearest road geometry for a start anchor.")
                near = rgeoms[int(ni)]
                try:
                    anch = nearest_points(p, near)[1]
                except Exception:
                    anch = p
                anch = _as_point(anch)
                if not _is_finite_point(anch):
                    return U._fail(ctx, "Computed start anchor has non-finite coordinates (check roads geometry).")
                anch_pts.append(anch)
                anch_d.append(float(d))
                snap_distances.append(float(d))

            out_anch = os.path.join(ctx["inter_dir"], "start_anch.shp")
            start_anch = gpd.GeoDataFrame(
                {"src_id": [chosen_id], "root_i": [1], "snap_m": [anch_d[0]], "src_mode": [start_pts_source]},
                geometry=[anch_pts[0]],
                crs=f"EPSG:{epsg}",
            )
            U._write_shp(start_anch, out_anch)
            U._log(ctx, f"Stage3: start_anch snap distance = {anch_d[0]:.3f} m")

            if len(anch_pts) > 1:
                out_anchs = os.path.join(ctx["inter_dir"], "start_anchs.shp")
                gdfa = gpd.GeoDataFrame(
                    {"src_id": [chosen_id] * len(anch_pts), "root_i": list(range(1, len(anch_pts) + 1)), "snap_m": anch_d, "src_mode": [start_pts_source] * len(anch_pts)},
                    geometry=anch_pts,
                    crs=f"EPSG:{epsg}",
                )
                U._write_shp(gdfa, out_anchs)
                U._log(ctx, f"Stage3: wrote start_anchs.shp (n={len(anch_pts)})")

        # -------------------------
        # Persist context for downstream stages
        # -------------------------
        ctx["src_id_used"] = chosen_id

        # Backward compatible pointers
        ctx["start_pt_shp"] = out_start
        if out_anch:
            ctx["start_anch_shp"] = out_anch

        # Multi-root pointers/metadata
        ctx["start_pts_count"] = int(len(start_pts))
        ctx["start_pts"] = [{"root_i": i + 1, "x": float(p.x), "y": float(p.y), "src_id": chosen_id} for i, p in enumerate(start_pts)]
        ctx["stage3_root_count"] = int(len(start_pts))
        ctx["stage3_root_ids"] = [f"ROOT{i + 1:02d}" for i in range(len(start_pts))]
        ctx["stage3_root_pole_ids"] = []
        ctx["stage3_root_points"] = [{"root_id": f"ROOT{i + 1:02d}", "root_i": i + 1, "x": float(p.x), "y": float(p.y), "src_id": chosen_id} for i, p in enumerate(start_pts)]
        if out_starts:
            ctx["start_pts_shp"] = out_starts
        if out_anchs:
            ctx["start_anchs_shp"] = out_anchs
        if snap_distances:
            ctx["start_anch_snap_m"] = snap_distances
        if out_anch and "anch_pts" in locals():
            ctx["stage3_anchor_points"] = [
                {"root_id": f"ROOT{i + 1:02d}", "root_i": i + 1, "x": float(p.x), "y": float(p.y)}
                for i, p in enumerate(anch_pts)
                if _is_finite_point(p)
            ]

        # AMENDMENT: reset downstream confirmation gate if start point changed/resumed
        ctx["trg_confirmed"] = False

        root_records = []
        for i, p in enumerate(start_pts):
            rec = {
                "root_id": f"ROOT{i + 1:02d}",
                "root_i": i + 1,
                "src_id": chosen_id,
                "src_mode": start_pts_source,
                "x": float(p.x),
                "y": float(p.y),
            }
            if snap_distances and i < len(snap_distances):
                rec["snap_m"] = float(snap_distances[i])
            root_records.append(rec)
        ctx["network_truth_path"] = NTRUTH.record_stage3_roots(
            ctx,
            root_records=root_records,
            root_count=len(root_records),
            root_source=start_pts_source,
        )

        U._write_json(ctx["run_settings_path"], ctx)
        return {**ctx, "status": "OK"}

    except Exception as e:
        return U._fail(ctx, str(e))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", required=True)
    args = ap.parse_args()
    ctx = U._read_json(os.path.abspath(args.run_settings))
    out = run_stage(ctx)
    U._write_json(os.path.abspath(out.get("run_settings_path", args.run_settings)), out)
    if out.get("status") != "OK":
        print("Stage 3 failed:", out.get("error"))
        return 1
    print("Stage 3 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
