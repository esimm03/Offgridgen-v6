# ===========================
# stage05_poles_and_types.py
# ===========================


from __future__ import annotations

import argparse
import json
import math
from shapely.ops import unary_union, nearest_points
import os
from typing import Any, Dict, List, Tuple, Optional, Set

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, MultiLineString, Point, MultiPoint
from shapely.ops import split, unary_union, linemerge as _linemerge, snap as _snap, nearest_points

import stage01_setup_and_params as U
from gridplanner_core import material_budget as MBUD


# -----------------------------
# Plan mode helper (match Stage 13/4 behavior)
# -----------------------------

def _get_plan_mode(ctx: Dict[str, Any], params: Dict[str, Any]) -> str:
    pm = (ctx.get("plan_mode") or params.get("plan_mode") or "CROW_FLIES")
    pm = U._normalize_plan_mode(pm)
    return "RESPECT_INFRA" if pm == "RESPECT_ROADS" else "CROW_FLIES"


# -----------------------------
# Local spatial helpers (DO NOT depend on Stage 1)
# -----------------------------

def _build_sindex_for_geoms(geoms: List) -> Tuple[Optional[Any], str]:
    """
    Build a spatial index for a plain list of shapely geometries.

    Returns:
      (sindex, kind)
        - kind = "sindex" or "none"
    """
    if not geoms:
        return None, "none"
    try:
        gs = gpd.GeoSeries(geoms)
        sidx = gs.sindex
        _ = sidx.size
        return sidx, "sindex"
    except Exception:
        return None, "none"

def _nudge_point_outside_union(pt: Point, u, eps: float = 0.05) -> Point:
    # Move pt to nearest boundary, then nudge slightly outward
    try:
        b = u.boundary
        bp = nearest_points(pt, b)[1]
        c = u.centroid
        dx = float(bp.x - c.x)
        dy = float(bp.y - c.y)
        n = (dx * dx + dy * dy) ** 0.5
        if n <= 0:
            return Point(bp.x + eps, bp.y)
        out = Point(bp.x + eps * (dx / n), bp.y + eps * (dy / n))
        # if still inside (rare), push harder
        if out.within(u):
            out = Point(bp.x + (eps * 20) * (dx / n), bp.y + (eps * 20) * (dy / n))
        return out
    except Exception:
        return pt


def _nearest_geom(query_pt: Point, idx_pack: Tuple[Optional[Any], str], geoms: List) -> Tuple[int, float]:
    """
    Returns (index, distance) of nearest geometry in `geoms` to `query_pt`.

    If spatial index exists, does candidate filtering; otherwise brute-force.
    """
    if not geoms:
        return -1, float("inf")

    sidx, kind = idx_pack if isinstance(idx_pack, tuple) and len(idx_pack) == 2 else (None, "none")

    # Candidate indices
    cand_idx: List[int]
    if kind == "sindex" and sidx is not None:
        cand_idx = []
        # Expand search box until we get candidates; units are meters (UTM)
        for buf in (0.5, 2.0, 10.0, 50.0, 200.0, 1000.0):
            try:
                box = query_pt.buffer(buf).bounds
                cand_idx = list(sidx.intersection(box))
            except Exception:
                cand_idx = []
            if cand_idx:
                break
        if not cand_idx:
            cand_idx = list(range(len(geoms)))
    else:
        cand_idx = list(range(len(geoms)))

    best_i = -1
    best_d = float("inf")
    for i in cand_idx:
        try:
            d = float(query_pt.distance(geoms[i]))
        except Exception:
            continue
        if d < best_d:
            best_d = d
            best_i = int(i)

    return best_i, float(best_d)


# -----------------------------
# Geometry helpers
# -----------------------------

def _safe_linemerge(geom):
    if geom is None:
        return geom
    if isinstance(geom, LineString):
        return geom
    try:
        return _linemerge(geom)
    except Exception:
        return geom


def _bearing_deg(a: Point, b: Point) -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    ang = math.degrees(math.atan2(dy, dx))
    if ang < 0:
        ang += 360.0
    return float(ang)


def _angle_between_bearings(b1: float, b2: float) -> float:
    d = abs(b1 - b2) % 360.0
    return float(min(d, 360.0 - d))


def _alignment_angle(b1: float, b2: float) -> float:
    d = _angle_between_bearings(b1, b2)
    return float(180.0 - abs(180.0 - d))


def _vertex_angles(ls: LineString, min_seg_m: float = 0.25) -> List[Tuple[Point, float]]:
    coords = list(ls.coords)
    out: List[Tuple[Point, float]] = []
    if len(coords) < 3:
        return out
    for i in range(1, len(coords) - 1):
        p0 = Point(coords[i - 1])
        p1 = Point(coords[i])
        p2 = Point(coords[i + 1])

        if float(p0.distance(p1)) < min_seg_m or float(p1.distance(p2)) < min_seg_m:
            continue

        b1 = _bearing_deg(p1, p0)
        b2 = _bearing_deg(p1, p2)
        ang = _alignment_angle(b1, b2)
        out.append((p1, float(ang)))
    return out


def _key_xy(p: Point, tol: float) -> Tuple[float, float]:
    return (round(p.x / tol) * tol, round(p.y / tol) * tol)


def _dedup_points(pts: List[Point], key_tol: float = 0.05) -> List[Point]:
    buckets: Dict[Tuple[float, float], List[Point]] = {}
    for p in pts:
        if p is None or p.is_empty:
            continue
        k = _key_xy(p, key_tol)
        buckets.setdefault(k, []).append(p)

    out: List[Point] = []
    for _k, arr in buckets.items():
        arr_sorted = sorted(arr, key=lambda q: (q.x, q.y))
        out.append(Point(arr_sorted[0].x, arr_sorted[0].y))

    out.sort(key=lambda q: (q.x, q.y))
    return out


def _route_union(lines: List[LineString]):
    if not lines:
        return None
    if len(lines) == 1:
        return lines[0]
    return unary_union(lines)


def _dist_to_route(p: Point, route_geom) -> float:
    if route_geom is None:
        return float("inf")
    try:
        return float(p.distance(route_geom))
    except Exception:
        return float("inf")


def _snap_points_to_route(pts: List[Point], route_geom, snap_tol: float) -> List[Point]:
    if route_geom is None or snap_tol <= 0:
        return pts
    out: List[Point] = []
    for p in pts:
        try:
            p_on_route = nearest_points(p, route_geom)[1]
            if float(p.distance(p_on_route)) <= snap_tol:
                out.append(Point(p_on_route.x, p_on_route.y))
            else:
                out.append(p)
        except Exception:
            out.append(p)
    return out


# -----------------------------
# Route extraction (preserve hierarchy fields)
# -----------------------------

def _explode_route_features(route: gpd.GeoDataFrame) -> List[Dict[str, Any]]:
    feats: List[Dict[str, Any]] = []

    has_root = "root_i" in route.columns
    has_ord = "ord_i" in route.columns
    has_seg = "seg_id" in route.columns
    has_ok = "infra_ok" in route.columns

    has_kind = "ln_kind" in route.columns
    has_is_trunk = "is_trunk" in route.columns
    has_backbone = "backbone_id" in route.columns

    for idx, r in enumerate(route.itertuples(index=False), 1):
        geom = getattr(r, "geometry", None)
        if geom is None or geom.is_empty:
            continue

        root_i = _safe_int_local(getattr(r, "root_i", 1), 1) if has_root else 1
        ord_i = _safe_int_local(getattr(r, "ord_i", idx), idx) if has_ord else idx
        seg_id = _safe_text_local(getattr(r, "seg_id", f"S{idx:04d}"), f"S{idx:04d}") if has_seg else f"S{idx:04d}"
        infra_ok = _safe_int_local(getattr(r, "infra_ok", 1), 1) if has_ok else 1

        # Hierarchy fields (robust fallbacks)
        if has_kind:
            ln_kind = _safe_text_local(getattr(r, "ln_kind", "TRUNK"), "TRUNK")
        else:
            ln_kind = "TRUNK" if _safe_int_local(getattr(r, "is_trunk", 1), 1) == 1 else "FEEDER"
        ln_kind = ln_kind.strip().upper() or "TRUNK"

        is_trunk = _safe_int_local(getattr(r, "is_trunk", 1), 1 if ln_kind == "TRUNK" else 0) if has_is_trunk else (1 if ln_kind == "TRUNK" else 0)
        backbone_id = _safe_text_local(getattr(r, "backbone_id", f"T{root_i:03d}"), f"T{root_i:03d}") if has_backbone else f"T{root_i:03d}"

        def _emit(g: LineString, sid: str):
            feats.append(
                {
                    "root_i": root_i,
                    "ord_i": ord_i,
                    "seg_id": sid,
                    "infra_ok": infra_ok,
                    "ln_kind": ln_kind,
                    "is_trunk": is_trunk,
                    "backbone_id": backbone_id,
                    "geometry": g,
                }
            )

        if isinstance(geom, LineString):
            _emit(geom, seg_id)
        elif isinstance(geom, MultiLineString):
            for j, g in enumerate(geom.geoms, 1):
                if isinstance(g, LineString) and (not g.is_empty) and float(g.length) > 0:
                    _emit(g, f"{seg_id}_{j}")

    feats.sort(key=lambda d: (_safe_int_local(d.get("root_i"), 1), _safe_int_local(d.get("ord_i"), 1), str(d["seg_id"])))
    return feats


# -----------------------------
# UPDATED: regular interval pole walking (10% leniency)
# -----------------------------

def _walk_spacing_poles(ls: LineString, fixed_pts: List[Point], max_spac: float) -> List[Point]:
    """
    Place poles along ls, always including fixed points (projected),
    and filling between them with near-regular spacing ≈ max_spac,
    allowing +/-10% tolerance by choosing k so spacing falls in [0.9, 1.1] * max_spac when possible.
    """
    max_spac = float(max_spac)
    if max_spac <= 0 or ls is None or ls.is_empty or float(ls.length) <= 0:
        return []

    tol_frac = 0.10
    lo = max_spac * (1.0 - tol_frac)
    hi = max_spac * (1.0 + tol_frac)

    dists = [ls.project(p) for p in fixed_pts]
    dists = sorted(set([max(0.0, min(float(ls.length), float(dd))) for dd in dists]))
    if 0.0 not in dists:
        dists = [0.0] + dists
    if float(ls.length) not in dists:
        dists = dists + [float(ls.length)]

    out: List[Point] = []
    last_s = None

    for a, b in zip(dists[:-1], dists[1:]):
        a = float(a)
        b = float(b)
        if b < a:
            a, b = b, a

        seg_len = b - a
        if seg_len < 1e-12:
            continue

        # always include the start of the segment (avoid dup)
        if last_s is None or abs(a - float(last_s)) > 1e-9:
            out.append(ls.interpolate(a))
            last_s = a

        # choose k so spacing ~ max_spac with leniency
        k = max(1, int(round(seg_len / max_spac)))
        while seg_len / k > hi + 1e-9:
            k += 1
        while k > 1 and seg_len / k < lo - 1e-9:
            k -= 1
            if seg_len / k > hi + 1e-9:
                k += 1
                break

        spacing = seg_len / float(k) if k > 0 else seg_len

        # add interior points (exclude a, include b)
        for j in range(1, k + 1):
            s = a + spacing * j
            if s > b:
                s = b
            if last_s is not None and abs(s - float(last_s)) <= 1e-9:
                continue
            out.append(ls.interpolate(s))
            last_s = s

    return out


def _points_near_line(points: List[Point], ls: LineString, tol: float) -> List[Point]:
    out: List[Point] = []
    for p in points:
        try:
            if float(p.distance(ls)) <= tol:
                out.append(p)
        except Exception:
            continue
    return out


# -----------------------------
# Split route at poles to pole-to-pole segments (preserve hierarchy)
# -----------------------------

def _split_route_at_points(
    route_feats: List[Dict[str, Any]],
    pole_pts: List[Point],
    snap_tol: float = 0.25,
    min_len: float = 0.05,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not route_feats or not pole_pts:
        return out

    mp = MultiPoint(pole_pts)

    for rf in route_feats:
        ls = rf["geometry"]
        root_i = _safe_int_local(rf.get("root_i"), 1)
        ord_i = _safe_int_local(rf.get("ord_i"), 1)
        src_seg = _safe_text_local(rf.get("seg_id"), "")
        infra_ok = _safe_int_local(rf.get("infra_ok", 1), 1)
        ln_kind = _safe_text_local(rf.get("ln_kind", "TRUNK"), "TRUNK").strip().upper()
        is_trunk = _safe_int_local(rf.get("is_trunk", 1 if ln_kind == "TRUNK" else 0), 1 if ln_kind == "TRUNK" else 0)
        backbone_id = _safe_text_local(rf.get("backbone_id"), f"T{root_i:03d}")
        try:
            ls2 = _snap(ls, mp, snap_tol) if snap_tol > 0 else ls
            parts = split(ls2, mp)
            for g in parts.geoms:
                if isinstance(g, LineString) and float(g.length) > min_len:
                    out.append(
                        {
                            "root_i": root_i,
                            "ord_i": ord_i,
                            "src_seg": src_seg,
                            "infra_ok": infra_ok,
                            "ln_kind": ln_kind,
                            "is_trunk": is_trunk,
                            "backbone_id": backbone_id,
                            "geometry": g,
                        }
                    )
        except Exception:
            # Fallback: keep the linestring as-is
            try:
                ls2 = _snap(ls, mp, snap_tol) if snap_tol > 0 else ls
                if isinstance(ls2, LineString) and float(ls2.length) > min_len:
                    out.append(
                        {
                            "root_i": root_i,
                            "ord_i": ord_i,
                            "src_seg": src_seg,
                            "infra_ok": infra_ok,
                            "ln_kind": ln_kind,
                            "is_trunk": is_trunk,
                            "backbone_id": backbone_id,
                            "geometry": ls2,
                        }
                    )
            except Exception:
                if isinstance(ls, LineString) and float(ls.length) > min_len:
                    out.append(
                        {
                            "root_i": root_i,
                            "ord_i": ord_i,
                            "src_seg": src_seg,
                            "infra_ok": infra_ok,
                            "ln_kind": ln_kind,
                            "is_trunk": is_trunk,
                            "backbone_id": backbone_id,
                            "geometry": ls,
                        }
                    )

    out.sort(
        key=lambda d: (
            _safe_int_local(d.get("root_i"), 1),
            _safe_int_local(d.get("ord_i"), 1),
            str(d["src_seg"]),
            str(d.get("ln_kind", "TRUNK")),
            round(float(d["geometry"].length), 6),
            round(float(d["geometry"].bounds[0]), 6),
            round(float(d["geometry"].bounds[1]), 6),
        )
    )
    return out


# -----------------------------
# Direction clustering
# -----------------------------

def _circular_mean_deg(angles: List[float]) -> float:
    if not angles:
        return 0.0
    sx = 0.0
    sy = 0.0
    for a in angles:
        r = math.radians(a % 360.0)
        sx += math.cos(r)
        sy += math.sin(r)
    if sx == 0.0 and sy == 0.0:
        return float(sorted([a % 360.0 for a in angles])[0])
    ang = math.degrees(math.atan2(sy, sx))
    if ang < 0:
        ang += 360.0
    return float(ang)


def _cluster_bearings_circular(bearings: List[float], tol_deg: float) -> List[List[float]]:
    b = sorted([float(x % 360.0) for x in bearings])
    clusters: List[List[float]] = []
    for ang in b:
        placed = False
        for c in clusters:
            m = _circular_mean_deg(c)
            if _angle_between_bearings(m, ang) <= tol_deg:
                c.append(ang)
                placed = True
                break
        if not placed:
            clusters.append([ang])
    return clusters


def _cluster_adaptive(bearings: List[float], dir_tol: float) -> Tuple[List[List[float]], float]:
    if not bearings:
        return [], dir_tol

    cl = _cluster_bearings_circular(bearings, dir_tol)
    if len(cl) <= 4:
        return cl, dir_tol

    tol = float(dir_tol)
    cap = float(max(20.0, 3.0 * dir_tol))
    step = float(max(2.0, dir_tol / 2.0))

    while tol < cap:
        tol = min(cap, tol + step)
        cl2 = _cluster_bearings_circular(bearings, tol)
        if len(cl2) <= 4:
            return cl2, tol

    return cl, dir_tol


# -----------------------------
# Root start points
# -----------------------------

def _load_root_starts(ctx: Dict[str, Any], plan_mode: str) -> List[Point]:
    inter = ctx["inter_dir"]
    if plan_mode == "RESPECT_INFRA":
        p_multi = os.path.join(inter, "start_anchs.shp")
        p_single = os.path.join(inter, "start_anch.shp")
    else:
        p_multi = os.path.join(inter, "start_pts.shp")
        p_single = os.path.join(inter, "start_pt.shp")

    p = p_multi if os.path.exists(p_multi) else p_single
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"Missing Stage 3 root output: {os.path.basename(p_single)} (or plural multi-root layer)."
        )

    g = gpd.read_file(p)
    if g.empty:
        raise ValueError("Root start layer is empty.")
    starts = [geom for geom in list(g.geometry) if geom is not None and (not geom.is_empty)]
    if not starts:
        raise ValueError("No valid root geometries in root start layer.")
    return starts


def _nearest_pole_key_for_point(
    p: Point, pole_points: List[Point], pole_keys: List[Tuple[float, float]], key_tol: float
) -> Tuple[float, float]:
    if not pole_points:
        return (0.0, 0.0)
    idx_pack = _build_sindex_for_geoms(pole_points)
    i, _d = _nearest_geom(p, idx_pack, pole_points)
    if i < 0:
        return sorted(pole_keys, key=lambda k: (k[0], k[1]))[0]
    return pole_keys[int(i)]


# -----------------------------
# Tri-balance rule helper (for Stage 8 downstream)
# -----------------------------

def _tri_balanced_from_means(means: List[float], lo: float = 110.0, hi: float = 130.0) -> bool:
    """
    Balanced 3-way: all 3 pairwise separation angles are within [lo, hi] degrees.
    Uses separation (0..180), not alignment.
    """
    if len(means) != 3:
        return False
    sep = []
    for a in range(3):
        for b in range(a + 1, 3):
            sep.append(_angle_between_bearings(means[a], means[b]))
    return all(lo <= float(x) <= hi for x in sep)


# -----------------------------
# Material checkpoint helpers
# -----------------------------

def _safe_int_local(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return int(default)
        if isinstance(v, str) and v.strip().upper() in {"", "NAN", "NONE", "NULL"}:
            return int(default)
        f = float(v)
        if not math.isfinite(f):
            return int(default)
        return int(f)
    except Exception:
        return int(default)


def _safe_text_local(v: Any, default: str = "") -> str:
    try:
        if v is None:
            return str(default)
        text = str(v).strip()
        if not text or text.upper() in {"NAN", "NONE", "NULL"}:
            return str(default)
        return text
    except Exception:
        return str(default)


def _is_trunk_edge_row(row: Any) -> bool:
    try:
        if _safe_int_local(getattr(row, "is_trunk", 0), 0) == 1:
            return True
    except Exception:
        pass
    try:
        return str(getattr(row, "ln_kind", "") or "").strip().upper() == "TRUNK"
    except Exception:
        return False


def _trunk_material_report(
    poles_gdf: gpd.GeoDataFrame,
    net_gdf: gpd.GeoDataFrame,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    usage = MBUD.usage_from_layers(poles=poles_gdf, net=net_gdf)
    report = MBUD.evaluate(usage, params)
    trunk_items = {
        k: v
        for k, v in dict(report.get("items", {}) or {}).items()
        if k in {"trunk_cable_m", "trunk_poles", "total_poles"}
    }
    trunk_overages = {
        k: v
        for k, v in dict(report.get("overages", {}) or {}).items()
        if k in trunk_items
    }
    report["trunk_items"] = trunk_items
    report["trunk_overages"] = trunk_overages
    report["trunk_status"] = "OVER_LIMIT" if trunk_overages else "OK"
    return report


def _trunk_material_request_id(report: Dict[str, Any], params: Dict[str, Any]) -> str:
    payload = {
        "mode": report.get("mode"),
        "items": report.get("trunk_items"),
        "limits": {k: (report.get("limits") or {}).get(k) for k in ("trunk_cable_m", "trunk_poles", "total_poles")},
        "waste": params.get("cable_waste_pct", params.get("material_waste_pct")),
        "reserve_poles": params.get("reserve_poles"),
        "reserve_cable_m": params.get("reserve_cable_m"),
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    import hashlib
    return "TRUNKMAT-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _root_pole_ids_for_trim(poles_gdf: gpd.GeoDataFrame) -> Set[str]:
    roots: Set[str] = set()
    if poles_gdf is None or poles_gdf.empty or "pole_id" not in poles_gdf.columns:
        return roots
    if "root_i" in poles_gdf.columns and "d_root" in poles_gdf.columns:
        try:
            for _root_i, grp in poles_gdf.groupby("root_i", dropna=False):
                g2 = grp.copy()
                g2["_d"] = g2["d_root"].apply(lambda v: float(v) if str(v).strip().lower() not in ("", "none", "nan") else float("inf"))
                g2 = g2.sort_values(["_d", "pole_id"], kind="mergesort")
                if len(g2) > 0:
                    roots.add(str(g2.iloc[0]["pole_id"]))
        except Exception:
            roots = set()
    if not roots:
        try:
            g2 = poles_gdf.copy()
            if "d_root" in g2.columns:
                g2["_d"] = g2["d_root"].apply(lambda v: float(v) if str(v).strip().lower() not in ("", "none", "nan") else float("inf"))
                g2 = g2.sort_values(["_d", "pole_id"], kind="mergesort")
            else:
                g2 = g2.sort_values(["pole_id"], kind="mergesort")
            if len(g2) > 0:
                roots.add(str(g2.iloc[0]["pole_id"]))
        except Exception:
            pass
    return roots


def _auto_trim_trunk_to_material(
    poles_gdf: gpd.GeoDataFrame,
    net_gdf: gpd.GeoDataFrame,
    params: Dict[str, Any],
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Dict[str, Any]]:
    limits = MBUD.limits_from_params(params)
    cable_limit = limits.get("trunk_cable_m")
    trunk_pole_limit = limits.get("trunk_poles")
    total_pole_limit = limits.get("total_poles")
    pole_limit_vals = [float(x) for x in (trunk_pole_limit, total_pole_limit) if x is not None]
    pole_limit = min(pole_limit_vals) if pole_limit_vals else None

    if cable_limit is None and pole_limit is None:
        return poles_gdf, net_gdf, {"trimmed": 0, "reason": "no_trunk_material_limit"}

    pid_set = set(str(x) for x in poles_gdf.get("pole_id", []).astype(str).tolist()) if "pole_id" in poles_gdf.columns else set()
    roots = _root_pole_ids_for_trim(poles_gdf)
    roots = set([r for r in roots if r in pid_set])
    if not roots and pid_set:
        roots = {sorted(pid_set)[0]}

    if pole_limit is not None and len(roots) > int(math.floor(float(pole_limit))):
        return poles_gdf.iloc[0:0].copy(), net_gdf.iloc[0:0].copy(), {
            "trimmed": int(len(poles_gdf)),
            "blocked": 1,
            "reason": "root_poles_exceed_pole_limit",
            "root_poles": sorted(roots),
            "usable_pole_limit": float(pole_limit),
        }

    G = nx.Graph()
    edge_rows: Dict[str, Dict[str, Any]] = {}
    for idx, row in enumerate(net_gdf.itertuples(index=True)):
        if not _is_trunk_edge_row(row):
            continue
        a = str(getattr(row, "a_pid", getattr(row, "from_id", "")) or "").strip()
        b = str(getattr(row, "b_pid", getattr(row, "to_id", "")) or "").strip()
        if not a or not b or a == b:
            continue
        eid = str(getattr(row, "edge_id", "") or f"EIDX_{idx}")
        length = float(getattr(row, "len_m", 0.0) or 0.0)
        if length <= 0:
            try:
                length = float(getattr(row, "geometry").length)
            except Exception:
                length = 0.0
        G.add_edge(a, b, weight=max(0.0, length), edge_id=eid)
        edge_rows[eid] = {"idx": int(idx), "a": a, "b": b, "length": float(length)}

    if G.number_of_edges() == 0:
        return poles_gdf, net_gdf, {"trimmed": 0, "reason": "no_trunk_edges"}

    roots_in_graph = sorted([r for r in roots if r in G.nodes])
    if not roots_in_graph:
        roots_in_graph = [sorted(G.nodes)[0]]

    try:
        distances = nx.multi_source_dijkstra_path_length(G, roots_in_graph, weight="weight")
    except Exception:
        distances = {n: 0.0 for n in G.nodes}

    candidates = []
    for eid, rec in edge_rows.items():
        a = rec["a"]
        b = rec["b"]
        far = max(float(distances.get(a, 0.0)), float(distances.get(b, 0.0)))
        near = min(float(distances.get(a, 0.0)), float(distances.get(b, 0.0)))
        candidates.append((far, near, float(rec["length"]), str(eid), rec))
    candidates.sort(key=lambda t: (float(t[0]), float(t[1]), float(t[2]), str(t[3])))

    retained_nodes: Set[str] = set(roots_in_graph)
    retained_edges: Set[str] = set()
    cable_used = 0.0
    max_cable = float(cable_limit) if cable_limit is not None else float("inf")
    max_poles = int(math.floor(float(pole_limit))) if pole_limit is not None else 2_147_483_647

    changed = True
    while changed:
        changed = False
        for _far, _near, _length, eid, rec in candidates:
            if eid in retained_edges:
                continue
            a = rec["a"]
            b = rec["b"]
            touches = (a in retained_nodes) or (b in retained_nodes)
            if not touches:
                continue
            new_nodes = {a, b} - retained_nodes
            if len(retained_nodes) + len(new_nodes) > max_poles:
                continue
            if cable_used + float(rec["length"]) > max_cable + 1e-9:
                continue
            retained_edges.add(eid)
            retained_nodes.update(new_nodes)
            cable_used += float(rec["length"])
            changed = True

    keep_edge_idx = [int(edge_rows[eid]["idx"]) for eid in retained_edges if eid in edge_rows]
    trimmed_net = net_gdf.loc[keep_edge_idx].copy() if keep_edge_idx else net_gdf.iloc[0:0].copy()
    if "pole_id" in poles_gdf.columns:
        trimmed_poles = poles_gdf.loc[poles_gdf["pole_id"].astype(str).isin(retained_nodes)].copy()
    else:
        trimmed_poles = poles_gdf.copy()

    return trimmed_poles, trimmed_net, {
        "trimmed": int(max(0, len(poles_gdf) - len(trimmed_poles))),
        "edges_before": int(len(net_gdf)),
        "edges_after": int(len(trimmed_net)),
        "poles_before": int(len(poles_gdf)),
        "poles_after": int(len(trimmed_poles)),
        "trunk_cable_after_m": float(cable_used),
        "root_poles": sorted(roots_in_graph),
        "retained_edge_ids": sorted(retained_edges),
    }


def _write_trunk_material_preview_html(
    ctx: Dict[str, Any],
    net_gdf: gpd.GeoDataFrame,
    retained_edge_ids: Set[str],
    report: Dict[str, Any],
) -> str:
    maps_dir = str(ctx.get("maps_dir") or "").strip()
    if not maps_dir:
        maps_dir = os.path.join(str(ctx.get("run_dir") or ""), "03_maps")
    os.makedirs(maps_dir, exist_ok=True)
    out_path = os.path.join(maps_dir, "trunk_material_review.html")

    lines = []
    try:
        gdf = net_gdf.copy()
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)
        for row in gdf.itertuples(index=False):
            if not _is_trunk_edge_row(row):
                continue
            eid = str(getattr(row, "edge_id", "") or "")
            geom = getattr(row, "geometry", None)
            if not isinstance(geom, LineString) or geom.is_empty:
                continue
            coords = [[float(y), float(x)] for x, y in list(geom.coords)]
            lines.append({
                "edge_id": eid,
                "kept": bool(eid in retained_edge_ids),
                "coords": coords,
            })
    except Exception:
        lines = []

    items = report.get("trunk_items") or {}
    rows_html = []
    for metric, row in sorted(items.items()):
        used = float(row.get("used", 0.0) or 0.0)
        limit = row.get("limit")
        over = float(row.get("over", 0.0) or 0.0)
        lim_s = "unlimited" if limit is None else f"{float(limit):.1f}"
        rows_html.append(f"<tr><td>{metric}</td><td>{used:.1f}</td><td>{lim_s}</td><td>{over:.1f}</td></tr>")

    data_json = json.dumps(lines)
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Trunk Material Review</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <style>
    body {{ margin:0; font-family: Arial, sans-serif; }}
    #map {{ height: 72vh; }}
    .panel {{ padding: 12px 16px; }}
    table {{ border-collapse: collapse; }}
    td, th {{ border: 1px solid #bbb; padding: 4px 8px; }}
    .kept {{ color: #0b7a2a; font-weight: bold; }}
    .cut {{ color: #c62828; font-weight: bold; }}
  </style>
</head>
<body>
<div class="panel">
  <h2>Trunk Material Review</h2>
  <p><span class="kept">Green</span> = retained by auto-fit. <span class="cut">Red</span> = would be cut first to fit stock.</p>
  <table><tr><th>Metric</th><th>Used</th><th>Limit</th><th>Over</th></tr>{''.join(rows_html)}</table>
</div>
<div id="map"></div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const lines = {data_json};
const map = L.map('map');
const all = [];
for (const rec of lines) {{
  const color = rec.kept ? '#1b8f3a' : '#d32f2f';
  const line = L.polyline(rec.coords, {{color, weight: rec.kept ? 5 : 4, opacity: 0.9}});
  line.bindPopup((rec.kept ? 'Retained: ' : 'Would cut: ') + rec.edge_id);
  line.addTo(map);
  all.push(...rec.coords);
}}
if (all.length) {{
  map.fitBounds(all, {{padding: [20, 20]}});
}} else {{
  map.setView([0,0], 2);
}}
L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{maxZoom: 19}}).addTo(map);
</script>
</body>
</html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    ctx["stage5_trunk_material_preview_html"] = out_path
    return out_path


# -----------------------------
# Stage runner
# -----------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        params = ctx.get("parameters") or {}
        route_path = os.path.join(ctx["inter_dir"], "main_route.shp")
        if not os.path.exists(route_path):
            return U._fail(ctx, "Missing Stage 4 output main_route.shp.")

        route = gpd.read_file(route_path)
        if route.empty:
            return U._fail(ctx, "main_route is empty.")

        # Preserve hierarchy fields
        route_feats = _explode_route_features(route)
        if not route_feats:
            return U._fail(ctx, "No valid route line features found.")

        generate_all_mainline = bool(int(ctx.get("stage5_generate_all_mainline_poles", 0) or 0))

        # Standard pipeline: before feeder generation, only trunk-aligned poles may be generated.
        # Edited-grid recalc generation mode: allow both trunk and feeder mainline features.
        route_feats_all = list(route_feats)
        if generate_all_mainline:
            route_feats = [
                rf for rf in route_feats_all
                if str(rf.get("ln_kind", "TRUNK")).strip().upper() in {"TRUNK", "FEEDER"}
                or _safe_int_local(rf.get("is_trunk", 0), 0) in {0, 1}
            ]
            dropped_non_mainline = int(max(0, len(route_feats_all) - len(route_feats)))
            if dropped_non_mainline > 0:
                U._log(ctx, f"Stage5: ignoring {dropped_non_mainline} non-mainline route feature(s) for edited-grid pole generation.")
            if not route_feats:
                return U._fail(ctx, "Stage5: no TRUNK/FEEDER features available in main_route for edited-grid pole generation.")
            U._log(ctx, "Stage5: edited-grid pole generation mode enabled (TRUNK and FEEDER lines included).")
        else:
            route_feats = [
                rf for rf in route_feats_all
                if str(rf.get("ln_kind", "TRUNK")).strip().upper() == "TRUNK" or _safe_int_local(rf.get("is_trunk", 0), 0) == 1
            ]
            dropped_non_trunk = int(max(0, len(route_feats_all) - len(route_feats)))
            if dropped_non_trunk > 0:
                U._log(ctx, f"Stage5: ignoring {dropped_non_trunk} non-trunk route feature(s) for pre-feeder pole generation.")
            if not route_feats:
                return U._fail(ctx, "Stage5: no TRUNK features available in main_route for trunk-pole generation.")

        # Parameters
        max_spac = U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0)
        pole_bend = float(params["pole_bend_d"])
        U._log(ctx, f"Stage5: average_pole_spacing_m (user value) = {max_spac:.3f} m")
        U._log(ctx, f"Stage5: pole_bend_d (user value) = {pole_bend} deg")
        dir_tol = float(params.get("dir_mrg_d", 10.0))
        toff_tol = float(params.get("toff_tol_d", 15.0))
        four_tol = float(params.get("four_tol_d", 15.0))

        snap_tol_m = float(params.get("snap_tol_m", 0.25))
        key_tol_m = float(params.get("key_tol_m", 0.05))
        kink_min_seg_m = float(params.get("kink_min_seg_m", max(0.25, 5.0 * key_tol_m)))

        # NOTE: inter_straight_d is used as the "support threshold" (<150 => support), NOT to define inter vs sect.
        inter_straight_d = float(params.get("anch_cnt_d", 150.0))

        # CAD LV drawing truth constants (20230721 - CAD - LV Drawings.pdf).
        # Alignment degrees use 180 as straight-through.
        INTER_MIN_D = 120.0
        SECT_MIN_D = 60.0
        SECT_MAX_D = 120.0
        TOFF_DRILL_D = 75.0  # drill on T-off if tap alignment < 75

        # FIX (SPEC ALIGNMENT): Effective-degree clustering tolerance is fixed at 10 degrees (non-adaptive)
        strict_dir_tol = 10.0

        # Version 3: place trunk first
        route_feats.sort(
            key=lambda d: (
                0 if str(d.get("ln_kind", "TRUNK")).upper() == "TRUNK" else 1,
                _safe_int_local(d.get("root_i"), 1),
                _safe_int_local(d.get("ord_i"), 1),
            )
        )

        lines_all = [rf["geometry"] for rf in route_feats if isinstance(rf["geometry"], LineString)]
        route_geom = _route_union(lines_all)

        all_poles: List[Point] = []
        trunk_pole_pts: List[Point] = []

        for rf in route_feats:
            ls = rf["geometry"]
            ln_kind = str(rf.get("ln_kind", "TRUNK")).upper()

            req: List[Point] = [Point(ls.coords[0]), Point(ls.coords[-1])]
            for p, ang in _vertex_angles(ls, min_seg_m=kink_min_seg_m):
                if ang < pole_bend:
                    req.append(p)

            req = _dedup_points(req, key_tol=key_tol_m)
            req_near = _points_near_line(req, ls, tol=max(key_tol_m, snap_tol_m))

            poles = _walk_spacing_poles(ls, req_near, max_spac)
            all_poles.extend(poles)

            if ln_kind == "TRUNK":
                trunk_pole_pts.extend(poles)

        all_poles = _dedup_points(all_poles, key_tol=key_tol_m)
        trunk_pole_pts = _dedup_points(trunk_pole_pts, key_tol=key_tol_m)

        d_before = [_dist_to_route(p, route_geom) for p in all_poles]
        all_poles = _snap_points_to_route(all_poles, route_geom, snap_tol=snap_tol_m)
        all_poles = _dedup_points(all_poles, key_tol=key_tol_m)
        d_after = [_dist_to_route(p, route_geom) for p in all_poles]

        trunk_pole_pts = _snap_points_to_route(trunk_pole_pts, route_geom, snap_tol=snap_tol_m)
        trunk_pole_pts = _dedup_points(trunk_pole_pts, key_tol=key_tol_m)

        # PATCH: filter "splinter" micro-segments created by tiny endpoint mismatches after snapping/splitting
        min_seg_len = float(max(1.0, 2.0 * snap_tol_m, key_tol_m))

        seg_dicts = _split_route_at_points(route_feats, all_poles, snap_tol=snap_tol_m, min_len=min_seg_len)
        if not seg_dicts:
            return U._fail(ctx, "Stage5: could not split route into pole-to-pole segments (no segments produced).")

        pole_by_key: Dict[Tuple[float, float], Point] = {}
        for p in all_poles:
            k = _key_xy(p, key_tol_m)
            if k not in pole_by_key:
                pole_by_key[k] = p
            else:
                cur = pole_by_key[k]
                if (p.x, p.y) < (cur.x, cur.y):
                    pole_by_key[k] = p

        pole_keys = sorted(list(pole_by_key.keys()), key=lambda kk: (kk[0], kk[1]))
        pole_points = [pole_by_key[k] for k in pole_keys]

        # Determine pole_role based on proximity to trunk poles
        trunk_idx_pack = _build_sindex_for_geoms(trunk_pole_pts)
        trunk_role_by_key: Dict[Tuple[float, float], str] = {}
        for k in pole_keys:
            p = pole_by_key[k]
            if trunk_pole_pts:
                i, d = _nearest_geom(p, trunk_idx_pack, trunk_pole_pts)
                trunk_role_by_key[k] = "TRUNK" if (i >= 0 and float(d) <= max(key_tol_m, snap_tol_m)) else "UNKNOWN"
            else:
                trunk_role_by_key[k] = "UNKNOWN"

        # Dedup segments so TRUNK and FEEDER cannot overlap:
        # if a pole-to-pole segment is identical, keep TRUNK over FEEDER.
        def _kind_rank(k: str) -> int:
            kk = str(k or "").strip().upper()
            if kk == "TRUNK":
                return 0
            if kk == "FEEDER":
                return 1
            return 2

        uniq_segs: Dict[Tuple[Tuple[float, float], Tuple[float, float], int], Dict[str, Any]] = {}
        for sd in seg_dicts:
            ls = sd["geometry"]
            a = Point(ls.coords[0])
            b = Point(ls.coords[-1])
            ka = _key_xy(a, key_tol_m)
            kb = _key_xy(b, key_tol_m)
            if ka not in pole_by_key or kb not in pole_by_key or ka == kb:
                continue
            k1, k2 = (ka, kb) if ka < kb else (kb, ka)
            root_i = _safe_int_local(sd.get("root_i", 1), 1)
            kk = (k1, k2, root_i)

            ln_kind_new = str(sd.get("ln_kind", "TRUNK")).strip().upper()
            if kk not in uniq_segs:
                uniq_segs[kk] = sd
            else:
                cur = uniq_segs[kk]
                ln_kind_cur = str(cur.get("ln_kind", "TRUNK")).strip().upper()

                r_new = _kind_rank(ln_kind_new)
                r_cur = _kind_rank(ln_kind_cur)

                if r_new < r_cur:
                    uniq_segs[kk] = sd
                elif r_new == r_cur:
                    if float(ls.length) < float(cur["geometry"].length):
                        uniq_segs[kk] = sd

        segs = list(uniq_segs.values())
        segs.sort(
            key=lambda d: (
                _safe_int_local(d.get("root_i"), 1),
                _safe_int_local(d.get("ord_i"), 1),
                str(d["src_seg"]),
                str(d.get("ln_kind", "TRUNK")),
                round(float(d["geometry"].length), 6),
            )
        )

        # =====================================================================
        # Bearings / degree for classification — MAINLINE ONLY (ROBUST TERMINALS)
        # =====================================================================
        MAINLINE_KINDS = {"TRUNK", "FEEDER"}

        # neighbors per pole (unique neighbor keys) and incident kinds per pole
        nbrs: Dict[Tuple[float, float], set] = {k: set() for k in pole_by_key.keys()}
        inc_kinds: Dict[Tuple[float, float], set] = {k: set() for k in pole_by_key.keys()}
        pole_roots: Dict[Tuple[float, float], List[int]] = {k: [] for k in pole_by_key.keys()}

        for sd in segs:
            ln_kind = str(sd.get("ln_kind", "TRUNK")).strip().upper()
            if ln_kind not in MAINLINE_KINDS:
                continue  # hard guard: ignore any non-mainline segments

            e = sd["geometry"]
            a = Point(e.coords[0])
            b = Point(e.coords[-1])
            ka = _key_xy(a, key_tol_m)
            kb = _key_xy(b, key_tol_m)
            if ka not in pole_by_key or kb not in pole_by_key or ka == kb:
                continue

            # neighbors
            nbrs[ka].add(kb)
            nbrs[kb].add(ka)

            # incident kinds for cable_mix
            inc_kinds[ka].add(ln_kind)
            inc_kinds[kb].add(ln_kind)

            ri = _safe_int_local(sd.get("root_i", 1), 1)
            pole_roots[ka].append(ri)
            pole_roots[kb].append(ri)

        # Graph for root-distance ordering (keep all segments as before)
        G = nx.Graph()
        for k in pole_by_key.keys():
            G.add_node(k)
        for sd in segs:
            e = sd["geometry"]
            a = Point(e.coords[0])
            b = Point(e.coords[-1])
            ka = _key_xy(a, key_tol_m)
            kb = _key_xy(b, key_tol_m)
            if ka == kb or ka not in pole_by_key or kb not in pole_by_key:
                continue
            w = float(e.length)
            if G.has_edge(ka, kb):
                if w < float(G[ka][kb].get("weight", w)):
                    G[ka][kb]["weight"] = w
            else:
                G.add_edge(ka, kb, weight=w)

        plan_mode = _get_plan_mode(ctx, params)
        root_starts = _load_root_starts(ctx, plan_mode)
        U._log(ctx, f"Stage5(V3): detected {len(root_starts)} root start point(s) from Stage3 ({plan_mode}).")

        root_nodes: Dict[int, Tuple[float, float]] = {}
        for i, rp in enumerate(root_starts, 1):
            rk = _nearest_pole_key_for_point(rp, pole_points, pole_keys, key_tol_m)
            root_nodes[i] = rk

        pole_root_i: Dict[Tuple[float, float], int] = {}
        for k in pole_by_key.keys():
            rr = pole_roots.get(k, [])
            if not rr:
                pole_root_i[k] = 1
                continue
            counts: Dict[int, int] = {}
            for r in rr:
                counts[int(r)] = counts.get(int(r), 0) + 1
            mx = max(counts.values())
            winners = sorted([ri for ri, c in counts.items() if c == mx])
            pole_root_i[k] = int(winners[0])

        dist_by_root: Dict[int, Dict[Tuple[float, float], float]] = {}
        for ri, rk in sorted(root_nodes.items()):
            try:
                dist = nx.single_source_dijkstra_path_length(G, rk, weight="weight")
                dist_by_root[int(ri)] = {k: float(v) for k, v in dist.items()}
            except Exception:
                dist_by_root[int(ri)] = {}

        def pole_sort_key(k: Tuple[float, float]) -> Tuple[int, float, float, float]:
            ri = int(pole_root_i.get(k, 1))
            dd = float(dist_by_root.get(ri, {}).get(k, float("inf")))
            p = pole_by_key[k]
            return (ri, dd, float(p.x), float(p.y))

        ordered_keys = sorted(list(pole_by_key.keys()), key=pole_sort_key)

        pole_id_by_key: Dict[Tuple[float, float], str] = {}
        pole_droot_by_key: Dict[Tuple[float, float], float] = {}
        for i, k in enumerate(ordered_keys):
            pole_id_by_key[k] = f"P{i+1:06d}"
            ri = int(pole_root_i.get(k, 1))
            pole_droot_by_key[k] = float(dist_by_root.get(ri, {}).get(k, float("inf")))

        # Pole classification
        records: List[Dict[str, Any]] = []
        deg_counts: Dict[int, int] = {}
        n_four_ok = 0
        n_four_fail = 0
        n_multi = 0
        n_reclass_to_tri = 0
        n_reclass_to_toff = 0
        n_adaptive_used = 0
        acute_sections = 0

        for k in ordered_keys:
            # ROBUST: degree by unique neighbors (mainline only)
            neigh_list = sorted(list(nbrs.get(k, set())))
            deg_neighbors = int(len(neigh_list))

            # bearings derived from unique neighbors (prevents dup segment artifacts)
            bearings: List[float] = []
            pk = pole_by_key[k]
            for nbk in neigh_list:
                pb = pole_by_key.get(nbk)
                if pb is None:
                    continue
                bearings.append(_bearing_deg(pk, pb))

            # SPEC ALIGNMENT: compute effective directions with fixed 10-degree clustering (non-adaptive)
            clusters = _cluster_bearings_circular(bearings, strict_dir_tol)

            # For classification, keep deg as clustered directions,
            # but terminals must be decided by neighbor-degree.
            deg = int(len(clusters))

            deg_counts[int(deg_neighbors)] = deg_counts.get(int(deg_neighbors), 0) + 1

            ang_deg = None
            ptype = "inter"
            ptype_eng = "int"
            four_ok = 0
            four_fail = 0
            cross_ang = None

            # New explicit QA/rule fields
            acute = 0
            tri_bal = 0
            cross_like = 0

            # ULTIMATE TRUTH output fields (<=10 char for SHP)
            cable_mix = 0
            drill_req = 0
            man_calc = 0
            man_val = 0
            anch_req = 0
            sup_req = 0

            tap_ang = None

            # Determine cable mix at pole: TRUNK + FEEDER both present
            kinds_here = set([str(x).strip().upper() for x in inc_kinds.get(k, set()) if x])
            if ("TRUNK" in kinds_here) and ("FEEDER" in kinds_here):
                cable_mix = 1

            # -----------------------------
            # TERMINALS: decide by neighbor degree (NOT by cluster count)
            # -----------------------------
            if deg_neighbors <= 0:
                # isolated: treat as terminal (should be rare)
                ptype = "term"
                ptype_eng = "term"
                deg = 1
            elif deg_neighbors == 1:
                ptype = "term"
                ptype_eng = "term"
                deg = 1
            else:
                # Non-terminal: use clustered direction count for geometry typing
                if deg <= 0:
                    # safety fallback: treat as terminal if clustering failed
                    ptype = "term"
                    ptype_eng = "term"
                    deg = 1

                elif deg == 1:
                    # with >1 neighbor this means directions collapsed into 1 cluster (near-collinear),
                    # treat as intermediate straight-ish (but still needs support by your rules elsewhere)
                    ptype = "inter"
                    ptype_eng = "int"
                    anch_req = 1
                    sup_req = 1

                elif deg == 2:
                    b1 = _circular_mean_deg(clusters[0])
                    b2 = _circular_mean_deg(clusters[1])
                    ang = _alignment_angle(b1, b2)
                    ang_deg = float(ang)

                    if cable_mix == 1 or (SECT_MIN_D <= ang < SECT_MAX_D):
                        ptype = "sect"
                        ptype_eng = "sect"
                        anch_req = 1
                        sup_req = 1
                        drill_req = 1
                        if ang < 90.0:
                            acute = 1
                            acute_sections += 1
                    elif ang >= INTER_MIN_D:
                        ptype = "inter"
                        ptype_eng = "int"
                        if ang < 180.0:
                            anch_req = 1
                        sup_req = 1 if ang < inter_straight_d else 0
                    else:
                        ptype = "review"
                        ptype_eng = "review"
                        drill_req = 0
                        man_calc = 1
                        man_val = 1
                        sup_req = 0
                        anch_req = 0
                        if ang < 60.0:
                            acute = 1
                            acute_sections += 1

                elif deg == 3:
                    means = [_circular_mean_deg(c) for c in clusters]

                    pair_align = []
                    pair_idx = []
                    for a in range(3):
                        for b in range(a + 1, 3):
                            al = _alignment_angle(means[a], means[b])
                            pair_align.append(al)
                            pair_idx.append((a, b))

                    max_i = int(max(range(len(pair_align)), key=lambda i: float(pair_align[i]))) if pair_align else -1
                    is_t_geom = (max_i >= 0 and float(pair_align[max_i]) >= (180.0 - toff_tol))

                    if is_t_geom:
                        ptype = "toff"
                        ptype_eng = "toff"

                        i1, i2 = pair_idx[max_i]
                        rem = [0, 1, 2]
                        rem.remove(i1)
                        rem.remove(i2)
                        ir = rem[0]

                        t1 = _alignment_angle(means[ir], means[i1])
                        t2 = _alignment_angle(means[ir], means[i2])
                        tap_ang = float(min(t1, t2))

                        anch_req = 1
                        sup_req = 1
                        drill_req = 1 if (tap_ang is not None and tap_ang < TOFF_DRILL_D) else 0

                        man_calc = 1
                        man_val = 0
                    else:
                        ptype = "tri"
                        ptype_eng = "3way"
                        drill_req = 1
                        man_calc = 1
                        man_val = 1
                        sup_req = 0
                        anch_req = 0

                    if ptype == "tri":
                        tri_bal = 1 if _tri_balanced_from_means(means, lo=110.0, hi=130.0) else 0

                else:
                    means = [_circular_mean_deg(c) for c in clusters]
                    pairs = []
                    for a in range(len(means)):
                        for b in range(a + 1, len(means)):
                            al = _alignment_angle(means[a], means[b])
                            if al >= (180.0 - four_tol):
                                pairs.append((a, b, al))

                    if len(pairs) >= 2:
                        pairs.sort(key=lambda t: (-t[2], t[0], t[1]))
                        first = pairs[0]
                        second = None
                        for pr in pairs[1:]:
                            if len({first[0], first[1], pr[0], pr[1]}) == 4:
                                second = pr
                                break
                        if second is not None:
                            d1 = means[first[0]]
                            d2 = means[second[0]]
                            cross_ang = float(_angle_between_bearings(d1, d2))
                            if abs(cross_ang - 90.0) <= four_tol:
                                four_ok = 1

                    if four_ok == 1:
                        ptype = "four"
                        ptype_eng = "4way"
                        n_four_ok += 1
                        cross_like = 1

                        anch_req = 0
                        sup_req = 0
                        drill_req = 0
                        man_calc = 0
                        man_val = 0

                    else:
                        four_fail = 1
                        n_four_fail += 1
                        looser = float(max(strict_dir_tol, min(30.0, 2.0 * strict_dir_tol)))
                        clusters2 = _cluster_bearings_circular(bearings, looser)
                        if len(clusters2) == 3:
                            means2 = [_circular_mean_deg(c) for c in clusters2]
                            pair_align2 = []
                            pair_idx2 = []
                            for a in range(3):
                                for b in range(a + 1, 3):
                                    al2 = _alignment_angle(means2[a], means2[b])
                                    pair_align2.append(al2)
                                    pair_idx2.append((a, b))

                            max_i2 = int(max(range(len(pair_align2)), key=lambda i: float(pair_align2[i]))) if pair_align2 else -1
                            is_t_geom2 = (max_i2 >= 0 and float(pair_align2[max_i2]) >= (180.0 - toff_tol))

                            if is_t_geom2:
                                ptype = "toff"
                                ptype_eng = "toff"

                                i1, i2 = pair_idx2[max_i2]
                                rem = [0, 1, 2]
                                rem.remove(i1)
                                rem.remove(i2)
                                ir = rem[0]
                                t1 = _alignment_angle(means2[ir], means2[i1])
                                t2 = _alignment_angle(means2[ir], means2[i2])
                                tap_ang = float(min(t1, t2))

                                anch_req = 1
                                sup_req = 1
                                drill_req = 1 if (tap_ang is not None and tap_ang < TOFF_DRILL_D) else 0
                                man_calc = 1
                                man_val = 0

                                n_reclass_to_toff += 1
                            else:
                                ptype = "tri"
                                ptype_eng = "3way"
                                drill_req = 1
                                man_calc = 1
                                man_val = 1
                                sup_req = 0
                                anch_req = 0

                                n_reclass_to_tri += 1
                                tri_bal = 1 if _tri_balanced_from_means(means2, lo=110.0, hi=130.0) else 0

                            deg = 3
                        else:
                            ptype = "review"
                            ptype_eng = "review"
                            n_multi += 1
                            U._log(ctx, f"WARNING: pole at {k} deg>=4 near-cross failed; classified for manual review.")

                            drill_req = 0
                            man_calc = 1
                            man_val = 1
                            sup_req = 0
                            anch_req = 0

            # Terminal pole ultimate truth: anchor/support required, not manual
            if ptype == "term":
                anch_req = 1
                sup_req = 1
                drill_req = 0
                man_calc = 0
                man_val = 0

            # Ensure four-way never carries support/anchor even if earlier defaults were set
            if ptype == "four":
                anch_req = 0
                sup_req = 0
                drill_req = 0
                man_calc = 0
                man_val = 0

            pole_role = str(trunk_role_by_key.get(k, "UNKNOWN"))
            if pole_role != "TRUNK":
                if "FEEDER" in kinds_here:
                    pole_role = "FEEDER"
                elif "TRUNK" in kinds_here:
                    pole_role = "TRUNK"

            records.append(
                {
                    "pole_id": pole_id_by_key[k],
                    "root_i": int(pole_root_i.get(k, 1)),
                    "d_root": float(pole_droot_by_key.get(k, float("inf"))),
                    "ptype": ptype,
                    "ptype_eng": ptype_eng,
                    "deg": int(deg),
                    "ang_deg": float(ang_deg) if ang_deg is not None else None,
                    "four_ok": int(four_ok),
                    "four_fail": int(four_fail),
                    "cross_ang": float(cross_ang) if cross_ang is not None else None,
                    "cross_like": int(cross_like),
                    "acute": int(acute),
                    "tri_bal": int(tri_bal),
                    "pme": 0,
                    "sup_req": int(sup_req),
                    "pole_role": pole_role,
                    "cable_mix": int(cable_mix),
                    "drill_req": int(drill_req),
                    "man_calc": int(man_calc),
                    "man_val": int(man_val),
                    "anch_req": int(anch_req),
                    "sup_req2": int(sup_req),
                    "tap_ang": float(tap_ang) if tap_ang is not None else None,
                }
            )

        poles_gdf = gpd.GeoDataFrame(records, geometry=[pole_by_key[k] for k in ordered_keys], crs=route.crs)

        # Amendment mode: defer type classification until later stages.
        defer_pole_type_classification = bool(
            int(params.get("defer_pole_type_classification", ctx.get("defer_pole_type_classification", 1) or 1) or 1)
        )
        if defer_pole_type_classification:
            poles_gdf["ptype"] = "int"
            poles_gdf["ptype_eng"] = "int"
            poles_gdf["ang_deg"] = None
            poles_gdf["four_ok"] = 0
            poles_gdf["four_fail"] = 0
            poles_gdf["cross_ang"] = None
            poles_gdf["cross_like"] = 0
            poles_gdf["acute"] = 0
            poles_gdf["tri_bal"] = 0
            poles_gdf["drill_req"] = 0
            poles_gdf["man_calc"] = 0
            poles_gdf["man_val"] = 0
            poles_gdf["anch_req"] = 0
            poles_gdf["sup_req"] = 0
            poles_gdf["sup_req2"] = 0
            poles_gdf["tap_ang"] = None
            U._log(ctx, "Stage5(V3): deferred pole type classification (ptype forced to int).")

        # Road corridor rule (RESPECT_INFRA only)
        if _get_plan_mode(ctx, params) == "RESPECT_INFRA":
            roads_shp = str(ctx.get("roads_shp") or "")
            if not roads_shp or not os.path.exists(roads_shp):
                return U._fail(ctx, "RESPECT_INFRA requires roads_shp input for road corridor rule.")
            roads = gpd.read_file(roads_shp)
            roads = U._reproject_to_epsg(roads, int(params["crs_epsg"]), ctx, "roads")
            rgeoms = [g for g in list(roads.geometry) if g is not None and (not g.is_empty)]
            idx_pack = _build_sindex_for_geoms(rgeoms)

            road_corr = float(params["road_corr_m"])
            road_dev = float(params.get("road_dev_m", 0.0))

            rd_dist = []
            rd_ok = []
            for pp in poles_gdf.geometry:
                _, d = _nearest_geom(pp, idx_pack, rgeoms)
                rd_dist.append(float(d))
                if d <= road_corr:
                    rd_ok.append(1)
                elif d <= road_corr + road_dev:
                    rd_ok.append(0)
                else:
                    rd_ok.append(0)

            poles_gdf["rd_dist"] = rd_dist
            poles_gdf["rd_ok"] = rd_ok

            bad = poles_gdf[poles_gdf["rd_ok"] == 0]
            if not bad.empty:
                sample = [(r.pole_id, float(r.rd_dist)) for r in bad.itertuples(index=False)]
                U._log(ctx, f"WARNING: {len(bad)} poles outside corridor (or allowed deviation). Sample: {sample[:10]}")
        else:
            poles_gdf["rd_dist"] = 0.0
            poles_gdf["rd_ok"] = 1

        if int(ctx.get("use_no_go_zones") or 0) == 1 and ctx.get("exclusion_shp") and os.path.exists(str(ctx["exclusion_shp"])):
            try:
                ng = gpd.read_file(str(ctx["exclusion_shp"]))
                ng = U._reproject_to_epsg(ng, int(params["crs_epsg"]), ctx, "no_go_zones")
                geoms = [g for g in ng.geometry.tolist() if g is not None and (not g.is_empty)]
                u = unary_union(geoms) if geoms else None
            except Exception:
                u = None

            if u is not None and (not getattr(u, "is_empty", True)):
                fixed = []
                new_geoms = []
                for pt in poles_gdf.geometry:
                    if pt is None or getattr(pt, "is_empty", True):
                        new_geoms.append(pt)
                        fixed.append(0)
                        continue
                    if pt.within(u):
                        new_geoms.append(_nudge_point_outside_union(pt, u, eps=0.05))
                        fixed.append(1)
                    else:
                        new_geoms.append(pt)
                        fixed.append(0)

                poles_gdf = poles_gdf.copy()
                poles_gdf["ng_fix"] = fixed
                poles_gdf.set_geometry(new_geoms, inplace=True)
                if any(fixed):
                    U._log(ctx, f"Stage5: moved {sum(fixed)} poles out of no-go zones (ng_fix=1).")

        try:
            poles_gdf, cust_poly_report = U.enforce_poles_outside_customer_polygons(
                poles_gdf,
                ctx,
                int(params["crs_epsg"]),
            )
            if int(cust_poly_report.get("moved_count", 0) or 0) > 0:
                U._log(
                    ctx,
                    "Stage5: moved "
                    f"{int(cust_poly_report['moved_count'])} pole(s) outside customer polygon footprint(s) "
                    f"(source={cust_poly_report.get('source_path', '')}).",
                )
        except Exception as exc:
            U._log(ctx, f"Stage5: WARNING: customer polygon pole guard skipped ({exc})")



        # Write poles
        out_poles = os.path.join(ctx["final_dir"], "poles_all.shp")
        U._write_shp(poles_gdf, out_poles)
        ctx["stage5_poles_all_shp"] = out_poles

        # Write network work lines (preserve hierarchy fields)
        edge_recs: List[Dict[str, Any]] = []
        for i, sd in enumerate(segs, 1):
            ls = sd["geometry"]
            a = Point(ls.coords[0])
            b = Point(ls.coords[-1])
            ka = _key_xy(a, key_tol_m)
            kb = _key_xy(b, key_tol_m)
            if ka not in pole_id_by_key or kb not in pole_id_by_key or ka == kb:
                continue

            ln_kind = _safe_text_local(sd.get("ln_kind", "TRUNK"), "TRUNK").strip().upper()
            is_trunk = _safe_int_local(sd.get("is_trunk", 1 if ln_kind == "TRUNK" else 0), 1 if ln_kind == "TRUNK" else 0)
            root_i_for_backbone = _safe_int_local(sd.get("root_i", 1), 1)
            backbone_id = _safe_text_local(sd.get("backbone_id"), f"T{root_i_for_backbone:03d}")

            fallback_ri = min(_safe_int_local(pole_root_i.get(ka, 1), 1), _safe_int_local(pole_root_i.get(kb, 1), 1))
            eri = _safe_int_local(sd.get("root_i", fallback_ri), fallback_ri)
            edge_recs.append(
                {
                    "edge_id": f"E{i:06d}",
                    "root_i": _safe_int_local(eri, 1),
                    "infra_ok": _safe_int_local(sd.get("infra_ok", 1), 1),
                    "a_pid": str(pole_id_by_key[ka]),
                    "b_pid": str(pole_id_by_key[kb]),
                    "len_m": float(ls.length),
                    "src_seg": str(sd.get("src_seg", ""))[:10],
                    "ln_kind": ln_kind,
                    "is_trunk": _safe_int_local(is_trunk, 0),
                    "backbone_id": backbone_id,
                    "geometry": ls,
                }
            )

        net_gdf = gpd.GeoDataFrame(
            {
                "edge_id": [r["edge_id"] for r in edge_recs],
                "root_i": [int(r["root_i"]) for r in edge_recs],
                "infra_ok": [int(r["infra_ok"]) for r in edge_recs],
                "a_pid": [str(r["a_pid"]) for r in edge_recs],
                "b_pid": [str(r["b_pid"]) for r in edge_recs],
                "len_m": [float(r["len_m"]) for r in edge_recs],
                "src_seg": [str(r["src_seg"]) for r in edge_recs],
                "ln_kind": [str(r["ln_kind"]) for r in edge_recs],
                "is_trunk": [int(r["is_trunk"]) for r in edge_recs],
                "backbone_id": [str(r["backbone_id"]) for r in edge_recs],
            },
            geometry=[r["geometry"] for r in edge_recs],
            crs=route.crs,
        )

        material_report = _trunk_material_report(poles_gdf, net_gdf, params)
        ctx["stage5_trunk_material_status"] = str(material_report.get("trunk_status", "OK"))
        ctx["stage5_trunk_material_report"] = material_report

        out_net = os.path.join(ctx["inter_dir"], "net_lns_work.shp")
        U._write_shp(net_gdf, out_net)
        ctx["stage5_net_work_shp"] = out_net
        ctx["stage5_pole_bend_d_used"] = float(pole_bend)

        # Diagnostics
        def _stat(v: List[float]) -> Tuple[float, float, float]:
            vv = sorted([float(x) for x in v if x is not None and math.isfinite(float(x))])
            if not vv:
                return (0.0, 0.0, 0.0)
            mid = vv[len(vv) // 2]
            return (vv[0], mid, vv[-1])

        bmin, bmed, bmax = _stat(d_before)
        amin, amed, amax = _stat(d_after)

        counts = poles_gdf["ptype"].value_counts().to_dict()
        counts_eng = poles_gdf["ptype_eng"].value_counts().to_dict()
        avg_edge = float(net_gdf["len_m"].mean()) if (not net_gdf.empty and "len_m" in net_gdf.columns) else 0.0
        trunk_poles_n = int((poles_gdf["pole_role"] == "TRUNK").sum()) if "pole_role" in poles_gdf.columns else 0
        n_cmix = int((poles_gdf["cable_mix"] == 1).sum()) if "cable_mix" in poles_gdf.columns else 0
        n_manual = int((poles_gdf["man_calc"] == 1).sum()) if "man_calc" in poles_gdf.columns else 0

        U._log(ctx, f"Stage5(V3): poles placed = {len(poles_gdf)} (trunk poles={trunk_poles_n}); avg pole-to-pole segment length ~ {avg_edge:.1f} m")
        U._log(ctx, f"Stage5(V3): route snap tol = {snap_tol_m} m; key tol = {key_tol_m} m; kink_min_seg_m={kink_min_seg_m} m")
        U._log(ctx, f"Stage5(V3): pole distance->route BEFORE snap (min/med/max) = {bmin:.4f}/{bmed:.4f}/{bmax:.4f} m")
        U._log(ctx, f"Stage5(V3): pole distance->route AFTER  snap (min/med/max) = {amin:.4f}/{amed:.4f}/{amax:.4f} m")
        U._log(ctx, f"Stage5(V3): atomic edge segments after split = {len(net_gdf)} (deduped)")
        U._log(ctx, f"Stage5(V3): deg_counts (by neighbor-degree) = {deg_counts}")
        U._log(ctx, f"Stage5(V3): pole counts by type (ptype) = {counts}")
        U._log(ctx, f"Stage5(V3): pole counts by engineering type (ptype_eng) = {counts_eng}")
        U._log(ctx, f"Stage5(V3): four_ok={n_four_ok} four_fail={n_four_fail} reclass_tri={n_reclass_to_tri} reclass_toff={n_reclass_to_toff} multi={n_multi}")
        U._log(ctx, f"Stage5(V3): effective-direction clustering uses fixed 10° tolerance (spec).")
        U._log(ctx, f"Stage5(V3): ultimate-truth flags: cable_mix={n_cmix} manual_calc={n_manual}")
        if acute_sections:
            U._log(ctx, f"Stage5(V3): acute section bends (ang_deg < 90) count = {acute_sections}")
        U._log(ctx, f"Stage5(V3): wrote net_lns_work.shp (n={len(net_gdf)}) with hierarchy fields.")

        # Optional per-type splits
        for t in ["term", "inter", "sect", "toff", "tri", "four", "multi"]:
            sub = poles_gdf[poles_gdf["ptype"] == t].copy()
            if sub.empty:
                continue
            U._write_shp(sub, os.path.join(ctx["final_dir"], f"poles_{t}.shp"))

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
        print("Stage 5 failed:", out.get("error"))
        return 1
    print("Stage 5 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
