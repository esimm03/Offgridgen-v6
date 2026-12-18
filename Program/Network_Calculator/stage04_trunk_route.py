# stage04_trunk_route.py
# ======================
"""
Stage 4 (AMENDED, QUADRANT TRUNK) — Backbone trunk creation using USER-CHOSEN CLUSTERS (K=2/3/4/5)
and limiting to max ONE trunk per quadrant around each power source root.

AMENDMENTS (Road network + exclusion zones):
- Plan mode now supports RESPECT_ROAD_NETWORK (and treats legacy RESPECT_INFRA / RESPECT_ROADS as RESPECT_ROAD_NETWORK).
- In RESPECT_ROAD_NETWORK, trunk routing is constrained to the road network AND must remain within the road corridor buffer.
  * Road-routing fallback to straight lines is NOT permitted in RESPECT_ROAD_NETWORK.
- New optional exclusion zones input (polygon/multipolygon):
    * customers inside exclusion are removed (ignored completely)
    * strictness option:
        1) "NO_POLES_NO_CROSS" => trunk lines may NOT intersect exclusion polygons (no overhead crossing)
        2) "NO_POLES_ALLOW_CROSS" => trunk lines may cross (poles-only enforcement happens in later stages)
    * if user_trunk_enabled=1 and the user trunk crosses an exclusion polygon, that polygon is ignored.

Fixes included:
1) TRUE polygon safety:
   - trunk_clusters.shp and svc_area.shp are guaranteed polygon/multipolygon.
   - all non-polygon geometries are forced to polygon via buffer or dropped.
2) ROOT support:
   - supports multiple roots via root_i assignments (Stage 3 outputs).
3) USER TRUNK support:
- if user_trunk_enabled=1, loads a user trunk LineString and uses it as the backbone route
    (NOTE: when disconnected user trunk sections are detected, the user can choose whether to
     stitch them by shortest endpoint bridges before downstream pole/feeder generation.)
   - trunk clustering outputs used by Stage 6 are derived from the USER trunk vertices:
       * centroid set = vertices along the user trunk LineString
       * customers assigned to nearest centroid vertex
       * outputs written as trunk_centroids.shp, trunk_clusters.shp, customers_trunk_clustered.shp

Usage:
  python stage04_trunk_route.py --run_settings "<path_to_run_settings.json>"
"""

from __future__ import annotations

import argparse
import math
import os
import random
import json
import hashlib
from typing import Any, Dict, List, Tuple, Optional

import geopandas as gpd
import pandas as pd
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPoint,
    Point,
    Polygon,
    MultiPolygon,
    GeometryCollection,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union, linemerge

import stage01_setup_and_params as U


# -----------------------------
# Shapefile delete helper
# -----------------------------

def _delete_shp_set(path: str) -> None:
    if not path:
        return
    base, _ = os.path.splitext(path)
    for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".fix", ".sbn", ".sbx"]:
        p = base + ext
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


# -----------------------------
# Plan mode helper
# -----------------------------

def _get_plan_mode(ctx: Dict[str, Any], params: Dict[str, Any]) -> str:
    """
    Normalized plan mode (canonical):
      - RESPECT_ROAD_NETWORK
    Legacy aliases accepted:
      - RESPECT_ROADS
      - RESPECT_INFRA
      - RESPECT_INFRASTRUCTURE
    """
    pm = (ctx.get("plan_mode") or params.get("plan_mode") or "CROW_FLIES")
    pm = str(pm).strip().upper()
    if pm in ("RESPECT_ROAD_NETWORK", "RESPECT_ROADS", "RESPECT_INFRA", "RESPECT_INFRASTRUCTURE"):
        return "RESPECT_ROAD_NETWORK"
    return "CROW_FLIES"


# -----------------------------
# Truthy helper (robust gate)
# -----------------------------

def _is_truthy(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float)):
        try:
            return int(v) != 0
        except Exception:
            return False
    s = str(v).strip().lower()
    return s in ("1", "true", "t", "yes", "y", "on")


def _optional_bool(v: Any) -> Optional[bool]:
    if v is None:
        return None
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float)):
        try:
            return bool(int(v))
        except Exception:
            return None
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    if s in ("", "ask", "auto", "prompt", "default"):
        return None
    return None


def _resolve_user_trunk_stitch_pref(ctx: Dict[str, Any], params: Dict[str, Any]) -> Optional[bool]:
    """
    Returns:
      True  -> stitch disconnected user trunk parts
      False -> do not stitch; continue with disconnected trunk
      None  -> ask user
    """
    for key in ("user_trunk_stitch_gaps", "user_trunk_auto_stitch"):
        vb = _optional_bool((ctx or {}).get(key))
        if vb is not None:
            return vb
        vb = _optional_bool((params or {}).get(key))
        if vb is not None:
            return vb
    return None


# -----------------------------
# Exclusion zones helpers
# -----------------------------

def _norm_excl_strictness(v: Any) -> str:
    s = str(v or "").strip().upper()
    # Accept UI-ish strings too
    if "LINES CANNOT CROSS" in s or "NO_CROSS" in s or "OVERHEAD" in s:
        return "NO_POLES_NO_CROSS"
    if "LINES MAY CROSS" in s or "ALLOW_CROSS" in s:
        return "NO_POLES_ALLOW_CROSS"
    if s in ("NO_POLES_NO_CROSS", "NO_POLES_ALLOW_CROSS"):
        return s
    # default: less strict
    return "NO_POLES_ALLOW_CROSS"


def _load_exclusion_zones(ctx: Dict[str, Any], params: Dict[str, Any], epsg: int) -> Tuple[gpd.GeoDataFrame, str]:
    """
    Loads optional exclusion zones polygon layer.
    Accepted ctx keys (first found wins):
      - ctx["exclusion_zones_shp"]
      - ctx["exclusion_zone_shp"]
      - ctx["exclusion_shp"]
    Returns (gdf, used_path). If not provided/invalid, returns (empty_gdf,"").
    """
    cand = [
        ctx.get("exclusion_zones_shp"),
        ctx.get("exclusion_zone_shp"),
        ctx.get("exclusion_shp"),
    ]
    p = next((str(x).strip() for x in cand if x), "")
    if not p:
        return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}"), ""

    p = os.path.abspath(os.path.expanduser(p))
    if not os.path.exists(p):
        U._log(ctx, f"Stage4: exclusion zones path provided but not found: {p} (ignored)")
        return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}"), ""

    try:
        g = gpd.read_file(p)
        if g is None or g.empty:
            return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}"), p
        g = U._reproject_to_epsg(g, epsg, ctx, "exclusion_zones")
        # ensure polygonal; buffer small if needed
        g = _ensure_polygon_gdf(g, buf_m=float(ctx.get("exclusion_force_poly_buf_m", 1.0)), ctx=ctx, label="exclusion_zones")
        if g is None or g.empty:
            return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}"), p
        # create stable id
        g = g.copy()
        if "excl_id" not in g.columns:
            g["excl_id"] = [f"EX{i+1:04d}" for i in range(len(g))]
        else:
            g["excl_id"] = g["excl_id"].astype(str).fillna("")
            bad = (g["excl_id"].str.strip() == "") | g["excl_id"].duplicated()
            if bad.any():
                g["excl_id"] = [f"EX{i+1:04d}" for i in range(len(g))]
        return g[["excl_id", "geometry"]].copy(), p
    except Exception as e:
        U._log(ctx, f"Stage4: failed reading exclusion zones ({p}): {e} (ignored)")
        return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}"), ""


def _drop_customers_in_exclusion(ctx: Dict[str, Any], cust_pts: gpd.GeoDataFrame, excl: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if cust_pts is None or cust_pts.empty:
        return cust_pts
    if excl is None or excl.empty:
        return cust_pts

    try:
        excl_u = unary_union(list(excl.geometry))
        if excl_u is None or getattr(excl_u, "is_empty", True):
            return cust_pts
    except Exception:
        return cust_pts

    before = int(len(cust_pts))
    try:
        mask = cust_pts.geometry.apply(lambda g: False if (g is None or getattr(g, "is_empty", True)) else bool(g.within(excl_u)))
        out = cust_pts.loc[~mask].copy()
        removed = before - int(len(out))
        if removed > 0:
            U._log(ctx, f"Stage4: exclusion zones removed {removed} customers (ignored completely).")
        return out
    except Exception:
        return cust_pts


def _ignore_exclusions_crossed_by_user_trunk(ctx: Dict[str, Any], excl: gpd.GeoDataFrame, user_trunk_geom: BaseGeometry) -> Tuple[gpd.GeoDataFrame, List[str]]:
    """
    Per spec: if user's generated trunk crosses the exclusion zone, that one polygon is ignored.
    Applies only to enforcement (line crossing); customers still get removed earlier.
    """
    if excl is None or excl.empty or user_trunk_geom is None or getattr(user_trunk_geom, "is_empty", True):
        return excl, []

    ignored: List[str] = []
    keep_rows = []
    for i, r in excl.reset_index(drop=True).iterrows():
        g = r.geometry
        if g is None or getattr(g, "is_empty", True):
            continue
        try:
            if user_trunk_geom.intersects(g):
                ignored.append(str(r.get("excl_id", f"EX{i+1:04d}")))
                continue
        except Exception:
            # if uncertain, keep it (safer)
            keep_rows.append(i)
            continue
        keep_rows.append(i)

    out = excl.iloc[keep_rows].copy() if keep_rows else excl.iloc[0:0].copy()
    return out, ignored


def _enforce_no_cross_exclusions(ctx: Dict[str, Any], line: BaseGeometry, excl: gpd.GeoDataFrame) -> Optional[str]:
    """
    Strict mode: trunk lines cannot cross/intersect exclusion polygons.
    Returns error message if violated, else None.
    """
    if line is None or getattr(line, "is_empty", True):
        return None
    if excl is None or excl.empty:
        return None
    try:
        u = unary_union(list(excl.geometry))
        if u is None or getattr(u, "is_empty", True):
            return None
    except Exception:
        return None

    try:
        if line.intersects(u):
            return "Stage4: trunk route intersects exclusion zone(s) under strict mode (NO_POLES_NO_CROSS)."
    except Exception:
        # if we can't safely test, fail closed in strict mode
        return "Stage4: could not validate exclusion crossing (strict mode); refusing to proceed."

    return None


def _reroute_line_around_exclusions(
    ctx: Dict[str, Any],
    geom: BaseGeometry,
    excl_gdf: gpd.GeoDataFrame,
    params: Dict[str, Any],
    allowed_area: Optional[BaseGeometry] = None,
) -> BaseGeometry:
    """
    STRICT mode helper:
    If a line crosses exclusion polygons, attempt to detour around them using a small grid + A*.
    This is designed to be local (only around the crossing), so it stays fast.

    allowed_area:
      - If provided (e.g. road corridor polygon), the detour is constrained to stay inside it.
    """

    # ---- quick exits / sanity ----
    if geom is None or getattr(geom, "is_empty", True):
        return geom
    if excl_gdf is None or excl_gdf.empty:
        return geom

    # Parameters (safe defaults if not present in parameters.txt)
    try:
        grid_m = float(params.get("exclusion_grid_m", 25.0) or 25.0)  # grid spacing
    except Exception:
        grid_m = 25.0
    grid_m = max(5.0, min(200.0, grid_m))

    try:
        pad_m = float(params.get("exclusion_detour_pad_m", 150.0) or 150.0)  # bbox padding around crossing
    except Exception:
        pad_m = 150.0
    pad_m = max(20.0, pad_m)

    try:
        avoid_buf_m = float(params.get("exclusion_detour_buffer_m", 2.0) or 2.0)  # buffer polygons a bit (avoid “touch”)
    except Exception:
        avoid_buf_m = 2.0
    avoid_buf_m = max(0.5, avoid_buf_m)

    # Build union obstacle (buffered)
    try:
        u0 = unary_union([g for g in excl_gdf.geometry if g is not None and (not g.is_empty)])
        if u0 is None or getattr(u0, "is_empty", True):
            return geom
        obstacle = u0.buffer(avoid_buf_m)
    except Exception:
        return geom

    # Convert MultiLineString-ish into one LineString when possible
    try:
        if str(getattr(geom, "geom_type", "")).lower() in ("multilinestring", "geometrycollection"):
            merged = linemerge(geom)
            if merged is not None and (not getattr(merged, "is_empty", True)):
                geom = merged
    except Exception:
        pass

    if str(getattr(geom, "geom_type", "")).lower() != "linestring":
        # Not something we can detour cleanly here
        return geom

    # If it doesn't intersect, done
    try:
        if not geom.intersects(obstacle):
            return geom
    except Exception:
        # strict-ish: if we can't test, just return original (Stage4 will re-check and fail)
        return geom

    # -----------------------------
    # Helpers used by A* grid routing
    # -----------------------------
    import heapq

    def _covers(area: Optional[BaseGeometry], pt: Point) -> bool:
        if area is None:
            return True
        try:
            return bool(area.covers(pt))
        except Exception:
            try:
                return bool(pt.within(area) or pt.intersects(area))
            except Exception:
                return False

    def _blocked(pt: Point) -> bool:
        try:
            return bool(obstacle.covers(pt))
        except Exception:
            try:
                return bool(pt.within(obstacle) or pt.intersects(obstacle))
            except Exception:
                return True

    def _edge_ok(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        seg = LineString([a, b])
        try:
            if seg.intersects(obstacle):
                return False
        except Exception:
            return False
        if allowed_area is not None:
            # keep the midpoint inside allowed area (cheap constraint)
            mx = (a[0] + b[0]) * 0.5
            my = (a[1] + b[1]) * 0.5
            if not _covers(allowed_area, Point(mx, my)):
                return False
        return True

    def _astar_grid(
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        bbox: Tuple[float, float, float, float],
        cell: float,
    ) -> Optional[List[Tuple[float, float]]]:
        minx, miny, maxx, maxy = bbox
        w = maxx - minx
        h = maxy - miny

        # cap grid size: if too big, make cells bigger until manageable
        max_nodes = 180_000
        cell_use = float(cell)
        while True:
            nx = int(math.floor(w / cell_use)) + 1
            ny = int(math.floor(h / cell_use)) + 1
            if nx * ny <= max_nodes:
                break
            cell_use *= 1.5
            if cell_use > 500:
                return None

        def to_ij(xy: Tuple[float, float]) -> Tuple[int, int]:
            x, y = xy
            i = int(round((x - minx) / cell_use))
            j = int(round((y - miny) / cell_use))
            i = max(0, min(nx - 1, i))
            j = max(0, min(ny - 1, j))
            return (i, j)

        def to_xy(ij: Tuple[int, int]) -> Tuple[float, float]:
            i, j = ij
            return (minx + i * cell_use, miny + j * cell_use)

        s = to_ij(start_xy)
        g = to_ij(goal_xy)

        # if start/goal land inside obstacle, nudge by searching nearby cells
        def nearest_free(ij: Tuple[int, int]) -> Optional[Tuple[int, int]]:
            i0, j0 = ij
            for r in range(0, 50):
                for di in range(-r, r + 1):
                    for dj in range(-r, r + 1):
                        ii = i0 + di
                        jj = j0 + dj
                        if ii < 0 or jj < 0 or ii >= nx or jj >= ny:
                            continue
                        p = Point(*to_xy((ii, jj)))
                        if _blocked(p):
                            continue
                        if not _covers(allowed_area, p):
                            continue
                        return (ii, jj)
            return None

        s2 = nearest_free(s)
        g2 = nearest_free(g)
        if s2 is None or g2 is None:
            return None
        s = s2
        g = g2

        def hscore(aij: Tuple[int, int]) -> float:
            ax, ay = to_xy(aij)
            bx, by = to_xy(g)
            return math.hypot(ax - bx, ay - by)

        open_heap: List[Tuple[float, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (hscore(s), s))
        came: Dict[Tuple[int, int], Tuple[int, int]] = {}
        gbest: Dict[Tuple[int, int], float] = {s: 0.0}
        closed: set = set()

        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == g:
                # reconstruct
                path_ij = [cur]
                while cur in came:
                    cur = came[cur]
                    path_ij.append(cur)
                path_ij.reverse()
                # convert to xy
                pts = [to_xy(p) for p in path_ij]
                return pts

            closed.add(cur)
            cx, cy = to_xy(cur)

            for di, dj in nbrs:
                nb = (cur[0] + di, cur[1] + dj)
                if nb[0] < 0 or nb[1] < 0 or nb[0] >= nx or nb[1] >= ny:
                    continue

                nx_xy = to_xy(nb)
                # node validity
                pnb = Point(*nx_xy)
                if _blocked(pnb):
                    continue
                if not _covers(allowed_area, pnb):
                    continue
                # edge validity
                if not _edge_ok((cx, cy), nx_xy):
                    continue

                step = math.hypot(nx_xy[0] - cx, nx_xy[1] - cy)
                cand = gbest[cur] + step
                if (nb not in gbest) or (cand < gbest[nb]):
                    gbest[nb] = cand
                    came[nb] = cur
                    heapq.heappush(open_heap, (cand + hscore(nb), nb))

        return None

    # -----------------------------
    # Local detour: do it segment-by-segment
    # -----------------------------
    coords = list(geom.coords)
    out_coords: List[Tuple[float, float]] = []

    for idx in range(len(coords) - 1):
        a = (float(coords[idx][0]), float(coords[idx][1]))
        b = (float(coords[idx + 1][0]), float(coords[idx + 1][1]))
        seg = LineString([a, b])

        try:
            hit = seg.intersects(obstacle)
        except Exception:
            hit = True

        if not hit:
            if not out_coords:
                out_coords.append(a)
            out_coords.append(b)
            continue

        # Find entry/exit points by cutting out obstacle area
        entry = None
        exitp = None
        try:
            outside = seg.difference(obstacle)
            parts: List[LineString] = []
            if outside is None or getattr(outside, "is_empty", True):
                parts = []
            else:
                gt = str(getattr(outside, "geom_type", "")).lower()
                if gt == "linestring":
                    parts = [outside]
                elif gt == "multilinestring":
                    parts = list(outside.geoms)
                else:
                    parts = []
            if len(parts) >= 2:
                # sort along original segment direction
                parts.sort(key=lambda ls: seg.project(Point(ls.coords[0])))
                first = parts[0]
                last = parts[-1]
                entry = (float(first.coords[-1][0]), float(first.coords[-1][1]))
                exitp = (float(last.coords[0][0]), float(last.coords[0][1]))
        except Exception:
            entry = None
            exitp = None

        # Fallback: detour the whole segment if we couldn't find entry/exit
        if entry is None or exitp is None:
            entry = a
            exitp = b

        # Bounding box for the LOCAL grid: around crossing + some padding
        minx = min(entry[0], exitp[0])
        miny = min(entry[1], exitp[1])
        maxx = max(entry[0], exitp[0])
        maxy = max(entry[1], exitp[1])

        # also include obstacle bounds (so grid includes the thing we go around)
        try:
            ob = obstacle.bounds
            minx = min(minx, float(ob[0]))
            miny = min(miny, float(ob[1]))
            maxx = max(maxx, float(ob[2]))
            maxy = max(maxy, float(ob[3]))
        except Exception:
            pass

        bbox = (minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)

        detour_pts = _astar_grid(entry, exitp, bbox=bbox, cell=grid_m)
        if not detour_pts:
            # No detour found: leave as-is (Stage4 will fail on re-check)
            return geom

        # Stitch: ensure continuity
        if not out_coords:
            out_coords.append(a)
        else:
            if out_coords[-1] != a:
                out_coords.append(a)

        # add detour (skip duplicate first)
        for p in detour_pts:
            pp = (float(p[0]), float(p[1]))
            if out_coords and out_coords[-1] == pp:
                continue
            out_coords.append(pp)

        # ensure we end at b
        if out_coords[-1] != b:
            out_coords.append(b)

    # Build final geometry and return
    try:
        out_ls = LineString(out_coords)
        return out_ls
    except Exception:
        return geom



def _excl_union_for_routing(ctx: Dict[str, Any], excl: gpd.GeoDataFrame, params: Dict[str, Any]) -> Optional[BaseGeometry]:
    """
    Build a single union geometry for routing avoidance.
    We also buffer it slightly so routes don't "kiss" the boundary (which can still count as intersects).
    """
    if excl is None or excl.empty:
        return None
    try:
        u = unary_union([g for g in excl.geometry.tolist() if g is not None and (not g.is_empty)])
    except Exception:
        return None
    if u is None or getattr(u, "is_empty", True):
        return None

    # Small safety buffer (metres). You can tweak via run_settings.json if you want.
    pole_sp = U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0)
    buf_m = float(params.get("exclusion_avoid_buffer_m", max(0.5, min(5.0, 0.10 * pole_sp))))
    try:
        u2 = u.buffer(buf_m)
        if u2 is not None and (not u2.is_empty):
            u = u2
    except Exception:
        pass

    return u


def _grid_detour_path(
    ctx: Dict[str, Any],
    a: Point,
    b: Point,
    obst: BaseGeometry,
    *,
    step_m: float,
    pad_m: float,
) -> Optional[LineString]:
    """
    A* search on a grid to connect a->b without intersecting obst.
    Returns a LineString, or None if no route found.
    """
    import heapq

    if a is None or b is None or a.is_empty or b.is_empty:
        return None
    if obst is None or getattr(obst, "is_empty", True):
        return LineString([(float(a.x), float(a.y)), (float(b.x), float(b.y))])

    # Bounding box around both points + obstacle bounds + padding
    try:
        minx = min(float(a.x), float(b.x), float(obst.bounds[0])) - pad_m
        miny = min(float(a.y), float(b.y), float(obst.bounds[1])) - pad_m
        maxx = max(float(a.x), float(b.x), float(obst.bounds[2])) + pad_m
        maxy = max(float(a.y), float(b.y), float(obst.bounds[3])) + pad_m
    except Exception:
        minx = min(float(a.x), float(b.x)) - pad_m
        miny = min(float(a.y), float(b.y)) - pad_m
        maxx = max(float(a.x), float(b.x)) + pad_m
        maxy = max(float(a.y), float(b.y)) + pad_m

    # Avoid insane grids: auto-increase step if too many nodes
    step = max(5.0, float(step_m))
    for _ in range(20):
        nx = int((maxx - minx) / step) + 1
        ny = int((maxy - miny) / step) + 1
        if nx * ny <= 250_000:
            break
        step *= 1.25  # coarsen grid

    def to_ij(p: Point) -> Tuple[int, int]:
        return (int(round((float(p.x) - minx) / step)), int(round((float(p.y) - miny) / step)))

    def to_xy(i: int, j: int) -> Tuple[float, float]:
        return (minx + i * step, miny + j * step)

    def h(i: int, j: int, gi: int, gj: int) -> float:
        dx = (i - gi) * step
        dy = (j - gj) * step
        return float(math.hypot(dx, dy))

    try:
        from shapely.prepared import prep
        obst_p = prep(obst)
        def intersects_obst(g: BaseGeometry) -> bool:
            try:
                return bool(obst_p.intersects(g))
            except Exception:
                return bool(g.intersects(obst))
    except Exception:
        def intersects_obst(g: BaseGeometry) -> bool:
            try:
                return bool(g.intersects(obst))
            except Exception:
                return True  # fail closed

    si, sj = to_ij(a)
    gi, gj = to_ij(b)

    # If start or goal is inside obstacle, nudge by searching nearest free cell
    def is_blocked(i: int, j: int) -> bool:
        x, y = to_xy(i, j)
        return intersects_obst(Point(x, y))

    def nudge_to_free(i0: int, j0: int) -> Tuple[int, int]:
        if not is_blocked(i0, j0):
            return (i0, j0)
        # small expanding square search
        for rad in range(1, 200):
            for di in range(-rad, rad + 1):
                for dj in (-rad, rad):
                    ii, jj = i0 + di, j0 + dj
                    if not is_blocked(ii, jj):
                        return (ii, jj)
            for dj in range(-rad, rad + 1):
                for di in (-rad, rad):
                    ii, jj = i0 + di, j0 + dj
                    if not is_blocked(ii, jj):
                        return (ii, jj)
        return (i0, j0)

    si, sj = nudge_to_free(si, sj)
    gi, gj = nudge_to_free(gi, gj)

    # 8-neighbour moves
    moves = [
        (1, 0, step), (-1, 0, step), (0, 1, step), (0, -1, step),
        (1, 1, step * 1.41421356237), (1, -1, step * 1.41421356237),
        (-1, 1, step * 1.41421356237), (-1, -1, step * 1.41421356237),
    ]

    def edge_ok(i1: int, j1: int, i2: int, j2: int) -> bool:
        x1, y1 = to_xy(i1, j1)
        x2, y2 = to_xy(i2, j2)
        seg = LineString([(x1, y1), (x2, y2)])
        return (not intersects_obst(seg))

    openh = []
    heapq.heappush(openh, (h(si, sj, gi, gj), 0.0, (si, sj)))
    came: Dict[Tuple[int, int], Tuple[int, int]] = {}
    gbest: Dict[Tuple[int, int], float] = {(si, sj): 0.0}

    max_iters = 500_000
    it = 0

    while openh and it < max_iters:
        it += 1
        _f, gcur, (ci, cj) = heapq.heappop(openh)
        if (ci, cj) == (gi, gj):
            # rebuild
            path = [(ci, cj)]
            while (ci, cj) in came:
                ci, cj = came[(ci, cj)]
                path.append((ci, cj))
            path.reverse()

            coords = [to_xy(i, j) for (i, j) in path]
            try:
                ls = LineString(coords)
                return ls
            except Exception:
                return None

        for di, dj, cost in moves:
            ni, nj = ci + di, cj + dj
            if is_blocked(ni, nj):
                continue
            if not edge_ok(ci, cj, ni, nj):
                continue
            ng = gcur + cost
            key = (ni, nj)
            if ng < gbest.get(key, 1e99):
                gbest[key] = ng
                came[key] = (ci, cj)
                heapq.heappush(openh, (ng + h(ni, nj, gi, gj), ng, key))

    U._log(ctx, "Stage4: WARNING: grid detour could not find a strict no-cross route (too constrained).")
    return None


def _route_waypoints_avoiding_excl(
    ctx: Dict[str, Any],
    waypoints: List[Point],
    excl: gpd.GeoDataFrame,
    params: Dict[str, Any],
) -> Optional[LineString]:
    """
    Connect waypoints in order, but detour around exclusion union if needed.
    """
    if not waypoints or len(waypoints) < 2:
        return None

    obst = _excl_union_for_routing(ctx, excl, params)
    if obst is None:
        return LineString([(float(p.x), float(p.y)) for p in waypoints])

    pole_sp = U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0)
    step_m = float(params.get("exclusion_grid_step_m", max(10.0, min(60.0, 0.50 * pole_sp))))
    pad_m = float(params.get("exclusion_grid_pad_m", 5.0 * step_m))

    coords_out: List[Tuple[float, float]] = []

    for i in range(len(waypoints) - 1):
        p0 = waypoints[i]
        p1 = waypoints[i + 1]
        direct = LineString([(float(p0.x), float(p0.y)), (float(p1.x), float(p1.y))])

        try:
            hits = direct.intersects(obst)
        except Exception:
            hits = True

        if not hits:
            seg = direct
        else:
            seg = _grid_detour_path(ctx, p0, p1, obst, step_m=step_m, pad_m=pad_m)
            if seg is None or seg.is_empty:
                return None

        seg_coords = list(seg.coords)
        if not coords_out:
            coords_out.extend(seg_coords)
        else:
            # avoid duplicating the join point
            if coords_out[-1] == seg_coords[0]:
                coords_out.extend(seg_coords[1:])
            else:
                coords_out.extend(seg_coords)

    try:
        ls = LineString(coords_out)
        # light simplify so it isn't insanely “stair-steppy”
        try:
            ls2 = ls.simplify(max(0.1, 0.35 * step_m), preserve_topology=False)
            if ls2 is not None and (not ls2.is_empty) and float(ls2.length) > 0:
                ls = ls2
        except Exception:
            pass
        return ls
    except Exception:
        return None


# -----------------------------
# Angle helpers
# -----------------------------

def _angles_along_linestring(ls: LineString) -> List[float]:
    coords = list(ls.coords)
    angs: List[float] = []
    if len(coords) < 3:
        return angs
    for i in range(1, len(coords) - 1):
        x0, y0 = coords[i - 1][0], coords[i - 1][1]
        x1, y1 = coords[i][0], coords[i][1]
        x2, y2 = coords[i + 1][0], coords[i + 1][1]
        v1 = (x0 - x1, y0 - y1)
        v2 = (x2 - x1, y2 - y1)
        n1 = math.hypot(v1[0], v1[1])
        n2 = math.hypot(v2[0], v2[1])
        if n1 == 0 or n2 == 0:
            continue
        dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
        dot = max(-1.0, min(1.0, dot))
        ang = math.degrees(math.acos(dot))
        angs.append(ang)
    return angs


# -----------------------------
# Polygon safety (CRITICAL)
# -----------------------------

def _force_polygon_geom(g, buf_m: float):
    """
    Return a Polygon/MultiPolygon version of g, or None if impossible.
    - If g is polygonal: return as-is
    - Else: buffer by buf_m to force polygon
    """
    if g is None:
        return None
    try:
        if g.is_empty:
            return None
    except Exception:
        return None

    gt = str(getattr(g, "geom_type", "")).lower()
    if gt in ("polygon", "multipolygon"):
        return g

    try:
        b = float(buf_m)
        if not math.isfinite(b) or b <= 0:
            b = 1.0
    except Exception:
        b = 1.0

    try:
        gg = g.buffer(b)
        if gg is None or gg.is_empty:
            return None
        gt2 = str(getattr(gg, "geom_type", "")).lower()
        if gt2 in ("polygon", "multipolygon"):
            return gg
    except Exception:
        return None

    return None


def _ensure_polygon_gdf(gdf: gpd.GeoDataFrame, buf_m: float, ctx: Dict[str, Any], label: str) -> gpd.GeoDataFrame:
    """
    Ensures gdf contains ONLY polygon/multipolygon geometry.
    Non-polygon geometries are buffered into polygons or dropped.
    """
    if gdf is None or gdf.empty:
        return gdf

    geoms = []
    keep_rows = []
    for i, geom in enumerate(gdf.geometry.tolist()):
        pg = _force_polygon_geom(geom, buf_m)
        if pg is None:
            continue
        keep_rows.append(i)
        geoms.append(pg)

    out = gdf.iloc[keep_rows].copy()
    out["geometry"] = geoms
    out = out.set_geometry("geometry")

    types = out.geometry.geom_type.astype(str).str.lower()
    out = out[types.isin(["polygon", "multipolygon"])].copy()

    dropped = int(len(gdf) - len(out))
    if dropped > 0:
        U._log(ctx, f"Stage4: WARNING: {label} dropped {dropped} non-polygon features after forcing polygons.")

    return out


# -----------------------------
# Service area dissolve (polygon safe)
# -----------------------------

def _dissolve_to_service_areas(cust_buf: gpd.GeoDataFrame, ctx: Dict[str, Any], epsg: int) -> gpd.GeoDataFrame:
    merged = unary_union(list(cust_buf.geometry))
    gdf = gpd.GeoDataFrame(geometry=[merged], crs=f"EPSG:{epsg}")
    gdf = gdf.explode(index_parts=False, ignore_index=True)
    gdf["sa_id"] = [f"A{i+1:04d}" for i in range(len(gdf))]
    gdf = _ensure_polygon_gdf(gdf, buf_m=float(ctx.get("svc_area_force_poly_buf_m", 1.0)), ctx=ctx, label="svc_area")
    return gdf


# -----------------------------
# Dense-center selection (retained for reporting)
# -----------------------------

def _select_dense_centers(
    ctx: Dict[str, Any],
    svc_area: gpd.GeoDataFrame,
    cust_pts: gpd.GeoDataFrame,
    params: Dict[str, Any],
) -> gpd.GeoDataFrame:
    dense_min = int(params.get("dense_min_c", 1))

    join = gpd.sjoin(
        cust_pts[["cust_id", "geometry"]],
        svc_area[["sa_id", "geometry"]],
        predicate="within",
        how="left",
    )
    counts = join.groupby("sa_id", dropna=True)["cust_id"].count().to_dict()
    svc_area = svc_area.copy()
    svc_area["cust_cnt"] = svc_area["sa_id"].map(lambda k: int(counts.get(k, 0))).astype(int)

    dense = svc_area[svc_area["cust_cnt"] >= dense_min].copy()
    if dense.empty:
        mx = int(svc_area["cust_cnt"].max())
        dense = svc_area[svc_area["cust_cnt"] == mx].copy()
        U._log(ctx, f"Stage4: no dense areas >= {dense_min}; fallback to max cust_cnt={mx} area(s).")

    dense = dense.copy()
    dense["geometry"] = dense.geometry.apply(lambda g: g.point_on_surface())
    dense = dense.set_geometry("geometry")
    dense["tgt_id"] = dense["sa_id"]
    return dense[["tgt_id", "geometry"]].copy()


# -----------------------------
# Roads planarization + graph
# -----------------------------

def _planarize_roads(roads: gpd.GeoDataFrame) -> MultiLineString:
    geoms = [g for g in roads.geometry.tolist() if g is not None and (not g.is_empty)]
    u = unary_union(geoms)
    if isinstance(u, LineString):
        return MultiLineString([u])
    if isinstance(u, MultiLineString):
        return u
    try:
        b = u.buffer(0)
        if hasattr(b, "boundary"):
            bd = b.boundary
            if isinstance(bd, LineString):
                return MultiLineString([bd])
            if isinstance(bd, MultiLineString):
                return bd
    except Exception:
        pass
    return MultiLineString([])


def _safe_linemerge(g: BaseGeometry) -> BaseGeometry:
    try:
        return linemerge(g)
    except Exception:
        return g


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def _build_road_graph(ctx: Dict[str, Any], roads: gpd.GeoDataFrame, params: Dict[str, Any], excl_union: Optional[BaseGeometry] = None):   
    
    
    """
    Build a simple weighted graph from road vertices.
    Graph is stored as adjacency dict: node -> list[(neighbor, weight)].
    Node is a tuple(x,y).
    """
    mls = _planarize_roads(roads)
    if len(mls.geoms) == 0:
        raise ValueError("Stage4: roads appear empty after planarize.")

    adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]] = {}


    # Prepare exclusion test (fast)
    excl_p = None
    if excl_union is not None and (not getattr(excl_union, "is_empty", True)):
        try:
            from shapely.prepared import prep
            excl_p = prep(excl_union)
        except Exception:
            excl_p = None

    def add_edge(a: Tuple[float, float], b: Tuple[float, float]) -> None:
        w = _dist(a, b)
        if w <= 0:
            return

        # STRICT: don't even add road segments that touch the no-go union
        if excl_union is not None and (not getattr(excl_union, "is_empty", True)):
            try:
                seg = LineString([a, b])
                bad = bool(excl_p.intersects(seg)) if excl_p is not None else bool(seg.intersects(excl_union))
                if bad:
                    return
            except Exception:
                # fail closed: don't add the edge if unsure
                return

        adj.setdefault(a, []).append((b, w))
        adj.setdefault(b, []).append((a, w))

    for ls in mls.geoms:
        coords = list(ls.coords)
        if len(coords) < 2:
            continue
        prev = (float(coords[0][0]), float(coords[0][1]))
        for i in range(1, len(coords)):
            cur = (float(coords[i][0]), float(coords[i][1]))
            add_edge(prev, cur)
            prev = cur

    U._log(ctx, f"Stage4: road graph nodes={len(adj)}")
    return adj


def _build_road_geom_index(roads_geom_list: List[BaseGeometry]):
    """
    Build STRtree index for road geometry snapping.
    Returns (tree, idmap, geoms)
    """
    try:
        from shapely.strtree import STRtree
        geoms = [g for g in roads_geom_list if g is not None and (not g.is_empty)]
        tree = STRtree(geoms)
        idmap = {id(g): i for i, g in enumerate(geoms)}
        return (tree, idmap, geoms)
    except Exception:
        return (None, None, [])


def _nearest_road_point(pt: Point, roads_geom_list: List[BaseGeometry], roads_idx_pack) -> Point:
    tree, idmap, geoms = roads_idx_pack
    if tree is None:
        best = None
        best_d = None
        for g in roads_geom_list:
            if g is None or g.is_empty:
                continue
            try:
                np = g.interpolate(g.project(pt))
                d = float(pt.distance(np))
                if best_d is None or d < best_d:
                    best_d = d
                    best = np
            except Exception:
                continue
        return best if isinstance(best, Point) else pt
    try:
        hit = tree.nearest(pt)
        if hit is None:
            return pt
        if isinstance(hit, BaseGeometry):
            g = hit
        else:
            try:
                ii = int(hit)
                if ii < 0 or ii >= len(geoms):
                    return pt
                g = geoms[ii]
            except Exception:
                return pt
        np = g.interpolate(g.project(pt))
        return np if isinstance(np, Point) else pt
    except Exception:
        return pt


def _dijkstra_shortest_path(
    adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]],
    start: Tuple[float, float],
    goal: Tuple[float, float],
) -> Optional[List[Tuple[float, float]]]:
    if start not in adj or goal not in adj:
        return None
    dist_map: Dict[Tuple[float, float], float] = {start: 0.0}
    prev: Dict[Tuple[float, float], Optional[Tuple[float, float]]] = {start: None}
    visited: set = set()

    while True:
        cur = None
        cur_d = None
        for n, d in dist_map.items():
            if n in visited:
                continue
            if cur_d is None or d < cur_d:
                cur = n
                cur_d = d
        if cur is None:
            return None
        if cur == goal:
            break
        visited.add(cur)
        for nb, w in adj.get(cur, []):
            if nb in visited:
                continue
            nd = cur_d + w
            if (nb not in dist_map) or (nd < dist_map[nb]):
                dist_map[nb] = nd
                prev[nb] = cur

    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = prev.get(cur)
    path.reverse()
    return path


def _snap_to_nearest_graph_node(adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]], pt: Point) -> Tuple[float, float]:
    x, y = float(pt.x), float(pt.y)
    best = None
    best_d = None
    for (nx, ny) in adj.keys():
        d = math.hypot(nx - x, ny - y)
        if best_d is None or d < best_d:
            best_d = d
            best = (nx, ny)
    return best if best is not None else (x, y)


def _route_over_roads(
    ctx: Dict[str, Any],
    params: Dict[str, Any],
    waypoints: List[Point],
    roads_geom_list: List[BaseGeometry],
    roads_idx_pack,
    G,
    *,
    allow_fallback: bool,
) -> Tuple[Optional[LineString], int]:
    """
    Route between consecutive waypoint anchors over road graph.

    Returns (LineString, infra_ok).
      - infra_ok=1 if all segments routed on-road.
      - infra_ok=0 if any segment could not be routed.

    IMPORTANT:
      In RESPECT_ROAD_NETWORK, allow_fallback MUST be False; failures return (None,0)
      so trunk generation cannot silently "straight-line" through the corridor.
    """
    if not waypoints or len(waypoints) < 2:
        return None, 0

    adj = G
    infra_ok = 1
    coords_out: List[Tuple[float, float]] = []

    anchors: List[Point] = []
    nodes: List[Tuple[float, float]] = []
    for p in waypoints:
        a = _nearest_road_point(p, roads_geom_list, roads_idx_pack)
        anchors.append(a)
        nodes.append(_snap_to_nearest_graph_node(adj, a))

    for i in range(len(nodes) - 1):
        s = nodes[i]
        t = nodes[i + 1]
        path = _dijkstra_shortest_path(adj, s, t)
        if not path:
            infra_ok = 0
            U._log(ctx, f"Stage4: WARNING: road routing failed between anchors {i}->{i+1}.")
            if not allow_fallback:
                return None, 0

            # Fallback straight segment ONLY when explicitly allowed
            a0 = anchors[i]
            a1 = anchors[i + 1]
            seg = [(float(a0.x), float(a0.y)), (float(a1.x), float(a1.y))]
            if not coords_out:
                coords_out.extend(seg)
            else:
                coords_out.extend(seg[1:])
            continue

        if not coords_out:
            coords_out.extend(path)
        else:
            coords_out.extend(path[1:])

    try:
        ls = LineString(coords_out)
        if ls.is_empty or float(ls.length) <= 0:
            return None, 0
        return ls, infra_ok
    except Exception:
        return None, 0


def _build_road_corridor_polygon(ctx: Dict[str, Any], roads: gpd.GeoDataFrame, params: Dict[str, Any]) -> Optional[BaseGeometry]:
    """
    Road corridor polygon used to enforce: trunk must stay within corridor (RESPECT_ROAD_NETWORK).
    Uses params["road_corr_m"] (>=0). If 0, uses tiny epsilon buffer so "within" checks are meaningful.
    """
    try:
        corr = float(params.get("road_corr_m", 0.0) or 0.0)
    except Exception:
        corr = 0.0
    eps = float(ctx.get("road_corr_epsilon_m", 0.01) or 0.01)
    if corr <= 0:
        corr = max(eps, 0.001)
    try:
        u = unary_union([g for g in roads.geometry.tolist() if g is not None and (not g.is_empty)])
        if u is None or getattr(u, "is_empty", True):
            return None
        poly = u.buffer(corr)
        return poly if poly is not None and (not getattr(poly, "is_empty", True)) else None
    except Exception:
        return None


def _enforce_within_corridor(ctx: Dict[str, Any], line: BaseGeometry, corridor: BaseGeometry) -> Optional[str]:
    """
    Enforce trunk is within corridor with a tiny tolerance.
    Returns error string if violated.
    """
    if line is None or getattr(line, "is_empty", True):
        return "Stage4: trunk geometry missing/empty when enforcing corridor."
    if corridor is None or getattr(corridor, "is_empty", True):
        return "Stage4: road corridor polygon missing/empty (cannot enforce RESPECT_ROAD_NETWORK corridor)."

    tol = float(ctx.get("road_corr_check_tol_m", 0.05) or 0.05)
    try:
        # allow tiny touches by buffering corridor slightly
        ok = line.within(corridor.buffer(tol))
        if not ok:
            return "Stage4: trunk route violates road corridor constraint (RESPECT_ROAD_NETWORK)."
    except Exception:
        return "Stage4: could not validate corridor constraint; refusing to proceed in RESPECT_ROAD_NETWORK."
    return None


# -----------------------------
# K-means (deterministic, no sklearn)
# -----------------------------

def _kmeans(points: List[Tuple[float, float]], k: int, seed: int = 1337, iters: int = 60) -> Tuple[List[int], List[Tuple[float, float]]]:
    if k <= 0:
        raise ValueError("k must be >0")
    if len(points) < k:
        raise ValueError("not enough points for k")

    rnd = random.Random(seed)
    centers = [points[i] for i in rnd.sample(range(len(points)), k)]

    def assign(p):
        best_i = 0
        best_d = None
        for i, c in enumerate(centers):
            d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
            if best_d is None or d < best_d:
                best_d = d
                best_i = i
        return best_i

    labels = [0] * len(points)

    for _ in range(iters):
        labels = [assign(p) for p in points]
        new_centers = []
        for i in range(k):
            xs = [points[j][0] for j, lab in enumerate(labels) if lab == i]
            ys = [points[j][1] for j, lab in enumerate(labels) if lab == i]
            if not xs:
                new_centers.append(centers[i])
            else:
                new_centers.append((sum(xs) / len(xs), sum(ys) / len(ys)))
        if all(_dist(centers[i], new_centers[i]) < 1e-6 for i in range(k)):
            centers = new_centers
            break
        centers = new_centers

    return labels, centers


# -----------------------------
# Trunk clustering (Stage 6 dependency)
# -----------------------------

def _compute_trunk_clusters(
    ctx: Dict[str, Any],
    params: Dict[str, Any],
    cust_pts: gpd.GeoDataFrame,
    k: int,
    hull_buffer_m: float,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    geom_types = [str(t).lower() for t in cust_pts.geom_type.unique() if t is not None]
    if any(gt in ("polygon", "multipolygon") for gt in geom_types):
        tmp = cust_pts.copy()
        tmp["geometry"] = tmp.geometry.representative_point()
        cust_pts = tmp

    def _as_xy(g) -> Optional[Tuple[float, float]]:
        if g is None or g.is_empty:
            return None
        gt = str(g.geom_type).lower()
        if gt == "point":
            return (float(g.x), float(g.y))
        if gt == "multipoint":
            try:
                p0 = list(g.geoms)[0]
                return (float(p0.x), float(p0.y))
            except Exception:
                return None
        return None

    rows = []
    pts_xy: List[Tuple[float, float]] = []
    for idx, r in cust_pts.reset_index(drop=True).iterrows():
        xy = _as_xy(r.geometry)
        if xy is None:
            continue
        pts_xy.append(xy)
        rows.append(idx)

    if len(pts_xy) < max(5, k):
        raise ValueError(f"Stage4: not enough customer points to compute K={k} trunk clusters (n={len(pts_xy)}).")

    labels, centers = _kmeans(pts_xy, k=k, seed=1337, iters=60)

    cust2 = cust_pts.reset_index(drop=True).iloc[rows].copy()
    cust2["tr_k"] = int(k)
    cust2["tr_id"] = [f"TR{int(l)+1:02d}" for l in labels]
    cust2["tr_i"] = [int(l) + 1 for l in labels]

    cent_pts = [Point(cx, cy) for (cx, cy) in centers]
    cent = gpd.GeoDataFrame(
        {
            "tr_k": [int(k)] * len(cent_pts),
            "tr_i": [i + 1 for i in range(len(cent_pts))],
            "tr_id": [f"TR{i+1:02d}" for i in range(len(cent_pts))],
        },
        geometry=cent_pts,
        crs=f"EPSG:{int(params['crs_epsg'])}",
    )

    hull_rows: List[Dict[str, Any]] = []
    for i in range(1, k + 1):
        sub = cust2[cust2["tr_i"] == i]
        if sub.empty:
            continue

        try:
            u = unary_union(list(sub.geometry))
            h = u.convex_hull if u is not None else None
        except Exception:
            h = None

        h2 = _force_polygon_geom(h, hull_buffer_m)
        if h2 is None:
            try:
                cpt = cent.loc[cent["tr_i"] == i].geometry.iloc[0]
                h2 = _force_polygon_geom(cpt, hull_buffer_m)
            except Exception:
                h2 = None

        if h2 is None:
            continue

        hull_rows.append(
            {
                "tr_k": int(k),
                "tr_i": int(i),
                "tr_id": f"TR{i:02d}",
                "n_cust": int(len(sub)),
                "geometry": h2,
            }
        )

    hull = gpd.GeoDataFrame(hull_rows, geometry="geometry", crs=f"EPSG:{int(params['crs_epsg'])}")
    if not hull.empty:
        hull = _ensure_polygon_gdf(hull, buf_m=hull_buffer_m, ctx=ctx, label="trunk_clusters")

    return cent, hull, cust2


def _extract_line_parts(g: BaseGeometry) -> List[LineString]:
    out: List[LineString] = []
    if g is None:
        return out
    try:
        if g.is_empty:
            return out
    except Exception:
        return out

    gt = str(getattr(g, "geom_type", "")).lower()

    if gt == "linestring":
        try:
            ls = g  # type: ignore
            if (not ls.is_empty) and float(ls.length) > 0:
                out.append(ls)
        except Exception:
            pass
        return out

    if gt == "multilinestring":
        try:
            for ls in list(g.geoms):  # type: ignore
                if isinstance(ls, LineString) and (not ls.is_empty) and float(ls.length) > 0:
                    out.append(ls)
        except Exception:
            pass
        return out

    if gt == "geometrycollection":
        try:
            for gg in list(g.geoms):  # type: ignore
                out.extend(_extract_line_parts(gg))
        except Exception:
            pass
        return out

    return out


def _compute_trunk_clusters_from_user_trunk(
    ctx: Dict[str, Any],
    params: Dict[str, Any],
    cust_pts: gpd.GeoDataFrame,
    trunk_lines: List[LineString],
    hull_buffer_m: float,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    if not trunk_lines:
        raise ValueError("Stage4: user trunk clustering requires non-empty trunk geometry (LineString parts).")

    geom_types = [str(t).lower() for t in cust_pts.geom_type.unique() if t is not None]
    if any(gt in ("polygon", "multipolygon") for gt in geom_types):
        tmp = cust_pts.copy()
        tmp["geometry"] = tmp.geometry.representative_point()
        cust_pts = tmp

    vcoords: List[Tuple[float, float]] = []
    for ls in trunk_lines:
        try:
            coords = list(ls.coords)
        except Exception:
            continue
        for c in coords:
            x2, y2 = float(c[0]), float(c[1])
            if not vcoords or (abs(vcoords[-1][0] - x2) > 1e-9 or abs(vcoords[-1][1] - y2) > 1e-9):
                vcoords.append((x2, y2))

    if len(vcoords) < 2:
        raise ValueError("Stage4: user trunk vertices insufficient after extraction/de-duplication.")

    cent_pts = [Point(x, y) for (x, y) in vcoords]
    k = len(cent_pts)

    try:
        from shapely.strtree import STRtree
        tree = STRtree(cent_pts)
        geom_id_to_idx = {id(g): i for i, g in enumerate(cent_pts)}

        def nearest_idx(p: Point) -> int:
            hit = tree.nearest(p)
            if hit is None:
                return 0
            # Shapely 2.x returns integer index; Shapely 1.x may return geometry.
            try:
                ii = int(hit)
                if 0 <= ii < len(cent_pts):
                    return int(ii)
            except Exception:
                pass
            try:
                return int(geom_id_to_idx.get(id(hit), 0))
            except Exception:
                return 0
    except Exception:
        def nearest_idx(p: Point) -> int:
            best_i = 0
            best_d = None
            for i, c in enumerate(cent_pts):
                d = float(p.distance(c))
                if best_d is None or d < best_d:
                    best_d = d
                    best_i = i
            return int(best_i)

    cust2 = cust_pts.copy().reset_index(drop=True)
    cust2["tr_k"] = int(k)

    labels: List[int] = []
    for g in cust2.geometry.tolist():
        if g is None or getattr(g, "is_empty", True):
            labels.append(0)
            continue
        if not isinstance(g, Point):
            g = g.representative_point()
        labels.append(nearest_idx(g))

    cust2["tr_i"] = [int(l) + 1 for l in labels]
    cust2["tr_id"] = [f"TR{int(l)+1:04d}" for l in labels]

    cent = gpd.GeoDataFrame(
        {
            "tr_k": [int(k)] * k,
            "tr_i": [i + 1 for i in range(k)],
            "tr_id": [f"TR{i+1:04d}" for i in range(k)],
        },
        geometry=cent_pts,
        crs=f"EPSG:{int(params['crs_epsg'])}",
    )

    hull_rows: List[Dict[str, Any]] = []
    for i in range(1, k + 1):
        sub = cust2[cust2["tr_i"] == i]
        if sub.empty:
            continue

        try:
            u = unary_union(list(sub.geometry))
            h = u.convex_hull if u is not None else None
        except Exception:
            h = None

        h2 = _force_polygon_geom(h, hull_buffer_m)
        if h2 is None:
            try:
                cpt = cent.loc[cent["tr_i"] == i].geometry.iloc[0]
                h2 = _force_polygon_geom(cpt, hull_buffer_m)
            except Exception:
                h2 = None

        if h2 is None:
            continue

        hull_rows.append(
            {
                "tr_k": int(k),
                "tr_i": int(i),
                "tr_id": f"TR{i:04d}",
                "n_cust": int(len(sub)),
                "geometry": h2,
            }
        )

    hull = gpd.GeoDataFrame(hull_rows, geometry="geometry", crs=f"EPSG:{int(params['crs_epsg'])}")
    if not hull.empty:
        hull = _ensure_polygon_gdf(hull, buf_m=hull_buffer_m, ctx=ctx, label="trunk_clusters_user_trunk")

    return cent, hull, cust2


# -----------------------------
# Quadrant logic
# -----------------------------

def _quadrant_of(start: Point, p: Point) -> str:
    sx, sy = float(start.x), float(start.y)
    px, py = float(p.x), float(p.y)
    if px >= sx and py >= sy:
        return "NE"
    if px < sx and py >= sy:
        return "NW"
    if px >= sx and py < sy:
        return "SE"
    return "SW"


def _order_points_from_start(start: Point, pts: List[Point]) -> List[Point]:
    if not pts:
        return []
    rem = pts[:]

    def dist(a: Point, b: Point) -> float:
        return float(a.distance(b))

    rem.sort(key=lambda p: (dist(start, p), round(p.x, 3), round(p.y, 3)))
    ordered = [rem.pop(0)]
    while rem:
        last = ordered[-1]
        rem.sort(key=lambda p: (dist(last, p), round(p.x, 3), round(p.y, 3)))
        ordered.append(rem.pop(0))
    return ordered


def _assign_centroids_to_nearest_root(
    centroids: gpd.GeoDataFrame,
    roots: List[Dict[str, Any]],
    plan_mode: str,
) -> gpd.GeoDataFrame:
    root_pts: List[Tuple[int, Point]] = []
    for r in sorted(roots, key=lambda x: x["root_i"]):
        rid = int(r["root_i"])
        rp = r["anch"] if plan_mode == "RESPECT_ROAD_NETWORK" else r["pt"]
        rp = rp if rp is not None else r["pt"]
        root_pts.append((rid, rp))

    def nearest_root_id(p: Point) -> int:
        best_d = None
        best_rid = root_pts[0][0]
        for rid, rp in root_pts:
            d = float(p.distance(rp))
            if best_d is None or d < best_d:
                best_d = d
                best_rid = rid
        return int(best_rid)

    out = centroids.copy()
    out["root_i"] = out.geometry.apply(nearest_root_id).astype(int)
    return out


def _nearest_root_id_for_linestring(
    ls: LineString,
    roots: List[Dict[str, Any]],
    plan_mode: str,
) -> int:
    if not roots:
        return 1
    if len(roots) == 1:
        return int(roots[0]["root_i"])

    try:
        rp = ls.interpolate(0.5, normalized=True)
        if not isinstance(rp, Point):
            rp = ls.representative_point()
    except Exception:
        rp = ls.representative_point()

    best_d = None
    best_rid = int(sorted(roots, key=lambda x: x["root_i"])[0]["root_i"])
    for r in roots:
        rid = int(r["root_i"])
        root_pt = (r["anch"] if plan_mode == "RESPECT_ROAD_NETWORK" else r["pt"]) or r["pt"]
        if root_pt is None or getattr(root_pt, "is_empty", True):
            continue
        d = float(rp.distance(root_pt))
        if best_d is None or d < best_d:
            best_d = d
            best_rid = rid
    return int(best_rid)


# -----------------------------
# USER TRUNK helpers
# -----------------------------

def _resolve_user_trunk_path(ctx: Dict[str, Any]) -> str:
    inter_dir = str(ctx.get("inter_dir") or "")
    p1 = os.path.join(inter_dir, "user_trunk_utm.shp") if inter_dir else ""
    p2 = os.path.join(inter_dir, "user_trunk_raw.shp") if inter_dir else ""
    p3 = str(ctx.get("user_trunk_path") or "").strip()

    for p in [p1, p2, p3]:
        if not p:
            continue
        pp = os.path.abspath(os.path.expanduser(p))
        if os.path.exists(pp):
            return pp
    return ""


def _load_user_trunk_parts(ctx: Dict[str, Any], epsg: int) -> Tuple[List[LineString], str, int]:
    used_path = _resolve_user_trunk_path(ctx)
    if not used_path:
        return ([], "", 0)

    try:
        g = gpd.read_file(used_path)
    except Exception:
        return ([], "", 0)

    if g is None or g.empty:
        return ([], used_path, 0)

    feat_count = int(len(g))

    try:
        if g.crs is None or g.crs.to_epsg() != epsg:
            g = U._reproject_to_epsg(g, epsg, ctx, "user_trunk")
    except Exception:
        return ([], used_path, feat_count)

    parts: List[LineString] = []
    for geom in g.geometry.tolist():
        parts.extend(_extract_line_parts(geom))

    clean: List[LineString] = []
    for ls in parts:
        try:
            if ls is None or ls.is_empty:
                continue
            if float(ls.length) <= 0:
                continue
            clean.append(ls)
        except Exception:
            continue

    return (clean, used_path, feat_count)


def _line_endpoints(ls: LineString) -> Optional[Tuple[Point, Point]]:
    try:
        coords = list(ls.coords)
        if len(coords) < 2:
            return None
        a = Point(float(coords[0][0]), float(coords[0][1]))
        b = Point(float(coords[-1][0]), float(coords[-1][1]))
        if not (math.isfinite(float(a.x)) and math.isfinite(float(a.y)) and math.isfinite(float(b.x)) and math.isfinite(float(b.y))):
            return None
        return (a, b)
    except Exception:
        return None


def _line_components_by_connectivity(lines: List[LineString], endpoint_tol_m: float = 0.25) -> List[List[int]]:
    n = len(lines)
    if n <= 1:
        return [list(range(n))] if n == 1 else []

    endpts: List[Optional[Tuple[Point, Point]]] = [_line_endpoints(ls) for ls in lines]
    adj: List[set] = [set() for _ in range(n)]
    tol = max(0.0, float(endpoint_tol_m))

    for i in range(n):
        li = lines[i]
        ei = endpts[i]
        if li is None or li.is_empty:
            continue
        for j in range(i + 1, n):
            lj = lines[j]
            ej = endpts[j]
            if lj is None or lj.is_empty:
                continue

            linked = False
            if ei is not None and ej is not None:
                dmin = min(
                    float(ei[0].distance(ej[0])),
                    float(ei[0].distance(ej[1])),
                    float(ei[1].distance(ej[0])),
                    float(ei[1].distance(ej[1])),
                )
                if dmin <= tol + 1e-9:
                    linked = True

            if not linked:
                try:
                    if li.touches(lj) or li.intersects(lj):
                        linked = True
                except Exception:
                    linked = False

            if linked:
                adj[i].add(j)
                adj[j].add(i)

    comps: List[List[int]] = []
    seen = set()
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        comp: List[int] = []
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    stack.append(y)
        comps.append(sorted(comp))
    return comps


def _snap_user_trunk_endpoints_within_tol(
    lines: List[LineString],
    endpoint_tol_m: float = 0.25,
) -> Tuple[List[LineString], int]:
    """
    Geometrically snap near-coincident line endpoints to identical coordinates.
    This converts tolerance-based connectivity into true unified geometry.
    Returns (snapped_lines, snapped_endpoint_count).
    """
    tol = max(0.0, float(endpoint_tol_m))
    if tol <= 0.0 or not lines:
        return list(lines), 0

    ep: List[Tuple[int, int, Point]] = []  # (line_idx, end_idx 0|1, point)
    for i, ls in enumerate(lines):
        e = _line_endpoints(ls)
        if e is None:
            continue
        ep.append((i, 0, e[0]))
        ep.append((i, 1, e[1]))
    n = len(ep)
    if n <= 1:
        return list(lines), 0

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra = _find(a)
        rb = _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        pi = ep[i][2]
        for j in range(i + 1, n):
            pj = ep[j][2]
            try:
                if float(pi.distance(pj)) <= tol + 1e-9:
                    _union(i, j)
            except Exception:
                continue

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    rep_xy: Dict[int, Tuple[float, float]] = {}
    for gidx, members in groups.items():
        if len(members) == 1:
            p = ep[members[0]][2]
            rep_xy[gidx] = (float(p.x), float(p.y))
            continue
        xs = [float(ep[m][2].x) for m in members]
        ys = [float(ep[m][2].y) for m in members]
        rep_xy[gidx] = (float(sum(xs) / len(xs)), float(sum(ys) / len(ys)))

    snapped = list(lines)
    moved = 0
    updates_by_line: Dict[int, Dict[int, Tuple[float, float]]] = {}
    for i, (li, end_idx, p) in enumerate(ep):
        gidx = _find(i)
        rx, ry = rep_xy[gidx]
        try:
            if float(Point(rx, ry).distance(p)) > 1e-9:
                moved += 1
        except Exception:
            pass
        updates_by_line.setdefault(int(li), {})[int(end_idx)] = (float(rx), float(ry))

    for li, ends in updates_by_line.items():
        ls = snapped[li]
        try:
            coords = list(ls.coords)
            if len(coords) < 2:
                continue
            if 0 in ends:
                coords[0] = ends[0]
            if 1 in ends:
                coords[-1] = ends[1]
            nls = LineString(coords)
            if (nls is not None) and (not nls.is_empty) and float(nls.length) > 0.0:
                snapped[li] = nls
        except Exception:
            continue

    return snapped, int(moved)


def _connect_user_trunk_parts_with_bridges(
    parts: List[LineString],
    endpoint_tol_m: float = 0.25,
) -> Tuple[List[LineString], List[LineString], int]:
    """
    Connect disconnected user trunk components by repeatedly bridging the
    closest pair of component endpoints until a single connected component remains.
    """
    lines = [ls for ls in parts if ls is not None and (not ls.is_empty) and float(ls.length) > 0.0]
    if len(lines) <= 1:
        return lines, [], 0

    lines, snapped_n = _snap_user_trunk_endpoints_within_tol(lines, endpoint_tol_m=endpoint_tol_m)

    bridges: List[LineString] = []
    max_steps = max(0, len(lines) - 1)

    for _ in range(max_steps):
        comps = _line_components_by_connectivity(lines, endpoint_tol_m=endpoint_tol_m)
        if len(comps) <= 1:
            break

        endpts = [_line_endpoints(ls) for ls in lines]
        best = None  # (dist, comp_a_i, comp_b_i, pt_a, pt_b)

        for ca in range(len(comps)):
            for cb in range(ca + 1, len(comps)):
                for ia in comps[ca]:
                    ea = endpts[ia]
                    if ea is None:
                        continue
                    for ib in comps[cb]:
                        eb = endpts[ib]
                        if eb is None:
                            continue
                        candidates = [
                            (float(ea[0].distance(eb[0])), ea[0], eb[0]),
                            (float(ea[0].distance(eb[1])), ea[0], eb[1]),
                            (float(ea[1].distance(eb[0])), ea[1], eb[0]),
                            (float(ea[1].distance(eb[1])), ea[1], eb[1]),
                        ]
                        for d, pa, pb in candidates:
                            if best is None or d < best[0]:
                                best = (d, ca, cb, pa, pb)

        if best is None:
            break

        d, _ca, _cb, pa, pb = best
        if d <= 1e-9:
            # practically same point; continue to next iteration
            continue

        bridge = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
        if bridge is None or bridge.is_empty:
            break
        if float(bridge.length) <= 0.0:
            break

        bridges.append(bridge)
        lines.append(bridge)

    # final geometric endpoint snap so stitched joints are exactly unified
    lines, snapped_n2 = _snap_user_trunk_endpoints_within_tol(lines, endpoint_tol_m=endpoint_tol_m)
    return lines, bridges, int(snapped_n + snapped_n2)


def _write_user_trunk_connectivity_report(
    ctx: Dict[str, Any],
    *,
    epsg: int,
    input_parts_n: int,
    input_comp_n: int,
    stitched_parts_n: int,
    stitched_comp_n: int,
    bridges_n: int,
    bridge_len_m: float,
    bridge_max_m: float,
    endpoints_snapped_n: int = 0,
) -> None:
    try:
        report = {
            "epsg": int(epsg),
            "input_parts_n": int(input_parts_n),
            "input_components_n": int(input_comp_n),
            "stitched_parts_n": int(stitched_parts_n),
            "stitched_components_n": int(stitched_comp_n),
            "bridges_added_n": int(bridges_n),
            "bridge_total_length_m": float(bridge_len_m),
            "bridge_max_length_m": float(bridge_max_m),
            "endpoints_snapped_n": int(endpoints_snapped_n),
            "ok_connected": bool(int(stitched_comp_n) <= 1),
        }
        out_path = os.path.join(ctx["inter_dir"], "trunk_connectivity_report.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        ctx["stage4_trunk_connectivity_report_json"] = out_path
    except Exception:
        pass


def _ensure_line_starts_near_root(ls: LineString, root_pt: Point) -> LineString:
    coords = list(ls.coords)
    if len(coords) < 2:
        return ls
    a = Point(coords[0][0], coords[0][1])
    b = Point(coords[-1][0], coords[-1][1])
    if float(b.distance(root_pt)) < float(a.distance(root_pt)):
        coords.reverse()
        return LineString(coords)
    return ls


# -----------------------------
# Roots and highway loading
# -----------------------------

def _load_roots(ctx: Dict[str, Any], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    epsg = int(params.get("crs_epsg"))
    inter_dir = str(ctx.get("inter_dir") or "")
    candidates = [
        ctx.get("stage3_roots_shp"),
        ctx.get("stage3_root_shp"),
        os.path.join(inter_dir, "roots.shp") if inter_dir else "",
        ctx.get("stage3_start_pt_shp"),
        os.path.join(inter_dir, "start_pt.shp") if inter_dir else "",
    ]
    roots_shp = next((p for p in candidates if p and os.path.exists(p)), "")
    if not roots_shp:
        raise ValueError("Stage4: missing roots layer. Expected roots.shp or start_pt.shp (Stage 3).")

    g = gpd.read_file(roots_shp)
    g = U._reproject_to_epsg(g, epsg, ctx, "roots")

    if "root_i" not in g.columns:
        g = g.copy()
        g["root_i"] = [1] * len(g)

    out = []
    for _, r in g.iterrows():
        pt = r.geometry
        if not isinstance(pt, Point):
            pt = pt.representative_point()
        out.append({"root_i": int(r["root_i"]), "pt": pt, "anch": None})

    anch_candidates = [
        ctx.get("stage3_roots_anch_shp"),
        os.path.join(inter_dir, "roots_anch.shp") if inter_dir else "",
        ctx.get("stage3_start_anch_shp"),
        os.path.join(inter_dir, "start_anch.shp") if inter_dir else "",
    ]
    anch_shp = next((p for p in anch_candidates if p and os.path.exists(p)), "")

    if anch_shp:
        a = gpd.read_file(anch_shp)
        a = U._reproject_to_epsg(a, epsg, ctx, "roots_anch")
        if "root_i" not in a.columns:
            a = a.copy()
            a["root_i"] = [1] * len(a)
        am = {int(rr["root_i"]): rr.geometry if isinstance(rr.geometry, Point) else rr.geometry.representative_point() for _, rr in a.iterrows()}
        for d in out:
            d["anch"] = am.get(int(d["root_i"]))

    return out


def _load_highway_geom(ctx: Dict[str, Any], params: Dict[str, Any]) -> Optional[BaseGeometry]:
    p = str(ctx.get("highways_shp") or ctx.get("highway_shp") or "").strip()
    if not p:
        return None
    p = os.path.abspath(os.path.expanduser(p))
    if not os.path.exists(p):
        return None
    try:
        g = gpd.read_file(p)
        if g.empty:
            return None
        epsg = int(params.get("crs_epsg"))
        g = U._reproject_to_epsg(g, epsg, ctx, "highways")
        u = g.geometry.unary_union
        if u is None or getattr(u, "is_empty", True):
            return None
        return u
    except Exception:
        return None


def _crosses_highway(line: LineString, highway_geom: BaseGeometry) -> int:
    try:
        if highway_geom is None or highway_geom.is_empty or line is None or line.is_empty:
            return 0

        inter = line.intersection(highway_geom)
        if inter is None or inter.is_empty:
            return 0

        gtype = str(getattr(inter, "geom_type", "")).lower()

        if gtype == "point":
            return 1

        if gtype == "multipoint":
            try:
                return len(inter.geoms)
            except Exception:
                return 1

        if hasattr(inter, "geoms"):
            pts = 0
            for g in inter.geoms:
                gg = str(getattr(g, "geom_type", "")).lower()
                if gg == "point":
                    pts += 1
                elif gg == "multipoint":
                    try:
                        pts += len(g.geoms)
                    except Exception:
                        pts += 1
            return int(pts)

        return int(line.crosses(highway_geom))
    except Exception:
        return 0
# -----------------------------
# Main Stage 4 run
# -----------------------------

def run_stage(ctx: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    try:
        epsg = int(params.get("crs_epsg"))
    except Exception:
        return U._fail(ctx, "Stage4: invalid params['crs_epsg'].")

    plan_mode = _get_plan_mode(ctx, params)
    U._log(ctx, f"Stage4: plan_mode={plan_mode}")

    cust_buf_path = ctx.get("stage2_cust_buf_shp") or os.path.join(ctx["inter_dir"], "cust_buf.shp")
    cust_pts_path = (
        ctx.get("stage2_cust_pts_shp")
        or ctx.get("customers_std_shp")
        or os.path.join(ctx["inter_dir"], "customers_pts.shp")
    )

    if not cust_buf_path or not os.path.exists(cust_buf_path):
        return U._fail(ctx, "Stage4: missing cust_buf.shp (Stage 2).")
    if not cust_pts_path or not os.path.exists(cust_pts_path):
        return U._fail(ctx, "Stage4: missing cust_pts.shp (Stage 2).")

    use_user_trunk = _is_truthy(ctx.get("user_trunk_enabled")) or _is_truthy(params.get("user_trunk_enabled"))

    trunk_k = ctx.get("trunk_cluster_k") or params.get("trunk_cluster_k")
    try:
        trunk_k = int(trunk_k)
    except Exception:
        trunk_k = None

    if not use_user_trunk:
        if trunk_k not in [2, 3, 4, 5]:
            return U._fail(ctx, "Stage4: trunk_cluster_k missing/invalid. Requires trunk_cluster_k in {2,3,4,5} for AUTO trunk mode.")
        k = int(trunk_k)
        U._log(ctx, f"Stage4: trunk_cluster_k={k} (AUTO cluster-centroid trunk with quadrant limit).")
    else:
        if trunk_k not in [2, 3, 4, 5]:
            trunk_k = 4
        k = int(trunk_k)
        U._log(ctx, "Stage4: user_trunk_enabled=1 (USER trunk backbone; clusters derived from trunk vertices).")

    cust_buf = gpd.read_file(cust_buf_path)
    cust_buf = U._reproject_to_epsg(cust_buf, epsg, ctx, "cust_buf")

    cust_pts = gpd.read_file(cust_pts_path)
    cust_pts = U._reproject_to_epsg(cust_pts, epsg, ctx, "customers")

    if "cust_id" not in cust_pts.columns:
        idf = ctx.get("cust_id_field")
        if not idf or idf not in cust_pts.columns:
            return U._fail(ctx, "Customer cust_id not present; Stage 2 must have run successfully.")
        cust_pts = cust_pts.copy()
        cust_pts["cust_id"] = cust_pts[idf].astype(str)

    # -------------------------
    # Exclusion zones: load + remove customers in zones
    # -------------------------
    excl_gdf, excl_path = _load_exclusion_zones(ctx, params, epsg=epsg)
    excl_strict = _norm_excl_strictness(ctx.get("exclusion_strictness") or ctx.get("exclusion_zone_strictness") or params.get("exclusion_strictness"))
    if excl_path:
        U._log(ctx, f"Stage4: exclusion zones enabled (strictness={excl_strict}) from {excl_path}")
        ctx["exclusion_zones_used_path"] = excl_path
        ctx["exclusion_strictness_norm"] = excl_strict

    cust_pts = _drop_customers_in_exclusion(ctx, cust_pts, excl_gdf)
    if cust_pts is None or cust_pts.empty:
        return U._fail(ctx, "Stage4: all customers were removed by exclusion zones; no trunk planning possible.")

    svc_area = _dissolve_to_service_areas(cust_buf, ctx=ctx, epsg=epsg)
    out_svc = os.path.join(ctx["inter_dir"], "svc_area.shp")
    _delete_shp_set(out_svc)
    U._write_shp(svc_area, out_svc)

    try:
        dense_ctr = _select_dense_centers(ctx, svc_area, cust_pts, params)
        out_trg = os.path.join(ctx["inter_dir"], "dense_ctr.shp")
        _delete_shp_set(out_trg)
        U._write_shp(dense_ctr, out_trg)
    except Exception as e:
        U._log(ctx, f"WARNING: Stage4: could not write dense_ctr.shp ({e})")

    roots = _load_roots(ctx, params)
    U._log(ctx, f"Stage4: roots detected = {len(roots)} (<=4 quadrant trunks per root unless user trunk).")

    highway_geom = _load_highway_geom(ctx, params)
    if highway_geom is not None:
        U._log(ctx, "Stage4: highway/barrier layer loaded (crossings counted; no optimisation).")

    # -------------------------
    # Roads / corridor (RESPECT_ROAD_NETWORK)
    # -------------------------
    G = None
    roads_geom_list = None
    roads_idx_pack = None
    road_corridor_poly = None

    if plan_mode == "RESPECT_ROAD_NETWORK":
        roads_shp = ctx.get("roads_shp")
        if not roads_shp or not os.path.exists(roads_shp):
            return U._fail(ctx, "RESPECT_ROAD_NETWORK requires roads_shp input.")
        roads = gpd.read_file(roads_shp)
        roads = U._reproject_to_epsg(roads, epsg, ctx, "roads")
        roads_geom_list = list(roads.geometry)
        roads_idx_pack = _build_road_geom_index(roads_geom_list)
        excl_u_roads = None
        if excl_strict == "NO_POLES_NO_CROSS" and excl_gdf is not None and (not excl_gdf.empty):
            excl_u_roads = _excl_union_for_routing(ctx, excl_gdf, params)



        excl_u_roads = None
        if excl_strict == "NO_POLES_NO_CROSS" and excl_gdf is not None and (not excl_gdf.empty):
            excl_u_roads = _excl_union_for_routing(ctx, excl_gdf, params)

        G = _build_road_graph(ctx, roads, params, excl_union=excl_u_roads)
        road_corridor_poly = _build_road_corridor_polygon(ctx, roads, params)
        if road_corridor_poly is None:
            return U._fail(ctx, "Stage4: could not build road corridor polygon for RESPECT_ROAD_NETWORK.")
        # persist corridor for later stages if useful
        try:
            out_corr = os.path.join(ctx["inter_dir"], "roads_corridor_stage4.shp")
            _delete_shp_set(out_corr)
            gpd.GeoDataFrame({"corr_id": ["RC0001"]}, geometry=[road_corridor_poly], crs=f"EPSG:{epsg}").to_file(out_corr, driver="ESRI Shapefile")
            ctx["stage4_roads_corridor_shp"] = out_corr
        except Exception:
            pass

    # ---------------------------------------------------------
    # Trunk clustering outputs (Stage 6 depends on these)
    # ---------------------------------------------------------
    if not use_user_trunk:
        hull_buffer_m = float(params.get("cluster_hull_buffer_m", 2.0) or 2.0)
        trunk_centroids_gdf, trunk_clusters_gdf, customers_clustered_gdf = _compute_trunk_clusters(
            ctx, params, cust_pts, k=int(k), hull_buffer_m=hull_buffer_m
        )

        trunk_centroids_gdf = _assign_centroids_to_nearest_root(trunk_centroids_gdf, roots, plan_mode)

        m = {row["tr_id"]: int(row["root_i"]) for _, row in trunk_centroids_gdf[["tr_id", "root_i"]].iterrows()}
        customers_clustered_gdf = customers_clustered_gdf.copy()
        customers_clustered_gdf["root_i"] = customers_clustered_gdf["tr_id"].map(lambda tid: int(m.get(tid, 1))).astype(int)

        if trunk_clusters_gdf is not None and (not trunk_clusters_gdf.empty):
            trunk_clusters_gdf = trunk_clusters_gdf.copy()
            trunk_clusters_gdf["root_i"] = trunk_clusters_gdf["tr_id"].map(lambda tid: int(m.get(tid, 1))).astype(int)
            trunk_clusters_gdf = _ensure_polygon_gdf(trunk_clusters_gdf, buf_m=hull_buffer_m, ctx=ctx, label="trunk_clusters_final")

        out_cent = os.path.join(ctx["inter_dir"], "trunk_centroids.shp")
        _delete_shp_set(out_cent)
        U._write_shp(trunk_centroids_gdf[["tr_k", "tr_i", "tr_id", "root_i", "geometry"]], out_cent)
        ctx["stage4_trunk_centroids_shp"] = out_cent

        out_hull = os.path.join(ctx["inter_dir"], "trunk_clusters.shp")
        _delete_shp_set(out_hull)
        if trunk_clusters_gdf is not None and (not trunk_clusters_gdf.empty):
            U._write_shp(trunk_clusters_gdf[["tr_k", "tr_i", "tr_id", "n_cust", "root_i", "geometry"]], out_hull)
            ctx["stage4_trunk_clusters_shp"] = out_hull
        else:
            ctx["stage4_trunk_clusters_shp"] = ""

        out_ccl = os.path.join(ctx["inter_dir"], "customers_trunk_clustered.shp")
        _delete_shp_set(out_ccl)
        keep = [c for c in ["cust_id", "tr_k", "tr_i", "tr_id", "root_i", "geometry"] if c in customers_clustered_gdf.columns]
        U._write_shp(customers_clustered_gdf[keep], out_ccl)
        ctx["stage4_customers_trunk_clustered_shp"] = out_ccl

    # ---------------------------------------------------------
    # Backbone creation
    # ---------------------------------------------------------
    rows: List[Dict[str, Any]] = []
    total_len = 0.0
    total_cross = 0

    if use_user_trunk:
        trunk_parts, used_path, feat_count = _load_user_trunk_parts(ctx, epsg)

        if not trunk_parts:
            return U._fail(ctx, "Stage4: user_trunk_enabled=1 but user trunk file missing/empty/invalid. No auto-trunk fallback is allowed.")

        trunk_parts_raw = list(trunk_parts)
        loaded_len = float(sum(float(ls.length) for ls in trunk_parts_raw))
        U._log(ctx, f"Stage4: User trunk loaded from: {used_path}")
        U._log(ctx, f"Stage4: User trunk features={feat_count} line_parts={len(trunk_parts_raw)} total_len_m={loaded_len:.1f}")

        pre_comps = _line_components_by_connectivity(trunk_parts_raw, endpoint_tol_m=float(params.get("snap_tol_m", 0.25) or 0.25))
        pre_comp_n = int(len(pre_comps))
        stitch_tol_m = float(params.get("snap_tol_m", 0.25) or 0.25)
        stitch_pref = _resolve_user_trunk_stitch_pref(ctx, params)
        if pre_comp_n > 1 and stitch_pref is None:
            if _is_truthy(ctx.get("non_interactive")):
                stitch_pref = False
                U._log(
                    ctx,
                    "Stage4: non_interactive mode with disconnected user trunk detected; "
                    "defaulting to no stitching.",
                )
            else:
                return U._need_user_input(
                    ctx,
                    "USER_TRUNK_STITCH_DECISION",
                    (
                        "We have detected that the trunk line you provided has gaps. "
                        "This program requires a continuous trunk line for accuracy. "
                        "Would you like us to stitch it together? "
                        "If you press No, the program won't crash, but feeder line generation may be less accurate."
                    ),
                    payload={
                        "input_components_n": int(pre_comp_n),
                        "line_parts_n": int(len(trunk_parts_raw)),
                        "snap_tolerance_m": float(stitch_tol_m),
                        "recommended": "YES",
                    },
                )

        do_stitch = bool(stitch_pref) if pre_comp_n > 1 else False
        if do_stitch:
            trunk_parts, bridge_parts, snapped_ep_n = _connect_user_trunk_parts_with_bridges(
                trunk_parts_raw,
                endpoint_tol_m=stitch_tol_m,
            )
        else:
            trunk_parts = list(trunk_parts_raw)
            bridge_parts = []
            snapped_ep_n = 0

        post_comps = _line_components_by_connectivity(trunk_parts, endpoint_tol_m=stitch_tol_m)
        post_comp_n = int(len(post_comps))
        stitched_len = float(sum(float(ls.length) for ls in trunk_parts))
        bridge_len = float(sum(float(ls.length) for ls in bridge_parts))
        bridge_max = float(max([float(ls.length) for ls in bridge_parts], default=0.0))
        _write_user_trunk_connectivity_report(
            ctx,
            epsg=int(epsg),
            input_parts_n=int(len(trunk_parts_raw)),
            input_comp_n=pre_comp_n,
            stitched_parts_n=int(len(trunk_parts)),
            stitched_comp_n=post_comp_n,
            bridges_n=int(len(bridge_parts)),
            bridge_len_m=float(bridge_len),
            bridge_max_m=float(bridge_max),
            endpoints_snapped_n=int(snapped_ep_n),
        )
        if bridge_parts:
            U._log(
                ctx,
                f"Stage4: stitched user trunk components with {len(bridge_parts)} bridge segment(s), "
                f"bridge_len_m={bridge_len:.1f}, stitched_total_len_m={stitched_len:.1f}.",
            )
        elif pre_comp_n > 1 and (not do_stitch):
            U._log(
                ctx,
                "Stage4: user selected NO stitching for disconnected trunk. "
                f"Components remain={post_comp_n}; feeder generation may be less accurate.",
            )
        else:
            U._log(ctx, "Stage4: user trunk already connected; no stitching bridges needed.")
        if int(snapped_ep_n) > 0:
            U._log(ctx, f"Stage4: geometrically snapped {int(snapped_ep_n)} trunk endpoint(s) within tolerance={stitch_tol_m:.3f}m.")

        if do_stitch and post_comp_n > 1:
            U._log(
                ctx,
                "Stage4: WARNING: user trunk remains disconnected after stitch attempt "
                f"(components={post_comp_n}). Continuing with best-effort trunk; "
                "downstream feeder accuracy may be reduced.",
            )

        # Write raw user trunk parts
        try:
            raw_rows = [{"seg_id": f"USER_TRUNK_{i+1:04d}", "geometry": ls} for i, ls in enumerate(trunk_parts_raw)]
            raw_gdf = gpd.GeoDataFrame(raw_rows, geometry="geometry", crs=f"EPSG:{epsg}")

            out_raw = os.path.join(ctx["inter_dir"], "user_trunk_raw.shp")
            _delete_shp_set(out_raw)
            U._write_shp(raw_gdf, out_raw)
            ctx["stage4_user_trunk_raw_shp"] = out_raw

            try:
                h = hashlib.sha256()
                for ls in trunk_parts_raw:
                    h.update(ls.wkb)
                sha = h.hexdigest()
            except Exception:
                sha = ""

            meta = {
                "epsg": int(epsg),
                "feature_count": int(feat_count),
                "line_parts": int(len(trunk_parts_raw)),
                "length_m": float(loaded_len),
                "input_components_n": int(pre_comp_n),
                "stitch_applied": bool(do_stitch),
                "stitched_line_parts": int(len(trunk_parts)),
                "stitched_length_m": float(stitched_len),
                "stitched_components_n": int(post_comp_n),
                "bridge_segments_added": int(len(bridge_parts)),
                "bridge_total_length_m": float(bridge_len),
                "sha256_wkb_concat": sha,
                "source_path": str(used_path),
            }
            if sha:
                ctx["user_trunk_sha256_wkb"] = sha
            ctx["user_trunk_raw_len_m"] = float(loaded_len)

            out_meta = os.path.join(ctx["inter_dir"], "user_trunk_integrity.json")
            try:
                with open(out_meta, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                ctx["stage4_user_trunk_integrity_json"] = out_meta
            except Exception:
                pass

            if bridge_parts:
                try:
                    br_rows = [{"seg_id": f"USER_BRIDGE_{i+1:04d}", "geometry": ls} for i, ls in enumerate(bridge_parts)]
                    br_gdf = gpd.GeoDataFrame(br_rows, geometry="geometry", crs=f"EPSG:{epsg}")
                    out_br = os.path.join(ctx["inter_dir"], "user_trunk_bridges.shp")
                    _delete_shp_set(out_br)
                    U._write_shp(br_gdf, out_br)
                    ctx["stage4_user_trunk_bridges_shp"] = out_br
                except Exception:
                    pass
        except Exception as e:
            return U._fail(ctx, f"Stage4: failed to write user_trunk_raw.shp ({e})")

        # USER-TRUNK: generate trunk clusters from ALL trunk vertices
        hull_buffer_m = float(params.get("cluster_hull_buffer_m", 2.0) or 2.0)
        trunk_centroids_gdf, trunk_clusters_gdf, customers_clustered_gdf = _compute_trunk_clusters_from_user_trunk(
            ctx, params, cust_pts, trunk_lines=trunk_parts, hull_buffer_m=hull_buffer_m
        )

        trunk_centroids_gdf = _assign_centroids_to_nearest_root(trunk_centroids_gdf, roots, plan_mode)

        m = {row["tr_id"]: int(row["root_i"]) for _, row in trunk_centroids_gdf[["tr_id", "root_i"]].iterrows()}
        customers_clustered_gdf = customers_clustered_gdf.copy()
        customers_clustered_gdf["root_i"] = customers_clustered_gdf["tr_id"].map(lambda tid: int(m.get(tid, 1))).astype(int)

        if trunk_clusters_gdf is not None and (not trunk_clusters_gdf.empty):
            trunk_clusters_gdf = trunk_clusters_gdf.copy()
            trunk_clusters_gdf["root_i"] = trunk_clusters_gdf["tr_id"].map(lambda tid: int(m.get(tid, 1))).astype(int)
            trunk_clusters_gdf = _ensure_polygon_gdf(trunk_clusters_gdf, buf_m=hull_buffer_m, ctx=ctx, label="trunk_clusters_user_trunk_final")

        out_cent = os.path.join(ctx["inter_dir"], "trunk_centroids.shp")
        _delete_shp_set(out_cent)
        U._write_shp(trunk_centroids_gdf[["tr_k", "tr_i", "tr_id", "root_i", "geometry"]], out_cent)
        ctx["stage4_trunk_centroids_shp"] = out_cent

        out_hull = os.path.join(ctx["inter_dir"], "trunk_clusters.shp")
        _delete_shp_set(out_hull)
        if trunk_clusters_gdf is not None and (not trunk_clusters_gdf.empty):
            U._write_shp(trunk_clusters_gdf[["tr_k", "tr_i", "tr_id", "n_cust", "root_i", "geometry"]], out_hull)
            ctx["stage4_trunk_clusters_shp"] = out_hull
        else:
            ctx["stage4_trunk_clusters_shp"] = ""

        out_ccl = os.path.join(ctx["inter_dir"], "customers_trunk_clustered.shp")
        _delete_shp_set(out_ccl)
        keep = [c for c in ["cust_id", "tr_k", "tr_i", "tr_id", "root_i", "geometry"] if c in customers_clustered_gdf.columns]
        U._write_shp(customers_clustered_gdf[keep], out_ccl)
        ctx["stage4_customers_trunk_clustered_shp"] = out_ccl

        # Exclusion enforcement: ignore polygons crossed by user trunk (per spec)
        excl_for_enforcement = excl_gdf
        ignored_ids: List[str] = []
        if excl_for_enforcement is not None and (not excl_for_enforcement.empty):
            try:
                user_u = unary_union(trunk_parts)
            except Exception:
                user_u = None
            excl_for_enforcement, ignored_ids = _ignore_exclusions_crossed_by_user_trunk(ctx, excl_for_enforcement, user_u)
            if ignored_ids:
                ctx["exclusion_ignored_ids_user_trunk"] = ignored_ids
                U._log(ctx, f"Stage4: user trunk intersects exclusion polygons; ignoring these for enforcement: {ignored_ids[:20]}")

        # Build output segments (no rerouting)
        written_len = 0.0
        base_count = int(len(trunk_parts_raw))
        for i, ls in enumerate(trunk_parts):
            rid = _nearest_root_id_for_linestring(ls, roots, plan_mode)
            backbone_id = f"T{rid:03d}"
            infra_ok = 1

            root_ref = next((r for r in roots if int(r["root_i"]) == rid), None) or sorted(roots, key=lambda x: x["root_i"])[0]
            root_pt = (root_ref["anch"] if plan_mode == "RESPECT_ROAD_NETWORK" else root_ref["pt"]) or root_ref["pt"]
            ls_stats = _ensure_line_starts_near_root(ls, root_pt) if isinstance(root_pt, Point) else ls

            cx = _crosses_highway(ls_stats, highway_geom) if highway_geom is not None else 0
            if highway_geom is not None and int(cx) > 1:
                return U._fail(ctx, f"Stage4: user trunk crosses highways {int(cx)} times; maximum allowed is 1.")

            angs = _angles_along_linestring(ls_stats)
            min_internal = float(min(angs)) if angs else 180.0

            # Strict exclusion enforcement (NO_CROSS) against remaining polygons
            if excl_strict == "NO_POLES_NO_CROSS":
                err = _enforce_no_cross_exclusions(ctx, ls, excl_for_enforcement)
                if err:
                    return U._fail(ctx, err)

            # User trunk is accepted as supplied, even if it leaves road corridor.
            # This avoids crashes when field-traced trunk geometry is off-road.
            if plan_mode == "RESPECT_ROAD_NETWORK":
                try:
                    if road_corridor_poly is not None and (not road_corridor_poly.is_empty):
                        if not bool(ls.within(road_corridor_poly)):
                            U._log(ctx, "Stage4: user trunk segment leaves road corridor; accepted by design.")
                except Exception:
                    pass

            length_m = float(ls.length)
            written_len += length_m
            total_len += length_m
            total_cross += int(cx)

            rows.append(
                {
                    "seg_id": (f"USER_TRUNK_{i+1:04d}" if i < base_count else f"USER_BRIDGE_{(i - base_count) + 1:04d}"),
                    "ord_i": int(i + 1),
                    "ln_kind": "TRUNK",
                    "is_trunk": 1,
                    "backbone_id": str(backbone_id),
                    "root_i": int(rid),
                    "infra_ok": int(infra_ok),
                    "len_m": float(length_m),
                    "cross_hw": int(cx),
                    "min_ang": float(min_internal),
                    "geometry": ls,
                }
            )

        U._log(ctx, f"Stage4: main_route written from user trunk: parts={len(trunk_parts)} total_len_m={written_len:.1f}")
        if abs(written_len - stitched_len) > max(0.01, 0.001 * max(stitched_len, 1.0)):
            U._log(ctx, f"Stage4: WARNING: stitched trunk length mismatch (stitched={stitched_len:.3f}m vs written={written_len:.3f}m).")

    else:
        # AUTO quadrant-centroid workflow
        trunk_centroids_path = ctx.get("stage4_trunk_centroids_shp") or os.path.join(ctx["inter_dir"], "trunk_centroids.shp")
        if not trunk_centroids_path or (not os.path.exists(trunk_centroids_path)):
            return U._fail(ctx, "Stage4: missing trunk_centroids.shp for non-user-trunk path.")
        cent = gpd.read_file(trunk_centroids_path)
        cent = U._reproject_to_epsg(cent, epsg, ctx, "trunk_centroids")

        ord_counter = 0

        for r in sorted(roots, key=lambda x: x["root_i"]):
            rid = int(r["root_i"])
            start_pt = (r["anch"] if plan_mode == "RESPECT_ROAD_NETWORK" else r["pt"]) or r["pt"]
            if start_pt is None or start_pt.is_empty:
                continue
            if plan_mode == "RESPECT_ROAD_NETWORK" and roads_geom_list is not None and roads_idx_pack is not None:
                try:
                    start_pt = _nearest_road_point(start_pt, roads_geom_list, roads_idx_pack)
                except Exception:
                    pass

            sub = cent[cent["root_i"] == rid].copy() if "root_i" in cent.columns else cent.copy()
            if sub.empty:
                continue

            qmap: Dict[str, List[Point]] = {"NE": [], "NW": [], "SE": [], "SW": []}
            for p in sub.geometry.tolist():
                if p is None or p.is_empty:
                    continue
                q = _quadrant_of(start_pt, p)
                qmap[q].append(p)

            for q, pts in qmap.items():
                if not pts:
                    continue
                ordered = _order_points_from_start(start_pt, pts)
                if plan_mode == "RESPECT_ROAD_NETWORK" and roads_geom_list is not None and roads_idx_pack is not None:
                    # Explicitly snap cluster-centroid waypoints to nearest road points
                    # before routing, so auto trunk starts from road-nearest centroids.
                    snapped_ordered: List[Point] = []
                    for pp in ordered:
                        try:
                            rp = _nearest_road_point(pp, roads_geom_list, roads_idx_pack)
                            snapped_ordered.append(rp if isinstance(rp, Point) else pp)
                        except Exception:
                            snapped_ordered.append(pp)
                    ordered = snapped_ordered
                wpts = [start_pt] + ordered

                infra_ok = 1
                out_geom = LineString([(float(p.x), float(p.y)) for p in wpts])

                if excl_strict == "NO_POLES_NO_CROSS" and excl_gdf is not None and (not excl_gdf.empty):
                    det = _route_waypoints_avoiding_excl(ctx, wpts, excl_gdf, params)
                    if det is None or det.is_empty:
                        return U._fail(ctx, "Stage4: could not detour around exclusion zone(s) in strict mode.")
                    out_geom = det



                # RESPECT_ROAD_NETWORK: must route on roads (NO fallback allowed)
                if plan_mode == "RESPECT_ROAD_NETWORK":
                    assert G is not None and roads_geom_list is not None and roads_idx_pack is not None
                    out_geom, infra_ok = _route_over_roads(
                        ctx, params, wpts, roads_geom_list, roads_idx_pack, G, allow_fallback=False
                    )
                    if out_geom is None or out_geom.is_empty:
                        return U._fail(ctx, "Stage4: RESPECT_ROAD_NETWORK routing failed (no fallback allowed).")
                    # Enforce corridor strictly
                    err = _enforce_within_corridor(ctx, out_geom, road_corridor_poly)
                    if err:
                        return U._fail(ctx, err)

                if out_geom is None or out_geom.is_empty or float(out_geom.length) <= 0:
                    continue


                # Strict exclusion enforcement (NO_CROSS) — DETOUR around zones instead of failing
                if excl_strict == "NO_POLES_NO_CROSS":
                    out_geom = _reroute_line_around_exclusions(
                        ctx,
                        out_geom,
                        excl_gdf,
                        params,
                        allowed_area=road_corridor_poly if plan_mode == "RESPECT_ROAD_NETWORK" else None,
                    )
                    if out_geom is None or out_geom.is_empty:
                        return U._fail(
                            ctx,
                            "Stage4: could not find a detour around exclusion zones. "
                            "Try ALLOW mode or increase 'exclusion_grid_m' / 'exclusion_detour_pad_m'."
                        )

                    # If we're respecting roads, re-check we stayed inside corridor
                    if plan_mode == "RESPECT_ROAD_NETWORK":
                        err2 = _enforce_within_corridor(ctx, out_geom, road_corridor_poly)
                        if err2:
                            return U._fail(ctx, err2)

                    # Final strict re-check (must pass now)
                    err = _enforce_no_cross_exclusions(ctx, out_geom, excl_gdf)
                    if err:
                        return U._fail(ctx, err)


                cx = _crosses_highway(out_geom, highway_geom) if highway_geom is not None else 0
                if highway_geom is not None and int(cx) > 1:
                    U._log(ctx, f"Stage4: skipped trunk segment in quadrant {q} for root {rid} because it crosses highways {int(cx)} times (max=1).")
                    continue

                angs = _angles_along_linestring(out_geom)
                min_internal = float(min(angs)) if angs else 180.0
                length_m = float(out_geom.length)
                total_len += length_m
                total_cross += int(cx)

                ord_counter += 1
                rows.append(
                    {
                        "seg_id": f"R{rid}_{q}",
                        "ord_i": int(ord_counter),
                        "ln_kind": "TRUNK",
                        "is_trunk": 1,
                        "backbone_id": f"T{rid:03d}",
                        "root_i": int(rid),
                        "infra_ok": int(infra_ok),
                        "len_m": float(length_m),
                        "cross_hw": int(cx),
                        "min_ang": float(min_internal),
                        "geometry": out_geom,
                    }
                )

    if not rows:
        return U._fail(ctx, "Stage4: no trunk route segments were produced.")

    route_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=f"EPSG:{epsg}")

    out_route = os.path.join(ctx["inter_dir"], "main_route.shp")
    _delete_shp_set(out_route)
    U._write_shp(route_gdf, out_route)
    ctx["stage4_main_route_shp"] = out_route

    U._log(ctx, f"Stage4: main_route segments={len(route_gdf)} total_len_m={total_len:.1f} crossings={total_cross}")

    return U._ok(ctx, stage="stage4")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", required=True)
    args = ap.parse_args()

    ctx, params = U._load_run_settings(args.run_settings)

    out = run_stage(ctx, params)
    if not out.get("ok"):
        print("Stage 4 failed:", out.get("error"))
        return 1
    print("Stage 4 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
