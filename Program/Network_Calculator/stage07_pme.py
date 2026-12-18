# =========================
# stage07_pme.py
# =========================
"""
Stage 7 — PME pole selection (GRAPH-BASED, multi-root safe).

This version implements the FIX spec (and avoids the common “PME labelling is nonsense” failure modes):

Why the old approach breaks
- Picking PME poles by “distance along main_route” ignores the *actual* working network connectivity.
- If Stage 4/5/6 produce multiple branches (or feeders), linear-referencing a single trunk line
  gives unstable/incorrect spacing and can pick poles that are not meaningful junctions.
- If you have multiple supply origins (“start points”), there are multiple roots.

What this script does now (deterministic):
1) Build the network graph from actual pole-to-pole segments:
   - Prefer: 01_intermediate_layers/net_work.shp (Stage 6 output, trunk + feeders)
   - Fallback: 01_intermediate_layers/net_lns_work.shp (Stage 5 “working network”)
   - Fallback: Stage 4 main_route ONLY if no segment network exists (last resort; logs WARNING)

2) Identify one root pole per supply start point:
   - Prefer: 01_intermediate_layers/start_pts.shp (multi-root future-proof)
   - Else:   01_intermediate_layers/start_anch.shp (RESPECT_INFRA)
   - Else:   01_intermediate_layers/start_pt.shp
   - Root = nearest pole to each start point (tie-break by pole_id)

3) Build a deterministic spanning forest from all roots (multi-source BFS):
   - Every pole gets:
       pme_root : which root reached it first (tie-break: smaller root pole_id wins)
       pme_lvl  : hop-count (number of edges) from that root in the spanning tree
   - Deterministic neighbor expansion (sorted pole_id)

4) PME assignment rule (spec-aligned):
   - Always mark PME on terminal poles (graph degree == 1)  AND poles with ptype == "term"
   - Additionally mark “every Nth pole” along the spanning tree from the nearest root:
       mark if (pme_lvl > 0) and (pme_lvl % pme_n == 0)
   - NOTE: Here pme_n is treated as a SPACING parameter (Nth pole), not a max count.
     (This matches the FIX text: “every pme_n along root-to-leaf paths”.)

Outputs:
- 02_final_layers/poles_all.shp   (updated with fields: pme, pme_root, pme_lvl)
- 02_final_layers/pme_poles.shp   (subset where pme=1)

CLI:
  python stage07_pme.py --run_settings "<path_to_run_settings.json>"
"""

from __future__ import annotations

import argparse
import math
import os
import traceback
from numbers import Integral
from typing import Any, Dict, List, Tuple, Optional

import geopandas as gpd
import networkx as nx
from shapely.geometry import Point, LineString
from shapely.geometry.base import BaseGeometry

import stage01_setup_and_params as U


# -----------------------------
# Helpers
# -----------------------------

def _as_point(g: BaseGeometry) -> Point:
    if g is None or g.is_empty:
        return Point(float("nan"), float("nan"))
    if isinstance(g, Point):
        return g
    rp = g.representative_point()
    return Point(float(rp.x), float(rp.y))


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


def _find_first_existing(path_list: List[str]) -> str:
    for p in path_list:
        if p and os.path.exists(p):
            return p
    return ""


def _pick_col(df: gpd.GeoDataFrame, candidates: List[str]) -> str:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return ""


def _normalised_attr_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    return "".join(ch for ch in text if ch.isalnum())


def _normalise_pole_id_column(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if poles is None or poles.empty or "pole_id" in poles.columns:
        return poles
    geom_name = str(poles.geometry.name) if hasattr(poles, "geometry") else "geometry"
    columns = [str(col) for col in poles.columns if str(col) != geom_name]
    normalised = {_normalised_attr_name(col): str(col) for col in columns}
    for candidate in ("Pole ID", "Pole_ID", "PoleID", "POLE_ID", "auth_pid", "id", "ID"):
        col = candidate if candidate in columns else normalised.get(_normalised_attr_name(candidate), "")
        if col:
            out = poles.copy()
            out["pole_id"] = out[col]
            return out
    return poles


# -----------------------------
# Nearest-pole indexing (Shapely STRtree)  [self-contained, no Stage1 dependency]
# -----------------------------

def _build_point_index(points: List[Point]):
    """
    Returns (tree, id_to_orig_idx, valid_geoms) or (None, {}, []) if cannot build.
    """
    valid_idx: List[int] = [i for i, p in enumerate(points) if _is_finite_point(p)]
    if not valid_idx:
        return None, {}, []

    valid_geoms = [points[i] for i in valid_idx]

    try:
        from shapely.strtree import STRtree  # Shapely 2
        tree = STRtree(valid_geoms)
        id_to_orig = {id(g): orig_i for g, orig_i in zip(valid_geoms, valid_idx)}
        # Shapely STRtree.nearest() may return an integer index (Shapely 2) or a geometry object.
        # Keep both lookup styles so nearest-pole resolution is robust across environments.
        for pos, orig_i in enumerate(valid_idx):
            id_to_orig[int(pos)] = int(orig_i)
        return tree, id_to_orig, valid_geoms
    except Exception:
        # Fallback: no tree available
        return None, {}, []


def _nearest_point_idx(p: Point, idx_pack, all_points: List[Point]) -> Tuple[int, float]:
    """
    Returns (index_in_all_points, distance) or (-1, inf).
    """
    if not _is_finite_point(p) or not all_points:
        return -1, float("inf")

    tree, id_to_orig, _valid = idx_pack

    # STRtree path
    if tree is not None:
        try:
            ng = tree.nearest(p)
            oi = None
            if isinstance(ng, Integral):
                oi = id_to_orig.get(int(ng))
            elif hasattr(ng, "__len__") and (not hasattr(ng, "geom_type")):
                try:
                    if len(ng) == 1 and isinstance(ng[0], Integral):
                        oi = id_to_orig.get(int(ng[0]))
                except Exception:
                    oi = None
            if oi is None:
                oi = id_to_orig.get(id(ng))
            if oi is None:
                # Rare fallback: match by coordinate
                try:
                    tx, ty = float(ng.x), float(ng.y)
                    for j, q in enumerate(all_points):
                        if _is_finite_point(q) and abs(float(q.x) - tx) < 1e-9 and abs(float(q.y) - ty) < 1e-9:
                            oi = j
                            break
                except Exception:
                    oi = None

            if oi is None:
                return -1, float("inf")

            try:
                d = float(p.distance(all_points[int(oi)]))
            except Exception:
                d = float("inf")
            return int(oi), float(d)
        except Exception:
            pass

    # Brute-force fallback
    best_i = -1
    best_d = float("inf")
    for i, q in enumerate(all_points):
        if not _is_finite_point(q):
            continue
        try:
            d = float(p.distance(q))
        except Exception:
            d = float("inf")
        if d < best_d:
            best_d = d
            best_i = i
            if best_d <= 0:
                break
    return int(best_i), float(best_d)


def _nearest_pole_id(
    start_pt: Point,
    pole_pts: List[Point],
    pole_ids: List[str],
) -> Optional[str]:
    """
    Deterministic nearest pole to a start point.
    Tie-break by pole_id (lexicographic).
    """
    if not _is_finite_point(start_pt) or not pole_pts:
        return None

    idx_pack = _build_point_index(pole_pts)
    i, d = _nearest_point_idx(start_pt, idx_pack, pole_pts)
    if int(i) < 0:
        return None

    # Handle ties robustly: search within a tiny epsilon of d
    # (In practice, nearest index is fine; ties are rare.)
    pid0 = str(pole_ids[int(i)])
    try:
        d0 = float(d)
    except Exception:
        d0 = float("inf")

    # If distance is not finite, give up
    if not math.isfinite(d0):
        return None

    # Tie scan (optional, deterministic)
    eps = 1e-9
    best_pid = pid0
    best_d = d0

    # Scan nearby candidates by brute force only if the network is small-ish;
    # keeps deterministic correctness without big runtime risk.
    if len(pole_pts) <= 5000:
        for pid, pp in zip(pole_ids, pole_pts):
            if not _is_finite_point(pp):
                continue
            try:
                dd = float(start_pt.distance(pp))
            except Exception:
                continue
            if dd < best_d - eps:
                best_d = dd
                best_pid = str(pid)
            elif abs(dd - best_d) <= eps:
                if str(pid) < best_pid:
                    best_pid = str(pid)

    return best_pid


def _load_start_points(ctx: Dict[str, Any], epsg: int) -> List[Point]:
    """
    Multi-root safe start points loader:
      - start_pts.shp (future multi-start)
      - start_anch.shp (RESPECT_INFRA)
      - start_pt.shp
    Returns list of Points (can be empty).
    """
    inter = ctx.get("inter_dir") or ""
    p = _find_first_existing(
        [
            os.path.join(inter, "start_pts.shp"),
            os.path.join(inter, "start_anch.shp"),
            os.path.join(inter, "start_pt.shp"),
        ]
    )
    if not p:
        return []

    g = gpd.read_file(p)
    if g.empty:
        return []
    g = U._reproject_to_epsg(g, epsg, ctx, "start_pts")

    pts: List[Point] = []
    for geom in g.geometry.tolist():
        pt = _as_point(geom)
        if _is_finite_point(pt):
            pts.append(pt)

    # Deterministic: sort by x,y
    pts.sort(key=lambda q: (round(float(q.x), 6), round(float(q.y), 6)))
    return pts


def _load_network_segments(ctx: Dict[str, Any], epsg: int) -> Tuple[gpd.GeoDataFrame, str]:
    """
    Prefer net_work.shp (Stage6), then net_lns_work.shp (Stage5).
    Returns (gdf, source_label).
    May return empty gdf if none exist.
    """
    inter = ctx.get("inter_dir") or ""
    p = _find_first_existing(
        [
            os.path.join(inter, "net_work.shp"),
            os.path.join(inter, "net_lns_work.shp"),
        ]
    )
    if not p:
        return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}"), "NONE"

    g = gpd.read_file(p)
    if g.empty:
        return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}"), os.path.basename(p)

    g = U._reproject_to_epsg(g, epsg, ctx, os.path.basename(p))
    return g, os.path.basename(p)


def _build_graph_from_segments(
    segs: gpd.GeoDataFrame,
    poles: gpd.GeoDataFrame,
    ctx: Dict[str, Any],
) -> nx.Graph:
    """
    Build graph nodes as pole_id strings.
    Build edges from segment from/to fields when available.
    If fields missing, attempt endpoint-to-nearest-pole fallback.
    """
    G = nx.Graph()

    # Map pole_id -> point
    poles = _normalise_pole_id_column(poles)
    if "pole_id" not in poles.columns:
        raise ValueError("poles_all is missing pole_id; Stage 5 must produce stable pole_id.")
    poles = poles.copy()
    poles["pole_id"] = poles["pole_id"].astype(str)
    pole_ids = poles["pole_id"].tolist()
    pole_pts = [_as_point(g) for g in poles.geometry.tolist()]

    # Add nodes
    for pid, pp in zip(pole_ids, pole_pts):
        if _is_finite_point(pp):
            G.add_node(str(pid))

    # Choose likely field names (Stage6: from_id/to_id; Stage5 work: a_pid/b_pid)
    a_col = _pick_col(segs, ["from_id", "a_pid", "from", "a_id"])
    b_col = _pick_col(segs, ["to_id", "b_pid", "to", "b_id"])

    use_fields = bool(a_col and b_col)

    # Spatial index for fallback endpoint snapping (only if needed)
    idx_pack = None
    if not use_fields:
        idx_pack = _build_point_index(pole_pts)
        U._log(ctx, "WARNING: Stage7: network segment fields from/to not found; falling back to snapping segment endpoints to nearest poles.")

    # Build edges deterministically
    for r in segs.itertuples(index=False):
        geom = getattr(r, "geometry", None)
        if geom is None or geom.is_empty:
            continue
        if not geom.geom_type.lower().startswith("line"):
            continue

        if use_fields:
            a = str(getattr(r, a_col, "")).strip()
            b = str(getattr(r, b_col, "")).strip()
        else:
            # endpoint-to-nearest-pole fallback
            try:
                p0 = Point(geom.coords[0])
                p1 = Point(geom.coords[-1])
            except Exception:
                continue
            i0, _d0 = _nearest_point_idx(p0, idx_pack, pole_pts)  # type: ignore[arg-type]
            i1, _d1 = _nearest_point_idx(p1, idx_pack, pole_pts)  # type: ignore[arg-type]
            if int(i0) < 0 or int(i1) < 0:
                continue
            a = str(pole_ids[int(i0)])
            b = str(pole_ids[int(i1)])

        if not a or not b or a == b:
            continue
        if (a not in G) or (b not in G):
            # if poles missing for an edge endpoint, skip (better than invent nodes)
            continue

        w = float(getattr(geom, "length", 1.0) or 1.0)

        # if multiple edges exist between same nodes, keep the shortest (deterministic)
        if G.has_edge(a, b):
            if w < float(G[a][b].get("weight", 1e18)):
                G[a][b]["weight"] = w
        else:
            G.add_edge(a, b, weight=w)

    return G


def _multi_source_bfs_forest(G: nx.Graph, roots: List[str]) -> Tuple[Dict[str, Optional[str]], Dict[str, int], Dict[str, str]]:
    """
    Deterministic spanning forest from multiple roots (unweighted BFS by hop count).
    Returns:
      parent[node] -> parent node (None for roots/unreached)
      level[node]  -> hop distance from its assigned root (roots level=0)
      root_of[node]-> which root claimed it

    Tie-breaking:
      - earlier root in sorted(roots) wins for same-level reach
      - within same frontier, lower node_id wins
      - neighbor expansion sorted by neighbor_id
    """
    roots_sorted = sorted([str(r) for r in roots])

    parent: Dict[str, Optional[str]] = {n: None for n in G.nodes}
    level: Dict[str, int] = {n: 10**9 for n in G.nodes}
    root_of: Dict[str, str] = {n: "" for n in G.nodes}

    # Initialize queue as list of tuples (lvl, root_id, node_id)
    # We implement BFS with bucketed levels while retaining deterministic ordering.
    frontier: List[Tuple[int, str, str]] = []

    for r in roots_sorted:
        if r in G:
            level[r] = 0
            root_of[r] = r
            parent[r] = None
            frontier.append((0, r, r))

    # If no valid roots, choose a deterministic fallback root (min node id)
    if not frontier:
        nodes = sorted([str(n) for n in G.nodes])
        if not nodes:
            return parent, {n: 10**9 for n in parent.keys()}, root_of
        r = nodes[0]
        level[r] = 0
        root_of[r] = r
        parent[r] = None
        frontier.append((0, r, r))

    # Sort initial frontier deterministically
    frontier.sort(key=lambda t: (t[0], t[1], t[2]))

    # Use an index pointer instead of pop(0) for speed
    i = 0
    while i < len(frontier):
        cur_lvl, cur_root, u = frontier[i]
        i += 1

        # If this entry is stale (a better assignment exists), skip
        if int(cur_lvl) != int(level.get(u, 10**9)) or str(cur_root) != str(root_of.get(u, "")):
            continue

        neigh = sorted([str(v) for v in G.neighbors(u)])
        for v in neigh:
            cand_lvl = int(cur_lvl) + 1

            # Decide if we should assign/update v:
            # - strictly better level
            # - or equal level but better root (lex smaller) due to deterministic tie-break
            # - or equal level+root but better parent (lex smaller) (rare but deterministic)
            better = False
            if cand_lvl < int(level.get(v, 10**9)):
                better = True
            elif cand_lvl == int(level.get(v, 10**9)):
                if (root_of.get(v, "") == "") or (str(cur_root) < str(root_of.get(v, ""))):
                    better = True
                elif str(cur_root) == str(root_of.get(v, "")):
                    # parent tie-break
                    pu = parent.get(v)
                    if pu is None or str(u) < str(pu):
                        better = True

            if better:
                level[v] = cand_lvl
                root_of[v] = str(cur_root)
                parent[v] = str(u)
                frontier.append((cand_lvl, str(cur_root), str(v)))

    return parent, level, root_of


# -----------------------------
# Stage 7
# -----------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        if not ctx.get("run_dir"):
            return U._fail(ctx, "Missing run_dir; run Stage 1 first.")

        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._fail(ctx, "crs_epsg missing/invalid; cannot run Stage 7.")

        # pme_n is treated as spacing ("every Nth pole")
        pme_n = int(params.get("pme_n", 0) or 0)
        if pme_n <= 0:
            U._log(ctx, "Stage7: pme_n <= 0; skipping PME selection (all pme=0).")
            pme_n = 0

        poles_path = os.path.join(ctx["final_dir"], "poles_all.shp")
        if not os.path.exists(poles_path):
            return U._fail(ctx, "Missing poles_all.shp; run Stage 5 first.")

        poles = gpd.read_file(poles_path)
        if poles.empty:
            return U._fail(ctx, "poles_all.shp is empty.")
        poles = U._reproject_to_epsg(poles, epsg, ctx, "poles_all")
        poles = _normalise_pole_id_column(poles)

        if "pole_id" not in poles.columns:
            return U._fail(ctx, "poles_all.shp missing pole_id.")
        poles = poles.copy()
        poles["pole_id"] = poles["pole_id"].astype(str)

        # Ensure fields exist / reset deterministically
        if "ptype" not in poles.columns:
            poles["ptype"] = "inter"
        if "pme" not in poles.columns:
            poles["pme"] = 0
        poles["pme"] = 0

        # Load network segments (net_work preferred)
        segs, seg_src = _load_network_segments(ctx, epsg)

        # Build graph
        G = None
        if not segs.empty:
            G = _build_graph_from_segments(segs, poles, ctx)
            U._log(ctx, f"Stage7: graph built from {seg_src} (nodes={G.number_of_nodes()} edges={G.number_of_edges()}).")
        else:
            # LAST resort: attempt to build a degenerate graph from main_route by connecting nearest poles by projection order
            U._log(ctx, "WARNING: Stage7: no net_work/net_lns_work found. Falling back to main_route-based ordering (less reliable).")
            route_path = os.path.join(ctx["inter_dir"], "main_route.shp")
            if not os.path.exists(route_path):
                return U._fail(ctx, "Missing net_work/net_lns_work AND missing main_route.shp; cannot assign PME robustly.")
            route = gpd.read_file(route_path)
            if route.empty:
                return U._fail(ctx, "main_route.shp is empty.")
            route = U._reproject_to_epsg(route, epsg, ctx, "main_route")
            # Choose first line-ish geometry
            ref = None
            for gg in route.geometry.tolist():
                if gg is None or gg.is_empty:
                    continue
                if gg.geom_type.lower().startswith("line"):
                    ref = gg
                    break
            if ref is None:
                return U._fail(ctx, "Could not extract a usable line from main_route.shp.")

            # Order poles by projection along the line and connect consecutive
            d_along = []
            for g in poles.geometry.tolist():
                try:
                    d_along.append(float(ref.project(g)))
                except Exception:
                    d_along.append(float("inf"))
            poles2 = poles.copy()
            poles2["__d"] = d_along
            poles2 = poles2.sort_values(["__d", "pole_id"], ascending=[True, True]).reset_index(drop=True)

            G = nx.Graph()
            for pid in poles2["pole_id"].tolist():
                G.add_node(str(pid))
            for a, b in zip(poles2["pole_id"].tolist()[:-1], poles2["pole_id"].tolist()[1:]):
                if a != b:
                    G.add_edge(str(a), str(b), weight=1.0)
            U._log(ctx, f"Stage7: fallback graph built from main_route ordering (nodes={G.number_of_nodes()} edges={G.number_of_edges()}).")

        if G.number_of_nodes() == 0:
            return U._fail(ctx, "Stage7: network graph has zero nodes; cannot assign PME.")

        # Load start points and find root poles
        start_pts = _load_start_points(ctx, epsg)

        pole_ids = poles["pole_id"].tolist()
        pole_pts = [_as_point(g) for g in poles.geometry.tolist()]

        roots: List[str] = []
        if start_pts:
            for sp in start_pts:
                rid = _nearest_pole_id(sp, pole_pts, pole_ids)
                if rid is not None and rid in G:
                    roots.append(str(rid))
        roots = sorted(list(dict.fromkeys(roots)))  # unique, deterministic

        debug_allow_root_fallback = bool((ctx.get("parameters") or {}).get("debug_allow_root_fallback", False))
        if not roots:
            if debug_allow_root_fallback:
                roots = sorted([str(n) for n in G.nodes])[:1]
                U._log(ctx, f"WARNING: Stage7: no start points found; using debug fallback root={roots[0] if roots else '(none)'}")
            else:
                return U._fail(
                    ctx,
                    "Stage7: no valid start-point to pole root mapping was found. "
                    "Refusing to fabricate a fallback root in production mode. "
                    "Set debug_allow_root_fallback=true only for debugging.",
                )
        U._log(ctx, f"Stage7: roots identified (one per start point where possible) = {roots}")

        # Build deterministic spanning forest
        parent, level, root_of = _multi_source_bfs_forest(G, roots)

        # Identify terminals (graph degree == 1) and ptype == term
        term_graph = set([str(n) for n in G.nodes if int(G.degree(n)) == 1])
        term_ptype = set(
            poles.loc[poles["ptype"].astype(str).str.lower() == "term", "pole_id"].astype(str).tolist()
        )
        terminals = term_graph.union(term_ptype)

        # PME assignment
        pme_set = set()

        # Always mark terminal poles
        for pid in terminals:
            if pid in G:
                pme_set.add(pid)

        # Every-N rule along tree (by hop count from nearest root)
        if pme_n > 0:
            for pid in G.nodes:
                pid = str(pid)
                lvl = int(level.get(pid, 10**9))
                if lvl <= 0 or lvl >= 10**9:
                    continue
                if (lvl % pme_n) == 0:
                    pme_set.add(pid)

        # Apply to poles dataframe
        poles["pme"] = poles["pole_id"].astype(str).map(lambda s: 1 if s in pme_set else 0).astype(int)

        # Store helpful debug fields (shp-safe: <=10 chars)
        # pme_root: root pole_id (truncated) that claimed the node (blank if unreached)
        # pme_lvl : hop count (int; large for unreached)
        poles["pme_root"] = poles["pole_id"].astype(str).map(lambda s: str(root_of.get(str(s), ""))[:10])
        poles["pme_lvl"] = poles["pole_id"].astype(str).map(lambda s: int(level.get(str(s), 10**9)) if int(level.get(str(s), 10**9)) < 10**9 else -1).astype(int)

        # Write outputs
        poles_out = U._sanitize_fieldnames(poles)
        U._write_shp(poles_out, poles_path)

        pme_poles = poles_out[poles_out["pme"] == 1].copy()
        U._write_shp(pme_poles, os.path.join(ctx["final_dir"], "pme_poles.shp"))

        # Logging
        U._log(ctx, f"Stage7: PME poles selected = {len(pme_poles)} (spacing rule: every {pme_n} poles; terminals forced).")
        U._log(ctx, f"Stage7: terminal poles forced PME = {len([x for x in terminals if x in G])}")
        if roots:
            # counts per root (deterministic)
            per_root: Dict[str, int] = {r: 0 for r in roots}
            for pid in pme_set:
                r = str(root_of.get(pid, ""))
                if r in per_root:
                    per_root[r] += 1
            U._log(ctx, f"Stage7: PME counts per root = {per_root}")
        U._log(ctx, f"Stage7: PME pole_ids sample: {sorted(list(pme_set))[:15]}")

        # Persist
        ctx["stage7_pme_n"] = int(pme_n)
        ctx["stage7_pme_total"] = int(len(pme_poles))
        ctx["stage7_root_pole_ids"] = list(roots)
        U._write_json(ctx["run_settings_path"], ctx)
        return {**ctx, "status": "OK"}

    except Exception as e:
        tb = traceback.format_exc()
        try:
            U._log(ctx, f"Stage7 EXCEPTION: {type(e).__name__}: {e}")
            U._log(ctx, tb)
        except Exception:
            pass
        return U._fail(ctx, f"{type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", required=True)
    args = ap.parse_args()
    ctx = U._read_json(os.path.abspath(args.run_settings))
    out = run_stage(ctx)
    U._write_json(os.path.abspath(out.get("run_settings_path", args.run_settings)), out)

    if out.get("status") != "OK":
        print("Stage 7 failed:", out.get("error") or "(no error)")
        return 1

    print("Stage 7 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
