# ========================
# stage11_trunk_feeder_tag.py
# ========================


from __future__ import annotations

import argparse
import hashlib
import math
import os
import numbers
from typing import Any, Dict, List, Optional, Set, Tuple

import geopandas as gpd
import networkx as nx
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

import stage01_setup_and_params as U
from gridplanner_core import network_truth as NTRUTH
from gridplanner_core import trunk_deadend_redraw as TDREDRAW
from gridplanner_core import trunk_deadend_review as TDREVIEW
from gridplanner_core import trunk_preview as TPVIEW


# -----------------------------
# Small truthy helper (robust flags)
# -----------------------------

def _truthy(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, numbers.Integral):
        return int(v) != 0
    s = str(v).strip().lower()
    return s in ("1", "true", "t", "yes", "y", "on")


# -----------------------------
# Geometry helpers
# -----------------------------

def _as_point(g: BaseGeometry | None) -> Point:
    if g is None:
        return Point(float("nan"), float("nan"))
    try:
        if g.is_empty:
            return Point(float("nan"), float("nan"))
    except Exception:
        pass
    try:
        if isinstance(g, Point) or str(getattr(g, "geom_type", "")).lower() == "point":
            return Point(float(g.x), float(g.y))
        rp = g.representative_point()
        return Point(float(rp.x), float(rp.y))
    except Exception:
        return Point(float("nan"), float("nan"))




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


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _load_optional_layer(path: str, epsg: int, ctx: Dict[str, Any], label: str) -> Optional[gpd.GeoDataFrame]:
    if not path or not os.path.exists(path):
        return None
    try:
        gdf = gpd.read_file(path)
        return U._reproject_to_epsg(gdf, epsg, ctx, label)
    except Exception:
        return None


# -----------------------------
# Nearest point indexing (Shapely STRtree)
# -----------------------------

def _build_point_index(points: List[Point]):
    """
    Returns (tree, id_to_orig, valid_pts, valid_idx) or (None, {}, [], []).
    """
    valid_idx = [i for i, p in enumerate(points) if _is_finite_point(p)]
    if not valid_idx:
        return None, {}, [], []
    valid_pts = [points[i] for i in valid_idx]
    try:
        from shapely.strtree import STRtree  # Shapely 2
        tree = STRtree(valid_pts)
        id_to_orig = {id(g): orig_i for g, orig_i in zip(valid_pts, valid_idx)}
        return tree, id_to_orig, valid_pts, valid_idx
    except Exception:
        return None, {}, [], []


def _nearest_point_idx(p: Point, idx_pack, all_points: List[Point]) -> Tuple[int, float]:
    """
    Returns (index_in_all_points, distance) or (-1, inf).
    STRtree.nearest may return geometry or integer index into valid points.
    """
    if not _is_finite_point(p) or not all_points:
        return -1, float("inf")

    tree, id_to_orig, _valid_pts, valid_idx = idx_pack

    if tree is not None:
        try:
            ng = tree.nearest(p)

            if isinstance(ng, numbers.Integral):
                vi = int(ng)
                if 0 <= vi < len(valid_idx):
                    oi = int(valid_idx[vi])
                    try:
                        return oi, float(p.distance(all_points[oi]))
                    except Exception:
                        return oi, float("inf")
                return -1, float("inf")

            oi = id_to_orig.get(id(ng))
            if oi is None:
                return -1, float("inf")
            try:
                return int(oi), float(p.distance(all_points[int(oi)]))
            except Exception:
                return int(oi), float("inf")
        except Exception:
            pass

    # brute force fallback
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


# -----------------------------
# Cust_out served detection
# -----------------------------

def _detect_served(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Accept both conventions:
      - served == 1
      - status == "SERVED"
    Returns subset that is served.
    """
    if gdf is None or gdf.empty:
        return gdf.iloc[0:0].copy()

    if "served" in gdf.columns:
        try:
            return gdf[gdf["served"].fillna(0).astype(int) == 1].copy()
        except Exception:
            pass

    if "status" in gdf.columns:
        return gdf[gdf["status"].astype(str).str.strip().str.upper() == "SERVED"].copy()

    return gdf.iloc[0:0].copy()


# -----------------------------
# Roots + furthest pole selection
# -----------------------------

def _get_root_poles_from_ctx_or_stage3(ctx: Dict[str, Any], poles: gpd.GeoDataFrame, epsg: int) -> List[str]:
    """
    Prefer Stage 10 computed roots. Else derive from Stage 3 start points/anchors by nearest pole.

    NOTE: must not rely on U._build_spatial_index / U._nearest_geom.
    """
    roots = ctx.get("stage10_root_pole_ids") or ctx.get("stage10_roots") or ctx.get("stage10_root_poles")
    if isinstance(roots, list) and roots:
        out = [str(x).strip() for x in roots if str(x).strip()]
        out = sorted(list(dict.fromkeys(out)))
        return out

    # fallback: Stage 3 outputs differ by plan mode; try multiple
    cand_paths = [
        os.path.join(ctx.get("inter_dir", ""), "start_anchs.shp"),
        os.path.join(ctx.get("inter_dir", ""), "start_anch.shp"),
        os.path.join(ctx.get("inter_dir", ""), "start_pts.shp"),
        os.path.join(ctx.get("inter_dir", ""), "start_pt.shp"),
    ]
    start_path = ""
    for p in cand_paths:
        if p and os.path.exists(p):
            start_path = p
            break
    if not start_path:
        return []

    start = gpd.read_file(start_path)
    start = U._reproject_to_epsg(start, epsg, ctx, "start_pts_or_anchs")
    start_pts = [_as_point(g) for g in start.geometry.tolist() if g is not None and (not getattr(g, "is_empty", True))]
    start_pts = [p for p in start_pts if _is_finite_point(p)]
    if not start_pts:
        return []

    poles2 = poles.copy()
    if "pole_id" not in poles2.columns:
        poles2["pole_id"] = [f"P{(i+1):06d}" for i in range(len(poles2))]
    poles2["pole_id"] = poles2["pole_id"].astype(str)

    pole_pts = [_as_point(g) for g in poles2.geometry.tolist()]
    idx_pack = _build_point_index(pole_pts)

    roots2: List[str] = []
    for sp in start_pts:
        i, d = _nearest_point_idx(sp, idx_pack, pole_pts)
        if int(i) >= 0 and math.isfinite(float(d)):
            roots2.append(str(poles2["pole_id"].iloc[int(i)]))

    roots2 = sorted(list(dict.fromkeys([r for r in roots2 if r])))
    return roots2

def _pick_furthest_reachable_pole_id(
    ctx: Dict[str, Any],
    cust_out: gpd.GeoDataFrame,
    G: nx.Graph,
    roots: List[str],
) -> Optional[str]:
    """
    Pick the furthest SERVED pole that is actually reachable from at least one root
    in the Stage 11 graph.

    Priority:
      1) Try Stage10's furthest pole if it is reachable in this graph.
      2) Otherwise scan served customers and pick the highest net_m/path_m pole
         that is reachable from a valid root.
    """
    if cust_out is None or cust_out.empty or "pole_id" not in cust_out.columns:
        return None
    if G is None or G.number_of_nodes() == 0:
        return None

    roots = [str(r).strip() for r in (roots or []) if str(r).strip() in G.nodes]
    if not roots:
        return None

    def _reachable(pid: str) -> bool:
        pid = str(pid or "").strip()
        if not pid or pid not in G.nodes:
            return False
        for r in roots:
            try:
                if nx.has_path(G, r, pid):
                    return True
            except Exception:
                continue
        return False

    # 1) First try Stage10 furthest pole if it works here
    stage10_pid = str(ctx.get("stage10_furthest_pole_id") or "").strip()
    if stage10_pid and _reachable(stage10_pid):
        return stage10_pid

    # 2) Otherwise choose furthest reachable served pole from cust_out
    served = _detect_served(cust_out)
    if served.empty:
        return None

    served = served.copy()
    served["pole_id"] = served["pole_id"].astype(str).str.strip()

    if "net_m" in served.columns:
        served["_k"] = served["net_m"].apply(lambda x: _safe_float(x, -1.0))
    elif "path_m" in served.columns:
        served["_k"] = served["path_m"].apply(lambda x: _safe_float(x, -1.0))
    else:
        served["_k"] = 0.0

    served = served.sort_values(["_k", "pole_id"], ascending=[False, True], kind="mergesort")

    for _, row in served.iterrows():
        pid = str(row.get("pole_id") or "").strip()
        if _reachable(pid):
            return pid

    return None

# -----------------------------
# Graph building
# -----------------------------

def _best_reachable_path_from_roots(
    G: nx.Graph,
    roots: List[str],
    cust_out: gpd.GeoDataFrame,
) -> Tuple[List[str], str]:
    """
    Fallback trunk finder.

    If the preferred furthest pole is missing/unreachable, pick the served pole
    that is reachable from any valid root and has the greatest net/path distance.

    Returns:
        (path_nodes, chosen_target_pole_id)

    If no usable path exists, returns ([], "").
    """
    if G is None or G.number_of_edges() == 0:
        return [], ""

    roots = [str(r).strip() for r in (roots or []) if str(r).strip() in G.nodes]
    if not roots:
        return [], ""

    served = _detect_served(cust_out)
    if served is None or served.empty or "pole_id" not in served.columns:
        return [], ""

    served = served.copy()
    served["pole_id"] = served["pole_id"].astype(str).str.strip()
    served = served[served["pole_id"].isin(set(G.nodes))].copy()
    if served.empty:
        return [], ""

    # score by net_m first, else path_m, else 0
    if "net_m" in served.columns:
        served["_score"] = served["net_m"].apply(lambda x: _safe_float(x, -1.0))
    elif "path_m" in served.columns:
        served["_score"] = served["path_m"].apply(lambda x: _safe_float(x, -1.0))
    else:
        served["_score"] = 0.0

    served = served.sort_values(["_score", "pole_id"], ascending=[False, True], kind="mergesort")

    best_path: List[str] = []
    best_target = ""
    best_score = -1.0

    for r in roots:
        for row in served.itertuples(index=False):
            pid = str(getattr(row, "pole_id", "") or "").strip()
            if not pid or pid == r:
                continue
            try:
                path = nx.shortest_path(G, r, pid, weight="weight")
            except Exception:
                continue
            if len(path) >= 2:
                score = _safe_float(getattr(row, "_score", 0.0), 0.0)
                if score > best_score:
                    best_score = score
                    best_path = [str(x) for x in path]
                    best_target = pid
                    # because served is sorted highest-first, first hit from a root is good enough
                    break
        if best_path:
            break

    return best_path, best_target

def _build_graph_and_edge_map(
    ctx: Dict[str, Any],
    net: gpd.GeoDataFrame,
    poles: gpd.GeoDataFrame,
) -> Tuple[nx.Graph, List[Dict[str, Any]]]:
    """
    Build an undirected weighted graph from net lines.

    Preferred: use explicit endpoint id columns:
        - from_id / to_id (Stage6 legacy)
        - a_pid / b_pid   (Stage5 V3)
        - a_id  / b_id    (other builds)
    Fallback: snap line endpoints to nearest poles using STRtree.

    Returns:
      - G (nodes pole_id, edges weight=min(length))
      - rows_meta: list with per-row endpoint ids + length (for tagging)
    """
    G = nx.Graph()

    poles2 = poles.copy()
    if "pole_id" not in poles2.columns:
        poles2["pole_id"] = [f"P{(i+1):06d}" for i in range(len(poles2))]
    poles2["pole_id"] = poles2["pole_id"].astype(str)

    pole_ids = poles2["pole_id"].tolist()
    pole_pts = [_as_point(g) for g in poles2.geometry.tolist()]
    idx_pack = _build_point_index(pole_pts)

    # Add all pole nodes for stability
    for pid in pole_ids:
        G.add_node(str(pid))

    # Choose best endpoint field pair (if any)
    endpoint_pairs = [
        ("from_id", "to_id"),
        ("a_pid", "b_pid"),
        ("a_id", "b_id"),
    ]
    ep_a = ep_b = ""
    for a, b in endpoint_pairs:
        if a in net.columns and b in net.columns:
            ep_a, ep_b = a, b
            break
    has_endpoints = bool(ep_a and ep_b)

    rows_meta: List[Dict[str, Any]] = []

    for row_i, r in enumerate(net.itertuples(index=False)):
        geom = getattr(r, "geometry", None)
        if geom is None or getattr(geom, "is_empty", True):
            continue

        gtype = str(getattr(geom, "geom_type", "")).lower()
        if not (gtype.startswith("line") or gtype.startswith("multiline")):
            continue

        try:
            w = float(geom.length)
        except Exception:
            continue
        if not math.isfinite(w) or w <= 0:
            continue

        a_id = ""
        b_id = ""

        if has_endpoints:
            a_id = str(getattr(r, ep_a, "") or "").strip()
            b_id = str(getattr(r, ep_b, "") or "").strip()

        # fallback if missing/blank
        if (not a_id) or (not b_id):
            try:
                a = Point(geom.coords[0])
                b = Point(geom.coords[-1])
            except Exception:
                continue

            ia, _da = _nearest_point_idx(_as_point(a), idx_pack, pole_pts)
            ib, _db = _nearest_point_idx(_as_point(b), idx_pack, pole_pts)
            if int(ia) >= 0:
                a_id = str(pole_ids[int(ia)]).strip()
            if int(ib) >= 0:
                b_id = str(pole_ids[int(ib)]).strip()

        if not a_id or not b_id or a_id == b_id:
            continue

        if G.has_edge(a_id, b_id):
            old = float(G[a_id][b_id].get("weight", float("inf")))
            if w < old:
                G[a_id][b_id]["weight"] = w
        else:
            G.add_edge(a_id, b_id, weight=w)

        rows_meta.append(
            {
                "row_i": int(row_i),
                "a": a_id,
                "b": b_id,
                "ekey": tuple(sorted([a_id, b_id])),
                "len_m": float(w),
            }
        )

    return G, rows_meta


# -----------------------------
# Trunk mutation planning + approval
# -----------------------------

def _edge_key(a: str, b: str) -> Tuple[str, str]:
    aa = str(a or "").strip()
    bb = str(b or "").strip()
    return tuple(sorted([aa, bb]))


def _edge_label(e: Tuple[str, str]) -> str:
    return f"{str(e[0])}<->{str(e[1])}"


_DEADEND_PRIMARY_ACTIONS = {"KEEP_CURRENT", "DELETE_AND_KEEP_FEEDER", "TRY_REDRAW_USING_TRUNK"}
_DEADEND_REDRAW_ACTIONS = {"APPLY_REDRAW", "DELETE_INSTEAD", "REVERT_TO_CURRENT"}


def _deadend_candidate_keys(review: Dict[str, Any]) -> List[str]:
    return [str(x).strip() for x in (review.get("candidate_keys") or []) if str(x).strip()]


def _deadend_primary_actions_payload(review: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    candidate_keys = _deadend_candidate_keys(review)
    return {
        "run_id": str(ctx.get("run_id", "") or "").strip(),
        "candidate_sig": str(review.get("signature", "") or "").strip(),
        "candidate_count": int(review.get("candidate_count", len(candidate_keys)) or len(candidate_keys)),
        "candidate_keys": candidate_keys,
    }


def _deadend_redraw_actions_payload(
    review: Dict[str, Any],
    redraw_review: Dict[str, Any],
    redraw_candidates: List[Dict[str, Any]],
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "run_id": str(ctx.get("run_id", "") or "").strip(),
        "candidate_sig": str(review.get("signature", "") or "").strip(),
        "candidate_keys": _deadend_candidate_keys(review),
        "redraw_candidate_ids": sorted(
            [
                str(c.get("candidate_id", "") or "").strip()
                for c in redraw_candidates
                if str(c.get("candidate_id", "") or "").strip()
            ]
        ),
        "proposal_sig": str(redraw_review.get("signature", "") or "").strip(),
        "proposal_keys": sorted(
            [str(x).strip() for x in (redraw_review.get("proposal_keys") or []) if str(x).strip()]
        ),
    }


def _validated_deadend_primary_actions(ctx: Dict[str, Any], review: Dict[str, Any]) -> Optional[Dict[str, str]]:
    actions = ctx.get("stage11_deadend_primary_actions")
    meta = ctx.get("stage11_deadend_primary_actions_meta")
    if not isinstance(actions, dict) or not isinstance(meta, dict):
        return None
    sig_expected = str(review.get("signature", "") or "").strip()
    sig_seen = str(meta.get("candidate_sig", "") or "").strip()
    keys_expected = sorted(_deadend_candidate_keys(review))
    keys_seen = sorted([str(x).strip() for x in (meta.get("candidate_keys") or []) if str(x).strip()])
    if not sig_expected or sig_seen != sig_expected or keys_seen != keys_expected:
        return None
    out: Dict[str, str] = {}
    for key in keys_expected:
        action = str(actions.get(key, "") or "").strip().upper()
        if action not in _DEADEND_PRIMARY_ACTIONS:
            return None
        out[key] = action
    return out


def _validated_deadend_redraw_actions(
    ctx: Dict[str, Any],
    review: Dict[str, Any],
    redraw_review: Dict[str, Any],
    redraw_candidates: List[Dict[str, Any]],
) -> Optional[Dict[str, str]]:
    actions = ctx.get("stage11_deadend_redraw_decisions")
    meta = ctx.get("stage11_deadend_redraw_decisions_meta")
    if not isinstance(actions, dict) or not isinstance(meta, dict):
        return None
    review_sig_expected = str(review.get("signature", "") or "").strip()
    review_sig_seen = str(meta.get("candidate_sig", "") or "").strip()
    redraw_sig_expected = str(redraw_review.get("signature", "") or "").strip()
    redraw_sig_seen = str(meta.get("proposal_sig", "") or "").strip()
    candidate_keys_expected = sorted(_deadend_candidate_keys(review))
    candidate_keys_seen = sorted([str(x).strip() for x in (meta.get("candidate_keys") or []) if str(x).strip()])
    redraw_ids_expected = sorted(
        [
            str(c.get("candidate_id", "") or "").strip()
            for c in redraw_candidates
            if str(c.get("candidate_id", "") or "").strip()
        ]
    )
    redraw_ids_seen = sorted([str(x).strip() for x in (meta.get("redraw_candidate_ids") or []) if str(x).strip()])
    proposal_keys_expected = sorted(
        [str(x).strip() for x in (redraw_review.get("proposal_keys") or []) if str(x).strip()]
    )
    proposal_keys_seen = sorted([str(x).strip() for x in (meta.get("proposal_keys") or []) if str(x).strip()])
    if (
        not review_sig_expected
        or review_sig_seen != review_sig_expected
        or candidate_keys_seen != candidate_keys_expected
        or redraw_ids_seen != redraw_ids_expected
        or redraw_sig_seen != redraw_sig_expected
        or proposal_keys_seen != proposal_keys_expected
    ):
        return None
    proposal_by_candidate = {
        str(p.get("candidate_id", "") or "").strip(): str(p.get("proposal_id", "") or "").strip()
        for p in (redraw_review.get("proposals") or [])
        if isinstance(p, dict)
    }
    out: Dict[str, str] = {}
    for candidate_id in redraw_ids_expected:
        action = str(actions.get(candidate_id, "") or "").strip().upper()
        if action not in _DEADEND_REDRAW_ACTIONS:
            return None
        if action == "APPLY_REDRAW" and not proposal_by_candidate.get(candidate_id):
            return None
        out[candidate_id] = action
    return out


def _validated_deadend_actions(ctx: Dict[str, Any], review: Dict[str, Any]) -> Optional[Dict[str, str]]:
    actions = ctx.get("stage11_deadend_actions")
    meta = ctx.get("stage11_deadend_actions_meta")
    if not isinstance(actions, dict) or not isinstance(meta, dict):
        return None
    sig_expected = str(review.get("signature", "") or "").strip()
    sig_seen = str(meta.get("candidate_sig", "") or "").strip()
    keys_expected = sorted(_deadend_candidate_keys(review))
    keys_seen = sorted([str(x).strip() for x in (meta.get("candidate_keys") or []) if str(x).strip()])
    if not sig_expected or sig_seen != sig_expected or keys_seen != keys_expected:
        return None
    out: Dict[str, str] = {}
    for key in keys_expected:
        action = str(actions.get(key, "") or "").strip().upper()
        if action == "DELETE":
            out[key] = "DELETE_AND_KEEP_FEEDER"
        elif action == "KEEP":
            out[key] = "KEEP_CURRENT"
        else:
            return None
    return out


def _clear_deadend_review_ctx(ctx: Dict[str, Any]) -> None:
    for key in (
        "stage11_deadend_review_pending",
        "stage11_deadend_redraw_review_pending",
        "stage11_deadend_actions",
        "stage11_deadend_actions_meta",
        "stage11_deadend_primary_actions",
        "stage11_deadend_primary_actions_meta",
        "stage11_deadend_redraw_decisions",
        "stage11_deadend_redraw_decisions_meta",
        "stage11_deadend_redraw_proposal_sig",
        "stage11_deadend_redraw_proposal_ids",
        "stage11_deadend_redraw_candidate_ids",
    ):
        ctx.pop(key, None)


def _reset_deadend_metrics(ctx: Dict[str, Any]) -> None:
    ctx["stage11_deadend_segments_removed"] = 0
    ctx["stage11_deadend_removed_poles"] = 0
    ctx["stage11_deadend_removed_trunk_m"] = 0.0
    ctx["stage11_deadend_removed_candidate_ids"] = []
    ctx["stage11_deadend_redraw_segments_applied"] = 0
    ctx["stage11_deadend_redraw_new_poles"] = 0
    ctx["stage11_deadend_redraw_feeder_delta_m"] = 0.0
    ctx["stage11_deadend_redraw_proposal_ids_applied"] = []
    ctx["stage11_deadend_resolution_mode"] = "NONE"


def _resolution_mode_from_actions(final_actions: Dict[str, str]) -> str:
    vals = {str(v).strip().upper() for v in final_actions.values() if str(v).strip()}
    if not vals:
        return "NONE"
    if vals <= {"KEEP_CURRENT", "REVERT_TO_CURRENT"}:
        return "KEEP_ONLY"
    if vals <= {"DELETE_AND_KEEP_FEEDER", "DELETE_INSTEAD"}:
        return "DELETE_ONLY"
    if vals <= {"APPLY_REDRAW"}:
        return "REDRAW_ONLY"
    return "MIXED"


def _write_deadend_review_report(
    ctx: Dict[str, Any],
    review: Dict[str, Any],
    *,
    primary_actions: Optional[Dict[str, str]] = None,
    redraw_review: Optional[Dict[str, Any]] = None,
    redraw_decisions: Optional[Dict[str, str]] = None,
    final_actions: Optional[Dict[str, str]] = None,
    removed_stats: Optional[Dict[str, Any]] = None,
    redraw_stats: Optional[Dict[str, Any]] = None,
) -> None:
    final_dir = str(ctx.get("final_dir") or "").strip()
    if not final_dir:
        return
    report_path = os.path.join(final_dir, "trunk_deadend_review.json")
    redraw_review = dict(redraw_review or {})
    report = {
        "candidate_count": int(review.get("candidate_count", 0) or 0),
        "candidate_keys": list(review.get("candidate_keys") or []),
        "candidate_signature": str(review.get("signature", "") or "").strip(),
        "roots": list(review.get("roots") or []),
        "candidates": list(review.get("candidates") or []),
        "primary_actions": dict(primary_actions or {}),
        "redraw_review": {
            "proposal_count": int(len(redraw_review.get("proposals") or [])),
            "proposal_keys": list(redraw_review.get("proposal_keys") or []),
            "proposal_signature": str(redraw_review.get("signature", "") or "").strip(),
            "candidate_results": list(redraw_review.get("candidate_results") or []),
            "proposals": list(redraw_review.get("proposals") or []),
        },
        "redraw_decisions": dict(redraw_decisions or {}),
        "final_actions": dict(final_actions or {}),
        "removed_stats": dict(removed_stats or {}),
        "redraw_stats": dict(redraw_stats or {}),
        "resolution_mode": str(ctx.get("stage11_deadend_resolution_mode", "") or "").strip(),
    }
    try:
        U._write_json(report_path, report)
        ctx["stage11_deadend_review_json"] = report_path
    except Exception as exc:
        U._log(ctx, f"Stage11: WARNING: could not write trunk_deadend_review.json ({exc})")


def _maybe_apply_trunk_deadend_review(
    *,
    ctx: Dict[str, Any],
    net: gpd.GeoDataFrame,
    poles: gpd.GeoDataFrame,
    cust_out: gpd.GeoDataFrame,
    svc: Optional[gpd.GeoDataFrame],
    epsg: int,
) -> Dict[str, Any]:
    review = TDREVIEW.find_dead_end_candidates(
        poles=poles,
        net=net,
        cust_out=cust_out,
        ctx=ctx,
        svc=svc,
        service_tol_m=1e-6,
    )
    candidates = list(review.get("candidates") or [])
    candidate_ids = [
        str(c.get("candidate_id", "") or "").strip()
        for c in candidates
        if str(c.get("candidate_id", "") or "").strip()
    ]
    ctx["stage11_deadend_candidate_count"] = int(review.get("candidate_count", len(candidates)) or len(candidates))
    ctx["stage11_deadend_candidate_sig"] = str(review.get("signature", "") or "").strip()
    ctx["stage11_deadend_candidate_ids"] = candidate_ids
    if not candidates:
        _reset_deadend_metrics(ctx)
        _clear_deadend_review_ctx(ctx)
        _write_deadend_review_report(ctx, review)
        return {"status": "OK", "net": net, "poles": poles, "mutated": False}

    primary_actions = _validated_deadend_primary_actions(ctx, review)
    if primary_actions is None:
        primary_actions = _validated_deadend_actions(ctx, review)
    if primary_actions is None:
        if _truthy(ctx.get("non_interactive")):
            primary_actions = {candidate_id: "DELETE_AND_KEEP_FEEDER" for candidate_id in candidate_ids}
            U._log(
                ctx,
                f"Stage11: non_interactive mode detected {len(candidates)} unused trunk dead-end segment(s); defaulting all actions to DELETE_AND_KEEP_FEEDER.",
            )
        else:
            req_id = str(review.get("signature", "") or "").strip()[:12] or "TRUNKDEADEND"
            payload = {
                "request_id": req_id,
                "candidates": candidates,
                "actions_meta": _deadend_primary_actions_payload(review, ctx),
                "decision_stage": "PRIMARY",
            }
            try:
                preview_payload = TPVIEW.write_trunk_deadend_review_preview(
                    ctx,
                    net,
                    request_id=req_id,
                    stage_label="Stage 11",
                    candidates=candidates,
                    poles=poles,
                )
                if isinstance(preview_payload, dict) and preview_payload:
                    payload.update(preview_payload)
            except Exception as exc:
                U._log(ctx, f"Stage11: dead-end preview generation skipped: {exc}")
            ctx["stage11_deadend_review_pending"] = payload
            _write_deadend_review_report(ctx, review)
            total_trunk_saved = float(sum(float(c.get("trunk_cable_saved_m", 0.0) or 0.0) for c in candidates))
            message = (
                f"We found {len(candidates)} terminal trunk segment(s) with no customers attached anywhere on the segment. "
                f"Choose whether to keep each dead-end, delete it and keep the current feeder takeoff, "
                f"or try reusing the trunk first. Deleting every candidate would save about {total_trunk_saved:.1f} m of trunk cable."
            )
            return {
                "status": "NEED_USER_INPUT",
                "kind": "TRUNK_DEADEND_DECISION",
                "payload": payload,
                "message": message,
            }

    redraw_candidates = [
        c for c in candidates if primary_actions.get(str(c.get("candidate_id", "") or "").strip()) == "TRY_REDRAW_USING_TRUNK"
    ]
    redraw_review: Dict[str, Any] = {"proposals": [], "signature": "", "proposal_keys": [], "candidate_results": []}
    redraw_decisions: Dict[str, str] = {}
    if redraw_candidates:
        redraw_review = TDREDRAW.propose_redraws(
            poles=poles,
            net=net,
            cust_out=cust_out,
            ctx=ctx,
            candidates=redraw_candidates,
        )
        ctx["stage11_deadend_redraw_proposal_sig"] = str(redraw_review.get("signature", "") or "").strip()
        ctx["stage11_deadend_redraw_proposal_ids"] = list(redraw_review.get("proposal_keys") or [])
        ctx["stage11_deadend_redraw_candidate_ids"] = [
            str(c.get("candidate_id", "") or "").strip()
            for c in redraw_candidates
            if str(c.get("candidate_id", "") or "").strip()
        ]
        redraw_actions = _validated_deadend_redraw_actions(ctx, review, redraw_review, redraw_candidates)
        if redraw_actions is None:
            if _truthy(ctx.get("non_interactive")):
                redraw_decisions = {
                    str(c.get("candidate_id", "") or "").strip(): "REVERT_TO_CURRENT"
                    for c in redraw_candidates
                    if str(c.get("candidate_id", "") or "").strip()
                }
                U._log(
                    ctx,
                    "Stage11: non_interactive mode cannot confirm trunk-reuse redraws; defaulting redraw candidates to REVERT_TO_CURRENT.",
                )
            else:
                req_id = str(review.get("signature", "") or "").strip()[:12] or "TRUNKREDRAW"
                payload = {
                    "request_id": req_id,
                    "candidates": redraw_candidates,
                    "proposals": list(redraw_review.get("proposals") or []),
                    "candidate_results": list(redraw_review.get("candidate_results") or []),
                    "actions_meta": _deadend_redraw_actions_payload(review, redraw_review, redraw_candidates, ctx),
                    "decision_stage": "REDRAW_REVIEW",
                }
                try:
                    preview_payload = TPVIEW.write_trunk_deadend_redraw_preview(
                        ctx,
                        net,
                        request_id=req_id,
                        stage_label="Stage 11",
                        candidates=redraw_candidates,
                        proposals=payload["proposals"],
                        candidate_results=payload["candidate_results"],
                    )
                    if isinstance(preview_payload, dict) and preview_payload:
                        payload.update(preview_payload)
                except Exception as exc:
                    U._log(ctx, f"Stage11: trunk reuse redraw preview generation skipped: {exc}")
                ctx["stage11_deadend_redraw_review_pending"] = payload
                feasible_count = int(len(redraw_review.get("proposals") or []))
                _write_deadend_review_report(
                    ctx,
                    review,
                    primary_actions=primary_actions,
                    redraw_review=redraw_review,
                )
                message = (
                    f"We prepared {feasible_count} trunk-reuse redraw proposal(s) for the dead-end segments you marked for reuse. "
                    "Review the proposed feeder bypasses before committing: apply the redraw, delete the dead-end instead, or revert to the current layout."
                )
                return {
                    "status": "NEED_USER_INPUT",
                    "kind": "TRUNK_DEADEND_REDRAW_REVIEW",
                    "payload": payload,
                    "message": message,
                }
        else:
            redraw_decisions = redraw_actions

    proposal_by_candidate = {
        str(p.get("candidate_id", "") or "").strip(): dict(p)
        for p in (redraw_review.get("proposals") or [])
        if isinstance(p, dict) and str(p.get("candidate_id", "") or "").strip()
    }
    selected_proposal_ids: Set[str] = set()
    delete_actions: Dict[str, str] = {}
    final_actions: Dict[str, str] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id", "") or "").strip()
        if not candidate_id:
            continue
        primary_action = str(primary_actions.get(candidate_id, "KEEP_CURRENT") or "KEEP_CURRENT").strip().upper()
        if primary_action == "DELETE_AND_KEEP_FEEDER":
            delete_actions[candidate_id] = "DELETE"
            final_actions[candidate_id] = "DELETE_AND_KEEP_FEEDER"
            continue
        if primary_action == "TRY_REDRAW_USING_TRUNK":
            redraw_action = str(redraw_decisions.get(candidate_id, "REVERT_TO_CURRENT") or "REVERT_TO_CURRENT").strip().upper()
            if redraw_action == "APPLY_REDRAW":
                proposal = proposal_by_candidate.get(candidate_id)
                proposal_id = str(proposal.get("proposal_id", "") or "").strip() if proposal else ""
                if proposal_id:
                    selected_proposal_ids.add(proposal_id)
                    final_actions[candidate_id] = "APPLY_REDRAW"
                    continue
                redraw_action = "REVERT_TO_CURRENT"
            if redraw_action == "DELETE_INSTEAD":
                delete_actions[candidate_id] = "DELETE"
                final_actions[candidate_id] = "DELETE_INSTEAD"
            else:
                final_actions[candidate_id] = "REVERT_TO_CURRENT"
            continue
        final_actions[candidate_id] = "KEEP_CURRENT"

    poles_work = poles.copy()
    net_work = net.copy()
    redraw_stats: Dict[str, Any] = {
        "proposal_ids": [],
        "proposal_count": 0,
        "new_poles_added": 0,
        "feeder_added_m": 0.0,
        "feeder_removed_m": 0.0,
        "feeder_delta_m": 0.0,
    }
    if selected_proposal_ids:
        poles_work, net_work, redraw_stats = TDREDRAW.apply_redraw_proposals(
            poles=poles_work,
            net=net_work,
            proposals=list(redraw_review.get("proposals") or []),
            selected_proposal_ids=selected_proposal_ids,
        )

    removed_stats: Dict[str, Any] = {
        "candidate_count": 0,
        "candidate_ids": [],
        "pole_count": 0,
        "trunk_cable_saved_m": 0.0,
    }
    if delete_actions:
        delete_action_map = {candidate_id: ("DELETE" if candidate_id in delete_actions else "KEEP") for candidate_id in candidate_ids}
        layers, removed_stats = TDREVIEW.apply_dead_end_actions(
            poles=poles_work,
            net=net_work,
            candidates=candidates,
            actions=delete_action_map,
        )
        poles_work = layers["poles"]
        net_work = layers["net"]

        for shp_names, key, out_name in (
            (("pme_poles.shp",), "pme_poles", "pme_poles.shp"),
            (("stays_points.shp", "supports_points.shp", "supports_pts.shp"), "supports_pts", "stays_points.shp"),
            (("stays_lines.shp", "supports_lines.shp", "supports_lns.shp"), "supports_lns", "stays_lines.shp"),
        ):
            path = ""
            for shp_name in shp_names:
                candidate = os.path.join(ctx.get("final_dir", ""), shp_name)
                if os.path.exists(candidate):
                    path = candidate
                    break
            if not path:
                path = os.path.join(ctx.get("final_dir", ""), shp_names[0])
            layer = _load_optional_layer(path, epsg, ctx, os.path.basename(path))
            if layer is None:
                continue
            layer_out = TDREVIEW.apply_dead_end_actions(
                poles=poles,
                net=net,
                candidates=candidates,
                actions=delete_action_map,
                **{key: layer},
            )[0].get(key)
            if layer_out is not None:
                U._write_shp(U._sanitize_fieldnames(layer_out), os.path.join(ctx.get("final_dir", ""), out_name))

    mutated = bool(int(removed_stats.get("candidate_count", 0) or 0) > 0 or int(redraw_stats.get("proposal_count", 0) or 0) > 0)
    _reset_deadend_metrics(ctx)
    ctx["stage11_deadend_segments_removed"] = int(removed_stats.get("candidate_count", 0) or 0)
    ctx["stage11_deadend_removed_poles"] = int(removed_stats.get("pole_count", 0) or 0)
    ctx["stage11_deadend_removed_trunk_m"] = float(removed_stats.get("trunk_cable_saved_m", 0.0) or 0.0)
    ctx["stage11_deadend_removed_candidate_ids"] = list(removed_stats.get("candidate_ids") or [])
    ctx["stage11_deadend_redraw_segments_applied"] = int(redraw_stats.get("proposal_count", 0) or 0)
    ctx["stage11_deadend_redraw_new_poles"] = int(redraw_stats.get("new_poles_added", 0) or 0)
    ctx["stage11_deadend_redraw_feeder_delta_m"] = float(redraw_stats.get("feeder_delta_m", 0.0) or 0.0)
    ctx["stage11_deadend_redraw_proposal_ids_applied"] = list(redraw_stats.get("proposal_ids") or [])
    ctx["stage11_deadend_resolution_mode"] = _resolution_mode_from_actions(final_actions)

    if mutated:
        poles_path = os.path.join(ctx.get("final_dir", ""), "poles_all.shp")
        if poles_path:
            try:
                poles_work, cust_poly_report = U.enforce_poles_outside_customer_polygons(poles_work, ctx, epsg)
                if int(cust_poly_report.get("moved_count", 0) or 0) > 0:
                    U._log(
                        ctx,
                        "Stage11: moved "
                        f"{int(cust_poly_report['moved_count'])} pole(s) outside customer polygon footprint(s) "
                        f"(source={cust_poly_report.get('source_path', '')}).",
                    )
            except Exception as exc:
                U._log(ctx, f"Stage11: WARNING: customer polygon pole guard skipped ({exc})")
            U._write_shp(U._sanitize_fieldnames(poles_work), poles_path)
            ctx["poles_shp"] = poles_path
        if int(redraw_stats.get("proposal_count", 0) or 0) > 0:
            U._log(
                ctx,
                "Stage11: applied trunk reuse redraw(s) "
                f"(segments={ctx['stage11_deadend_redraw_segments_applied']}, new_poles={ctx['stage11_deadend_redraw_new_poles']}, "
                f"feeder_delta_m={ctx['stage11_deadend_redraw_feeder_delta_m']:.1f}).",
            )
        if int(removed_stats.get("candidate_count", 0) or 0) > 0:
            U._log(
                ctx,
                "Stage11: removed unused trunk dead-end segment(s) "
                f"(segments={ctx['stage11_deadend_segments_removed']}, poles={ctx['stage11_deadend_removed_poles']}, "
                f"trunk_saved_m={ctx['stage11_deadend_removed_trunk_m']:.1f}).",
            )
    else:
        U._log(ctx, "Stage11: unused trunk dead-end review complete; current layout was retained.")

    _clear_deadend_review_ctx(ctx)
    _write_deadend_review_report(
        ctx,
        review,
        primary_actions=primary_actions,
        redraw_review=redraw_review,
        redraw_decisions=redraw_decisions,
        final_actions=final_actions,
        removed_stats=removed_stats,
        redraw_stats=redraw_stats,
    )
    return {
        "status": "OK",
        "net": net_work,
        "poles": poles_work,
        "mutated": mutated,
    }


def _row_is_trunk(r: Any) -> int:
    kind = str(getattr(r, "ln_kind", "") or "").strip().upper()
    raw_is_trunk = getattr(r, "is_trunk", 0)
    try:
        is_trunk_num = int(float(raw_is_trunk))
    except Exception:
        is_trunk_num = 0
    return 1 if kind == "TRUNK" or is_trunk_num == 1 else 0


def _extract_trunk_edge_set(net: gpd.GeoDataFrame, rows_meta: List[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    by_row: Dict[int, Tuple[str, str]] = {}
    for m in rows_meta:
        by_row[int(m.get("row_i", -1))] = tuple(m.get("ekey", ("", "")))

    out: Set[Tuple[str, str]] = set()
    for row_i, r in enumerate(net.itertuples(index=False)):
        if _row_is_trunk(r) != 1:
            continue
        e = by_row.get(int(row_i))
        if not e or not e[0] or not e[1]:
            continue
        out.add(tuple(sorted([str(e[0]), str(e[1])])))
    return out


def _edge_weights_from_rows(rows_meta: List[Dict[str, Any]]) -> Dict[Tuple[str, str], float]:
    w: Dict[Tuple[str, str], float] = {}
    for m in rows_meta:
        ek = tuple(m.get("ekey", ("", "")))
        if not ek or not ek[0] or not ek[1]:
            continue
        cur = float(m.get("len_m", 0.0) or 0.0)
        old = w.get(ek)
        if old is None or cur < old:
            w[ek] = cur
    return w


def _plan_trunk_gap_closures(
    G: nx.Graph,
    trunk_edges_in: Set[Tuple[str, str]],
) -> Tuple[Set[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Return:
      - trunk edge set after adding minimum bridge paths to connect disconnected
        trunk components.
      - list of added edge keys.
    """
    trunk_edges = set(trunk_edges_in)
    added_edges: List[Tuple[str, str]] = []

    if G.number_of_edges() <= 0 or not trunk_edges:
        return trunk_edges, added_edges

    max_steps = max(1, min(2000, G.number_of_edges() + 5))
    for _ in range(max_steps):
        TG = nx.Graph()
        TG.add_nodes_from(G.nodes())
        for a, b in trunk_edges:
            if G.has_edge(a, b):
                TG.add_edge(a, b, weight=float(G[a][b].get("weight", 1.0)))
        comps = [set(c) for c in nx.connected_components(TG) if c]
        if len(comps) <= 1:
            break

        best: Optional[Tuple[float, List[str], int, int]] = None
        for i in range(len(comps)):
            srcs = list(comps[i])
            if not srcs:
                continue
            try:
                dist, paths = nx.multi_source_dijkstra(G, srcs, weight="weight")
            except Exception:
                continue
            for j in range(i + 1, len(comps)):
                tgt_nodes = comps[j]
                cand_dist = float("inf")
                cand_path: List[str] = []
                for t in tgt_nodes:
                    d = float(dist.get(t, float("inf")))
                    if d < cand_dist:
                        p = paths.get(t) or []
                        if isinstance(p, list) and len(p) >= 2:
                            cand_dist = d
                            cand_path = [str(x) for x in p]
                if cand_path:
                    score = (float(cand_dist), cand_path, i, j)
                    if best is None or score[0] < best[0]:
                        best = score

        if best is None:
            break

        _, path_nodes, _, _ = best
        changed = False
        for a, b in zip(path_nodes[:-1], path_nodes[1:]):
            ek = _edge_key(a, b)
            if ek not in trunk_edges:
                trunk_edges.add(ek)
                added_edges.append(ek)
                changed = True
        if not changed:
            break

    return trunk_edges, added_edges


def _plan_trunk_loop_breaks(
    trunk_edges_in: Set[Tuple[str, str]],
    edge_weight_by_key: Dict[Tuple[str, str], float],
) -> Tuple[Set[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Break trunk-only loops by removing a deterministic longest edge per cycle.
    """
    trunk_edges = set(trunk_edges_in)
    removed_edges: List[Tuple[str, str]] = []
    if not trunk_edges:
        return trunk_edges, removed_edges

    TG = nx.Graph()
    for a, b in trunk_edges:
        TG.add_edge(a, b, weight=float(edge_weight_by_key.get((a, b), 0.0)))

    while True:
        cycles = nx.cycle_basis(TG)
        if not cycles:
            break
        cyc = cycles[0]
        cyc_edges: List[Tuple[str, str]] = []
        for i in range(len(cyc)):
            a = str(cyc[i])
            b = str(cyc[(i + 1) % len(cyc)])
            cyc_edges.append(_edge_key(a, b))

        def _drop_rank(e: Tuple[str, str]) -> Tuple[float, str, str]:
            return (float(edge_weight_by_key.get(e, 0.0)), str(e[0]), str(e[1]))

        drop = sorted(cyc_edges, key=_drop_rank, reverse=True)[0]
        if TG.has_edge(drop[0], drop[1]):
            TG.remove_edge(drop[0], drop[1])
        if drop in trunk_edges:
            trunk_edges.remove(drop)
            removed_edges.append(drop)

    return trunk_edges, removed_edges


def _trunk_mutation_request_id(
    stage_tag: str,
    add_edges: List[Tuple[str, str]],
    remove_edges: List[Tuple[str, str]],
) -> str:
    raw = "|".join(
        [
            str(stage_tag or "").strip().upper(),
            ",".join(sorted([_edge_label(e) for e in add_edges])),
            ",".join(sorted([_edge_label(e) for e in remove_edges])),
        ]
    )
    sig = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"TRUNKMUT-{sig}"


def _is_approved(ctx: Dict[str, Any], request_id: str) -> bool:
    approvals = ctx.get("trunk_mutation_approvals", {})
    if not isinstance(approvals, dict):
        return False
    rec = approvals.get(request_id, {})
    if isinstance(rec, dict):
        return _truthy(rec.get("approved"))
    return _truthy(rec)


def _build_trunk_need_payload(
    stage_tag: str,
    request_id: str,
    add_edges: List[Tuple[str, str]],
    remove_edges: List[Tuple[str, str]],
) -> Dict[str, Any]:
    sample_n = 12
    return {
        "request_id": str(request_id),
        "stage": str(stage_tag),
        "add_count": int(len(add_edges)),
        "remove_count": int(len(remove_edges)),
        "add_edges_sample": [_edge_label(e) for e in add_edges[:sample_n]],
        "remove_edges_sample": [_edge_label(e) for e in remove_edges[:sample_n]],
    }


# -----------------------------
# Stage runner
# -----------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; Stage 13 must provide EPSG.")

        if not ctx.get("run_settings_path"):
            if ctx.get("run_dir"):
                ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        # ============================================================
        # Network source priority (authoritative first):
        # 1) explicit ctx net_lns_shp / net_lns_path
        # 2) final_dir/net_lns.shp   (may already include Stage9 edits)
        # 3) inter_dir/net_work.shp  (Stage6)
        # 4) inter_dir/net_lns_work.shp (Stage5 fallback)
        #
        # This prevents Stage11 from accidentally discarding Stage9
        # topology edits (for example service-pole connectors).
        # ============================================================
        inter_dir = ctx.get("inter_dir", "")
        final_dir = ctx.get("final_dir", "")
        net_candidates: List[str] = []

        for k in ("net_lns_shp", "net_lns_path"):
            p = str(ctx.get(k) or "").strip()
            if p:
                net_candidates.append(p)

        if final_dir:
            net_candidates.append(os.path.join(final_dir, "net_lns.shp"))
        if inter_dir:
            net_candidates.append(os.path.join(inter_dir, "net_work.shp"))
            net_candidates.append(os.path.join(inter_dir, "net_lns_work.shp"))

        net_path = ""
        for p in net_candidates:
            if p and os.path.exists(p):
                net_path = p
                break

        poles_path = os.path.join(ctx.get("final_dir", ""), "poles_all.shp")
        cust_out_path = os.path.join(ctx.get("final_dir", ""), "cust_out.shp")

        if not net_path or not os.path.exists(net_path):
            return U._fail(ctx, f"Missing network lines source for Stage11. Checked: {net_candidates}")
        if not os.path.exists(poles_path):
            return U._fail(ctx, f"Missing poles_all.shp at {poles_path}.")
        if not os.path.exists(cust_out_path):
            return U._fail(ctx, f"Missing cust_out.shp (Stage 9) at {cust_out_path}.")

        mode = "PROGRAM"
        ctx["trunk_tag_mode"] = "PROGRAM"

        net = gpd.read_file(net_path)
        net = U._reproject_to_epsg(net, epsg, ctx, "net_work_or_net_lns_work")
        if net.empty:
            return U._fail(ctx, f"{os.path.basename(net_path)} is empty.")

        # Filter to line geometries only (robustness; no spec change)
        try:
            gtypes = net.geom_type.astype(str).str.lower()
            net = net[gtypes.str.startswith("line") | gtypes.str.startswith("multiline")].copy()
        except Exception:
            pass
        if net.empty:
            return U._fail(ctx, f"{os.path.basename(net_path)} has no line geometries after filtering.")

        # FIX (ONLY CHANGE): ensure row_i-based lists align with dataframe rows (avoid index alignment bugs)
        net = net.reset_index(drop=True)

        poles = gpd.read_file(poles_path)
        poles = U._reproject_to_epsg(poles, epsg, ctx, "poles_all")
        if poles.empty:
            return U._fail(ctx, "poles_all.shp is empty.")

        cust_out = gpd.read_file(cust_out_path)
        cust_out = U._reproject_to_epsg(cust_out, epsg, ctx, "cust_out")
        svc_path = os.path.join(ctx.get("final_dir", ""), "svc_cbl.shp")
        svc = _load_optional_layer(svc_path, epsg, ctx, "svc_cbl")

        net = net.copy()

        def _enforce_no_loops(
            df: gpd.GeoDataFrame,
            tag: str,
            *,
            strict_trunk_priority: bool = False,
        ) -> gpd.GeoDataFrame:
            try:
                df2, rep = NTRUTH.enforce_radial_no_cycles(df, strict_trunk_priority=strict_trunk_priority)
                removed = int(rep.get("cycle_edges_removed", 0))
                before = int(rep.get("cycle_count_before", 0))
                trunk_removed = int(rep.get("cycle_trunk_edges_removed", 0))
                if removed > 0:
                    U._log(
                        ctx,
                        f"Stage11: no-loop enforcement ({tag}) removed {removed} edge(s) "
                        f"(cycles_before={before}).",
                    )
                if trunk_removed > 0:
                    U._log(
                        ctx,
                        f"Stage11: no-loop enforcement ({tag}) removed {trunk_removed} trunk edge(s) while breaking loops.",
                    )
                ctx[f"stage11_cycle_edges_removed_{tag}"] = removed
                ctx[f"stage11_cycle_count_before_{tag}"] = before
                ctx[f"stage11_cycle_trunk_edges_removed_{tag}"] = trunk_removed
                df3, xrep = NTRUTH.enforce_no_unsnapped_crossings(df2, strict_trunk_priority=strict_trunk_priority)
                x_removed = int(xrep.get("crossing_edges_removed", 0))
                x_pairs = int(xrep.get("crossing_pairs_detected", 0))
                x_trunk_removed = int(xrep.get("crossing_trunk_edges_removed", 0))
                if x_removed > 0:
                    U._log(
                        ctx,
                        f"Stage11: unsnapped-crossing prune ({tag}) removed {x_removed} edge(s) "
                        f"(pairs_detected={x_pairs}).",
                    )
                if x_trunk_removed > 0:
                    U._log(
                        ctx,
                        f"Stage11 WARNING: unsnapped-crossing prune ({tag}) removed {x_trunk_removed} trunk edge(s).",
                    )
                ctx[f"stage11_crossing_edges_removed_{tag}"] = x_removed
                ctx[f"stage11_crossing_pairs_detected_{tag}"] = x_pairs
                ctx[f"stage11_crossing_trunk_edges_removed_{tag}"] = x_trunk_removed

                # Hard gate: no residual unsnapped crossings allowed in final net.
                _tmp, rem = NTRUTH.enforce_no_unsnapped_crossings(df3.copy(), strict_trunk_priority=strict_trunk_priority)
                rem_pairs = int(rem.get("crossing_pairs_detected", 0))
                if rem_pairs > 0:
                    raise RuntimeError(
                        f"Stage11 strict topology gate failed at {tag}: "
                        f"residual_unsnapped_crossings={rem_pairs}"
                    )

                df4, rep_post = NTRUTH.enforce_radial_no_cycles(df3, strict_trunk_priority=strict_trunk_priority)
                removed_post = int(rep_post.get("cycle_edges_removed", 0))
                removed_post_trunk = int(rep_post.get("cycle_trunk_edges_removed", 0))
                if removed_post > 0:
                    U._log(
                        ctx,
                        f"Stage11: additional no-loop prune after crossing handling ({tag}) "
                        f"removed {removed_post} edge(s).",
                    )
                if removed_post_trunk > 0:
                    U._log(
                        ctx,
                        f"Stage11: additional no-loop prune after crossing handling ({tag}) removed "
                        f"{removed_post_trunk} trunk edge(s).",
                    )
                ctx[f"stage11_cycle_trunk_edges_removed_post_cross_{tag}"] = removed_post_trunk
                return df4
            except Exception as _e:
                U._log(ctx, f"Stage11: no-loop enforcement failed at {tag}: {_e}")
                raise

        # Ensure ln_id exists (stable output id)
        if "ln_id" not in net.columns:
            net["ln_id"] = [f"L{i+1:06d}" for i in range(len(net))]
        net["ln_id"] = net["ln_id"].astype(str)

        # Always compute len_m (used by later summary)
        try:
            net["len_m"] = net.geometry.length.astype(float)
        except Exception:
            net["len_m"] = 0.0

        if mode == "MANUAL":
            # Spec: leave is_trunk blank for manual tagging workflows
            net["is_trunk"] = None
            net["cbl_mm2"] = None
            net["ln_kind"] = None
            net = _enforce_no_loops(net, "manual")

            out = os.path.join(ctx["final_dir"], "net_lns.shp")
            cols = [c for c in ["ln_id", "from_id", "to_id", "is_trunk", "cbl_mm2", "ln_kind", "len_m", "geometry"] if c in net.columns]
            net_out = net[cols].copy()
            U._write_shp(U._sanitize_fieldnames(net_out), out)
            U._log(ctx, "Stage11: trunk_tag_mode=MANUAL -> is_trunk left blank for all lines; wrote net_lns.shp")

            ctx["net_lns_shp"] = out
            U._write_json(ctx["run_settings_path"], ctx)
            return {**ctx, "status": "OK"}

        # PROGRAM mode (spec-compliant)
        trunk_mm2 = int(params.get("trunk_mm2", 50) or 50)
        feeder_mm2 = int(params.get("feeder_mm2", 25) or 25)

        fur_pid = ""
        assigned_root = ""
        path_nodes_for_ctx = []

        # Build graph and row->edge mapping once (used by both USER and PROGRAM flows).
        G, rows_meta = _build_graph_and_edge_map(ctx, net, poles)


        # ------------------------------------------------------------
        # USER TRUNK PRIORITY + MUTATION POLICY:
        # If user_trunk_enabled=1, NEVER override trunk tagging by
        # root->furthest shortest-path logic.
        #
        # Preserve existing trunk identity from net fields, prioritizing:
        #   1) is_trunk (if present)
        #   2) ln_kind  (if present)
        #   3) src_seg contains USER_TRUNK (if present)
        #
        # Then:
        #   - add to trunk ONLY to close disconnected trunk gaps
        #   - remove from trunk ONLY to break trunk loops
        # Any trunk mutation requires explicit user approval first.
        #
        # Else (no user trunk) fall back to original PROGRAM logic.
        # ------------------------------------------------------------
        use_user_trunk = _truthy(ctx.get("user_trunk_enabled"))
        if use_user_trunk:
            computed = False

            if "is_trunk" in net.columns:
                try:
                    if net["is_trunk"].notna().any():
                        net["is_trunk"] = net["is_trunk"].fillna(0).apply(lambda v: 1 if int(v or 0) == 1 else 0).astype(int)
                        computed = True
                except Exception:
                    pass

            if (not computed) and ("ln_kind" in net.columns):
                try:
                    if net["ln_kind"].notna().any():
                        lk = net["ln_kind"].astype(str).str.strip().str.upper()
                        net["is_trunk"] = lk.apply(lambda s: 1 if s == "TRUNK" else 0).astype(int)
                        computed = True
                except Exception:
                    pass

            if (not computed) and ("src_seg" in net.columns):
                try:
                    net["is_trunk"] = net["src_seg"].astype(str).str.contains("USER_TRUNK", case=False, na=False).astype(int)
                    computed = True
                except Exception:
                    pass

            if computed:
                base_trunk_edges = _extract_trunk_edge_set(net, rows_meta)
                edge_w = _edge_weights_from_rows(rows_meta)
                preserve_supplied_network_geometry = _truthy(ctx.get("edited_grid_preserve_network_geometry"))
                allow_trunk_promotions = bool(
                    _truthy(ctx.get("user_trunk_allow_promote_feeders"))
                    or _truthy((params or {}).get("user_trunk_allow_promote_feeders"))
                )
                if preserve_supplied_network_geometry:
                    trunk_edges_after_add = set(base_trunk_edges)
                    trunk_edges_final = set(base_trunk_edges)
                    add_edges = []
                    remove_edges = []
                    U._log(
                        ctx,
                        "Stage11: edited-grid recalc is preserving supplied trunk/feeder tags; "
                        "trunk gap-closing and loop-breaking mutations are disabled.",
                    )
                else:
                    if allow_trunk_promotions:
                        trunk_edges_after_add, add_edges = _plan_trunk_gap_closures(G, base_trunk_edges)
                    else:
                        trunk_edges_after_add = set(base_trunk_edges)
                        add_edges = []
                    trunk_edges_final, remove_edges = _plan_trunk_loop_breaks(trunk_edges_after_add, edge_w)
                    if not allow_trunk_promotions:
                        # Hard safety: never promote feeder edges to trunk in user-trunk mode unless explicitly allowed.
                        trunk_edges_final = set([e for e in trunk_edges_final if e in base_trunk_edges])

                if add_edges or remove_edges:
                    req_id = _trunk_mutation_request_id("STAGE11_USER_TRUNK", add_edges, remove_edges)
                    payload = _build_trunk_need_payload("Stage 11", req_id, add_edges, remove_edges)
                    try:
                        preview_payload = TPVIEW.write_trunk_mutation_preview(
                            ctx,
                            net,
                            request_id=req_id,
                            stage_label="Stage 11",
                            add_edges=add_edges,
                            remove_edges=remove_edges,
                        )
                        if isinstance(preview_payload, dict) and preview_payload:
                            payload.update(preview_payload)
                    except Exception as _pv_e:
                        U._log(ctx, f"Stage11: trunk mutation preview generation skipped: {_pv_e}")
                    ctx["stage11_trunk_mutation_pending"] = payload
                    if not _is_approved(ctx, req_id):
                        return U._need_user_input(
                            ctx,
                            "TRUNK_MUTATION_APPROVAL",
                            "Stage11 wants to modify trunk tagging. Approval is required before changes are applied.",
                            payload,
                        )
                    U._log(
                        ctx,
                        f"Stage11: trunk mutation approval accepted (request_id={req_id}, "
                        f"add={len(add_edges)}, remove={len(remove_edges)}).",
                    )

                is_trunk = [0] * len(net)
                for m in rows_meta:
                    ri = int(m["row_i"])
                    ekey = tuple(m["ekey"])
                    if ekey in trunk_edges_final and 0 <= ri < len(is_trunk):
                        is_trunk[ri] = 1

                net["is_trunk"] = is_trunk
                net["ln_kind"] = net["is_trunk"].apply(lambda v: "trunk" if int(v or 0) == 1 else "feeder")
                net["cbl_mm2"] = net["is_trunk"].apply(lambda v: trunk_mm2 if int(v or 0) == 1 else feeder_mm2)

                ctx["stage11_trunk_gap_edges_added"] = int(len(add_edges))
                ctx["stage11_trunk_loop_edges_removed"] = int(len(remove_edges))
                ctx["stage11_user_trunk_promotions_enabled"] = int(1 if allow_trunk_promotions else 0)
                ctx["stage11_trunk_mutation_add_sample"] = [_edge_label(e) for e in add_edges[:12]]
                ctx["stage11_trunk_mutation_remove_sample"] = [_edge_label(e) for e in remove_edges[:12]]

                trunk_len = float(net.loc[net["is_trunk"] == 1, "len_m"].sum())
                feeder_len = float(net.loc[net["is_trunk"] == 0, "len_m"].sum())

                if allow_trunk_promotions:
                    U._log(
                        ctx,
                        "Stage11: USER_TRUNK detected -> preserving trunk and applying "
                        "policy-limited mutations (gap closes / loop breaks only).",
                    )
                else:
                    U._log(
                        ctx,
                        "Stage11: USER_TRUNK detected -> feeder-to-trunk promotion is disabled; "
                        "only trunk loop-breaking removals are allowed.",
                    )
                U._log(ctx, f"Stage11: cable sizes -> trunk={trunk_mm2}mm2 feeder={feeder_mm2}mm2")
                U._log(ctx, f"Stage11: lengths -> trunk_len_m={trunk_len:.1f} feeder_len_m={feeder_len:.1f} total_m={(trunk_len + feeder_len):.1f}")

                ctx["stage11_trunk_len_m"] = float(trunk_len)
                ctx["stage11_feeder_len_m"] = float(feeder_len)
                ctx["stage11_trunk_mm2"] = int(trunk_mm2)
                ctx["stage11_feeder_mm2"] = int(feeder_mm2)

                deadend_out = _maybe_apply_trunk_deadend_review(
                    ctx=ctx,
                    net=net,
                    poles=poles,
                    cust_out=cust_out,
                    svc=svc,
                    epsg=epsg,
                )
                if str(deadend_out.get("status", "")).upper() == "NEED_USER_INPUT":
                    return U._need_user_input(
                        ctx,
                        str(deadend_out.get("kind", "") or "TRUNK_DEADEND_DECISION"),
                        str(deadend_out.get("message", "") or "Unused trunk dead-end review is required."),
                        deadend_out.get("payload") or {},
                    )
                net = deadend_out["net"]
                poles = deadend_out["poles"]

                out = os.path.join(ctx["final_dir"], "net_lns.shp")
                cols = [c for c in ["ln_id", "from_id", "to_id", "is_trunk", "cbl_mm2", "ln_kind", "len_m", "geometry"] if c in net.columns]
                net_out = net[cols].copy()
                U._write_shp(U._sanitize_fieldnames(net_out), out)

                ctx["net_lns_shp"] = out
                U._log(ctx, f"Stage11: wrote net_lns.shp (source_path={net_path})")
                U._write_json(ctx["run_settings_path"], ctx)
                return {**ctx, "status": "OK"}

        if G.number_of_edges() == 0:
            U._log(ctx, "Stage11 WARNING: graph has 0 edges; cannot tag trunk by path. Marking all as feeder.")
            net["is_trunk"] = 0
            net["cbl_mm2"] = feeder_mm2
            net["ln_kind"] = "feeder"
        else:
            roots = _get_root_poles_from_ctx_or_stage3(ctx, poles, epsg)
            roots = [r for r in roots if r in G.nodes]
            if not roots:
                roots = [sorted(list(G.nodes))[0]]

                fur_pid = _pick_furthest_reachable_pole_id(ctx, cust_out, G, roots)            
                if (not fur_pid) or (fur_pid not in G.nodes):
                    U._log(ctx, "Stage11 WARNING: could not find any reachable served pole for trunk tagging. Marking all as feeder.")
                    net["is_trunk"] = 0
                    net["cbl_mm2"] = feeder_mm2
                    net["ln_kind"] = "feeder"
            else:
                trunk_edge_set: set[Tuple[str, str]] = set()

                # Prefer Stage10 explicit path poles if present
                pp = ctx.get("stage10_furthest_path_poles")
                if isinstance(pp, list) and len(pp) >= 2:
                    path_nodes = [str(x).strip() for x in pp if str(x).strip()]
                    for a, b in zip(path_nodes[:-1], path_nodes[1:]):
                        trunk_edge_set.add(tuple(sorted([a, b])))
                    assigned_root = path_nodes[0] if path_nodes else ""
                    path_nodes_for_ctx = path_nodes
                else:
                    super_src = "__SRC__"
                    G2 = G.copy()
                    G2.add_node(super_src)
                    for rp in sorted(list(dict.fromkeys(roots))):
                        G2.add_edge(super_src, rp, weight=0.0)

                    try:
                        path_nodes = nx.shortest_path(G2, super_src, fur_pid, weight="weight")
                    except Exception:
                        path_nodes = []

                    if len(path_nodes) >= 3:
                        assigned_root = str(path_nodes[1])
                        core = path_nodes[1:]  # exclude __SRC__
                        for a, b in zip(core[:-1], core[1:]):
                            trunk_edge_set.add(tuple(sorted([str(a), str(b)])))
                        path_nodes_for_ctx = [str(x) for x in core]
                    else:
                        U._log(ctx, "Stage11 WARNING: preferred root->furthest path failed; trying reachable served-pole fallback.")
                        fallback_path, fallback_target = _best_reachable_path_from_roots(G, roots, cust_out)

                        if len(fallback_path) >= 2:
                            assigned_root = str(fallback_path[0])
                            for a, b in zip(fallback_path[:-1], fallback_path[1:]):
                                trunk_edge_set.add(tuple(sorted([str(a), str(b)])))
                            path_nodes_for_ctx = [str(x) for x in fallback_path]
                            U._log(ctx, f"Stage11 fallback trunk path selected: root={assigned_root} target={fallback_target} edges={len(trunk_edge_set)}")
                        else:
                            U._log(ctx, "Stage11 WARNING: no reachable served-pole fallback found; marking all as feeder.")
                            net["is_trunk"] = 0
                            net["cbl_mm2"] = feeder_mm2
                            net["ln_kind"] = "feeder"
                            assigned_root = ""
                            path_nodes_for_ctx = []
                # Tag net rows by membership in trunk path edge set
                is_trunk = [0] * len(net)
                for m in rows_meta:
                    ri = int(m["row_i"])
                    ekey = m["ekey"]
                    if ekey in trunk_edge_set and 0 <= ri < len(is_trunk):
                        is_trunk[ri] = 1

                net["is_trunk"] = is_trunk
                net["ln_kind"] = net["is_trunk"].apply(lambda v: "trunk" if int(v or 0) == 1 else "feeder")
                net["cbl_mm2"] = net["is_trunk"].apply(lambda v: trunk_mm2 if int(v or 0) == 1 else feeder_mm2)

                trunk_len = float(net.loc[net["is_trunk"] == 1, "len_m"].sum())
                feeder_len = float(net.loc[net["is_trunk"] == 0, "len_m"].sum())

                U._log(ctx, f"Stage11: PROGRAM trunk tagging -> roots={len(roots)} furthest_pole={fur_pid} trunk_edges={len(trunk_edge_set)} root_used={assigned_root}")
                U._log(ctx, f"Stage11: cable sizes -> trunk={trunk_mm2}mm2 feeder={feeder_mm2}mm2")
                U._log(ctx, f"Stage11: lengths -> trunk_len_m={trunk_len:.1f} feeder_len_m={feeder_len:.1f} total_m={(trunk_len + feeder_len):.1f}")

                # machine-readable summary keys
                ctx["stage11_trunk_len_m"] = float(trunk_len)
                ctx["stage11_feeder_len_m"] = float(feeder_len)
                ctx["stage11_trunk_mm2"] = int(trunk_mm2)
                ctx["stage11_feeder_mm2"] = int(feeder_mm2)

                # store computed trunk path poles for reporting
                try:
                    if isinstance(pp, list) and pp:
                        ctx["stage11_trunk_path_poles"] = [str(x) for x in pp]
                    elif isinstance(path_nodes_for_ctx, list) and len(path_nodes_for_ctx) >= 2:
                        ctx["stage11_trunk_path_poles"] = [str(x) for x in path_nodes_for_ctx]
                except Exception:
                    pass

        net = _enforce_no_loops(net, "program")
        deadend_out = _maybe_apply_trunk_deadend_review(
            ctx=ctx,
            net=net,
            poles=poles,
            cust_out=cust_out,
            svc=svc,
            epsg=epsg,
        )
        if str(deadend_out.get("status", "")).upper() == "NEED_USER_INPUT":
            return U._need_user_input(
                ctx,
                str(deadend_out.get("kind", "") or "TRUNK_DEADEND_DECISION"),
                str(deadend_out.get("message", "") or "Unused trunk dead-end review is required."),
                deadend_out.get("payload") or {},
            )
        net = deadend_out["net"]
        poles = deadend_out["poles"]
        out = os.path.join(ctx["final_dir"], "net_lns.shp")
        cols = [c for c in ["ln_id", "from_id", "to_id", "is_trunk", "cbl_mm2", "ln_kind", "len_m", "geometry"] if c in net.columns]
        net_out = net[cols].copy()
        U._write_shp(U._sanitize_fieldnames(net_out), out)

        ctx["net_lns_shp"] = out
        U._log(ctx, f"Stage11: wrote net_lns.shp (source_path={net_path})")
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
        print("Stage 11 failed:", out.get("error"))
        return 1
    print("Stage 11 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
