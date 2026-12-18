from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import LineString, Point

from gridplanner_core import network_truth as NTRUTH
from gridplanner_core import spec_profile as SPEC
from gridplanner_core import trunk_deadend_review as TDREVIEW


def _edge_id_column(net: gpd.GeoDataFrame) -> str:
    for name in ("ln_id", "edge_id"):
        if name in net.columns:
            return name
    return ""


def _endpoint_columns(net: gpd.GeoDataFrame) -> Tuple[str, str]:
    cols = set(str(c) for c in net.columns)
    if "from_id" in cols and "to_id" in cols:
        return "from_id", "to_id"
    if "a_pid" in cols and "b_pid" in cols:
        return "a_pid", "b_pid"
    if "a_id" in cols and "b_id" in cols:
        return "a_id", "b_id"
    return "", ""


def _is_trunk_row(row: Dict[str, Any]) -> bool:
    try:
        if int(float(row.get("is_trunk", 0) or 0)) == 1:
            return True
    except Exception:
        pass
    return str(row.get("ln_kind", "") or "").strip().upper() == "TRUNK"


def _safe_linestring_xy(a: Point, b: Point) -> Optional[LineString]:
    try:
        if a is None or b is None:
            return None
        return LineString([(float(a.x), float(a.y)), (float(b.x), float(b.y))])
    except Exception:
        return None


def _stable_new_id(existing_ids: Set[str], prefix: str) -> str:
    k = 1
    while True:
        cand = f"{prefix}{k:04d}"
        if cand not in existing_ids:
            existing_ids.add(cand)
            return cand
        k += 1


def _safe_len(geom: Any) -> float:
    try:
        return float(getattr(geom, "length", 0.0) or 0.0)
    except Exception:
        return 0.0


def _safe_point(geom: Any) -> Optional[Point]:
    try:
        if geom is None or getattr(geom, "is_empty", True):
            return None
        if str(getattr(geom, "geom_type", "")).lower() == "point":
            return Point(float(geom.x), float(geom.y))
        rp = geom.representative_point()
        return Point(float(rp.x), float(rp.y))
    except Exception:
        return None


def _normalize_net(net: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = net.copy()
    a_col, b_col = _endpoint_columns(out)
    if not a_col or not b_col:
        if "from_id" not in out.columns:
            out["from_id"] = ""
        if "to_id" not in out.columns:
            out["to_id"] = ""
        return out
    if a_col != "from_id":
        out["from_id"] = out[a_col]
    if b_col != "to_id":
        out["to_id"] = out[b_col]
    return out


def _served_counts_by_pole(cust_out: Optional[gpd.GeoDataFrame]) -> Tuple[Counter, Dict[str, List[str]]]:
    counts: Counter = Counter()
    ids_by_pole: Dict[str, List[str]] = defaultdict(list)
    if cust_out is None or cust_out.empty or "pole_id" not in cust_out.columns or "cust_id" not in cust_out.columns:
        return counts, ids_by_pole
    for row in cust_out.itertuples(index=False):
        cid = str(getattr(row, "cust_id", "") or "").strip()
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if not cid or not pid:
            continue
        ok = False
        try:
            if hasattr(row, "served"):
                ok = int(float(getattr(row, "served", 0) or 0)) == 1
            elif hasattr(row, "status"):
                ok = str(getattr(row, "status", "") or "").strip().upper() == "SERVED"
        except Exception:
            ok = False
        if not ok:
            continue
        counts[pid] += 1
        ids_by_pole[pid].append(cid)
    return counts, ids_by_pole


def _build_feeder_graph(net: gpd.GeoDataFrame) -> nx.Graph:
    G = nx.Graph()
    if net is None or net.empty:
        return G
    for row in net.to_dict("records"):
        if _is_trunk_row(row):
            continue
        a = str(row.get("from_id", "") or "").strip()
        b = str(row.get("to_id", "") or "").strip()
        if not a or not b or a == b:
            continue
        G.add_edge(a, b, weight=float(row.get("len_m", _safe_len(row.get("geometry"))) or 0.0))
    return G


def _even_step_points(a: Point, b: Point, step: float, tol_frac: float = 0.10) -> List[Point]:
    if a is None or b is None:
        return []
    step = float(step)
    if step <= 0:
        return [Point(float(b.x), float(b.y))]
    dx = float(b.x - a.x)
    dy = float(b.y - a.y)
    dist = math.hypot(dx, dy)
    if dist <= 1e-12:
        return [Point(float(b.x), float(b.y))]
    n_full = int(math.floor(dist / step + 1e-12))
    rem = dist - n_full * step
    lo = step * (1.0 - float(tol_frac))
    if n_full <= 0:
        return [Point(float(b.x), float(b.y))]
    pts: List[Point] = []
    if rem < lo:
        k = n_full + 1
        spacing = dist / float(k)
        for j in range(1, k + 1):
            t = (spacing * j) / dist
            pts.append(Point(float(a.x + dx * t), float(a.y + dy * t)))
    else:
        for j in range(1, n_full + 1):
            t = (step * j) / dist
            pts.append(Point(float(a.x + dx * t), float(a.y + dy * t)))
        pts.append(Point(float(b.x), float(b.y)))
    pts[-1] = Point(float(b.x), float(b.y))
    return pts


def _connector_geometry(
    *,
    anchor_id: str,
    root_id: str,
    anchor_pt: Point,
    root_pt: Point,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    pole_spac_m: float,
    feeder_mm2: int,
    min_edge_len_m: float,
) -> Optional[Dict[str, Any]]:
    existing_pole_ids = set(str(x).strip() for x in poles["pole_id"].astype(str).tolist() if str(x).strip()) if "pole_id" in poles.columns else set()
    existing_line_ids = set(str(x).strip() for x in net.get("ln_id", pd.Series([], dtype="object")).astype(str).tolist() if str(x).strip()) if "ln_id" in net.columns else set()

    bridge_pts = _even_step_points(anchor_pt, root_pt, max(0.5, float(pole_spac_m)), tol_frac=0.10)
    if not bridge_pts:
        bridge_pts = [Point(float(root_pt.x), float(root_pt.y))]

    poles_out: List[Dict[str, Any]] = []
    edges_out: List[Dict[str, Any]] = []
    prev_id = str(anchor_id)
    prev_pt = Point(float(anchor_pt.x), float(anchor_pt.y))

    for idx, pcur in enumerate(bridge_pts):
        is_last = idx == (len(bridge_pts) - 1)
        if is_last:
            cur_id = str(root_id)
            cur_pt = Point(float(root_pt.x), float(root_pt.y))
        else:
            cur_id = _stable_new_id(existing_pole_ids, "F")
            cur_pt = Point(float(pcur.x), float(pcur.y))
            pole_row = {c: None for c in poles.columns}
            pole_row["pole_id"] = str(cur_id)
            pole_row["geometry"] = cur_pt
            if "ptype" in pole_row:
                pole_row["ptype"] = "int"
            if "ptype_eng" in pole_row:
                pole_row["ptype_eng"] = "int"
            if "is_feeder" in pole_row:
                pole_row["is_feeder"] = 1
            if "pole_role" in pole_row:
                pole_row["pole_role"] = "FEEDER"
            if "src_cust" in pole_row:
                pole_row["src_cust"] = ""
            poles_out.append(pole_row)

        seg = _safe_linestring_xy(prev_pt, cur_pt)
        if seg is None:
            return None
        seg_len = _safe_len(seg)
        if seg_len <= float(min_edge_len_m) + 1e-9:
            return None

        line_row = {c: None for c in net.columns}
        if "ln_id" in line_row:
            line_row["ln_id"] = _stable_new_id(existing_line_ids, "L")
        line_row["from_id"] = str(prev_id)
        line_row["to_id"] = str(cur_id)
        line_row["ln_kind"] = "feeder"
        line_row["is_trunk"] = 0
        if "cbl_mm2" in line_row:
            line_row["cbl_mm2"] = int(feeder_mm2)
        if "ln_type" in line_row:
            line_row["ln_type"] = "feeder"
        line_row["len_m"] = float(seg_len)
        line_row["geometry"] = seg
        edges_out.append(line_row)
        prev_id = str(cur_id)
        prev_pt = cur_pt

    return {
        "new_poles": poles_out,
        "new_edges": edges_out,
        "new_pole_count": int(len(poles_out)),
        "added_feeder_m": float(sum(float(r.get("len_m", 0.0) or 0.0) for r in edges_out)),
    }


def _candidate_signature(candidate: Dict[str, Any], proposal_fields: Sequence[str]) -> str:
    src = "|".join(str(candidate.get(name, "") or "") for name in proposal_fields)
    return hashlib.sha1(src.encode("utf-8")).hexdigest()[:10]


def _proposal_id(candidate_id: str, feeder_root_id: str, anchor_pole_id: str) -> str:
    digest = hashlib.sha1(f"{candidate_id}|{feeder_root_id}|{anchor_pole_id}".encode("utf-8")).hexdigest()[:10]
    return f"REDRAW_{feeder_root_id}_{digest}"


def _candidate_still_deadend(
    *,
    candidate: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    cust_out: Optional[gpd.GeoDataFrame],
    ctx: Dict[str, Any],
) -> bool:
    review = TDREVIEW.find_dead_end_candidates(
        poles=poles,
        net=net,
        cust_out=cust_out,
        ctx=ctx,
        svc=None,
        service_tol_m=1e-6,
    )
    target_terminal = str(candidate.get("terminal_pole_id", "") or "").strip()
    target_parent = str(candidate.get("cut_parent_id", "") or "").strip()
    for row in review.get("candidates") or []:
        if str(row.get("terminal_pole_id", "") or "").strip() == target_terminal and str(row.get("cut_parent_id", "") or "").strip() == target_parent:
            return True
    return False


def _proposal_trial_layers(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    remove_edge_ids: Set[str],
    remove_edge_pairs: Set[Tuple[str, str]],
    new_poles: List[Dict[str, Any]],
    new_edges: List[Dict[str, Any]],
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    poles2 = poles.copy()
    net2 = _normalize_net(net.copy())

    eid_col = _edge_id_column(net2)
    if remove_edge_ids and eid_col:
        net2 = net2[~net2[eid_col].astype(str).isin(remove_edge_ids)].copy()
    elif remove_edge_pairs:
        mask_keep = []
        for row in net2.to_dict("records"):
            ek = tuple(sorted([str(row.get("from_id", "") or "").strip(), str(row.get("to_id", "") or "").strip()]))
            mask_keep.append(ek not in remove_edge_pairs)
        net2 = net2.loc[mask_keep].copy()

    if new_poles:
        poles2 = pd.concat([poles2, gpd.GeoDataFrame(new_poles, geometry="geometry", crs=poles2.crs)], ignore_index=True)
    if new_edges:
        net2 = pd.concat([net2, gpd.GeoDataFrame(new_edges, geometry="geometry", crs=net2.crs)], ignore_index=True)
    try:
        net2["len_m"] = net2.geometry.length.astype(float)
    except Exception:
        pass
    return poles2, net2


def propose_redraws(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    cust_out: Optional[gpd.GeoDataFrame],
    ctx: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    if poles is None or poles.empty or net is None or net.empty or not candidates:
        return {"proposals": [], "signature": "", "proposal_keys": [], "candidate_results": []}

    net2 = _normalize_net(net.copy())
    pole_points: Dict[str, Point] = {}
    for row in poles.itertuples(index=False):
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if not pid:
            continue
        pt = _safe_point(getattr(row, "geometry", None))
        if pt is not None:
            pole_points[pid] = pt

    feeder_graph = _build_feeder_graph(net2)
    served_counts, served_ids_by_pole = _served_counts_by_pole(cust_out)
    params = ctx.get("parameters") or {}
    pole_spac_m = SPEC.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0)
    feeder_mm2 = int(params.get("feeder_mm2", ctx.get("stage11_feeder_mm2", 25) or 25) or 25)
    min_edge_len_m = float(params.get("min_edge_len_m", ctx.get("min_edge_len_m", 0.5) or 0.5) or 0.5)

    proposals: List[Dict[str, Any]] = []
    candidate_results: List[Dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id", "") or "").strip()
        cut_parent_id = str(candidate.get("cut_parent_id", "") or "").strip()
        anchor_pole_id = str(candidate.get("terminal_pole_id", "") or "").strip()
        if not candidate_id or not cut_parent_id or not anchor_pole_id:
            candidate_results.append({"candidate_id": candidate_id, "status": "NO_PROPOSAL", "reason": "missing_candidate_fields"})
            continue
        anchor_pt = pole_points.get(anchor_pole_id)
        cut_parent_pt = pole_points.get(cut_parent_id)
        if anchor_pt is None or cut_parent_pt is None:
            candidate_results.append({"candidate_id": candidate_id, "status": "NO_PROPOSAL", "reason": "missing_anchor_points"})
            continue

        candidate_nodes = set(str(x).strip() for x in (candidate.get("node_ids") or []) if str(x).strip())
        direct_feeder_rows: List[Dict[str, Any]] = []
        for row in net2.to_dict("records"):
            if _is_trunk_row(row):
                continue
            a = str(row.get("from_id", "") or "").strip()
            b = str(row.get("to_id", "") or "").strip()
            if a == cut_parent_id and b and b not in candidate_nodes:
                rr = dict(row)
                rr["feeder_root_id"] = b
                direct_feeder_rows.append(rr)
            elif b == cut_parent_id and a and a not in candidate_nodes:
                rr = dict(row)
                rr["feeder_root_id"] = a
                direct_feeder_rows.append(rr)

        best_proposal: Optional[Dict[str, Any]] = None
        best_score: Optional[Tuple[float, float, float, str]] = None
        if not direct_feeder_rows:
            candidate_results.append({"candidate_id": candidate_id, "status": "NO_PROPOSAL", "reason": "no_direct_feeder_takeoff_from_cut_parent"})
            continue

        for row in direct_feeder_rows:
            feeder_root_id = str(row.get("feeder_root_id", "") or "").strip()
            root_pt = pole_points.get(feeder_root_id)
            if not feeder_root_id or root_pt is None:
                continue
            component_ids: Set[str] = set()
            if feeder_root_id in feeder_graph:
                component_ids = set(nx.node_connected_component(feeder_graph, feeder_root_id))
            else:
                component_ids = {feeder_root_id}
            customer_ids: Set[str] = set()
            for pid in component_ids:
                customer_ids |= set(served_ids_by_pole.get(pid, []))
            served_customer_count = int(len(customer_ids))
            if served_customer_count <= 0:
                continue

            connector = _connector_geometry(
                anchor_id=anchor_pole_id,
                root_id=feeder_root_id,
                anchor_pt=anchor_pt,
                root_pt=root_pt,
                poles=poles,
                net=net2,
                pole_spac_m=pole_spac_m,
                feeder_mm2=feeder_mm2,
                min_edge_len_m=min_edge_len_m,
            )
            if connector is None:
                continue

            eid_col = _edge_id_column(net2)
            remove_edge_ids: Set[str] = set()
            if eid_col:
                rid = str(row.get(eid_col, "") or "").strip()
                if rid:
                    remove_edge_ids.add(rid)
            remove_edge_pairs = {tuple(sorted([cut_parent_id, feeder_root_id]))}
            trial_poles, trial_net = _proposal_trial_layers(
                poles=poles,
                net=net2,
                remove_edge_ids=remove_edge_ids,
                remove_edge_pairs=remove_edge_pairs,
                new_poles=connector["new_poles"],
                new_edges=connector["new_edges"],
            )

            _tmp_cross, cross_rep = NTRUTH.enforce_no_unsnapped_crossings(trial_net.copy(), strict_trunk_priority=True)
            if int(cross_rep.get("crossing_edges_removed", 0) or 0) > 0:
                continue
            _tmp_cycle, cycle_rep = NTRUTH.enforce_radial_no_cycles(trial_net.copy(), strict_trunk_priority=True)
            if int(cycle_rep.get("cycle_edges_removed", 0) or 0) > 0:
                continue
            if _candidate_still_deadend(candidate=candidate, poles=trial_poles, net=trial_net, cust_out=cust_out, ctx=ctx):
                continue

            removed_feeder_m = float(row.get("len_m", _safe_len(row.get("geometry"))) or 0.0)
            added_feeder_m = float(connector["added_feeder_m"])
            feeder_delta_m = float(added_feeder_m - removed_feeder_m)
            trunk_used_m = float(candidate.get("trunk_cable_saved_m", 0.0) or 0.0)
            proposal_id = _proposal_id(candidate_id, feeder_root_id, anchor_pole_id)
            proposal = {
                "proposal_id": proposal_id,
                "candidate_id": candidate_id,
                "candidate_terminal_pole_id": anchor_pole_id,
                "cut_parent_id": cut_parent_id,
                "feeder_root_id": feeder_root_id,
                "feeder_component_ids": sorted(component_ids),
                "served_customer_ids": sorted(customer_ids),
                "served_customer_count": served_customer_count,
                "anchor_pole_id": anchor_pole_id,
                "trunk_used_m": trunk_used_m,
                "feeder_removed_m": removed_feeder_m,
                "feeder_added_m": added_feeder_m,
                "feeder_delta_m": feeder_delta_m,
                "new_poles_added": int(connector["new_pole_count"]),
                "remove_edge_ids": sorted(remove_edge_ids),
                "remove_edge_pairs": [list(x) for x in sorted(remove_edge_pairs)],
                "new_poles": [
                    {
                        **{k: v for k, v in rowp.items() if k != "geometry"},
                        "xy": [float(rowp["geometry"].x), float(rowp["geometry"].y)],
                    }
                    for rowp in connector["new_poles"]
                ],
                "new_edges": [
                    {
                        **{k: v for k, v in rowe.items() if k != "geometry"},
                        "coords": [(float(x), float(y)) for x, y in list(rowe["geometry"].coords)],
                    }
                    for rowe in connector["new_edges"]
                ],
                "preview_remove_edges": [list(x) for x in sorted(remove_edge_pairs)],
                "status": "VALID",
            }
            score = (
                float(feeder_delta_m),
                float(connector["new_pole_count"]),
                -float(served_customer_count),
                str(feeder_root_id),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_proposal = proposal

        if best_proposal is None:
            candidate_results.append({"candidate_id": candidate_id, "status": "NO_PROPOSAL", "reason": "no_valid_local_redraw"})
            continue
        proposals.append(best_proposal)
        candidate_results.append(
            {
                "candidate_id": candidate_id,
                "status": "VALID",
                "proposal_id": str(best_proposal["proposal_id"]),
                "feeder_root_id": str(best_proposal["feeder_root_id"]),
                "anchor_pole_id": str(best_proposal["anchor_pole_id"]),
            }
        )

    proposal_keys = [str(p.get("proposal_id", "") or "").strip() for p in proposals if str(p.get("proposal_id", "") or "").strip()]
    sig_src = "|".join(sorted(proposal_keys))
    signature = hashlib.sha1(sig_src.encode("utf-8")).hexdigest() if sig_src else ""
    return {
        "proposals": proposals,
        "proposal_keys": proposal_keys,
        "signature": signature,
        "candidate_results": candidate_results,
    }


def apply_redraw_proposals(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    proposals: Sequence[Dict[str, Any]],
    selected_proposal_ids: Set[str],
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Dict[str, Any]]:
    poles2 = poles.copy()
    net2 = _normalize_net(net.copy())
    applied: List[str] = []
    total_new_poles = 0
    total_added_feeder_m = 0.0
    total_removed_feeder_m = 0.0

    proposal_map = {
        str(p.get("proposal_id", "") or "").strip(): dict(p)
        for p in proposals
        if isinstance(p, dict) and str(p.get("proposal_id", "") or "").strip()
    }
    for proposal_id in sorted(selected_proposal_ids):
        proposal = proposal_map.get(str(proposal_id))
        if not proposal:
            continue
        remove_edge_ids = set(str(x).strip() for x in (proposal.get("remove_edge_ids") or []) if str(x).strip())
        remove_edge_pairs = {
            tuple(sorted([str(pair[0]).strip(), str(pair[1]).strip()]))
            for pair in (proposal.get("remove_edge_pairs") or [])
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        }
        new_poles = []
        for rowp in proposal.get("new_poles") or []:
            if not isinstance(rowp, dict):
                continue
            xy = rowp.get("xy") or []
            if not isinstance(xy, (list, tuple)) or len(xy) < 2:
                continue
            item = dict(rowp)
            item.pop("xy", None)
            item["geometry"] = Point(float(xy[0]), float(xy[1]))
            new_poles.append(item)
        new_edges = []
        for rowe in proposal.get("new_edges") or []:
            if not isinstance(rowe, dict):
                continue
            coords = rowe.get("coords") or []
            if not isinstance(coords, (list, tuple)) or len(coords) < 2:
                continue
            item = dict(rowe)
            item.pop("coords", None)
            item["geometry"] = LineString([(float(x), float(y)) for x, y in coords])
            new_edges.append(item)

        poles2, net2 = _proposal_trial_layers(
            poles=poles2,
            net=net2,
            remove_edge_ids=remove_edge_ids,
            remove_edge_pairs=remove_edge_pairs,
            new_poles=new_poles,
            new_edges=new_edges,
        )
        applied.append(str(proposal_id))
        total_new_poles += int(proposal.get("new_poles_added", 0) or 0)
        total_added_feeder_m += float(proposal.get("feeder_added_m", 0.0) or 0.0)
        total_removed_feeder_m += float(proposal.get("feeder_removed_m", 0.0) or 0.0)

    stats = {
        "proposal_ids": applied,
        "proposal_count": int(len(applied)),
        "new_poles_added": int(total_new_poles),
        "feeder_added_m": float(total_added_feeder_m),
        "feeder_removed_m": float(total_removed_feeder_m),
        "feeder_delta_m": float(total_added_feeder_m - total_removed_feeder_m),
    }
    return poles2, net2, stats
