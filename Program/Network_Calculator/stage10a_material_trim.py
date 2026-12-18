from __future__ import annotations

import heapq
import os
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import geopandas as gpd
import networkx as nx

import stage01_setup_and_params as U
import stage07_pme as s07
import stage08_supports as s08
import stage09_service_cables as s09
import stage10_voltage_drop as s10
from gridplanner_core import material_budget as MBUD
from gridplanner_core import customer_value as CV


SERVICE_TRIM_METRICS: Set[str] = {
    "service_cable_m",
    "meters",
    "one_phase_meters",
    "three_phase_meters",
    "ready_boards_1ph_16a",
    "ready_boards_1ph_32a",
    "ready_boards_3ph_32a",
}


def _load_layer(path: str, epsg: int, ctx: Dict[str, Any], label: str, *, optional: bool = False) -> Optional[gpd.GeoDataFrame]:
    if not path or not os.path.exists(path):
        if optional:
            return None
        raise FileNotFoundError(f"Stage10A: missing {label} at {path}")
    gdf = gpd.read_file(path)
    return U._reproject_to_epsg(gdf, epsg, ctx, label)


def _net_path(ctx: Dict[str, Any]) -> str:
    inter_dir = str(ctx.get("inter_dir") or "").strip()
    final_dir = str(ctx.get("final_dir") or "").strip()
    explicit_candidates = [
        str(ctx.get("net_lns_shp") or "").strip(),
        str(ctx.get("net_lns_path") or "").strip(),
        str(ctx.get("stage10a_trimmed_net_shp") or "").strip(),
    ]
    candidates = [
        *[p for p in explicit_candidates if p],
        os.path.join(final_dir, "net_lns.shp"),
        os.path.join(inter_dir, "net_work.shp"),
        os.path.join(inter_dir, "net_lns_work.shp"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return candidates[0]


def _refresh_dependent_stages(ctx: Dict[str, Any]) -> Dict[str, Any]:
    prev_freeze = ctx.get("stage10a_freeze_topology", None)
    prev_pass_no = ctx.get("stage10a_refresh_pass_no", None)
    prev_scope = ctx.get("stage10a_refresh_scope", None)
    ctx["stage10a_freeze_topology"] = 1
    try:
        for runner in (s07, s08, s09, s10):
            out = runner.run_stage(ctx)
            if not isinstance(out, dict):
                return U._fail(ctx, f"Stage10A: refresh step {runner.__name__} returned a non-dict response.")
            if str(out.get("status", "")).upper() != "OK":
                return out
            ctx.update(out)
        return {**ctx, "status": "OK"}
    finally:
        if prev_freeze is None:
            ctx.pop("stage10a_freeze_topology", None)
        else:
            ctx["stage10a_freeze_topology"] = prev_freeze
        if prev_pass_no is None:
            ctx.pop("stage10a_refresh_pass_no", None)
        else:
            ctx["stage10a_refresh_pass_no"] = prev_pass_no
        if prev_scope is None:
            ctx.pop("stage10a_refresh_scope", None)
        else:
            ctx["stage10a_refresh_scope"] = prev_scope


def _edge_id_column(net: gpd.GeoDataFrame) -> str:
    for name in ("edge_id", "ln_id"):
        if name in net.columns:
            return name
    return ""


def _endpoint_columns(net: gpd.GeoDataFrame) -> Tuple[str, str]:
    cols = set(str(c) for c in net.columns)
    if "from_id" in cols and "to_id" in cols:
        return "from_id", "to_id"
    if "a_pid" in cols and "b_pid" in cols:
        return "a_pid", "b_pid"
    return "", ""


def _is_trunk_row(row: Dict[str, Any]) -> bool:
    try:
        if int(float(row.get("is_trunk", 0) or 0)) == 1:
            return True
    except Exception:
        pass
    return str(row.get("ln_kind", "") or "").strip().upper() == "TRUNK"


def _truthy(v: Any) -> bool:
    try:
        if int(float(v or 0)) != 0:
            return True
    except Exception:
        pass
    return str(v or "").strip().lower() in {"true", "yes", "y", "on"}


def _trim_scope(ctx: Dict[str, Any]) -> str:
    return _trim_scope_for_report(ctx, None)


def _active_overage_metrics(report: Optional[Dict[str, Any]]) -> Set[str]:
    if not isinstance(report, dict):
        return set()
    raw = report.get("overages", {}) or {}
    return {str(key).strip() for key, value in raw.items() if str(key).strip() and float(value or 0.0) > 0.0}


def _trunk_metric_overage_active(report: Optional[Dict[str, Any]]) -> bool:
    active = _active_overage_metrics(report)
    return any(name in active for name in ("trunk_cable_m", "trunk_poles"))


def _trim_scope_for_report(ctx: Dict[str, Any], report: Optional[Dict[str, Any]]) -> str:
    use_user_trunk = _truthy(ctx.get("user_trunk_enabled"))
    strict_trunk = _truthy(ctx.get("strict_user_trunk_materials"))
    if use_user_trunk and strict_trunk:
        return "FEEDERS_ONLY"
    return "FULL_NETWORK" if _trunk_metric_overage_active(report) else "FEEDERS_ONLY"


def _served_customer_ids(cust_out: Optional[gpd.GeoDataFrame]) -> Set[str]:
    if cust_out is None or cust_out.empty:
        return set()
    served: Set[str] = set()
    has_served = "served" in cust_out.columns
    has_status = "status" in cust_out.columns
    for row in cust_out.itertuples(index=False):
        cid = str(getattr(row, "cust_id", "") or "").strip()
        if not cid:
            continue
        ok = False
        if has_served:
            try:
                ok = int(float(getattr(row, "served", 0) or 0)) == 1
            except Exception:
                ok = False
        elif has_status:
            ok = str(getattr(row, "status", "") or "").strip().upper() == "SERVED"
        if ok:
            served.add(cid)
    return served


def _served_counts_by_pole(cust_out: Optional[gpd.GeoDataFrame]) -> Tuple[Counter, Dict[str, List[str]]]:
    counts: Counter = Counter()
    by_pole: Dict[str, List[str]] = defaultdict(list)
    if cust_out is None or cust_out.empty or "pole_id" not in cust_out.columns or "cust_id" not in cust_out.columns:
        return counts, by_pole
    served_ids = _served_customer_ids(cust_out)
    for row in cust_out.itertuples(index=False):
        cid = str(getattr(row, "cust_id", "") or "").strip()
        if cid not in served_ids:
            continue
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if not pid:
            continue
        counts[pid] += 1
        by_pole[pid].append(cid)
    return counts, by_pole


def _served_value_by_pole(cust_out: Optional[gpd.GeoDataFrame]) -> Tuple[Counter, Counter]:
    value_by_pole: Counter = Counter()
    critical_by_pole: Counter = Counter()
    if cust_out is None or cust_out.empty or "pole_id" not in cust_out.columns:
        return value_by_pole, critical_by_pole
    served_ids = _served_customer_ids(cust_out)
    for row in cust_out.itertuples(index=False):
        cid = str(getattr(row, "cust_id", "") or "").strip()
        if cid not in served_ids:
            continue
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if not pid:
            continue
        try:
            weight = float(getattr(row, CV.FIELD_WEIGHT, CV.DEFAULT_WEIGHT) or CV.DEFAULT_WEIGHT)
        except Exception:
            weight = float(CV.DEFAULT_WEIGHT)
        if weight <= 0.0:
            weight = float(CV.band_weight(getattr(row, CV.FIELD_BAND, CV.DEFAULT_BAND)))
        value_by_pole[pid] += float(weight)
        if CV.normalize_band(getattr(row, CV.FIELD_BAND, CV.DEFAULT_BAND)) == "CRITICAL":
            critical_by_pole[pid] += 1
    return value_by_pole, critical_by_pole


def _service_len_by_pole(svc: Optional[gpd.GeoDataFrame]) -> Counter:
    lengths: Counter = Counter()
    if svc is None or svc.empty or "pole_id" not in svc.columns:
        return lengths
    for row in svc.itertuples(index=False):
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if not pid:
            continue
        try:
            lengths[pid] += float(getattr(row, "len_m", 0.0) or 0.0)
        except Exception:
            pass
    return lengths


def _weighted_customer_mode(cust_out: Optional[gpd.GeoDataFrame]) -> bool:
    try:
        return bool(cust_out is not None and CV.customer_priority_variation(cust_out))
    except Exception:
        return False


def _filter_layers_for_retained_poles(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    retained_poles: Set[str],
    retained_edges: Optional[Set[str]] = None,
    svc: Optional[gpd.GeoDataFrame] = None,
    cust_out: Optional[gpd.GeoDataFrame] = None,
    pme_poles: Optional[gpd.GeoDataFrame] = None,
    supports_pts: Optional[gpd.GeoDataFrame] = None,
    supports_lns: Optional[gpd.GeoDataFrame] = None,
) -> Dict[str, Optional[gpd.GeoDataFrame]]:
    poles2 = poles[poles["pole_id"].astype(str).isin(retained_poles)].copy() if "pole_id" in poles.columns else poles.copy()
    net2 = net.copy()
    a_col, b_col = _endpoint_columns(net2)
    if a_col and b_col:
        mask = net2[a_col].astype(str).isin(retained_poles) & net2[b_col].astype(str).isin(retained_poles)
        net2 = net2[mask].copy()
    if retained_edges is not None:
        eid_col = _edge_id_column(net2)
        if eid_col:
            net2 = net2[net2[eid_col].astype(str).isin(retained_edges)].copy()

    def _filter_pole_layer(layer: Optional[gpd.GeoDataFrame]) -> Optional[gpd.GeoDataFrame]:
        if layer is None:
            return None
        if layer.empty or "pole_id" not in layer.columns:
            return layer.copy()
        return layer[layer["pole_id"].astype(str).isin(retained_poles)].copy()

    svc2 = None
    if svc is not None:
        svc2 = svc.copy()
        if "pole_id" in svc2.columns:
            svc2 = svc2[svc2["pole_id"].astype(str).isin(retained_poles)].copy()

    cust2 = None
    if cust_out is not None:
        cust2 = cust_out.copy()
        if "pole_id" in cust2.columns:
            pole_ids = cust2["pole_id"].astype(str).str.strip()
            removed_mask = (pole_ids != "") & (~pole_ids.isin(retained_poles))
            for col, value in (("served", 0), ("pole_id", ""), ("svc_len_m", None), ("svc_exc", 1), ("status", "MATERIAL_TRIM")):
                if col in cust2.columns:
                    cust2.loc[removed_mask, col] = value

    return {
        "poles": poles2,
        "net": net2,
        "svc": svc2,
        "cust_out": cust2,
        "pme_poles": _filter_pole_layer(pme_poles),
        "supports_pts": _filter_pole_layer(supports_pts),
        "supports_lns": _filter_pole_layer(supports_lns),
    }


def _evaluate_layers(layers: Dict[str, Optional[gpd.GeoDataFrame]], params: Dict[str, Any]) -> Dict[str, Any]:
    usage = MBUD.usage_from_layers(
        poles=layers.get("poles"),
        net=layers.get("net"),
        svc=layers.get("svc"),
        supports_pts=layers.get("supports_pts"),
        supports_lns=layers.get("supports_lns"),
        pme_poles=layers.get("pme_poles"),
        cust_out=layers.get("cust_out"),
    )
    return MBUD.evaluate(usage, params)


def _layers_to_row_dicts(layer: Optional[gpd.GeoDataFrame]) -> List[Dict[str, Any]]:
    if layer is None or layer.empty:
        return []
    rows: List[Dict[str, Any]] = []
    for _, row in layer.iterrows():
        rows.append(dict(row))
    return rows


def _rows_to_gdf(rows: List[Dict[str, Any]], template: Optional[gpd.GeoDataFrame], epsg: int, columns: Sequence[str]) -> gpd.GeoDataFrame:
    crs = getattr(template, "crs", None) or (f"EPSG:{epsg}" if int(epsg or 0) > 0 else None)
    if rows:
        return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    return gpd.GeoDataFrame({name: [] for name in columns}, geometry="geometry", crs=crs)


def _edge_length_from_row(row: Dict[str, Any]) -> float:
    length = None
    try:
        raw = row.get("len_m", None)
        if raw not in (None, ""):
            val = float(raw)
            if val > 1e-9:
                length = val
    except Exception:
        length = None
    if length is None:
        try:
            geom = row.get("geometry", None)
            val = float(getattr(geom, "length", 0.0) or 0.0)
            if val > 1e-9:
                length = val
        except Exception:
            length = None
    return float(length or 0.0)


def _build_graph(net: gpd.GeoDataFrame) -> Tuple[nx.Graph, Dict[str, Dict[str, Any]]]:
    G = nx.Graph()
    edge_meta: Dict[str, Dict[str, Any]] = {}
    if net is None or net.empty:
        return G, edge_meta
    a_col, b_col = _endpoint_columns(net)
    eid_col = _edge_id_column(net)
    for idx, row in net.iterrows():
        if not a_col or not b_col:
            continue
        a = str(row.get(a_col, "") or "").strip()
        b = str(row.get(b_col, "") or "").strip()
        if not a or not b or a == b:
            continue
        eid = str(row.get(eid_col, "") or "").strip() if eid_col else f"E{idx:06d}"
        row_dict = dict(row)
        length = _edge_length_from_row(row_dict)
        trunk = _is_trunk_row(dict(row))
        G.add_edge(a, b, edge_id=eid, weight=max(0.0, length), is_trunk=trunk)
        edge_meta[eid] = {"a": a, "b": b, "length": float(length), "is_trunk": bool(trunk)}
    return G, edge_meta


def _customer_role_map(poles: gpd.GeoDataFrame, cust_out: Optional[gpd.GeoDataFrame]) -> Dict[str, str]:
    if poles is None or poles.empty or cust_out is None or cust_out.empty or "pole_id" not in poles.columns or "pole_id" not in cust_out.columns:
        return {}
    role_map = {}
    pole_roles = {}
    if "pole_role" in poles.columns:
        for row in poles.itertuples(index=False):
            pid = str(getattr(row, "pole_id", "") or "").strip()
            if pid:
                pole_roles[pid] = str(getattr(row, "pole_role", "") or "").strip().upper()
    for row in cust_out.itertuples(index=False):
        cid = str(getattr(row, "cust_id", "") or "").strip()
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if cid:
            role_map[cid] = pole_roles.get(pid, "")
    return role_map


def _root_ids(ctx: Dict[str, Any], poles: gpd.GeoDataFrame, G: nx.Graph) -> List[str]:
    roots = [str(x).strip() for x in (ctx.get("stage7_root_pole_ids") or []) if str(x).strip()]
    roots = [r for r in roots if r in G]
    if roots:
        return sorted(dict.fromkeys(roots))
    if "pole_role" in poles.columns and "pole_id" in poles.columns:
        roots = poles.loc[poles["pole_role"].astype(str).str.upper() == "TRUNK", "pole_id"].astype(str).tolist()
        roots = [r for r in roots if r in G]
        if roots:
            return sorted(dict.fromkeys(roots))
    return [sorted(G.nodes)[0]] if G.number_of_nodes() > 0 else []


def _dijkstra_tree(
    G: nx.Graph,
    roots: Sequence[str],
) -> Tuple[Dict[str, Optional[str]], Dict[str, Optional[str]], Dict[str, float], Dict[str, str], Dict[str, List[str]]]:
    parent: Dict[str, Optional[str]] = {r: None for r in roots}
    parent_edge: Dict[str, Optional[str]] = {r: None for r in roots}
    dist: Dict[str, float] = {r: 0.0 for r in roots}
    root_of: Dict[str, str] = {r: r for r in roots}
    heap: List[Tuple[float, str, str]] = [(0.0, str(r), str(r)) for r in sorted(roots)]
    while heap:
        cur_dist, node, root_id = heapq.heappop(heap)
        if cur_dist > dist.get(node, float("inf")) + 1e-9:
            continue
        for nbr in sorted(G.neighbors(node)):
            data = G.get_edge_data(node, nbr) or {}
            edge_len = float(data.get("weight", 0.0) or 0.0)
            alt = cur_dist + edge_len
            known = dist.get(nbr, float("inf"))
            better = alt + 1e-9 < known
            tie = (
                nbr not in parent
                and abs(alt - known) <= 1e-9
                and (node, root_id) < (parent.get(nbr) or "~", root_of.get(nbr) or "~")
            )
            if better or tie:
                dist[nbr] = alt
                parent[nbr] = node
                parent_edge[nbr] = str(data.get("edge_id", "") or "")
                root_of[nbr] = root_id
                heapq.heappush(heap, (alt, nbr, root_id))
    children: Dict[str, List[str]] = defaultdict(list)
    for node, par in parent.items():
        if par:
            children[par].append(node)
    for node in children:
        children[node] = sorted(children[node])
    return parent, parent_edge, dist, root_of, children


def _protected_trunk_nodes(poles: gpd.GeoDataFrame, G: nx.Graph) -> Set[str]:
    protected: Set[str] = set()
    if "pole_role" in poles.columns and "pole_id" in poles.columns:
        for row in poles.itertuples(index=False):
            if str(getattr(row, "pole_role", "") or "").strip().upper() == "TRUNK":
                protected.add(str(getattr(row, "pole_id", "") or "").strip())
    for a, b, data in G.edges(data=True):
        if bool(data.get("is_trunk")):
            protected.add(str(a))
            protected.add(str(b))
    return {x for x in protected if x}


def _support_counts_by_pole(
    supports_pts: Optional[gpd.GeoDataFrame],
    supports_lns: Optional[gpd.GeoDataFrame],
) -> Tuple[Counter, Counter, Counter]:
    total: Counter = Counter()
    stays: Counter = Counter()
    struts: Counter = Counter()
    support_layer = supports_lns if supports_lns is not None and not supports_lns.empty else supports_pts
    if support_layer is None or support_layer.empty or "pole_id" not in support_layer.columns:
        return total, stays, struts
    type_fields = [name for name in ("sup_type", "support_type", "type", "kind") if name in support_layer.columns]
    for row in support_layer.itertuples(index=False):
        try:
            if int(float(getattr(row, "manual_req", 0) or 0)) == 1:
                continue
        except Exception:
            pass
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if not pid:
            continue
        total[pid] += 1
        text = " ".join(str(getattr(row, name, "") or "") for name in type_fields).strip().lower()
        if "strut" in text:
            struts[pid] += 1
        else:
            stays[pid] += 1
    return total, stays, struts


def _pole_metric_flags(poles: gpd.GeoDataFrame) -> Dict[str, Dict[str, int]]:
    flags: Dict[str, Dict[str, int]] = {}
    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return flags
    for row in poles.itertuples(index=False):
        pid = str(getattr(row, "pole_id", "") or "").strip()
        if not pid:
            continue
        role = str(getattr(row, "pole_role", "") or "").strip().upper()
        feeder = 0
        try:
            feeder = 1 if int(float(getattr(row, "is_feeder", 0) or 0)) == 1 else 0
        except Exception:
            feeder = 0
        flags[pid] = {
            "trunk_poles": 1 if role == "TRUNK" else 0,
            "feeder_poles": 1 if (feeder == 1 or role == "FEEDER") else 0,
            "service_poles": 1 if role == "SERVICE" else 0,
        }
    return flags


def _tree_walk(
    roots: Sequence[str],
    children: Dict[str, List[str]],
) -> Tuple[List[str], Dict[str, int], Dict[str, int], List[str]]:
    order: List[str] = []
    postorder: List[str] = []
    tin: Dict[str, int] = {}
    tout: Dict[str, int] = {}

    def _dfs(node: str) -> None:
        tin[node] = len(order)
        order.append(node)
        for child in sorted(children.get(node, [])):
            _dfs(child)
        tout[node] = len(order) - 1
        postorder.append(node)

    for root in sorted(dict.fromkeys([str(x) for x in roots if str(x)])):
        if root not in tin:
            _dfs(root)
    return order, tin, tout, postorder


def _candidate_subtrees(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    svc: Optional[gpd.GeoDataFrame],
    cust_out: Optional[gpd.GeoDataFrame],
    pme_poles: Optional[gpd.GeoDataFrame],
    supports_pts: Optional[gpd.GeoDataFrame],
    supports_lns: Optional[gpd.GeoDataFrame],
    ctx: Dict[str, Any],
    scope: str,
    protect_trunk: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    if poles.empty or net.empty or "pole_id" not in poles.columns:
        return []
    G, edge_meta = _build_graph(net)
    if G.number_of_edges() == 0:
        return []
    roots = _root_ids(ctx, poles, G)
    if not roots:
        return []
    parent, parent_edge, dist, _root_of, children = _dijkstra_tree(G, roots)
    served_counts, cust_ids_by_pole = _served_counts_by_pole(cust_out)
    served_value_by_pole, critical_by_pole = _served_value_by_pole(cust_out)
    svc_len_by_pole = _service_len_by_pole(svc)
    pme_ids = set(pme_poles["pole_id"].astype(str).tolist()) if pme_poles is not None and not pme_poles.empty and "pole_id" in pme_poles.columns else set()
    support_ids, stay_ids, strut_ids = _support_counts_by_pole(supports_pts, supports_lns)
    pole_flags = _pole_metric_flags(poles)
    protect_trunk = (scope == "FEEDERS_ONLY") if protect_trunk is None else bool(protect_trunk)
    protected_nodes = _protected_trunk_nodes(poles, G) if protect_trunk else set()
    order, tin, tout, postorder = _tree_walk(roots, children)
    downstream_customers: Counter = Counter()
    downstream_service: Counter = Counter()
    downstream_poles: Counter = Counter()
    downstream_value: Counter = Counter()
    downstream_critical: Counter = Counter()
    downstream_pme: Counter = Counter()
    downstream_supports: Counter = Counter()
    downstream_stays: Counter = Counter()
    downstream_struts: Counter = Counter()
    downstream_trunk_cable: Counter = Counter()
    downstream_feeder_cable: Counter = Counter()
    downstream_leaves: Counter = Counter()
    downstream_served_poles: Counter = Counter()
    downstream_protected: Counter = Counter()

    for node in postorder:
        direct_customers = int(served_counts.get(node, 0) or 0)
        downstream_customers[node] += direct_customers
        downstream_value[node] += float(served_value_by_pole.get(node, 0.0) or 0.0)
        downstream_critical[node] += int(critical_by_pole.get(node, 0) or 0)
        downstream_service[node] += float(svc_len_by_pole.get(node, 0.0) or 0.0)
        downstream_poles[node] += 1
        downstream_pme[node] += 1 if node in pme_ids else 0
        downstream_supports[node] += int(support_ids.get(node, 0) or 0)
        downstream_stays[node] += int(stay_ids.get(node, 0) or 0)
        downstream_struts[node] += int(strut_ids.get(node, 0) or 0)
        downstream_served_poles[node] += 1 if direct_customers > 0 else 0
        downstream_protected[node] += 1 if node in protected_nodes else 0
        if len(children.get(node, [])) == 0:
            downstream_leaves[node] += 1

        peid = str(parent_edge.get(node, "") or "")
        if peid:
            edge_info = edge_meta.get(peid) or {}
            edge_len = float(edge_info.get("length", 0.0) or 0.0)
            if bool(edge_info.get("is_trunk")):
                downstream_trunk_cable[node] += edge_len
            else:
                downstream_feeder_cable[node] += edge_len

        for child in children.get(node, []):
            downstream_customers[node] += int(downstream_customers.get(child, 0) or 0)
            downstream_value[node] += float(downstream_value.get(child, 0.0) or 0.0)
            downstream_critical[node] += int(downstream_critical.get(child, 0) or 0)
            downstream_service[node] += float(downstream_service.get(child, 0.0) or 0.0)
            downstream_poles[node] += int(downstream_poles.get(child, 0) or 0)
            downstream_pme[node] += int(downstream_pme.get(child, 0) or 0)
            downstream_supports[node] += int(downstream_supports.get(child, 0) or 0)
            downstream_stays[node] += int(downstream_stays.get(child, 0) or 0)
            downstream_struts[node] += int(downstream_struts.get(child, 0) or 0)
            downstream_trunk_cable[node] += float(downstream_trunk_cable.get(child, 0.0) or 0.0)
            downstream_feeder_cable[node] += float(downstream_feeder_cable.get(child, 0.0) or 0.0)
            downstream_leaves[node] += int(downstream_leaves.get(child, 0) or 0)
            downstream_served_poles[node] += int(downstream_served_poles.get(child, 0) or 0)
            downstream_protected[node] += int(downstream_protected.get(child, 0) or 0)

    candidates: List[Dict[str, Any]] = []
    for node in order:
        if node in roots:
            continue
        if protect_trunk and node in protected_nodes:
            continue
        if protect_trunk and int(downstream_protected.get(node, 0) or 0) > 0:
            continue
        start = tin.get(node, -1)
        end = tout.get(node, -2)
        if start < 0 or end < start:
            continue
        subtree_nodes = list(order[start : end + 1])
        subtree_edges = [str(parent_edge.get(pid, "") or "") for pid in subtree_nodes if str(parent_edge.get(pid, "") or "")]
        customer_ids: List[str] = []
        for pid in subtree_nodes:
            customer_ids.extend(cust_ids_by_pole.get(pid, []))
        trunk_saved = float(downstream_trunk_cable.get(node, 0.0) or 0.0)
        feeder_saved = float(downstream_feeder_cable.get(node, 0.0) or 0.0)
        svc_saved = float(downstream_service.get(node, 0.0) or 0.0)
        pole_metrics = {"trunk_poles": 0, "feeder_poles": 0, "service_poles": 0}
        for pid in subtree_nodes:
            metric_row = pole_flags.get(pid) or {}
            for name in pole_metrics:
                pole_metrics[name] += int(metric_row.get(name, 0) or 0)
        candidates.append(
            {
                "cut_node_id": node,
                "leaf_id": node,
                "node_ids": subtree_nodes,
                "edge_ids": subtree_edges,
                "customers_lost": int(downstream_customers.get(node, 0) or 0),
                "customer_value_lost": float(downstream_value.get(node, 0.0) or 0.0),
                "critical_customers_lost": int(downstream_critical.get(node, 0) or 0),
                "customer_ids": sorted(dict.fromkeys([cid for cid in customer_ids if cid])),
                "pole_count": int(downstream_poles.get(node, 0) or 0),
                "served_pole_count": int(downstream_served_poles.get(node, 0) or 0),
                "leaf_count": int(downstream_leaves.get(node, 0) or 0),
                "direct_customers": int(served_counts.get(node, 0) or 0),
                "trunk_cable_saved_m": float(trunk_saved),
                "feeder_cable_saved_m": float(feeder_saved),
                "cable_saved_m": float(trunk_saved + feeder_saved),
                "service_saved_m": float(svc_saved),
                "support_saved": int(downstream_supports.get(node, 0) or 0),
                "stays_saved": int(downstream_stays.get(node, 0) or 0),
                "struts_saved": int(downstream_struts.get(node, 0) or 0),
                "pme_saved": int(downstream_pme.get(node, 0) or 0),
                "trunk_poles_saved": int(pole_metrics["trunk_poles"]),
                "feeder_poles_saved": int(pole_metrics["feeder_poles"]),
                "service_poles_saved": int(pole_metrics["service_poles"]),
                "distance_from_root_m": float(dist.get(node, 0.0) or 0.0),
            }
        )
    return candidates


def _candidate_trim_packets(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    svc: Optional[gpd.GeoDataFrame],
    cust_out: Optional[gpd.GeoDataFrame],
    pme_poles: Optional[gpd.GeoDataFrame],
    supports_pts: Optional[gpd.GeoDataFrame],
    supports_lns: Optional[gpd.GeoDataFrame],
    ctx: Dict[str, Any],
    scope: str,
    protect_trunk: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    if poles.empty or net.empty or "pole_id" not in poles.columns:
        return []
    G, edge_meta = _build_graph(net)
    if G.number_of_edges() == 0:
        return []
    roots = _root_ids(ctx, poles, G)
    if not roots:
        return []
    parent, parent_edge, dist, _root_of, children = _dijkstra_tree(G, roots)
    served_counts, cust_ids_by_pole = _served_counts_by_pole(cust_out)
    served_value_by_pole, critical_by_pole = _served_value_by_pole(cust_out)
    svc_len_by_pole = _service_len_by_pole(svc)
    pme_ids = set(pme_poles["pole_id"].astype(str).tolist()) if pme_poles is not None and not pme_poles.empty and "pole_id" in pme_poles.columns else set()
    support_ids, stay_ids, strut_ids = _support_counts_by_pole(supports_pts, supports_lns)
    pole_flags = _pole_metric_flags(poles)
    protect_trunk = (scope == "FEEDERS_ONLY") if protect_trunk is None else bool(protect_trunk)
    protected_nodes = _protected_trunk_nodes(poles, G) if protect_trunk else set()
    roots_set = set(str(x) for x in roots if str(x))

    def _direct_customers(node_id: str) -> int:
        return int(served_counts.get(node_id, 0) or 0)

    leaves = sorted([node for node in G.nodes if node not in roots_set and len(children.get(node, [])) == 0])
    packets: List[Dict[str, Any]] = []
    seen_signatures: Set[Tuple[str, ...]] = set()
    for leaf in leaves:
        if protect_trunk and leaf in protected_nodes:
            continue
        packet_nodes: List[str] = [leaf]
        current = leaf
        while True:
            parent_id = str(parent.get(current, "") or "").strip()
            if not parent_id or parent_id in roots_set:
                break
            if protect_trunk and parent_id in protected_nodes:
                break
            if len(children.get(parent_id, [])) != 1:
                break
            if _direct_customers(parent_id) > 0:
                break
            packet_nodes.append(parent_id)
            current = parent_id

        signature = tuple(sorted(packet_nodes))
        if not signature or signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        customer_ids: List[str] = []
        trunk_saved = 0.0
        feeder_saved = 0.0
        service_saved = 0.0
        support_saved = 0
        stays_saved = 0
        struts_saved = 0
        pme_saved = 0
        served_pole_count = 0
        customer_value_lost = 0.0
        critical_lost = 0
        pole_metrics = {"trunk_poles": 0, "feeder_poles": 0, "service_poles": 0}
        for node_id in packet_nodes:
            customer_ids.extend(cust_ids_by_pole.get(node_id, []))
            customer_value_lost += float(served_value_by_pole.get(node_id, 0.0) or 0.0)
            critical_lost += int(critical_by_pole.get(node_id, 0) or 0)
            service_saved += float(svc_len_by_pole.get(node_id, 0.0) or 0.0)
            support_saved += int(support_ids.get(node_id, 0) or 0)
            stays_saved += int(stay_ids.get(node_id, 0) or 0)
            struts_saved += int(strut_ids.get(node_id, 0) or 0)
            pme_saved += 1 if node_id in pme_ids else 0
            if _direct_customers(node_id) > 0:
                served_pole_count += 1
            metric_row = pole_flags.get(node_id) or {}
            for name in pole_metrics:
                pole_metrics[name] += int(metric_row.get(name, 0) or 0)
            peid = str(parent_edge.get(node_id, "") or "")
            if peid:
                edge_info = edge_meta.get(peid) or {}
                edge_len = float(edge_info.get("length", 0.0) or 0.0)
                if bool(edge_info.get("is_trunk")):
                    trunk_saved += edge_len
                else:
                    feeder_saved += edge_len

        cut_node_id = packet_nodes[-1]
        packets.append(
            {
                "cut_node_id": cut_node_id,
                "leaf_id": leaf,
                "node_ids": list(packet_nodes),
                "edge_ids": [str(parent_edge.get(node_id, "") or "") for node_id in packet_nodes if str(parent_edge.get(node_id, "") or "")],
                "customers_lost": int(sum(_direct_customers(node_id) for node_id in packet_nodes)),
                "customer_value_lost": float(customer_value_lost),
                "critical_customers_lost": int(critical_lost),
                "customer_ids": sorted(dict.fromkeys([cid for cid in customer_ids if cid])),
                "pole_count": int(len(packet_nodes)),
                "served_pole_count": int(served_pole_count),
                "leaf_count": 1,
                "direct_customers": int(_direct_customers(leaf)),
                "trunk_cable_saved_m": float(trunk_saved),
                "feeder_cable_saved_m": float(feeder_saved),
                "cable_saved_m": float(trunk_saved + feeder_saved),
                "service_saved_m": float(service_saved),
                "support_saved": int(support_saved),
                "stays_saved": int(stays_saved),
                "struts_saved": int(struts_saved),
                "pme_saved": int(pme_saved),
                "trunk_poles_saved": int(pole_metrics["trunk_poles"]),
                "feeder_poles_saved": int(pole_metrics["feeder_poles"]),
                "service_poles_saved": int(pole_metrics["service_poles"]),
                "distance_from_root_m": float(dist.get(leaf, 0.0) or 0.0),
            }
        )
    return packets


def _candidate_relief_score(candidate: Dict[str, Any], overages: Dict[str, Any]) -> Tuple[float, ...]:
    feeder_saved = float(candidate.get("feeder_cable_saved_m", candidate.get("cable_saved_m", 0.0)) or 0.0)
    trunk_saved = float(candidate.get("trunk_cable_saved_m", 0.0) or 0.0)
    service_saved = float(candidate.get("service_saved_m", 0.0) or 0.0)
    pole_saved = float(candidate.get("pole_count", 0) or 0)
    score = 0.0
    matched_metrics = 0
    if "feeder_cable_m" in overages and feeder_saved > 0.0:
        matched_metrics += 1
        score += min(float(overages.get("feeder_cable_m", 0.0) or 0.0), feeder_saved)
    if "trunk_cable_m" in overages and trunk_saved > 0.0:
        matched_metrics += 1
        score += min(float(overages.get("trunk_cable_m", 0.0) or 0.0), trunk_saved)
    if "service_cable_m" in overages and service_saved > 0.0:
        matched_metrics += 1
        score += min(float(overages.get("service_cable_m", 0.0) or 0.0), service_saved)
    for metric_name, field_name in (
        ("total_poles", "pole_count"),
        ("trunk_poles", "trunk_poles_saved"),
        ("feeder_poles", "feeder_poles_saved"),
        ("service_poles", "service_poles_saved"),
        ("stays", "stays_saved"),
        ("struts", "struts_saved"),
        ("pme_kits", "pme_saved"),
        ("meters", "customers_lost"),
        ("one_phase_meters", "customers_lost"),
        ("three_phase_meters", "customers_lost"),
        ("ready_boards_1ph_16a", "customers_lost"),
        ("ready_boards_1ph_32a", "customers_lost"),
        ("ready_boards_3ph_32a", "customers_lost"),
        ("security_lights", "pole_count"),
        ("surge_arrestor_kits", "pole_count"),
    ):
        if metric_name in overages:
            matched_metrics += 1
            score += min(float(overages.get(metric_name, 0.0) or 0.0), float(candidate.get(field_name, 0.0) or 0.0))
    return (
        float(score),
        float(feeder_saved + trunk_saved),
        float(service_saved),
        float(pole_saved),
        float(candidate.get("distance_from_root_m", 0.0) or 0.0),
        float(matched_metrics),
    )


def _candidate_has_active_relief(candidate: Dict[str, Any], overages: Dict[str, Any]) -> bool:
    try:
        return float(_candidate_relief_score(candidate, overages)[0]) > 1e-9
    except Exception:
        return False


def _apply_candidate(
    layers: Dict[str, Optional[gpd.GeoDataFrame]],
    candidate: Dict[str, Any],
) -> Dict[str, Optional[gpd.GeoDataFrame]]:
    poles = layers["poles"]
    net = layers["net"]
    assert poles is not None and net is not None
    retained_poles = set(poles["pole_id"].astype(str).tolist()) - set(str(x) for x in candidate.get("node_ids", []) if str(x))
    retained_edges = None
    eid_col = _edge_id_column(net)
    if eid_col:
        retained_edges = set(net[eid_col].astype(str).tolist()) - set(str(x) for x in candidate.get("edge_ids", []) if str(x))
    return _filter_layers_for_retained_poles(
        poles=poles,
        net=net,
        retained_poles=retained_poles,
        retained_edges=retained_edges,
        svc=layers.get("svc"),
        cust_out=layers.get("cust_out"),
        pme_poles=layers.get("pme_poles"),
        supports_pts=layers.get("supports_pts"),
        supports_lns=layers.get("supports_lns"),
    )


def _prune_empty_feeder_tails(
    *,
    layers: Dict[str, Optional[gpd.GeoDataFrame]],
    ctx: Dict[str, Any],
) -> Tuple[Dict[str, Optional[gpd.GeoDataFrame]], Dict[str, Any]]:
    work = {key: (value.copy() if value is not None else None) for key, value in layers.items()}
    history: List[Dict[str, Any]] = []
    while True:
        poles = work.get("poles")
        net = work.get("net")
        if poles is None or net is None or poles.empty or net.empty:
            break
        candidates = _candidate_trim_packets(
            poles=poles,
            net=net,
            svc=work.get("svc"),
            cust_out=work.get("cust_out"),
            pme_poles=work.get("pme_poles"),
            supports_pts=work.get("supports_pts"),
            supports_lns=work.get("supports_lns"),
            ctx=ctx,
            scope="FEEDERS_ONLY",
            protect_trunk=True,
        )
        candidates = [
            c
            for c in candidates
            if int(c.get("customers_lost", 0) or 0) == 0
            and float(c.get("service_saved_m", 0.0) or 0.0) <= 1e-9
            and float(c.get("feeder_cable_saved_m", 0.0) or 0.0) > 1e-9
        ]
        if not candidates:
            break
        candidates.sort(
            key=lambda c: (
                -float(c.get("feeder_cable_saved_m", 0.0) or 0.0),
                -int(c.get("pole_count", 0) or 0),
                -float(c.get("distance_from_root_m", 0.0) or 0.0),
                str(c.get("cut_node_id", c.get("leaf_id", ""))),
            )
        )
        chosen = candidates[0]
        work = _apply_candidate(work, chosen)
        history.append(
            {
                "cut_node_id": str(chosen.get("cut_node_id", "") or ""),
                "leaf_id": str(chosen.get("leaf_id", "") or ""),
                "pole_count": int(chosen.get("pole_count", 0) or 0),
                "feeder_cable_saved_m": float(chosen.get("feeder_cable_saved_m", 0.0) or 0.0),
                "customers_lost": 0,
            }
        )
    return work, {
        "trimmed": int(len(history)),
        "history": history,
        "poles_removed": int(sum(int(item.get("pole_count", 0) or 0) for item in history)),
        "feeder_cable_saved_m": float(sum(float(item.get("feeder_cable_saved_m", 0.0) or 0.0) for item in history)),
    }


def _service_trim_metrics_supported(report: Dict[str, Any]) -> bool:
    active = _active_overage_metrics(report)
    return bool(active) and active.issubset(SERVICE_TRIM_METRICS)


def _select_service_trim_plan(
    *,
    layers: Dict[str, Optional[gpd.GeoDataFrame]],
    params: Dict[str, Any],
    ctx: Dict[str, Any],
    report: Dict[str, Any],
) -> Tuple[Dict[str, Optional[gpd.GeoDataFrame]], Dict[str, Any]]:
    work = {key: (value.copy() if value is not None else None) for key, value in layers.items()}
    svc = work.get("svc")
    cust_out = work.get("cust_out")
    poles = work.get("poles")
    if svc is None or cust_out is None or svc.empty or cust_out.empty or poles is None or poles.empty:
        return work, {"trimmed": 0, "history": [], "final_report": report, "strategy": "service"}
    if not _service_trim_metrics_supported(report):
        return work, {"trimmed": 0, "history": [], "final_report": report, "strategy": "service"}

    svc_rows = _layers_to_row_dicts(svc)
    cust_rows = _layers_to_row_dicts(cust_out)
    new_svc_rows, new_cust_rows, trim_stats = MBUD.trim_service_rows_to_budget(
        svc_rows=svc_rows,
        cust_rows=cust_rows,
        params=params,
    )
    dropped_ids = sorted({str(x).strip() for x in (trim_stats.get("dropped_customer_ids") or []) if str(x).strip()})
    if not dropped_ids:
        return work, {"trimmed": 0, "history": [], "final_report": report, "strategy": "service"}

    role_map = _customer_role_map(poles, cust_out)
    svc2 = _rows_to_gdf(new_svc_rows, svc, 0, ["cust_id", "pole_id", "len_m", "geometry"])
    cust2 = _rows_to_gdf(new_cust_rows, cust_out, 0, ["cust_id", "pole_id", "served", "svc_len_m", "svc_exc", "status", "geometry"])
    work["svc"] = svc2
    work["cust_out"] = cust2
    work, cleanup_stats = _prune_empty_feeder_tails(layers=work, ctx=ctx)
    final_report = _evaluate_layers(work, params)
    return work, {
        "trimmed": int(trim_stats.get("trimmed", 0) or 0),
        "history": [
            {
                "strategy": "service_trim",
                "dropped_customer_ids": dropped_ids,
                "dropped_count": int(trim_stats.get("trimmed", 0) or 0),
                "used_before": float(trim_stats.get("used_before", 0.0) or 0.0),
                "used_after": float(trim_stats.get("used_after", 0.0) or 0.0),
                "used_after_by_metric": dict(trim_stats.get("used_after_by_metric", {}) or {}),
                "dropped_roles": dict(Counter(role_map.get(cid, "UNKNOWN") or "UNKNOWN" for cid in dropped_ids)),
                "cleanup": cleanup_stats,
            }
        ],
        "dropped_customer_ids": dropped_ids,
        "cleanup": cleanup_stats,
        "final_report": final_report,
        "strategy": "service",
    }


def _select_trim_plan(
    *,
    layers: Dict[str, Optional[gpd.GeoDataFrame]],
    params: Dict[str, Any],
    ctx: Dict[str, Any],
    scope: str,
) -> Tuple[Dict[str, Optional[gpd.GeoDataFrame]], Dict[str, Any]]:
    work = {key: (value.copy() if value is not None else None) for key, value in layers.items()}
    report = _evaluate_layers(work, params)
    history: List[Dict[str, Any]] = []
    if str(report.get("status", "OK")).upper() == "OK":
        return work, {"trimmed": 0, "history": history, "scope": scope, "final_report": report}
    while str(report.get("status", "OK")).upper() != "OK":
        current_overages = dict(report.get("overages", {}) or {})
        protect_trunk = (scope == "FEEDERS_ONLY") or (not _trunk_metric_overage_active(report))
        use_customer_value = _weighted_customer_mode(work.get("cust_out"))
        candidates = _candidate_trim_packets(
            poles=work["poles"],
            net=work["net"],
            svc=work.get("svc"),
            cust_out=work.get("cust_out"),
            pme_poles=work.get("pme_poles"),
            supports_pts=work.get("supports_pts"),
            supports_lns=work.get("supports_lns"),
            ctx=ctx,
            scope=scope,
            protect_trunk=protect_trunk,
        )
        candidates = [c for c in candidates if _candidate_has_active_relief(c, current_overages)]
        if not candidates:
            break
        if use_customer_value:
            min_value_loss = min(float(c.get("customer_value_lost", c.get("customers_lost", 0.0)) or 0.0) for c in candidates)
            bucket = [c for c in candidates if abs(float(c.get("customer_value_lost", c.get("customers_lost", 0.0)) or 0.0) - min_value_loss) <= 1e-9]
            min_critical_loss = min(int(c.get("critical_customers_lost", 0) or 0) for c in bucket)
            bucket = [c for c in bucket if int(c.get("critical_customers_lost", 0) or 0) == min_critical_loss]
            min_loss = min(int(c.get("customers_lost", 0) or 0) for c in bucket)
            bucket = [c for c in bucket if int(c.get("customers_lost", 0) or 0) == min_loss]
        else:
            min_loss = min(int(c.get("customers_lost", 0) or 0) for c in candidates)
            bucket = [c for c in candidates if int(c.get("customers_lost", 0) or 0) == min_loss]
        bucket.sort(
            key=lambda c: (
                -_candidate_relief_score(c, current_overages)[0],
                -_candidate_relief_score(c, current_overages)[5],
                -float(c.get("cable_saved_m", 0.0) or 0.0),
                -float(c.get("service_saved_m", 0.0) or 0.0),
                -int(c.get("pole_count", 0) or 0),
                -float(c.get("distance_from_root_m", 0.0) or 0.0),
                str(c.get("cut_node_id", c.get("leaf_id", ""))),
            )
        )
        chosen = bucket[0]
        work = _apply_candidate(work, chosen)
        report = _evaluate_layers(work, params)
        history.append(
            {
                "cut_node_id": str(chosen.get("cut_node_id", "") or ""),
                "leaf_id": str(chosen.get("leaf_id", "")),
                "customers_lost": int(chosen.get("customers_lost", 0) or 0),
                "customer_value_lost": float(chosen.get("customer_value_lost", 0.0) or 0.0),
                "critical_customers_lost": int(chosen.get("critical_customers_lost", 0) or 0),
                "customer_ids": list(chosen.get("customer_ids", []) or []),
                "pole_count": int(chosen.get("pole_count", 0) or 0),
                "served_pole_count": int(chosen.get("served_pole_count", 0) or 0),
                "leaf_count": int(chosen.get("leaf_count", 0) or 0),
                "direct_customers": int(chosen.get("direct_customers", 0) or 0),
                "trunk_cable_saved_m": float(chosen.get("trunk_cable_saved_m", 0.0) or 0.0),
                "feeder_cable_saved_m": float(chosen.get("feeder_cable_saved_m", 0.0) or 0.0),
                "cable_saved_m": float(chosen.get("cable_saved_m", 0.0) or 0.0),
                "service_saved_m": float(chosen.get("service_saved_m", 0.0) or 0.0),
                "support_saved": int(chosen.get("support_saved", 0) or 0),
                "stays_saved": int(chosen.get("stays_saved", 0) or 0),
                "struts_saved": int(chosen.get("struts_saved", 0) or 0),
                "pme_saved": int(chosen.get("pme_saved", 0) or 0),
                "trunk_poles_saved": int(chosen.get("trunk_poles_saved", 0) or 0),
                "feeder_poles_saved": int(chosen.get("feeder_poles_saved", 0) or 0),
                "service_poles_saved": int(chosen.get("service_poles_saved", 0) or 0),
                "remaining_overages": dict(report.get("overages", {}) or {}),
            }
        )
    return work, {
        "trimmed": int(len(history)),
        "history": history,
        "scope": scope,
        "final_report": report,
    }


def _overage_total(report: Dict[str, Any]) -> float:
    overages = dict((report or {}).get("overages", {}) or {})
    total = 0.0
    for value in overages.values():
        try:
            total += max(0.0, float(value or 0.0))
        except Exception:
            pass
    return float(total)


def _core_layers(ctx: Dict[str, Any], epsg: int) -> Dict[str, Optional[gpd.GeoDataFrame]]:
    final_dir = str(ctx.get("final_dir") or "").strip()
    net_path = _net_path(ctx)

    def _load_first(label: str, *names: str) -> Optional[gpd.GeoDataFrame]:
        for name in names:
            path = os.path.join(final_dir, name)
            if not os.path.exists(path):
                continue
            layer = _load_layer(path, epsg, ctx, label, optional=True)
            if layer is not None:
                return layer
        return None

    return {
        "poles": _load_layer(os.path.join(final_dir, "poles_all.shp"), epsg, ctx, "poles_all"),
        "net": _load_layer(net_path, epsg, ctx, "net_stage10a"),
        "svc": _load_layer(os.path.join(final_dir, "svc_cbl.shp"), epsg, ctx, "svc_cbl", optional=True),
        "cust_out": _load_layer(os.path.join(final_dir, "cust_out.shp"), epsg, ctx, "cust_out", optional=True),
        "pme_poles": _load_layer(os.path.join(final_dir, "pme_poles.shp"), epsg, ctx, "pme_poles", optional=True),
        "supports_pts": _load_first("supports_pts", "stays_points.shp", "supports_points.shp", "supports_pts.shp"),
        "supports_lns": _load_first("supports_lns", "stays_lines.shp", "supports_lines.shp", "supports_lns.shp"),
    }


def _write_trimmed_core(ctx: Dict[str, Any], layers: Dict[str, Optional[gpd.GeoDataFrame]]) -> None:
    poles = layers.get("poles")
    net = layers.get("net")
    if poles is None or net is None:
        raise RuntimeError("Stage10A: cannot write trimmed core layers without poles and net.")
    final_dir = str(ctx.get("final_dir") or "").strip()
    inter_dir = str(ctx.get("inter_dir") or "").strip()
    poles_path = os.path.join(final_dir, "poles_all.shp")
    net_work_path = os.path.join(inter_dir, "net_work.shp")
    net_final_path = os.path.join(final_dir, "net_lns.shp")
    U._write_shp(poles, poles_path)
    U._write_shp(net, net_work_path)
    U._write_shp(net, net_final_path)
    ctx["stage10a_trimmed_poles_shp"] = poles_path
    ctx["stage10a_trimmed_net_shp"] = net_work_path
    ctx["net_work_shp"] = net_work_path
    ctx["net_lns_shp"] = net_final_path


def _accept_best_effort(
    ctx: Dict[str, Any],
    report: Dict[str, Any],
    reason: str,
    pass_logs: List[Dict[str, Any]],
    *,
    service_trimmed_total: int = 0,
) -> Dict[str, Any]:
    overages = dict(report.get("overages", {}) or {})
    message = (
        "Stage10A best effort: design remains over material limits because it cannot be pruned lower without violating trim rules. "
        f"Reason={reason}. Remaining overages: {overages}"
    )
    ctx["stage10a_material_trim_history"] = pass_logs
    ctx["stage10a_material_trimmed"] = int(sum(int(p.get("trimmed_branches", 0) or 0) for p in pass_logs))
    ctx["stage10a_material_service_trimmed"] = int(service_trimmed_total)
    ctx["stage10a_material_status_after"] = str(report.get("status", "OVER_LIMIT"))
    ctx["stage10a_material_overages_after"] = overages
    ctx["stage10a_material_trim_blocked"] = 1
    ctx["stage10a_material_trim_reason"] = str(reason)
    ctx["stage10a_best_effort_proceeded"] = 1
    ctx["stage10a_best_effort_notice"] = message
    ctx.pop("error", None)
    U._log(ctx, f"WARNING: {message}")
    U._write_json(ctx["run_settings_path"], ctx)
    return {**ctx, "status": "OK"}


def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._fail(ctx, "Stage10A: crs_epsg missing/invalid.")

        layers = _core_layers(ctx, epsg)
        report = _evaluate_layers(layers, params)
        final_dir = str(ctx.get("final_dir") or "").strip()
        json_path, _csv_path = MBUD.write_reports(report, final_dir)
        ctx["materials_budget_report_json"] = json_path
        ctx.pop("materials_budget_report_csv", None)
        ctx["stage10a_material_scope"] = _trim_scope_for_report(ctx, report)
        ctx["stage10a_material_status_before"] = str(report.get("status", "OK"))
        ctx["stage10a_material_overages_before"] = dict(report.get("overages", {}) or {})
        ctx["stage10a_best_effort_proceeded"] = 0
        ctx.pop("stage10a_best_effort_notice", None)
        if not MBUD.is_enforcing(params):
            ctx["stage10a_material_trimmed"] = 0
            ctx["stage10a_material_status_after"] = str(report.get("status", "OK"))
            U._log(ctx, "Stage10A: material trimming skipped because enforcement is disabled.")
            U._write_json(ctx["run_settings_path"], ctx)
            return {**ctx, "status": "OK"}

        if str(report.get("status", "OK")).upper() == "OK":
            ctx["stage10a_material_trimmed"] = 0
            ctx["stage10a_material_status_after"] = "OK"
            U._log(ctx, "Stage10A: design is already within material limits; no trimming needed.")
            U._write_json(ctx["run_settings_path"], ctx)
            return {**ctx, "status": "OK"}

        scope = _trim_scope_for_report(ctx, report)
        pass_logs: List[Dict[str, Any]] = []
        service_trimmed_total = 0
        existing_excluded = {str(x).strip() for x in (ctx.get("stage10a_material_excluded_customer_ids") or []) if str(x).strip()} if isinstance(ctx.get("stage10a_material_excluded_customer_ids"), (list, tuple, set)) else set()
        max_passes = 24
        for pass_no in range(1, max_passes + 1):
            layers = _core_layers(ctx, epsg)
            plan_layers, plan_stats = _select_trim_plan(layers=layers, params=params, ctx=ctx, scope=scope)
            trimmed = int(plan_stats.get("trimmed", 0) or 0)
            planned_report = plan_stats.get("final_report", {}) or {}
            overage_before_refresh = _overage_total(report)
            if trimmed <= 0:
                service_layers, service_stats = _select_service_trim_plan(
                    layers=layers,
                    params=params,
                    ctx=ctx,
                    report=report,
                )
                trimmed = int(service_stats.get("trimmed", 0) or 0)
                if trimmed <= 0:
                    return _accept_best_effort(
                        ctx,
                        report,
                        "no_prunable_subtrees",
                        pass_logs,
                        service_trimmed_total=service_trimmed_total,
                    )
                plan_layers = service_layers
                plan_stats = service_stats
                planned_report = service_stats.get("final_report", {}) or {}
                dropped_ids = {str(x).strip() for x in (service_stats.get("dropped_customer_ids") or []) if str(x).strip()}
                existing_excluded |= dropped_ids
                ctx["stage10a_material_excluded_customer_ids"] = sorted(existing_excluded)
                service_trimmed_total += int(trimmed)

            _write_trimmed_core(ctx, plan_layers)
            ctx["stage10a_refresh_pass_no"] = int(pass_no)
            ctx["stage10a_refresh_scope"] = scope
            refresh_out = _refresh_dependent_stages(ctx)
            if str(refresh_out.get("status", "")).upper() != "OK":
                return refresh_out
            ctx.update(refresh_out)

            refreshed_layers = _core_layers(ctx, epsg)
            report = _evaluate_layers(refreshed_layers, params)
            overage_after_refresh = _overage_total(report)
            json_path, _csv_path = MBUD.write_reports(report, final_dir)
            ctx["materials_budget_report_json"] = json_path
            ctx.pop("materials_budget_report_csv", None)
            pass_logs.append(
                {
                    "pass_no": int(pass_no),
                    "scope": scope,
                    "trimmed_branches": int(trimmed),
                    "strategy": str(plan_stats.get("strategy", "branch")) if trimmed > 0 else "branch",
                    "trim_history": list(plan_stats.get("history", []) or []),
                    "planned_overages_after_trim": dict(planned_report.get("overages", {}) or {}),
                    "exact_overages_after_refresh": dict(report.get("overages", {}) or {}),
                    "overage_total_before_refresh": float(overage_before_refresh),
                    "overage_total_after_refresh": float(overage_after_refresh),
                    "overage_total_delta": float(overage_before_refresh - overage_after_refresh),
                }
            )
            if str(report.get("status", "OK")).upper() == "OK":
                break
            if overage_after_refresh >= overage_before_refresh - 1e-6:
                ctx["stage10a_material_trim_reason"] = "non_monotonic_refresh"
                U._log(
                    ctx,
                    "Stage10A: stopping trim loop because refreshed overage did not improve "
                    f"(before={overage_before_refresh:.3f}, after={overage_after_refresh:.3f}, pass={pass_no}).",
                )
                break

        ctx["stage10a_material_trim_history"] = pass_logs
        ctx["stage10a_material_trimmed"] = int(sum(int(p.get("trimmed_branches", 0) or 0) for p in pass_logs))
        ctx["stage10a_material_service_trimmed"] = int(service_trimmed_total)
        ctx["stage10a_material_status_after"] = str(report.get("status", "OVER_LIMIT"))
        ctx["stage10a_material_overages_after"] = dict(report.get("overages", {}) or {})
        ctx["stage10a_material_trim_blocked"] = 0 if str(report.get("status", "OK")).upper() == "OK" else 1

        if str(report.get("status", "OK")).upper() != "OK":
            return _accept_best_effort(
                ctx,
                report,
                str(ctx.get("stage10a_material_trim_reason") or "best_effort_exhausted"),
                pass_logs,
                service_trimmed_total=service_trimmed_total,
            )

        U._log(
            ctx,
            "Stage10A: material trimming complete "
            f"(scope={scope}, branches_trimmed={ctx['stage10a_material_trimmed']}).",
        )
        ctx.pop("error", None)
        U._write_json(ctx["run_settings_path"], ctx)
        return {**ctx, "status": "OK"}
    except Exception as exc:
        return U._fail(ctx, f"Stage10A error: {exc}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run_settings", required=True)
    args = parser.parse_args()
    ctx0 = U._read_json(os.path.abspath(args.run_settings))
    out0 = run_stage(ctx0)
    print(out0.get("status"))
    if str(out0.get("status", "")).upper() != "OK":
        print(out0.get("error", ""))
