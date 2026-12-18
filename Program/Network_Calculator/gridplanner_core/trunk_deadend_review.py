from __future__ import annotations

import hashlib
import heapq
import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import geopandas as gpd
import networkx as nx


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


def _edge_length_from_row(row: Dict[str, Any]) -> float:
    try:
        raw = row.get("len_m", None)
        if raw not in (None, ""):
            val = float(raw)
            if val > 1e-9:
                return float(val)
    except Exception:
        pass
    try:
        geom = row.get("geometry", None)
        return float(getattr(geom, "length", 0.0) or 0.0)
    except Exception:
        return 0.0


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
        trunk = _is_trunk_row(row_dict)
        G.add_edge(a, b, edge_id=eid, weight=max(0.0, length), is_trunk=trunk)
        edge_meta[eid] = {"a": a, "b": b, "length": float(length), "is_trunk": bool(trunk)}
    return G, edge_meta


def _customer_counts_by_pole(
    cust_out: Optional[gpd.GeoDataFrame],
    *,
    served_only: bool,
) -> Tuple[Counter, Dict[str, List[str]]]:
    counts: Counter = Counter()
    by_pole: Dict[str, List[str]] = defaultdict(list)
    if cust_out is None or cust_out.empty or "pole_id" not in cust_out.columns or "cust_id" not in cust_out.columns:
        return counts, by_pole
    for row in cust_out.itertuples(index=False):
        pid = str(getattr(row, "pole_id", "") or "").strip()
        cid = str(getattr(row, "cust_id", "") or "").strip()
        if not pid or not cid:
            continue
        if served_only:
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
        by_pole[pid].append(cid)
    return counts, by_pole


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


def _explicit_root_ids(ctx: Dict[str, Any], G: nx.Graph) -> List[str]:
    values: List[str] = []
    for key in ("stage10_root_pole_ids", "stage10_root_poles", "stage10_roots", "stage7_root_pole_ids"):
        raw = ctx.get(key)
        if isinstance(raw, (list, tuple)):
            values.extend(str(x).strip() for x in raw if str(x).strip())
    for key in ("stage10_root_pole_id", "stage10_assigned_root_id"):
        raw = str(ctx.get(key) or "").strip()
        if raw:
            values.append(raw)
    return sorted(dict.fromkeys([r for r in values if r in G]))


def _finite_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _choose_component_root(
    component_nodes: Set[str],
    poles: gpd.GeoDataFrame,
    G: nx.Graph,
    attached_counts: Counter,
    served_counts: Counter,
) -> Optional[str]:
    if not component_nodes:
        return None
    pole_rows: Dict[str, Dict[str, Any]] = {}
    if poles is not None and not poles.empty and "pole_id" in poles.columns:
        for row in poles.to_dict("records"):
            pid = str(row.get("pole_id", "") or "").strip()
            if pid and pid in component_nodes and pid not in pole_rows:
                pole_rows[pid] = row

    trunk_degree: Counter = Counter()
    trunk_nodes: Set[str] = set()
    for a, b, data in G.subgraph(component_nodes).edges(data=True):
        if not bool(data.get("is_trunk")):
            continue
        aa = str(a)
        bb = str(b)
        trunk_nodes.add(aa)
        trunk_nodes.add(bb)
        trunk_degree[aa] += 1
        trunk_degree[bb] += 1
    if not trunk_nodes:
        return None

    def _droot(pid: str) -> float:
        row = pole_rows.get(pid) or {}
        val = _finite_float(row.get("d_root", None))
        return float(val) if val is not None else float("inf")

    def _root_sort_key(pid: str) -> Tuple[Any, ...]:
        return (
            -int(served_counts.get(pid, 0) or 0),
            -int(attached_counts.get(pid, 0) or 0),
            0 if math.isfinite(_droot(pid)) else 1,
            _droot(pid),
            str(pid),
        )

    leaf_nodes = sorted([pid for pid in trunk_nodes if int(trunk_degree.get(pid, 0) or 0) <= 1], key=_root_sort_key)
    if leaf_nodes:
        return str(leaf_nodes[0])

    ordered_trunk = sorted(trunk_nodes, key=_root_sort_key)
    if ordered_trunk:
        return str(ordered_trunk[0])
    return sorted(component_nodes)[0]


def _root_ids(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    G: nx.Graph,
    cust_out: Optional[gpd.GeoDataFrame] = None,
) -> List[str]:
    roots = _explicit_root_ids(ctx, G)
    explicit_roots = bool(roots)

    attached_counts, _ = _customer_counts_by_pole(cust_out, served_only=False)
    served_counts, _ = _customer_counts_by_pole(cust_out, served_only=True)

    if not roots and poles is not None and not poles.empty and "pole_id" in poles.columns and "d_root" in poles.columns:
        droot_map: Dict[str, float] = {}
        for row in poles.to_dict("records"):
            pid = str(row.get("pole_id", "") or "").strip()
            droot = _finite_float(row.get("d_root", None))
            if pid and droot is not None:
                droot_map[pid] = float(droot)
        for component_nodes in nx.connected_components(G):
            component_set = {str(x) for x in component_nodes if str(x)}
            if not component_set:
                continue
            comp_roots = [pid for pid in component_set if pid in droot_map]
            if not comp_roots:
                continue
            roots.append(sorted(comp_roots, key=lambda pid: (droot_map[pid], str(pid)))[0])
        roots = sorted(dict.fromkeys([r for r in roots if r in G]))

    covered_nodes: Set[str] = set()
    for root_id in roots:
        try:
            covered_nodes |= set(nx.node_connected_component(G, root_id))
        except Exception:
            covered_nodes.add(str(root_id))

    if explicit_roots:
        for component_nodes in nx.connected_components(G):
            component_set = {str(x) for x in component_nodes if str(x)}
            if not component_set or covered_nodes.intersection(component_set):
                continue
            component_root = _choose_component_root(component_set, poles, G, attached_counts, served_counts)
            if component_root:
                roots.append(str(component_root))
                covered_nodes |= component_set

    if roots:
        return sorted(dict.fromkeys([r for r in roots if r in G]))
    return [sorted(G.nodes)[0]] if G.number_of_nodes() > 0 else []


def _component_nodes_after_cut(
    G: nx.Graph,
    *,
    start_node: str,
    banned_edge: Optional[Tuple[str, str]] = None,
) -> Set[str]:
    if not start_node or start_node not in G:
        return set()
    banned = None
    if banned_edge and banned_edge[0] and banned_edge[1]:
        banned = tuple(sorted((str(banned_edge[0]), str(banned_edge[1]))))
    seen: Set[str] = set()
    stack: List[str] = [str(start_node)]
    while stack:
        node = str(stack.pop())
        if node in seen:
            continue
        seen.add(node)
        for nbr in G.neighbors(node):
            edge_key = tuple(sorted((str(node), str(nbr))))
            if banned is not None and edge_key == banned:
                continue
            if str(nbr) not in seen:
                stack.append(str(nbr))
    return seen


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


def _candidate_id(cut_node_id: str, node_ids: Sequence[str], edge_ids: Sequence[str]) -> str:
    src = "|".join(
        [
            str(cut_node_id or "").strip(),
            ",".join(sorted(str(x).strip() for x in node_ids if str(x).strip())),
            ",".join(sorted(str(x).strip() for x in edge_ids if str(x).strip())),
        ]
    )
    digest = hashlib.sha1(src.encode("utf-8")).hexdigest()[:10]
    return f"DEADEND_{str(cut_node_id).strip()}_{digest}"


def _layer_filter_by_pole_ids(layer: Optional[gpd.GeoDataFrame], retained_poles: Set[str]) -> Optional[gpd.GeoDataFrame]:
    if layer is None:
        return None
    if layer.empty or "pole_id" not in layer.columns:
        return layer.copy()
    return layer[layer["pole_id"].astype(str).isin(retained_poles)].copy()


def find_dead_end_candidates(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    cust_out: Optional[gpd.GeoDataFrame],
    ctx: Dict[str, Any],
    svc: Optional[gpd.GeoDataFrame] = None,
    pme_poles: Optional[gpd.GeoDataFrame] = None,
    supports_pts: Optional[gpd.GeoDataFrame] = None,
    supports_lns: Optional[gpd.GeoDataFrame] = None,
    service_tol_m: float = 1e-6,
) -> Dict[str, Any]:
    if poles is None or poles.empty or "pole_id" not in poles.columns or net is None or net.empty:
        return {"candidates": [], "signature": "", "candidate_keys": [], "roots": []}

    G, edge_meta = _build_graph(net)
    if G.number_of_edges() == 0:
        return {"candidates": [], "signature": "", "candidate_keys": [], "roots": []}

    roots = _root_ids(ctx, poles, G, cust_out=cust_out)
    if not roots:
        return {"candidates": [], "signature": "", "candidate_keys": [], "roots": []}

    parent, parent_edge, dist, _root_of, children = _dijkstra_tree(G, roots)
    order, tin, tout, postorder = _tree_walk(roots, children)
    attached_counts, attached_ids_by_pole = _customer_counts_by_pole(cust_out, served_only=False)
    served_counts, served_ids_by_pole = _customer_counts_by_pole(cust_out, served_only=True)
    svc_len_by_pole = _service_len_by_pole(svc)
    pme_ids = (
        set(pme_poles["pole_id"].astype(str).tolist())
        if pme_poles is not None and not pme_poles.empty and "pole_id" in pme_poles.columns
        else set()
    )
    support_ids, stay_ids, strut_ids = _support_counts_by_pole(supports_pts, supports_lns)
    pole_flags = _pole_metric_flags(poles)

    trunk_nodes: Set[str] = set()
    trunk_degree: Counter = Counter()
    for _a, _b, data in G.edges(data=True):
        if not bool(data.get("is_trunk")):
            continue
        a = str(_a)
        b = str(_b)
        trunk_nodes.add(a)
        trunk_nodes.add(b)
        trunk_degree[a] += 1
        trunk_degree[b] += 1

    downstream_attached: Counter = Counter()
    downstream_served: Counter = Counter()
    downstream_service: Counter = Counter()
    downstream_poles: Counter = Counter()
    downstream_supports: Counter = Counter()
    downstream_stays: Counter = Counter()
    downstream_struts: Counter = Counter()
    downstream_pme: Counter = Counter()
    downstream_trunk_cable: Counter = Counter()
    downstream_feeder_cable: Counter = Counter()

    for node in postorder:
        downstream_attached[node] += int(attached_counts.get(node, 0) or 0)
        downstream_served[node] += int(served_counts.get(node, 0) or 0)
        downstream_service[node] += float(svc_len_by_pole.get(node, 0.0) or 0.0)
        downstream_poles[node] += 1
        downstream_supports[node] += int(support_ids.get(node, 0) or 0)
        downstream_stays[node] += int(stay_ids.get(node, 0) or 0)
        downstream_struts[node] += int(strut_ids.get(node, 0) or 0)
        downstream_pme[node] += 1 if node in pme_ids else 0

        peid = str(parent_edge.get(node, "") or "")
        if peid:
            edge_info = edge_meta.get(peid) or {}
            edge_len = float(edge_info.get("length", 0.0) or 0.0)
            if bool(edge_info.get("is_trunk")):
                downstream_trunk_cable[node] += edge_len
            else:
                downstream_feeder_cable[node] += edge_len

        for child in children.get(node, []):
            downstream_attached[node] += int(downstream_attached.get(child, 0) or 0)
            downstream_served[node] += int(downstream_served.get(child, 0) or 0)
            downstream_service[node] += float(downstream_service.get(child, 0.0) or 0.0)
            downstream_poles[node] += int(downstream_poles.get(child, 0) or 0)
            downstream_supports[node] += int(downstream_supports.get(child, 0) or 0)
            downstream_stays[node] += int(downstream_stays.get(child, 0) or 0)
            downstream_struts[node] += int(downstream_struts.get(child, 0) or 0)
            downstream_pme[node] += int(downstream_pme.get(child, 0) or 0)
            downstream_trunk_cable[node] += float(downstream_trunk_cable.get(child, 0.0) or 0.0)
            downstream_feeder_cable[node] += float(downstream_feeder_cable.get(child, 0.0) or 0.0)

    raw_candidates: List[Dict[str, Any]] = []
    by_node: Dict[str, Dict[str, Any]] = {}
    for node in order:
        if node in roots:
            continue
        start = tin.get(node, -1)
        end = tout.get(node, -2)
        if start < 0 or end < start:
            continue
        subtree_nodes = list(order[start : end + 1])
        subtree_edges = [str(parent_edge.get(pid, "") or "") for pid in subtree_nodes if str(parent_edge.get(pid, "") or "")]
        attached_customer_ids: List[str] = []
        served_customer_ids: List[str] = []
        pole_metrics = {"trunk_poles": 0, "feeder_poles": 0, "service_poles": 0}
        terminal_pole_ids: List[str] = []
        for pid in subtree_nodes:
            attached_customer_ids.extend(attached_ids_by_pole.get(pid, []))
            served_customer_ids.extend(served_ids_by_pole.get(pid, []))
            metric_row = pole_flags.get(pid) or {}
            for name in pole_metrics:
                pole_metrics[name] += int(metric_row.get(name, 0) or 0)
            if pid in trunk_nodes and int(trunk_degree.get(pid, 0) or 0) <= 1:
                terminal_pole_ids.append(pid)

        cut_edge_id = str(parent_edge.get(node, "") or "")
        cut_edge_meta = edge_meta.get(cut_edge_id) or {}
        candidate = {
            "cut_node_id": node,
            "cut_parent_id": str(parent.get(node, "") or ""),
            "cut_edge_id": cut_edge_id,
            "cut_edge_is_trunk": bool(cut_edge_meta.get("is_trunk")),
            "node_ids": subtree_nodes,
            "edge_ids": subtree_edges,
            "customers_attached": int(downstream_attached.get(node, 0) or 0),
            "served_customers_lost": int(downstream_served.get(node, 0) or 0),
            "customer_ids": sorted(dict.fromkeys([cid for cid in attached_customer_ids if cid])),
            "served_customer_ids": sorted(dict.fromkeys([cid for cid in served_customer_ids if cid])),
            "pole_count": int(downstream_poles.get(node, 0) or 0),
            "terminal_pole_ids": sorted(dict.fromkeys([pid for pid in terminal_pole_ids if pid])),
            "trunk_leaf_count": int(len(set([pid for pid in terminal_pole_ids if pid]))),
            "trunk_cable_saved_m": float(downstream_trunk_cable.get(node, 0.0) or 0.0),
            "feeder_cable_saved_m": float(downstream_feeder_cable.get(node, 0.0) or 0.0),
            "cable_saved_m": float((downstream_trunk_cable.get(node, 0.0) or 0.0) + (downstream_feeder_cable.get(node, 0.0) or 0.0)),
            "service_saved_m": float(downstream_service.get(node, 0.0) or 0.0),
            "support_saved": int(downstream_supports.get(node, 0) or 0),
            "stays_saved": int(downstream_stays.get(node, 0) or 0),
            "struts_saved": int(downstream_struts.get(node, 0) or 0),
            "pme_saved": int(downstream_pme.get(node, 0) or 0),
            "trunk_poles_saved": int(pole_metrics["trunk_poles"]),
            "feeder_poles_saved": int(pole_metrics["feeder_poles"]),
            "service_poles_saved": int(pole_metrics["service_poles"]),
            "distance_from_root_m": float(dist.get(node, 0.0) or 0.0),
        }
        candidate["terminal_pole_id"] = candidate["terminal_pole_ids"][0] if candidate["terminal_pole_ids"] else str(node)
        candidate["candidate_id"] = _candidate_id(str(node), subtree_nodes, subtree_edges)
        raw_candidates.append(candidate)
        by_node[str(node)] = candidate

    protected_roots = set(_explicit_root_ids(ctx, G))
    direct_active_nodes: Set[str] = set()
    for node_id in G.nodes:
        pid = str(node_id)
        if int(attached_counts.get(pid, 0) or 0) > 0:
            direct_active_nodes.add(pid)
            continue
        if int(served_counts.get(pid, 0) or 0) > 0:
            direct_active_nodes.add(pid)
            continue
        if float(svc_len_by_pole.get(pid, 0.0) or 0.0) > float(service_tol_m):
            direct_active_nodes.add(pid)

    non_trunk_graph = nx.Graph()
    for a, b, data in G.edges(data=True):
        if bool(data.get("is_trunk")):
            continue
        non_trunk_graph.add_edge(str(a), str(b))
    indirect_active_nodes: Set[str] = set()
    for component_nodes in nx.connected_components(non_trunk_graph):
        comp = {str(x) for x in component_nodes if str(x)}
        if not comp:
            continue
        has_activity = any(pid in direct_active_nodes for pid in comp)
        if has_activity:
            indirect_active_nodes |= comp

    trunk_graph = nx.Graph()
    for a, b, data in G.edges(data=True):
        if not bool(data.get("is_trunk")):
            continue
        trunk_graph.add_edge(str(a), str(b), **data)

    def _node_is_active(pid: str) -> bool:
        pid = str(pid or "").strip()
        if not pid:
            return False
        return pid in direct_active_nodes or pid in indirect_active_nodes

    candidates: List[Dict[str, Any]] = []
    seen_candidate_nodes: Set[Tuple[str, ...]] = set()
    leaf_ids = sorted([str(pid) for pid in trunk_graph.nodes if int(trunk_graph.degree(pid) or 0) <= 1])
    for leaf_id in leaf_ids:
        if leaf_id in protected_roots:
            continue
        if _node_is_active(leaf_id):
            continue

        chain_nodes: List[str] = []
        prev_id = ""
        cur_id = str(leaf_id)
        parent_id = ""
        while cur_id:
            if cur_id in protected_roots or _node_is_active(cur_id):
                parent_id = cur_id
                break
            chain_nodes.append(cur_id)
            nbrs = [str(nbr) for nbr in sorted(trunk_graph.neighbors(cur_id)) if str(nbr) != prev_id]
            if not nbrs:
                parent_id = ""
                break
            next_id = str(nbrs[0]) if len(nbrs) == 1 else ""
            if not next_id:
                parent_id = ""
                break
            if next_id in protected_roots or _node_is_active(next_id):
                parent_id = next_id
                break
            if int(trunk_graph.degree(next_id) or 0) != 2:
                if int(trunk_graph.degree(next_id) or 0) <= 1:
                    chain_nodes.append(next_id)
                    parent_id = ""
                else:
                    parent_id = next_id
                break
            prev_id, cur_id = cur_id, next_id

        if not chain_nodes:
            continue

        edge_parent = str(parent_id or "").strip()
        boundary_id = str(chain_nodes[-1])
        cut_edge_id = ""
        cut_edge_len = 0.0
        cut_edge_is_trunk = False
        if edge_parent:
            edge_data = G.get_edge_data(boundary_id, edge_parent) or {}
            cut_edge_id = str(edge_data.get("edge_id", "") or "")
            cut_edge_len = float(edge_data.get("weight", 0.0) or 0.0)
            cut_edge_is_trunk = bool(edge_data.get("is_trunk"))
        node_ids = _component_nodes_after_cut(
            G,
            start_node=str(leaf_id),
            banned_edge=(boundary_id, edge_parent) if edge_parent else None,
        )
        if not node_ids:
            continue
        node_key = tuple(sorted(node_ids))
        if node_key in seen_candidate_nodes:
            continue
        seen_candidate_nodes.add(node_key)

        subgraph = G.subgraph(node_ids).copy()
        edge_ids: List[str] = []
        trunk_saved_m = 0.0
        feeder_saved_m = 0.0
        for a, b, data in subgraph.edges(data=True):
            eid = str(data.get("edge_id", "") or "")
            if eid:
                edge_ids.append(eid)
            edge_len = float(data.get("weight", 0.0) or 0.0)
            if bool(data.get("is_trunk")):
                trunk_saved_m += edge_len
            else:
                feeder_saved_m += edge_len
        if cut_edge_id:
            edge_ids.append(cut_edge_id)
            if cut_edge_is_trunk:
                trunk_saved_m += float(cut_edge_len)
            else:
                feeder_saved_m += float(cut_edge_len)

        attached_customer_ids: List[str] = []
        served_customer_ids: List[str] = []
        pole_metrics = {"trunk_poles": 0, "feeder_poles": 0, "service_poles": 0}
        support_saved = 0
        stays_saved = 0
        struts_saved = 0
        pme_saved = 0
        service_saved_m = 0.0
        customers_attached = 0
        served_customers_lost = 0
        for pid in sorted(node_ids):
            attached_customer_ids.extend(attached_ids_by_pole.get(pid, []))
            served_customer_ids.extend(served_ids_by_pole.get(pid, []))
            customers_attached += int(attached_counts.get(pid, 0) or 0)
            served_customers_lost += int(served_counts.get(pid, 0) or 0)
            service_saved_m += float(svc_len_by_pole.get(pid, 0.0) or 0.0)
            support_saved += int(support_ids.get(pid, 0) or 0)
            stays_saved += int(stay_ids.get(pid, 0) or 0)
            struts_saved += int(strut_ids.get(pid, 0) or 0)
            pme_saved += 1 if pid in pme_ids else 0
            metric_row = pole_flags.get(pid) or {}
            for name in pole_metrics:
                pole_metrics[name] += int(metric_row.get(name, 0) or 0)

        removed_trunk_subgraph = trunk_graph.subgraph([pid for pid in node_ids if pid in trunk_graph]).copy()
        terminal_pole_ids = sorted([str(pid) for pid in removed_trunk_subgraph.nodes if int(removed_trunk_subgraph.degree(pid) or 0) <= 1])
        candidate = {
            "cut_node_id": boundary_id,
            "cut_parent_id": edge_parent,
            "cut_edge_id": cut_edge_id,
            "cut_edge_is_trunk": bool(cut_edge_is_trunk or not edge_parent),
            "node_ids": sorted(node_ids),
            "edge_ids": sorted(dict.fromkeys([eid for eid in edge_ids if eid])),
            "customers_attached": int(customers_attached),
            "served_customers_lost": int(served_customers_lost),
            "customer_ids": sorted(dict.fromkeys([cid for cid in attached_customer_ids if cid])),
            "served_customer_ids": sorted(dict.fromkeys([cid for cid in served_customer_ids if cid])),
            "pole_count": int(len(node_ids)),
            "terminal_pole_ids": terminal_pole_ids,
            "trunk_leaf_count": int(len(terminal_pole_ids)),
            "trunk_cable_saved_m": float(trunk_saved_m),
            "feeder_cable_saved_m": float(feeder_saved_m),
            "cable_saved_m": float(trunk_saved_m + feeder_saved_m),
            "service_saved_m": float(service_saved_m),
            "support_saved": int(support_saved),
            "stays_saved": int(stays_saved),
            "struts_saved": int(struts_saved),
            "pme_saved": int(pme_saved),
            "trunk_poles_saved": int(pole_metrics["trunk_poles"]),
            "feeder_poles_saved": int(pole_metrics["feeder_poles"]),
            "service_poles_saved": int(pole_metrics["service_poles"]),
            "distance_from_root_m": float(dist.get(boundary_id, 0.0) or 0.0),
        }
        candidate["terminal_pole_id"] = str(leaf_id)
        candidate["candidate_id"] = _candidate_id(str(boundary_id), candidate["node_ids"], candidate["edge_ids"])

        if int(candidate.get("customers_attached", 0) or 0) != 0:
            continue
        if int(candidate.get("served_customers_lost", 0) or 0) != 0:
            continue
        if float(candidate.get("service_saved_m", 0.0) or 0.0) > float(service_tol_m):
            continue
        if float(candidate.get("trunk_cable_saved_m", 0.0) or 0.0) <= 1e-9:
            continue
        candidates.append(candidate)

    candidates.sort(
        key=lambda c: (
            -float(c.get("trunk_cable_saved_m", 0.0) or 0.0),
            -int(c.get("pole_count", 0) or 0),
            -float(c.get("distance_from_root_m", 0.0) or 0.0),
            str(c.get("cut_node_id", "")),
        )
    )
    candidate_keys = [str(c.get("candidate_id", "") or "").strip() for c in candidates if str(c.get("candidate_id", "") or "").strip()]
    signature_src = "|".join(candidate_keys)
    signature = hashlib.sha1(signature_src.encode("utf-8")).hexdigest() if signature_src else ""
    return {
        "candidates": candidates,
        "candidate_keys": candidate_keys,
        "signature": signature,
        "roots": list(roots),
        "candidate_count": int(len(candidates)),
    }


def apply_dead_end_actions(
    *,
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    candidates: Sequence[Dict[str, Any]],
    actions: Dict[str, str],
    pme_poles: Optional[gpd.GeoDataFrame] = None,
    supports_pts: Optional[gpd.GeoDataFrame] = None,
    supports_lns: Optional[gpd.GeoDataFrame] = None,
) -> Tuple[Dict[str, Optional[gpd.GeoDataFrame]], Dict[str, Any]]:
    candidate_map = {
        str(c.get("candidate_id", "") or "").strip(): c
        for c in candidates
        if isinstance(c, dict) and str(c.get("candidate_id", "") or "").strip()
    }
    delete_keys = sorted(
        [
            key
            for key, action in (actions or {}).items()
            if str(key).strip() in candidate_map and str(action or "").strip().upper() == "DELETE"
        ]
    )
    delete_node_ids: Set[str] = set()
    delete_edge_ids: Set[str] = set()
    removed_stats = {
        "candidate_ids": delete_keys,
        "candidate_count": int(len(delete_keys)),
        "pole_count": 0,
        "trunk_cable_saved_m": 0.0,
        "feeder_cable_saved_m": 0.0,
        "cable_saved_m": 0.0,
        "support_saved": 0,
        "stays_saved": 0,
        "struts_saved": 0,
        "pme_saved": 0,
        "trunk_poles_saved": 0,
        "feeder_poles_saved": 0,
        "service_poles_saved": 0,
    }
    for key in delete_keys:
        candidate = candidate_map[key]
        delete_node_ids |= {str(x).strip() for x in (candidate.get("node_ids") or []) if str(x).strip()}
        delete_edge_ids |= {str(x).strip() for x in (candidate.get("edge_ids") or []) if str(x).strip()}
        for field in (
            "pole_count",
            "support_saved",
            "stays_saved",
            "struts_saved",
            "pme_saved",
            "trunk_poles_saved",
            "feeder_poles_saved",
            "service_poles_saved",
        ):
            removed_stats[field] += int(candidate.get(field, 0) or 0)
        for field in ("trunk_cable_saved_m", "feeder_cable_saved_m", "cable_saved_m"):
            removed_stats[field] += float(candidate.get(field, 0.0) or 0.0)

    retained_poles = set(poles["pole_id"].astype(str).tolist()) - delete_node_ids if "pole_id" in poles.columns else set()
    poles2 = poles[poles["pole_id"].astype(str).isin(retained_poles)].copy() if "pole_id" in poles.columns else poles.copy()

    net2 = net.copy()
    a_col, b_col = _endpoint_columns(net2)
    if a_col and b_col:
        mask = net2[a_col].astype(str).isin(retained_poles) & net2[b_col].astype(str).isin(retained_poles)
        net2 = net2[mask].copy()
    eid_col = _edge_id_column(net2)
    if eid_col and delete_edge_ids:
        net2 = net2[~net2[eid_col].astype(str).isin(delete_edge_ids)].copy()

    layers = {
        "poles": poles2,
        "net": net2,
        "pme_poles": _layer_filter_by_pole_ids(pme_poles, retained_poles),
        "supports_pts": _layer_filter_by_pole_ids(supports_pts, retained_poles),
        "supports_lns": _layer_filter_by_pole_ids(supports_lns, retained_poles),
    }
    removed_stats["removed_pole_ids"] = sorted(delete_node_ids)
    removed_stats["removed_edge_ids"] = sorted(delete_edge_ids)
    return layers, removed_stats
