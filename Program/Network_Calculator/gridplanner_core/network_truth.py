from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, Iterable, List, Set, Tuple

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point
from shapely.ops import linemerge


def network_truth_path(ctx: Dict[str, Any]) -> str:
    run_dir = str(ctx.get("run_dir") or "").strip()
    if run_dir:
        return os.path.join(run_dir, "network_truth.json")
    rs = str(ctx.get("run_settings_path") or "").strip()
    if rs:
        return os.path.join(os.path.dirname(rs), "network_truth.json")
    raise ValueError("Cannot determine network_truth.json path without run_dir or run_settings_path.")


def load_network_truth(ctx: Dict[str, Any]) -> Dict[str, Any]:
    path = network_truth_path(ctx)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_network_truth(ctx: Dict[str, Any], payload: Dict[str, Any]) -> str:
    path = network_truth_path(ctx)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(tmp, path)
    return path


def update_network_truth(ctx: Dict[str, Any], updates: Dict[str, Any]) -> str:
    payload = load_network_truth(ctx)
    payload.update(updates)
    return write_network_truth(ctx, payload)


def record_stage3_roots(
    ctx: Dict[str, Any],
    *,
    root_records: List[Dict[str, Any]],
    root_count: int,
    root_source: str,
) -> str:
    payload = load_network_truth(ctx)
    payload["spec_profile"] = str((ctx.get("parameters") or {}).get("spec_profile") or ctx.get("spec_profile") or "")
    payload["schema_version"] = int((ctx.get("parameters") or {}).get("schema_version") or ctx.get("schema_version") or 0)
    payload["stage3"] = {
        "root_count": int(root_count),
        "root_source": str(root_source),
        "root_records": root_records,
        "nearest_root_pole_ids": list(ctx.get("stage3_root_pole_ids") or []),
    }
    return write_network_truth(ctx, payload)


def _safe_len(geom) -> float:
    try:
        if geom is None or getattr(geom, "is_empty", False):
            return 0.0
        return float(getattr(geom, "length", 0.0) or 0.0)
    except Exception:
        return 0.0


def _build_graph(net, pole_id_set: set[str]) -> tuple[nx.Graph, List[Dict[str, Any]], List[Dict[str, Any]]]:
    G = nx.Graph()
    endpoint_mismatches: List[Dict[str, Any]] = []
    orphan_lines: List[Dict[str, Any]] = []

    pole_ids = sorted([str(x).strip() for x in pole_id_set if str(x).strip()], key=str)
    for pole_id in pole_ids:
        G.add_node(pole_id)

    if net is None or getattr(net, "empty", True):
        return G, endpoint_mismatches, orphan_lines

    if "from_id" not in net.columns:
        net["from_id"] = ""
    if "to_id" not in net.columns:
        net["to_id"] = ""

    for idx, row in net.iterrows():
        from_id = str(row.get("from_id") or "").strip()
        to_id = str(row.get("to_id") or "").strip()
        if not from_id or not to_id:
            orphan_lines.append({"line_index": int(idx), "reason": "missing_endpoint", "from_id": from_id, "to_id": to_id})
            continue
        if from_id not in pole_id_set or to_id not in pole_id_set:
            endpoint_mismatches.append({"line_index": int(idx), "from_id": from_id, "to_id": to_id})
            continue
        if from_id == to_id:
            orphan_lines.append({"line_index": int(idx), "reason": "self_loop", "from_id": from_id, "to_id": to_id})
            continue
        G.add_edge(from_id, to_id, weight=_safe_len(row.geometry))
    return G, endpoint_mismatches, orphan_lines


def _edge_len_from_row(row: Any) -> float:
    for key in ("len_m", "length_m", "length"):
        try:
            v = row.get(key)
            if v is not None:
                f = float(v)
                if math.isfinite(f) and f >= 0.0:
                    return f
        except Exception:
            pass
    return max(0.0, _safe_len(getattr(row, "geometry", None)))


def _endpoint_pair(net) -> tuple[str, str]:
    for a_col, b_col in (("from_id", "to_id"), ("a_pid", "b_pid")):
        if a_col in net.columns and b_col in net.columns:
            return a_col, b_col
    return "", ""


def enforce_radial_no_cycles(net, *, strict_trunk_priority: bool = False) -> tuple[Any, Dict[str, Any]]:
    """
    Remove closed loops from net by keeping a deterministic minimum-length spanning forest.
    Works on net rows with from_id/to_id and preserves all non-cycle rows.
    """
    report = {
        "cycle_count_before": 0,
        "cycle_edges_removed": 0,
        "cycle_trunk_edges_removed": 0,
        "removed_edge_records": [],
        "edges_before": int(len(net)) if net is not None else 0,
        "edges_after": int(len(net)) if net is not None else 0,
        "status": "skipped",
    }
    if net is None or getattr(net, "empty", True):
        report["status"] = "empty"
        return net, report
    a_col, b_col = _endpoint_pair(net)
    if not a_col or not b_col:
        report["status"] = "missing_endpoints"
        return net, report

    edge_rows: List[Dict[str, Any]] = []
    G_before = nx.Graph()

    for idx, row in net.iterrows():
        a = str(row.get(a_col) or "").strip()
        b = str(row.get(b_col) or "").strip()
        if not a or not b or a == b:
            continue
        kind = str(row.get("ln_kind") or "").strip().upper()
        raw_is_trunk = row.get("is_trunk", 0)
        try:
            is_trunk_num = int(float(raw_is_trunk))
        except Exception:
            is_trunk_num = 0
        is_trunk = 1 if kind == "TRUNK" or is_trunk_num == 1 else 0
        w = float(_edge_len_from_row(row))
        edge_rows.append({"idx": int(idx), "a": a, "b": b, "w": w, "is_trunk": is_trunk})
        G_before.add_edge(a, b)

    if G_before.number_of_edges() <= 0:
        report["status"] = "no_edges"
        return net, report

    report["cycle_count_before"] = int(len(nx.cycle_basis(G_before)))

    # Kruskal-style keep set: prefer lower length, then trunk, then stable index
    if strict_trunk_priority:
        ranked = sorted(
            edge_rows,
            key=lambda e: (
                0 if int(e["is_trunk"]) == 1 else 1,
                float(e["w"]),
                str(min(e["a"], e["b"])),
                str(max(e["a"], e["b"])),
                int(e["idx"]),
            ),
        )
    else:
        ranked = sorted(
            edge_rows,
            key=lambda e: (
                float(e["w"]) + (0.0001 if int(e["is_trunk"]) == 0 else 0.0),
                0 if int(e["is_trunk"]) == 1 else 1,
                str(min(e["a"], e["b"])),
                str(max(e["a"], e["b"])),
                int(e["idx"]),
            ),
        )

    parent: Dict[str, str] = {}
    rank: Dict[str, int] = {}

    def find(x: str) -> str:
        px = parent.get(x, x)
        if px != x:
            parent[x] = find(px)
            return parent[x]
        if x not in parent:
            parent[x] = x
            rank[x] = 0
        return x

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        rra, rrb = rank.get(ra, 0), rank.get(rb, 0)
        if rra < rrb:
            parent[ra] = rb
        elif rrb < rra:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] = rra + 1
        return True

    keep_idx: set[int] = set()
    drop_idx: set[int] = set()
    dropped_records: List[Dict[str, Any]] = []
    for e in ranked:
        a = str(e["a"])
        b = str(e["b"])
        if union(a, b):
            keep_idx.add(int(e["idx"]))
        else:
            drop_idx.add(int(e["idx"]))
            dropped_records.append(
                {
                    "idx": int(e["idx"]),
                    "a": a,
                    "b": b,
                    "is_trunk": int(e["is_trunk"]),
                    "w": float(e["w"]),
                    "reason": "cycle_break",
                }
            )

    if not drop_idx:
        report["status"] = "already_radial"
        report["edges_after"] = int(len(net))
        return net, report

    net2 = net.copy()
    keep_mask = ~net2.index.isin(drop_idx)
    net2 = net2.loc[keep_mask].copy()
    report["cycle_edges_removed"] = int(len(drop_idx))
    report["cycle_trunk_edges_removed"] = int(sum(1 for r in dropped_records if int(r.get("is_trunk", 0)) == 1))
    report["removed_edge_records"] = dropped_records
    report["edges_after"] = int(len(net2))
    report["status"] = "pruned"
    return net2, report


def _as_line(geom: Any) -> LineString | None:
    try:
        if geom is None or getattr(geom, "is_empty", True):
            return None
        gt = str(getattr(geom, "geom_type", "")).lower()
        if gt == "linestring":
            return geom
        if gt == "multilinestring":
            try:
                mg = linemerge(geom)
                if mg is not None and (not getattr(mg, "is_empty", True)):
                    if str(getattr(mg, "geom_type", "")).lower() == "linestring":
                        return mg
            except Exception:
                pass
            parts = [g for g in getattr(geom, "geoms", []) if str(getattr(g, "geom_type", "")).lower() == "linestring"]
            if not parts:
                return None
            parts = sorted(parts, key=lambda g: float(getattr(g, "length", 0.0) or 0.0), reverse=True)
            return parts[0]
        return None
    except Exception:
        return None


def _is_line_endpoint(p: Point, ls: LineString, eps: float = 1e-6) -> bool:
    try:
        if p is None or getattr(p, "is_empty", True) or ls is None or getattr(ls, "is_empty", True):
            return False
        a = Point(ls.coords[0])
        b = Point(ls.coords[-1])
        return bool(float(p.distance(a)) <= float(eps) or float(p.distance(b)) <= float(eps))
    except Exception:
        return False


def enforce_no_unsnapped_crossings(net, *, strict_trunk_priority: bool = False) -> tuple[Any, Dict[str, Any]]:
    """
    Remove edges that create geometric crossings without shared endpoints.
    Deterministic keep priority:
      1) keep TRUNK over FEEDER
      2) keep shorter edge
      3) keep lower stable row index
    """
    report = {
        "crossing_pairs_detected": 0,
        "crossing_edges_removed": 0,
        "crossing_trunk_edges_removed": 0,
        "removed_edge_records": [],
        "edges_before": int(len(net)) if net is not None else 0,
        "edges_after": int(len(net)) if net is not None else 0,
        "status": "skipped",
    }
    if net is None or getattr(net, "empty", True):
        report["status"] = "empty"
        return net, report

    a_col, b_col = _endpoint_pair(net)
    if not a_col or not b_col:
        report["status"] = "missing_endpoints"
        return net, report

    rows: List[Dict[str, Any]] = []
    for idx, row in net.iterrows():
        a = str(row.get(a_col) or "").strip()
        b = str(row.get(b_col) or "").strip()
        if not a or not b or a == b:
            continue
        g = _as_line(getattr(row, "geometry", None))
        if g is None:
            continue
        kind = str(row.get("ln_kind") or "").strip().upper()
        raw_is_trunk = row.get("is_trunk", 0)
        try:
            is_trunk_num = int(float(raw_is_trunk))
        except Exception:
            is_trunk_num = 0
        is_trunk = 1 if kind == "TRUNK" or is_trunk_num == 1 else 0
        rows.append(
            {
                "idx": int(idx),
                "a": a,
                "b": b,
                "geom": g,
                "is_trunk": int(is_trunk),
                "w": float(_edge_len_from_row(row)),
            }
        )

    if len(rows) < 2:
        report["status"] = "too_few_edges"
        return net, report

    def _keep_score(e: Dict[str, Any]) -> tuple:
        aa = str(min(e["a"], e["b"]))
        bb = str(max(e["a"], e["b"]))
        if strict_trunk_priority:
            return (
                0 if int(e["is_trunk"]) == 1 else 1,
                float(e["w"]),
                aa,
                bb,
                int(e["idx"]),
            )
        return (
            0 if int(e["is_trunk"]) == 1 else 1,
            float(e["w"]),
            aa,
            bb,
            int(e["idx"]),
        )

    drop_idx: set[int] = set()
    for i in range(len(rows)):
        ei = rows[i]
        if int(ei["idx"]) in drop_idx:
            continue
        gi = ei["geom"]
        bi = gi.bounds
        for j in range(i + 1, len(rows)):
            ej = rows[j]
            if int(ej["idx"]) in drop_idx:
                continue

            # Allow explicit topological sharing by endpoint IDs.
            if set([str(ei["a"]), str(ei["b"])]).intersection([str(ej["a"]), str(ej["b"])]):
                continue

            gj = ej["geom"]
            bj = gj.bounds
            if bi[2] < bj[0] or bj[2] < bi[0] or bi[3] < bj[1] or bj[3] < bi[1]:
                continue

            try:
                inter = gi.intersection(gj)
            except Exception:
                continue
            if inter is None or getattr(inter, "is_empty", True):
                continue

            crossing = False
            try:
                if gi.crosses(gj):
                    crossing = True
            except Exception:
                crossing = False

            if not crossing:
                gt = str(getattr(inter, "geom_type", "")).lower()
                if gt == "point":
                    if not (_is_line_endpoint(inter, gi) and _is_line_endpoint(inter, gj)):
                        crossing = True
                elif "line" in gt or "polygon" in gt or gt.startswith("multi") or gt == "geometrycollection":
                    crossing = True

            if not crossing:
                continue

            report["crossing_pairs_detected"] = int(report["crossing_pairs_detected"]) + 1

            si = _keep_score(ei)
            sj = _keep_score(ej)
            if si <= sj:
                drop_idx.add(int(ej["idx"]))
            else:
                drop_idx.add(int(ei["idx"]))
                break

    if not drop_idx:
        report["status"] = "already_non_crossing"
        report["edges_after"] = int(len(net))
        return net, report

    drop_rows = [r for r in rows if int(r.get("idx", -1)) in drop_idx]
    net2 = net.copy()
    net2 = net2.loc[~net2.index.isin(drop_idx)].copy()
    report["crossing_edges_removed"] = int(len(drop_idx))
    report["crossing_trunk_edges_removed"] = int(sum(1 for r in drop_rows if int(r.get("is_trunk", 0)) == 1))
    report["removed_edge_records"] = [
        {
            "idx": int(r.get("idx", -1)),
            "a": str(r.get("a", "")),
            "b": str(r.get("b", "")),
            "is_trunk": int(r.get("is_trunk", 0)),
            "w": float(r.get("w", 0.0)),
            "reason": "crossing_prune",
        }
        for r in drop_rows
    ]
    report["edges_after"] = int(len(net2))
    report["status"] = "pruned"
    return net2, report


def split_unsnapped_crossings_with_junctions(
    poles,
    net,
    *,
    junction_prefix: str = "JX",
    eps_m: float = 0.25,
) -> tuple[Any, Any, Dict[str, Any]]:
    """
    Convert interior line crossings into explicit topology:
      - add a junction pole at each unsnapped crossing point
      - split each crossed edge at that junction

    This preserves connectivity and served coverage better than edge deletion.
    """
    report = {
        "crossings_detected": 0,
        "crossings_split": 0,
        "junction_poles_added": 0,
        "edges_split": 0,
        "edges_added": 0,
        "status": "skipped",
    }
    if poles is None or getattr(poles, "empty", True) or net is None or getattr(net, "empty", True):
        report["status"] = "empty"
        return poles, net, report

    a_col, b_col = _endpoint_pair(net)
    if not a_col or not b_col:
        report["status"] = "missing_endpoints"
        return poles, net, report

    if "pole_id" not in poles.columns:
        report["status"] = "missing_pole_id"
        return poles, net, report

    try:
        eps = float(eps_m)
    except Exception:
        eps = 0.25
    if not math.isfinite(eps) or eps <= 0.0:
        eps = 0.25

    poles2 = poles.copy()
    net2 = net.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    pole_id_set: Set[str] = set([x for x in poles2["pole_id"].tolist() if x])

    rows: List[Dict[str, Any]] = []
    for idx, row in net2.iterrows():
        a = str(row.get(a_col) or "").strip()
        b = str(row.get(b_col) or "").strip()
        if not a or not b or a == b:
            continue
        g = _as_line(getattr(row, "geometry", None))
        if g is None or g.is_empty:
            continue
        rows.append({"idx": int(idx), "a": a, "b": b, "geom": g})

    if len(rows) < 2:
        report["status"] = "too_few_edges"
        return poles2, net2, report

    split_points_by_edge: Dict[int, List[Tuple[float, str, Point]]] = {}
    junction_points: Dict[str, Point] = {}
    crossing_hits = 0

    def _coord_key(p: Point) -> str:
        q = max(0.001, float(eps))
        kx = int(round(float(p.x) / q))
        ky = int(round(float(p.y) / q))
        return f"{kx}|{ky}"

    for i in range(len(rows)):
        ei = rows[i]
        gi = ei["geom"]
        for j in range(i + 1, len(rows)):
            ej = rows[j]

            # Explicit shared endpoints are valid topology; skip.
            if set([str(ei["a"]), str(ei["b"])]).intersection([str(ej["a"]), str(ej["b"])]):
                continue

            gj = ej["geom"]
            bi = gi.bounds
            bj = gj.bounds
            if bi[2] < bj[0] or bj[2] < bi[0] or bi[3] < bj[1] or bj[3] < bi[1]:
                continue

            try:
                inter = gi.intersection(gj)
            except Exception:
                continue
            if inter is None or getattr(inter, "is_empty", True):
                continue

            pts: List[Point] = []
            gt = str(getattr(inter, "geom_type", "")).lower()
            if gt == "point":
                pts = [inter]
            elif gt == "multipoint":
                pts = [p for p in getattr(inter, "geoms", []) if str(getattr(p, "geom_type", "")).lower() == "point"]
            else:
                # Overlaps/line-on-line cases are handled by crossing-prune fallback.
                continue

            for p in pts:
                if _is_line_endpoint(p, gi, eps=eps) or _is_line_endpoint(p, gj, eps=eps):
                    continue
                crossing_hits += 1
                ck = _coord_key(p)
                if ck not in junction_points:
                    junction_points[ck] = Point(float(p.x), float(p.y))
                split_points_by_edge.setdefault(int(ei["idx"]), []).append((float(gi.project(p)), ck, p))
                split_points_by_edge.setdefault(int(ej["idx"]), []).append((float(gj.project(p)), ck, p))

    report["crossings_detected"] = int(crossing_hits)
    if not split_points_by_edge:
        report["status"] = "already_snapped"
        return poles2, net2, report

    # Allocate stable junction ids.
    used_ids: Set[str] = set(pole_id_set)
    key_to_pid: Dict[str, str] = {}
    seq = 1
    for ck in sorted(junction_points.keys()):
        while True:
            pid = f"{junction_prefix}{seq:04d}"
            seq += 1
            if pid not in used_ids:
                break
        key_to_pid[ck] = pid
        used_ids.add(pid)

    # Split affected edges.
    net_cols = list(net2.columns)
    new_rows: List[Dict[str, Any]] = []
    edges_split = 0
    edges_added = 0

    for idx, row in net2.iterrows():
        row_dict = row.to_dict()
        if int(idx) not in split_points_by_edge:
            new_rows.append(row_dict)
            continue

        g = _as_line(getattr(row, "geometry", None))
        a = str(row.get(a_col) or "").strip()
        b = str(row.get(b_col) or "").strip()
        if g is None or g.is_empty or not a or not b or a == b:
            new_rows.append(row_dict)
            continue

        edge_len = float(g.length)
        raw_pts = split_points_by_edge.get(int(idx), [])
        raw_pts = sorted(raw_pts, key=lambda t: float(t[0]))

        dedup_pts: List[Tuple[float, str, Point]] = []
        last_t = None
        for t, ck, p in raw_pts:
            if t <= eps or t >= max(eps, edge_len - eps):
                continue
            if last_t is not None and abs(float(t) - float(last_t)) <= eps:
                continue
            dedup_pts.append((float(t), str(ck), p))
            last_t = float(t)

        if not dedup_pts:
            new_rows.append(row_dict)
            continue

        node_ids: List[str] = [a]
        seg_points: List[Point] = [Point(g.coords[0])]
        for t, ck, p in dedup_pts:
            node_ids.append(key_to_pid[ck])
            seg_points.append(Point(float(p.x), float(p.y)))
        node_ids.append(b)
        seg_points.append(Point(g.coords[-1]))

        seg_count = 0
        for k in range(len(node_ids) - 1):
            na = str(node_ids[k]).strip()
            nb = str(node_ids[k + 1]).strip()
            pa = seg_points[k]
            pb = seg_points[k + 1]
            if not na or not nb or na == nb:
                continue
            try:
                seg = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
            except Exception:
                continue
            if seg.is_empty or float(seg.length) <= 0.0:
                continue
            rr = dict(row_dict)
            rr[a_col] = na
            rr[b_col] = nb
            rr["geometry"] = seg
            if "len_m" in rr:
                rr["len_m"] = float(seg.length)
            if "ln_id" in rr and rr.get("ln_id") not in (None, ""):
                rr["ln_id"] = f"{rr['ln_id']}_X{k+1}"
            new_rows.append(rr)
            seg_count += 1

        if seg_count > 0:
            edges_split += 1
            edges_added += int(seg_count)
        else:
            new_rows.append(row_dict)

    if not new_rows:
        report["status"] = "no_output_rows"
        return poles2, net2, report

    net3 = gpd.GeoDataFrame(new_rows, geometry="geometry", crs=getattr(net2, "crs", None))
    for c in net_cols:
        if c not in net3.columns:
            net3[c] = None
    net3 = net3[net_cols].copy()

    # Append junction poles.
    if junction_points:
        pole_cols = list(poles2.columns)
        new_poles: List[Dict[str, Any]] = []
        base_row = {c: None for c in pole_cols}
        for ck in sorted(junction_points.keys()):
            pid = key_to_pid[ck]
            if pid in pole_id_set:
                continue
            pt = junction_points[ck]
            rr = dict(base_row)
            rr["pole_id"] = pid
            rr["geometry"] = pt
            if "ptype" in rr:
                rr["ptype"] = "sect"
            if "ptype_eng" in rr:
                rr["ptype_eng"] = "sect"
            if "pole_role" in rr:
                rr["pole_role"] = "FEEDER"
            if "is_feeder" in rr:
                rr["is_feeder"] = 1
            new_poles.append(rr)
        if new_poles:
            poles_new = gpd.GeoDataFrame(new_poles, geometry="geometry", crs=getattr(poles2, "crs", None))
            for c in pole_cols:
                if c not in poles_new.columns:
                    poles_new[c] = None
            poles_new = poles_new[pole_cols].copy()
            poles2 = gpd.GeoDataFrame(
                list(poles2.to_dict("records")) + list(poles_new.to_dict("records")),
                geometry="geometry",
                crs=getattr(poles2, "crs", None),
            )
            report["junction_poles_added"] = int(len(new_poles))

    report["crossings_split"] = int(len(split_points_by_edge))
    report["edges_split"] = int(edges_split)
    report["edges_added"] = int(edges_added)
    report["status"] = "split"
    return poles2, net3, report


def build_network_truth(poles, net, cust_out, root_pole_ids: Iterable[str]) -> Dict[str, Any]:
    poles2 = poles.copy()
    if "pole_id" not in poles2.columns:
        poles2["pole_id"] = [f"P{i+1:06d}" for i in range(len(poles2))]
    poles2["pole_id"] = poles2["pole_id"].fillna("").astype(str).str.strip()
    pole_id_set = set([pid for pid in poles2["pole_id"].tolist() if pid])

    roots = sorted(list(dict.fromkeys([str(x).strip() for x in root_pole_ids if str(x).strip()])), key=str)
    valid_roots = [r for r in roots if r in pole_id_set]

    G, endpoint_mismatches, orphan_lines = _build_graph(net.copy(), pole_id_set)

    reachable: set[str] = set()
    for root in valid_roots:
        if root in G.nodes:
            reachable.update(nx.node_connected_component(G, root))

    all_poles = set(pole_id_set)
    unreachable = sorted(list(all_poles - reachable))
    reachable_sorted = sorted(list(reachable))
    components = int(nx.number_connected_components(G)) if G.number_of_nodes() else 0
    cycle_count = 0
    try:
        cycle_count = int(len(nx.cycle_basis(G))) if G.number_of_edges() else 0
    except Exception:
        cycle_count = 0

    served_rooted: List[str] = []
    served_unrooted: List[str] = []
    orphan_customer_records: List[Dict[str, Any]] = []
    if cust_out is not None and not getattr(cust_out, "empty", True):
        for _, row in cust_out.iterrows():
            served = int(row.get("served", 0) or 0)
            if served != 1:
                continue
            cid = str(row.get("cust_id") or "").strip()
            pid = str(row.get("pole_id") or "").strip()
            if pid in reachable:
                served_rooted.append(cid)
            else:
                served_unrooted.append(cid)
                orphan_customer_records.append({"cust_id": cid, "pole_id": pid})

    return {
        "root_pole_ids": valid_roots,
        "root_count": int(len(valid_roots)),
        "components": components,
        "cycle_count": int(cycle_count),
        "has_cycles": bool(cycle_count > 0),
        "reachable_poles": reachable_sorted,
        "unreachable_poles": unreachable,
        "reachable_pole_count": int(len(reachable_sorted)),
        "unreachable_pole_count": int(len(unreachable)),
        "endpoint_mismatches": endpoint_mismatches,
        "endpoint_mismatch_count": int(len(endpoint_mismatches)),
        "orphan_lines": orphan_lines,
        "orphan_line_count": int(len(orphan_lines)),
        "served_customers_rooted": sorted([x for x in served_rooted if x]),
        "served_customers_rooted_count": int(len([x for x in served_rooted if x])),
        "served_customers_unrooted": sorted([x for x in served_unrooted if x]),
        "served_customers_unrooted_count": int(len([x for x in served_unrooted if x])),
        "served_customer_orphans": orphan_customer_records,
    }
