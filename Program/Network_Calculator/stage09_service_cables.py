# ===========================
# stage09_service_cables.py
# ===========================

from __future__ import annotations

import argparse
import math
import os
import re
import json
import hashlib
import numbers  # handle numpy integer indices returned by STRtree.nearest
from typing import Any, Dict, List, Optional, Tuple, Set

import geopandas as gpd
from shapely.ops import unary_union
import pandas as pd
import networkx as nx
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

import stage01_setup_and_params as U
from gridplanner_core import customer_value as CV
from gridplanner_core import network_truth as NTRUTH
from gridplanner_core import trunk_preview as TPVIEW

# -----------------------------
# Net endpoint normalization (robust across stages)
# -----------------------------

def _normalize_net_endpoints(
    net: gpd.GeoDataFrame,
    pole_ids_hint: Optional[Set[str]] = None,
) -> gpd.GeoDataFrame:
    """
    Return a copy of net with guaranteed string columns: from_id, to_id.

    Some stages output endpoints as from_id/to_id, others as a_pid/b_pid.
    Stage 9 must accept both, otherwise floating-component logic crashes
    (KeyError: 'from_id') and your popup never appears.

    If multiple endpoint column pairs exist, prefer the pair with the most
    usable references. When a pole-id hint set is available, prefer the pair
    whose endpoints best match that known pole universe.
    """
    def _clean_pid_token(v: Any) -> str:
        s = str(v or "").strip()
        if s.lower() in ("", "none", "nan", "null", "nat"):
            return ""
        return s

    if net is None or net.empty:
        return gpd.GeoDataFrame({"from_id": [], "to_id": [], "geometry": []}, geometry="geometry", crs=getattr(net, "crs", None))

    cand_pairs = [
        ("a_pid", "b_pid"),
        ("from_id", "to_id"),
        ("fromid", "toid"),
        ("fromId", "toId"),
    ]

    out = net.copy()
    best_pair = None
    best_a = None
    best_b = None
    best_score = None
    pole_hint = set(str(x).strip() for x in (pole_ids_hint or set()) if str(x).strip())
    for a_col, b_col in cand_pairs:
        if a_col not in net.columns or b_col not in net.columns:
            continue
        a_vals = net[a_col].apply(_clean_pid_token)
        b_vals = net[b_col].apply(_clean_pid_token)
        both_mask = (a_vals != "") & (b_vals != "")
        distinct_mask = both_mask & (a_vals != b_vals)
        in_hint = 0
        if pole_hint:
            in_hint = int((distinct_mask & a_vals.isin(pole_hint) & b_vals.isin(pole_hint)).sum())
        authority_bonus = 1 if (a_col, b_col) == ("a_pid", "b_pid") else 0
        score = (
            int(in_hint),
            int(distinct_mask.sum()),
            int(both_mask.sum()),
            int(authority_bonus),
        )
        if best_score is None or score > best_score:
            best_pair = (a_col, b_col)
            best_a = a_vals
            best_b = b_vals
            best_score = score

    if not best_pair or best_a is None or best_b is None:
        # Fail-safe: create empty canonical cols so later code won't crash
        if "from_id" not in out.columns:
            out["from_id"] = ""
        if "to_id" not in out.columns:
            out["to_id"] = ""
        try:
            out["from_id"] = out["from_id"].apply(_clean_pid_token)
            out["to_id"] = out["to_id"].apply(_clean_pid_token)
        except Exception:
            pass
        return out

    out["from_id"] = best_a
    out["to_id"] = best_b
    return out


def _network_line_kind(rr: Dict[str, Any]) -> str:
    lk = str(rr.get("ln_kind", "") or "").strip().upper()
    if lk in {"TRUNK", "FEEDER"}:
        return lk
    try:
        raw_is_trunk = rr.get("is_trunk", 0)
        raw_text = str(raw_is_trunk or "").strip().lower()
        if raw_text not in {"", "none", "nan", "null", "nat"}:
            return "TRUNK" if int(float(raw_is_trunk)) == 1 else "FEEDER"
    except Exception:
        pass
    lt = str(rr.get("ln_type", "") or "").strip().upper()
    if lt in {"TRUNK", "FEEDER"}:
        return lt
    return ""


def _customer_priority_weight_from_row(row: Dict[str, Any]) -> float:
    raw = row.get(CV.FIELD_WEIGHT, row.get(CV.FIELD_WEIGHT_ALIAS, CV.DEFAULT_WEIGHT))
    try:
        weight = float(raw or 0.0)
    except Exception:
        weight = 0.0
    if weight > 0.0:
        return float(weight)
    band = row.get(CV.FIELD_BAND, row.get(CV.FIELD_BAND_ALIAS, CV.DEFAULT_BAND))
    return float(CV.band_weight(band))


def _get_root_pole_ids_for_service_validation(ctx: Dict[str, Any]) -> List[str]:
    for key in (
        "stage9_root_pole_ids",
        "stage9_inferred_root_pole_ids",
        "stage7_root_pole_ids",
        "stage6_root_pole_ids",
        "stage3_root_pole_ids",
        "stage10_root_pole_ids",
        "stage10_roots",
    ):
        roots = ctx.get(key)
        if isinstance(roots, list):
            out = [str(x).strip() for x in roots if str(x).strip()]
            if out:
                return sorted(list(dict.fromkeys(out)))
    return []


def _clean_stage9_pid(value: Any) -> str:
    s = str(value or "").strip()
    if s.lower() in ("", "none", "nan", "null", "nat"):
        return ""
    return s


def _infer_root_pole_ids_from_poles(poles: gpd.GeoDataFrame) -> List[str]:
    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return []
    pole_ids = {_clean_stage9_pid(v) for v in poles["pole_id"].tolist()}
    pole_ids.discard("")
    if not pole_ids:
        return []

    counts: Dict[str, int] = {}
    for col in ("pme_root", "root_pole_id", "root_id", "source_root", "source_root_id"):
        if col not in poles.columns:
            continue
        for raw in poles[col].tolist():
            pid = _clean_stage9_pid(raw)
            if pid and pid in pole_ids:
                counts[pid] = int(counts.get(pid, 0)) + 1

    if counts:
        return [pid for pid, _count in sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))]

    if "root_i" in poles.columns and "d_root" in poles.columns:
        candidates: List[str] = []
        for _idx, row in poles.iterrows():
            pid = _clean_stage9_pid(row.get("pole_id"))
            if not pid:
                continue
            try:
                d_root = float(row.get("d_root", float("nan")))
            except Exception:
                d_root = float("nan")
            if math.isfinite(d_root) and abs(d_root) <= 1e-6:
                candidates.append(pid)
        if candidates:
            return sorted(list(dict.fromkeys(candidates)))

    return []


def _ensure_stage9_root_ids_from_poles(ctx: Dict[str, Any], poles: gpd.GeoDataFrame) -> List[str]:
    roots = _get_root_pole_ids_for_service_validation(ctx)
    if roots:
        return roots
    inferred = _infer_root_pole_ids_from_poles(poles)
    if inferred:
        ctx["stage9_root_pole_ids"] = list(inferred)
        ctx["stage9_inferred_root_pole_ids"] = list(inferred)
        try:
            U._log(ctx, "Stage9: inferred source root pole id(s) from poles_all attributes: " + ",".join(inferred[:12]))
        except Exception:
            pass
    return inferred


def _ctx_flag(ctx: Dict[str, Any], key: str, default: bool = False) -> bool:
    try:
        value = ctx.get(key, default)
    except Exception:
        value = default
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    try:
        return bool(int(float(value)))
    except Exception:
        return bool(default)


def _rooted_main_component_union(
    comps: List[Set[str]],
    root_pole_ids: List[str],
) -> Tuple[Set[str], str]:
    """
    Choose the network "main" set from roots when available.

    Returns:
      (node_set, mode) where mode is one of:
        - "roots": union of components that contain at least one root
        - "largest": fallback to largest component when no roots match
        - "empty": no components available
    """
    comp_sets = [set(c) for c in comps if c]
    if not comp_sets:
        return set(), "empty"

    root_set = {str(x).strip() for x in (root_pole_ids or []) if str(x).strip()}
    if root_set:
        rooted_union: Set[str] = set()
        for comp in comp_sets:
            if comp & root_set:
                rooted_union |= comp
        if rooted_union:
            return rooted_union, "roots"

    # deterministic fallback
    largest = max(
        comp_sets,
        key=lambda s: (len(s), sorted(list(s))[0] if s else ""),
    )
    return set(largest), "largest"


def _normalize_feeder_generation_mode_local(value: Any) -> str:
    s = str(value or "").strip().upper()
    if s in {"DENSITY", "DENSITY_SPINE", "DENSITY_CORRIDOR", "SERVICE_RADIUS", "SERVICE_RADIUS_SPINE"}:
        return "DENSITY_SPINE"
    return "RPCST_C"


def _current_feeder_generation_mode(ctx: Dict[str, Any]) -> str:
    params = ctx.get("parameters") if isinstance(ctx.get("parameters"), dict) else {}
    for key in ("stage6_feeder_generation_mode", "feeder_generation_mode", "stage6_method"):
        raw = ctx.get(key, None)
        if raw not in (None, ""):
            return _normalize_feeder_generation_mode_local(raw)
        raw = params.get(key, None)
        if raw not in (None, ""):
            return _normalize_feeder_generation_mode_local(raw)
    return "RPCST_C"


def _build_rooted_main_component_from_layers(
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    root_pole_ids: List[str],
) -> Tuple[Dict[str, Point], Optional[gpd.GeoDataFrame], Set[str], str]:
    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return {}, net, set(), "empty"
    pole_pt: Dict[str, Point] = {}
    for _, rr in poles.iterrows():
        pid = str(rr.get("pole_id", "") or "").strip()
        pt = _as_point(rr.geometry)
        if pid and _is_finite_point(pt):
            pole_pt[pid] = pt
    if not pole_pt or net is None or net.empty:
        return pole_pt, net, set(), "empty"

    net2 = _normalize_net_endpoints(net.copy(), set(pole_pt.keys()))
    G = nx.Graph()
    for pid in pole_pt.keys():
        G.add_node(pid)
    for _, rr in net2.iterrows():
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if a and b and a != b and a in pole_pt and b in pole_pt:
            G.add_edge(a, b)
    comps = [set(c) for c in nx.connected_components(G)] if G.number_of_nodes() else []
    main_set, main_mode = _rooted_main_component_union(comps, root_pole_ids)
    return pole_pt, net2, main_set, main_mode


def _floating_component_signature(
    run_id: str,
    component_keys: List[str],
) -> str:
    """
    Deterministic signature used to detect stale floating-component decisions.
    """
    rid = str(run_id or "").strip()
    keys = sorted([str(k).strip() for k in component_keys if str(k).strip()])
    raw = rid + "||" + "||".join(keys)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _prune_net_endpoint_mismatches(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    *,
    tag: str,
) -> Tuple[Optional[gpd.GeoDataFrame], Dict[str, int]]:
    """
    Remove net rows whose endpoints are blank, self-looped, or reference
    pole_ids that do not exist in poles_all.
    """
    report = {
        "edges_before": 0,
        "edges_after": 0,
        "dropped_missing_endpoint": 0,
        "dropped_unknown_endpoint": 0,
        "dropped_self_loop": 0,
    }
    if net is None or net.empty:
        return net, report

    pole_set = set(poles["pole_id"].astype(str).str.strip().tolist())
    net2 = _normalize_net_endpoints(net.copy(), pole_set)
    report["edges_before"] = int(len(net2))

    if poles is None or poles.empty or "pole_id" not in poles.columns:
        report["edges_after"] = int(len(net2))
        return net2, report

    keep_mask: List[bool] = []

    for _, rr in net2.iterrows():
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if (not a) or (not b):
            report["dropped_missing_endpoint"] += 1
            keep_mask.append(False)
            continue
        if a == b:
            report["dropped_self_loop"] += 1
            keep_mask.append(False)
            continue
        if (a not in pole_set) or (b not in pole_set):
            report["dropped_unknown_endpoint"] += 1
            keep_mask.append(False)
            continue
        keep_mask.append(True)

    net3 = net2.loc[keep_mask].copy()
    report["edges_after"] = int(len(net3))

    dropped_total = (
        int(report["dropped_missing_endpoint"])
        + int(report["dropped_unknown_endpoint"])
        + int(report["dropped_self_loop"])
    )
    if dropped_total > 0:
        U._log(
            ctx,
            "Stage9: endpoint-integrity prune "
            f"({tag}) removed {dropped_total} edge(s) "
            f"(missing={report['dropped_missing_endpoint']}, "
            f"unknown={report['dropped_unknown_endpoint']}, "
            f"self={report['dropped_self_loop']}).",
        )
    return net3, report


def _ensure_trunk_endpoint_poles_present(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
) -> Tuple[gpd.GeoDataFrame, int]:
    return _ensure_network_endpoint_poles_present(ctx, poles, net, line_kinds={"TRUNK"})


def _ensure_network_endpoint_poles_present(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    *,
    line_kinds: Optional[Set[str]] = None,
) -> Tuple[gpd.GeoDataFrame, int]:
    """
    Safety guard:
    Ensure every selected network edge endpoint pole_id exists in poles_all.
    If missing, reconstruct a pole at the line endpoint geometry.
    """
    if poles is None or poles.empty or net is None or net.empty:
        return poles, 0
    if "pole_id" not in poles.columns:
        return poles, 0
    allowed_kinds = {str(k or "").strip().upper() for k in (line_kinds or {"TRUNK", "FEEDER"}) if str(k or "").strip()}
    if not allowed_kinds:
        return poles, 0

    net2 = _normalize_net_endpoints(net.copy())
    pole_set = set(poles["pole_id"].astype(str).str.strip().tolist())
    cols = list(poles.columns)
    add_rows: List[Dict[str, Any]] = []

    def _base_row(pid: str, p: Point, root_i: int, role: str) -> Dict[str, Any]:
        row = {c: None for c in cols}
        row["pole_id"] = str(pid)
        row["geometry"] = Point(float(p.x), float(p.y))
        if "root_i" in row:
            row["root_i"] = int(root_i)
        if "is_feeder" in row:
            row["is_feeder"] = 0 if str(role).strip().upper() == "TRUNK" else 1
        if "pole_role" in row:
            row["pole_role"] = str(role).strip().upper() or "FEEDER"
        if "ptype" in row:
            row["ptype"] = "int"
        if "ptype_eng" in row:
            row["ptype_eng"] = "int"
        if "src_cust" in row:
            row["src_cust"] = ""
        return row

    for _, rr in net2.iterrows():
        kind = _network_line_kind(rr.to_dict() if hasattr(rr, "to_dict") else dict(rr))
        if kind not in allowed_kinds:
            continue

        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        g = rr.get("geometry", None)
        if (not a) or (not b) or (a == b):
            continue
        if g is None or getattr(g, "is_empty", True) or not isinstance(g, LineString):
            continue
        try:
            cc = list(g.coords)
            if len(cc) < 2:
                continue
            pa = Point(float(cc[0][0]), float(cc[0][1]))
            pb = Point(float(cc[-1][0]), float(cc[-1][1]))
        except Exception:
            continue
        try:
            root_i = int(rr.get("root_i", 1) or 1)
        except Exception:
            root_i = 1

        if a not in pole_set and math.isfinite(float(pa.x)) and math.isfinite(float(pa.y)):
            add_rows.append(_base_row(a, pa, root_i, kind))
            pole_set.add(a)
        if b not in pole_set and math.isfinite(float(pb.x)) and math.isfinite(float(pb.y)):
            add_rows.append(_base_row(b, pb, root_i, kind))
            pole_set.add(b)

    if not add_rows:
        return poles, 0

    add_gdf = gpd.GeoDataFrame(add_rows, geometry="geometry", crs=poles.crs)
    out = pd.concat([poles, add_gdf], ignore_index=True)
    U._log(
        ctx,
        "Stage9: reconstructed missing network endpoint poles "
        f"(kinds={','.join(sorted(allowed_kinds))}, n={len(add_rows)}).",
    )
    return out, int(len(add_rows))


def _network_connectivity_view(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
) -> Dict[str, Any]:
    def _clean_pid_token(v: Any) -> str:
        s = str(v or "").strip()
        if s.lower() in {"", "none", "nan", "null", "nat"}:
            return ""
        return s

    pole_pt: Dict[str, Point] = {}
    pole_set: Set[str] = set()
    if poles is not None and (not poles.empty) and "pole_id" in poles.columns:
        for _, rr in poles.iterrows():
            pid = str(rr.get("pole_id", "") or "").strip()
            pt = _as_point(rr.geometry)
            if not pid or not _is_finite_point(pt):
                continue
            pole_set.add(pid)
            pole_pt[pid] = pt

    net2 = _normalize_net_endpoints(net.copy(), pole_set) if net is not None else None
    G = nx.Graph()
    edge_rows: List[Dict[str, Any]] = []
    if net2 is not None and (not net2.empty):
        for rec in net2.to_dict("records"):
            kind = _network_line_kind(rec)
            if kind not in {"TRUNK", "FEEDER"}:
                continue
            a = _clean_pid_token(rec.get("from_id"))
            b = _clean_pid_token(rec.get("to_id"))
            g = rec.get("geometry")
            if not a or not b or a == b:
                continue
            if a not in pole_set or b not in pole_set:
                continue
            if not isinstance(g, LineString) or g.is_empty:
                continue
            pa = pole_pt.get(a)
            pb = pole_pt.get(b)
            if pa is None or pb is None or (not _is_finite_point(pa)) or (not _is_finite_point(pb)):
                continue
            try:
                edge_len = float(rec.get("len_m", 0.0) or 0.0)
            except Exception:
                edge_len = 0.0
            if (not math.isfinite(edge_len)) or edge_len <= 0.0:
                try:
                    edge_len = float(g.length or 0.0)
                except Exception:
                    edge_len = 0.0
            G.add_edge(a, b, weight=float(edge_len))
            edge_rows.append({"kind": kind, "a": a, "b": b, "geometry": g, "record": rec})

    comps = [set(c) for c in nx.connected_components(G)] if G.number_of_nodes() else []
    root_ids = _get_root_pole_ids_for_service_validation(ctx)
    main_set, main_mode = _rooted_main_component_union(comps, root_ids)
    if not main_set and comps:
        main_set = set(max(comps, key=lambda s: (len(s), sorted(list(s))[0] if s else "")))
        main_mode = "largest"
    return {
        "pole_pt": pole_pt,
        "pole_set": pole_set,
        "net": net2,
        "graph": G,
        "components": comps,
        "main_set": main_set,
        "main_mode": main_mode,
        "edges": edge_rows,
    }


def _build_disconnected_span_reconnect_need(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    *,
    reconstructed_endpoint_poles: int = 0,
) -> Optional[Dict[str, Any]]:
    if poles is None or poles.empty or net is None or net.empty:
        return None
    view = _network_connectivity_view(ctx, poles, net)
    main_set = set(view.get("main_set") or set())
    pole_pt = view.get("pole_pt") or {}
    comps = list(view.get("components") or [])
    edges = list(view.get("edges") or [])
    if not main_set or not comps or not edges:
        return None

    main_edges = [row for row in edges if row.get("a") in main_set and row.get("b") in main_set]
    if not main_edges:
        return None

    components: List[Dict[str, Any]] = []
    for idx, comp in enumerate(comps, start=1):
        comp_ids = sorted([str(pid).strip() for pid in comp if str(pid).strip()])
        if not comp_ids:
            continue
        if set(comp_ids).issubset(main_set):
            continue

        best: Optional[Tuple[float, str, str, str, str]] = None
        for pid in comp_ids:
            p = pole_pt.get(pid)
            if p is None or (not _is_finite_point(p)):
                continue
            for edge in main_edges:
                g = edge.get("geometry")
                if not isinstance(g, LineString) or g.is_empty:
                    continue
                try:
                    d = float(p.distance(g))
                except Exception:
                    continue
                if not math.isfinite(d):
                    continue
                cand = (
                    float(d),
                    str(pid),
                    str(edge.get("kind", "") or ""),
                    str(edge.get("a", "") or ""),
                    str(edge.get("b", "") or ""),
                )
                if best is None or cand < best:
                    best = cand
        if best is None:
            continue

        bridge_m, comp_pid, nearest_kind, anchor_a, anchor_b = best
        components.append(
            {
                "comp_id": f"DS{len(components) + 1:02d}",
                "comp_key": "|".join(comp_ids),
                "pole_ids": comp_ids,
                "comp_pid": str(comp_pid),
                "bridge_m": float(bridge_m),
                "nearest_kind": str(nearest_kind),
                "anchor_a": str(anchor_a),
                "anchor_b": str(anchor_b),
            }
        )

    if not components:
        return None

    comp_keys = sorted([str(row.get("comp_key", "") or "").strip() for row in components if str(row.get("comp_key", "") or "").strip()])
    req_raw = "DISCONNECTED_SPAN_RECONNECT|" + str(int(reconstructed_endpoint_poles)) + "|" + "|".join(comp_keys)
    req_id = "SPANFIX-" + hashlib.sha1(req_raw.encode("utf-8")).hexdigest()[:12]
    msg = (
        f"Detected {len(components)} disconnected feeder/trunk span group(s) in the edited network."
        "\n\nWould you like the program to reconnect them automatically at the nearest valid network point before recalculation continues?"
    )
    if int(reconstructed_endpoint_poles) > 0:
        msg += f"\n\nIt will also rebuild {int(reconstructed_endpoint_poles)} missing endpoint pole(s) directly from the edited line geometry."
    payload = {
        "request_id": req_id,
        "component_count": int(len(components)),
        "disconnected_components": components,
        "reconstructed_endpoint_poles": int(reconstructed_endpoint_poles),
        "main_component_mode": str(view.get("main_mode") or ""),
    }
    return {"kind": "DISCONNECTED_SPAN_RECONNECT", "message": msg, "payload": payload}


def _reconnect_disconnected_span_components(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    *,
    component_rows: List[Dict[str, Any]],
    epsg: int,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], Dict[str, Any]]:
    stats = {
        "components_requested": 0,
        "components_connected": 0,
        "components_failed": 0,
        "junction_poles_added": 0,
        "bridge_edges_added": 0,
    }
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, stats
    rows = [row for row in (component_rows or []) if isinstance(row, dict)]
    if not rows:
        return poles, net, stats

    poles_out = poles.copy()
    net_out = _normalize_net_endpoints(net.copy())
    stats["components_requested"] = int(len(rows))

    for row in rows:
        view = _network_connectivity_view(ctx, poles_out, net_out)
        main_set = set(view.get("main_set") or set())
        pole_pt = view.get("pole_pt") or {}
        if not main_set:
            stats["components_failed"] = int(stats["components_failed"]) + 1
            continue

        comp_pole_ids = [
            str(pid).strip()
            for pid in (row.get("pole_ids") or [])
            if str(pid).strip() and str(pid).strip() not in main_set and str(pid).strip() in pole_pt
        ]
        comp_pid = str(row.get("comp_pid", "") or "").strip()
        if comp_pid not in comp_pole_ids:
            comp_pid = comp_pole_ids[0] if comp_pole_ids else ""
        if not comp_pid:
            stats["components_failed"] = int(stats["components_failed"]) + 1
            continue

        service_pt = pole_pt.get(comp_pid)
        if service_pt is None or (not _is_finite_point(service_pt)):
            stats["components_failed"] = int(stats["components_failed"]) + 1
            continue

        existing_ids = set(str(x).strip() for x in poles_out["pole_id"].astype(str).tolist() if str(x).strip())
        before_poles = int(len(existing_ids))
        before_edges = int(len(net_out))
        poles_try, net_try, connected = _attach_service_pole_to_nearest_mainline(
            ctx,
            poles_out,
            net_out,
            epsg,
            service_pid=str(comp_pid),
            service_pt=service_pt,
            existing_ids=existing_ids,
            preferred_kind="FEEDER",
            candidate_node_ids=main_set,
        )
        if not connected:
            stats["components_failed"] = int(stats["components_failed"]) + 1
            continue

        poles_out = poles_try
        net_out = _normalize_net_endpoints(net_try)
        after_poles = int(len(set(str(x).strip() for x in poles_out["pole_id"].astype(str).tolist() if str(x).strip())))
        after_edges = int(len(net_out))
        stats["components_connected"] = int(stats["components_connected"]) + 1
        stats["junction_poles_added"] = int(stats["junction_poles_added"]) + max(0, after_poles - before_poles)
        stats["bridge_edges_added"] = int(stats["bridge_edges_added"]) + max(0, after_edges - before_edges)

    return poles_out, net_out, stats

def _choose_best_service_row_for_customer(
    cid: str,
    rows: List[Dict[str, Any]],
    pole_to_custset: Dict[str, Set[str]],
) -> Dict[str, Any]:
    """
    Shared rule for resolving duplicate service lines for ONE customer.

    Priority:
      1) pole with fewer OTHER customers already attached
      2) shorter service line
      3) smaller pole_id (stable tie-break)

    This must be the ONLY decision rule used everywhere in Stage 9.
    """
    def _safe_pid(x: Any) -> str:
        return str(x or "").strip()

    def _safe_len(x: Any) -> float:
        try:
            v = float(x)
            return v if math.isfinite(v) else float("inf")
        except Exception:
            return float("inf")

    cand = []
    for r in rows:
        pid = _safe_pid(r.get("pole_id", ""))
        lm = _safe_len(r.get("len_m", r.get("svc_len_m", None)))

        others_on_pole = 0
        if pid:
            others_on_pole = int(len(set(pole_to_custset.get(pid, set())) - {cid}))

        cand.append((others_on_pole, lm, pid, r))

    cand.sort(key=lambda t: (t[0], t[1], t[2]))
    return cand[0][3]


def _dedupe_service_cables_one_per_customer(
    svc_gdf: gpd.GeoDataFrame,
    cust_id_col: str,
    prefer_len_col: str = "svc_len"
) -> tuple[gpd.GeoDataFrame, dict]:
    """
    Keep exactly 1 service cable per customer: the shortest.
    Returns (deduped_gdf, stats).
    """
    stats = {"before": int(len(svc_gdf)), "customers_with_dupes": 0, "removed": 0}

    if svc_gdf.empty:
        return svc_gdf, stats

    if cust_id_col not in svc_gdf.columns:
        raise KeyError(f"Service cables layer missing customer id column: {cust_id_col}")

    # Use svc_len if present, otherwise geometry length
    if prefer_len_col in svc_gdf.columns:
        sort_col = prefer_len_col
    else:
        sort_col = "__geom_len__"
        svc_gdf = svc_gdf.copy()
        svc_gdf[sort_col] = svc_gdf.geometry.length

    # Find duplicates
    dup_mask = svc_gdf.duplicated(subset=[cust_id_col], keep=False)
    stats["customers_with_dupes"] = int(svc_gdf.loc[dup_mask, cust_id_col].nunique())

    # Keep shortest per customer
    svc_sorted = svc_gdf.sort_values(by=[cust_id_col, sort_col], ascending=[True, True])
    svc_keep = svc_sorted.drop_duplicates(subset=[cust_id_col], keep="first")

    stats["removed"] = int(len(svc_gdf) - len(svc_keep))
    stats["after"] = int(len(svc_keep))

    # Clean helper col
    if "__geom_len__" in svc_keep.columns:
        svc_keep = svc_keep.drop(columns=["__geom_len__"])

    return svc_keep, stats


def _load_no_go_union(ctx, params, epsg: int):
    p = str(ctx.get("exclusion_shp") or "").strip()
    if not p or (not os.path.exists(p)):
        return None
    try:
        ng = gpd.read_file(p)
        ng = U._reproject_to_epsg(ng, int(epsg), ctx, "no_go_zones")
        geoms = [g for g in ng.geometry.tolist() if g is not None and (not g.is_empty)]
        if not geoms:
            return None
        u = unary_union(geoms)
        if u is None or getattr(u, "is_empty", True):
            return None
        return u
    except Exception:
        return None



def build_floating_components_need(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Detect "floating poles" after Stage 11.

    FLOATING POLE DEFINITION (what YOU want):
    - A pole that is NOT connected to ANY TRUNK or FEEDER line.
    - It may still have service cables / customers.

    Behaviour:
    - If a floating pole serves 0 houses (within service max distance), delete it BEFORE GUI.
    - Otherwise include it in the popup review.
    - Also compute:
        * houses_served (0..6)
        * additional_poles_required (rough estimate using feeder_max_edge_m)
    """

    import os
    import math
    import networkx as nx
    import geopandas as gpd

    # ----------------------------
    # 1) Load inputs (ROBUST PATH RESOLUTION)
    # ----------------------------
    final_dir = str(ctx.get("final_dir") or "").strip()
    inter_dir = str(ctx.get("inter_dir") or "").strip()

    # Accept any of these keys (different stages use different names)
    poles_path = (
        str(ctx.get("poles_all_path") or ctx.get("poles_shp") or "").strip()
    )
    net_path = (
        str(ctx.get("net_lns_path") or ctx.get("net_lns_shp") or "").strip()
    )

    # Fallback to canonical outputs on disk
    if (not poles_path) and final_dir:
        poles_path = os.path.join(final_dir, "poles_all.shp")
    if (not net_path) and final_dir:
        net_path = os.path.join(final_dir, "net_lns.shp")

    # Last fallback: sometimes network is still in intermediate
    if (not net_path or not os.path.exists(net_path)) and inter_dir:
        for cand in (
            str(ctx.get("stage5_net_work_shp") or "").strip(),
            os.path.join(inter_dir, "net_lns_work.shp"),
            os.path.join(inter_dir, "net_work.shp"),
        ):
            if cand and os.path.exists(cand):
                net_path = cand
                break

    # If still missing, DO NOT pretend "OK" — log why, then return empty safely.
    if (not poles_path) or (not os.path.exists(poles_path)):
        try:
            U._log(ctx, f"build_floating_components_need: poles file missing (tried: {poles_path})")
        except Exception:
            pass
        return {"status": "OK", "need": {"floating_components": []}}

    if (not net_path) or (not os.path.exists(net_path)):
        try:
            U._log(ctx, f"build_floating_components_need: net file missing (tried: {net_path})")
        except Exception:
            pass
        return {"status": "OK", "need": {"floating_components": []}}

    # Store resolved paths back into ctx so Stage 13 can reuse them
    ctx["poles_shp"] = poles_path
    ctx["net_lns_shp"] = net_path

    poles = gpd.read_file(poles_path)
    net = gpd.read_file(net_path)




    if poles.empty:
        return {"status": "OK", "need": {"floating_components": []}}

    # Normalize pole id field
    poles = _ensure_valid_pole_ids(poles)
    poles["pole_id"] = poles["pole_id"].astype(str)

    # ----------------------------
    # 2) Only use TRUNK/FEEDER lines to define connectivity
    # ----------------------------
    # Stage 11 writes ln_kind in {"trunk","feeder"} and is_trunk boolean.
    if "ln_kind" in net.columns:
        net_tf = net[net["ln_kind"].astype(str).str.lower().isin(["trunk", "feeder"])].copy()
    else:
        # fallback: if user has other schema
        # (we keep lines that look like trunk/feeder by text in a "type" column)
        typcol = None
        for cand in ("line_type", "kind", "type", "asset_type"):
            if cand in net.columns:
                typcol = cand
                break
        if typcol:
            net_tf = net[net[typcol].astype(str).str.lower().str.contains("trunk|feeder")].copy()
        else:
            # if we cannot identify trunk/feeder, assume net is trunk/feeder already
            net_tf = net.copy()

    # --- normalize endpoints robustly (accept a_pid/b_pid etc) ---
    net_tf = _normalize_net_endpoints(net_tf)

    def _clean_pid(v: Any) -> str:
        s = str(v or "").strip()
        s_low = s.lower()
        if s_low in ("", "none", "nan", "null"):
            return ""
        return s

    net_tf["from_id"] = net_tf["from_id"].apply(_clean_pid)
    net_tf["to_id"] = net_tf["to_id"].apply(_clean_pid)

    pole_ids = set(poles["pole_id"].tolist())

    # ----------------------------
    # 3) Build trunk/feeder graph over poles
    # ----------------------------
    G = nx.Graph()
    for pid in pole_ids:
        G.add_node(pid)

    edge_count = 0
    for _, r in net_tf.iterrows():
        a = _clean_pid(r.get("from_id"))
        b = _clean_pid(r.get("to_id"))
        if not a or not b:
            continue
        if a == b:
            continue
        if a in pole_ids and b in pole_ids:
            G.add_edge(a, b)
            edge_count += 1

    comps = list(nx.connected_components(G)) if G.number_of_nodes() else []
    if not comps:
        # no poles in graph = nothing to do
        return {"status": "OK", "need": {"floating_components": []}}

    # choose main component(s) by source roots where possible; fallback to largest
    root_ids = _get_root_pole_ids_for_service_validation(ctx)
    main_comp, main_mode = _rooted_main_component_union([set(c) for c in comps], root_ids)
    if not main_comp:
        return {"status": "OK", "need": {"floating_components": []}}
    try:
        U._log(ctx, f"build_floating_components_need: main_component_mode={main_mode} roots={len(root_ids)}")
    except Exception:
        pass
    main_poles = poles[poles["pole_id"].isin(main_comp)].copy()

    # ----------------------------
    # 4) Compute "houses served" per pole (buffer = max_svc_m, take closest 6)
    # ----------------------------

    params = ctx.get("parameters")
    if not isinstance(params, dict):
        params = {}

    def _p(name: str, default: float) -> float:
        v = params.get(name, ctx.get(name, default))
        try:
            return float(v)
        except Exception:
            return float(default)

    max_svc_m = _p("max_svc_m", 60.0)
    feeder_max_edge_m = _p("feeder_max_edge_m", max_svc_m)

    customers = _read_customers_points(ctx)
    if customers is None or customers.empty:
        # no customers -> any non-main pole serves 0 -> delete them all before GUI
        floating_ids_all = set(poles["pole_id"]) - set(main_comp)
        if floating_ids_all:
            poles2 = poles[~poles["pole_id"].isin(floating_ids_all)].copy()
            poles2.to_file(poles_path)
        return {"status": "OK", "need": {"floating_components": []}}

    # spatial index for customers
    cust_sindex = customers.sindex

    def served_count_for_pole(p_geom):
        # candidates in bbox of buffer
        buf = p_geom.buffer(max_svc_m)
        idxs = list(cust_sindex.intersection(buf.bounds))
        if not idxs:
            return 0
        cand = customers.iloc[idxs]
        # true within buffer
        cand = cand[cand.geometry.within(buf)]
        if cand.empty:
            return 0
        # closest 6
        dists = cand.geometry.distance(p_geom)
        return int(min(6, dists.nsmallest(6).shape[0]))

    # precompute nearest-main distance for additional poles estimate
    if not main_poles.empty:
        main_sindex = main_poles.sindex

        def _nearest_main_geom(p_geom):
            """
            Robustly return the *single* nearest geometry from main_poles to p_geom.
            Handles GeoPandas/Shapely return-shape differences.
            """
            try:
                res = main_sindex.nearest(p_geom, return_all=False)
            except TypeError:
                # older versions
                res = main_sindex.nearest(p_geom, 1)

            # Possible shapes:
            # - generator/iterable of indices
            # - numpy array
            # - tuple(arr_from, arr_to) in some versions
            idx = None

            try:
                # tuple of arrays
                if isinstance(res, tuple) and len(res) >= 1:
                    a0 = res[0]
                    idx = int(list(a0)[0]) if hasattr(a0, "__iter__") else int(a0)
                else:
                    # iterable of indices
                    idx = int(list(res)[0]) if hasattr(res, "__iter__") and not isinstance(res, (str, bytes)) else int(res)
            except Exception:
                idx = None

            if idx is None:
                return None

            try:
                g = main_poles.iloc[int(idx)].geometry
                return g
            except Exception:
                return None

        def additional_poles_needed(p_geom):
            nearest_geom = _nearest_main_geom(p_geom)
            if nearest_geom is None or nearest_geom.is_empty:
                return 0
            try:
                d = float(p_geom.distance(nearest_geom))
            except Exception:
                return 0
            segs = int(math.ceil(d / feeder_max_edge_m)) if feeder_max_edge_m > 0 else 0
            return int(max(0, segs - 1))


    else:
        def additional_poles_needed(_p_geom):
            return 0

    poles["houses_served"] = poles.geometry.apply(served_count_for_pole)
    poles["additional_poles_required"] = poles.geometry.apply(additional_poles_needed)

    # ----------------------------
    # 5) Identify floating poles (NOT connected to main trunk/feeder component)
    # ----------------------------
    comp_of = {}
    for i, nodes in enumerate(comps):
        for n in nodes:
            comp_of[n] = i

    floating_poles = poles[~poles["pole_id"].isin(main_comp)].copy()

    # Auto-delete floaters that serve 0 houses (BEFORE GUI)
    delete_ids = set(floating_poles.loc[floating_poles["houses_served"] <= 0, "pole_id"].tolist())
    if delete_ids:
        poles_kept = poles[~poles["pole_id"].isin(delete_ids)].copy()
        poles_kept.to_file(poles_path)  # overwrite so later stages never see them
        # refresh floating list after delete
        poles = poles_kept
        floating_poles = poles[~poles["pole_id"].isin(main_comp)].copy()

    if floating_poles.empty:
        return {"status": "OK", "need": {"floating_components": []}}

    # ----------------------------
    # 6) Group into floating components and write Leaflet HTML into maps_dir
    # ----------------------------
    floating_components: List[Dict[str, Any]] = []

    # group by component index in G (based on trunk/feeder connectivity)
    group = {}
    for pid in floating_poles["pole_id"].tolist():
        ci = comp_of.get(pid, -1)
        group.setdefault(ci, []).append(pid)

    for ci, pids in sorted(group.items(), key=lambda kv: len(kv[1]), reverse=True):
        sub = floating_poles[floating_poles["pole_id"].isin(pids)].copy()
        pids_s = sorted([str(x).strip() for x in pids if str(x).strip()])
        sub = floating_poles[floating_poles["pole_id"].isin(pids)].copy()

        # Stage 13 expects comp_key so it can return actions {comp_key: "CONNECT"/...}
        comp_key = "|".join(pids_s)

        floating_components.append({
            # --- Stage 13 fields ---
            "comp_id": f"FC{len(floating_components)+1:02d}",
            "comp_key": comp_key,
            "pole_ids": pids_s,
            "n_poles": int(len(pids_s)),
            "n_cust": int(sub["houses_served"].sum()),  # "houses served" is what you're using as customers-served
            "add_poles": int(sub["additional_poles_required"].max()) if "additional_poles_required" in sub.columns and (not sub.empty) else 0,

            # --- keep your original fields too (harmless, useful for debugging) ---
            "component_id": int(ci),
            "num_poles": int(len(pids_s)),
            "total_houses_served": int(sub["houses_served"].sum()) if "houses_served" in sub.columns else 0,
            "max_houses_on_one_pole": int(sub["houses_served"].max()) if "houses_served" in sub.columns and (not sub.empty) else 0,
        })



    # Write HTML into maps_dir so Stage13 can serve it
    maps_dir = ctx.get("maps_dir") or ctx.get("tmp_dir") or os.path.dirname(poles_path)
    os.makedirs(maps_dir, exist_ok=True)
    html_path = os.path.join(maps_dir, "floating_components_review.html")

    # very simple leaflet map: floating poles red, main poles gray
    # popups show houses served + additional poles required
    _write_floating_leaflet_html(
        html_path=html_path,
        poles=poles,
        main_comp_ids=set(main_comp),
        floating_components=floating_components,
        max_svc_m=max_svc_m,
    )

    comp_keys_for_meta = sorted(
        [
            str(r.get("comp_key", "") or "").strip()
            for r in floating_components
            if str(r.get("comp_key", "") or "").strip()
        ]
    )
    run_id_for_meta = str(ctx.get("run_id", "") or "").strip()
    need = {
        "floating_components": floating_components,
        "html_path": html_path,
        "max_svc_m": max_svc_m,
        "actions_meta": {
            "run_id": run_id_for_meta,
            "component_sig": _floating_component_signature(run_id_for_meta, comp_keys_for_meta),
            "component_count": int(len(comp_keys_for_meta)),
            "component_keys": comp_keys_for_meta,
        },
    }
    return {"status": "NEED_USER_INPUT", "need": need}

def _write_floating_leaflet_html(
    html_path: str,
    poles: gpd.GeoDataFrame,
    main_comp_ids: set,
    floating_components: List[Dict[str, Any]],
    max_svc_m: float,
) -> None:
    """
    Write a Leaflet HTML map for floating pole review.

    IMPORTANT:
    This version restores the JavaScript hooks Stage 13 expects:
      - window.__highlightComp(comp_key)
      - window.__highlightMultipleComps(comp_keys)

    So:
      - clicking a table row highlights one floating component
      - ticking checkboxes highlights multiple floating components
    """
    import json

    poles_ll = poles.copy()
    try:
        if poles_ll.crs is not None:
            poles_ll = poles_ll.to_crs(epsg=4326)
    except Exception:
        pass

    # -----------------------------
    # pole_id -> lon/lat
    # -----------------------------
    pid_to_ll: Dict[str, Tuple[float, float]] = {}
    rows = []

    for _, r in poles_ll.iterrows():
        pid = str(r.get("pole_id", "") or "").strip()
        geom = r.geometry
        if (not pid) or geom is None or geom.is_empty:
            continue

        try:
            x = float(geom.x)   # lon
            y = float(geom.y)   # lat
        except Exception:
            continue

        pid_to_ll[pid] = (x, y)

        rows.append({
            "pole_id": pid,
            "x": x,
            "y": y,
            "is_main": bool(pid in main_comp_ids),
            "houses_served": int(r.get("houses_served", 0) or 0),
            "additional_poles_required": int(r.get("additional_poles_required", 0) or 0),
        })

    if rows:
        lons = [r["x"] for r in rows]
        lats = [r["y"] for r in rows]
        minlon, maxlon = min(lons), max(lons)
        minlat, maxlat = min(lats), max(lats)
    else:
        minlon = maxlon = 0.0
        minlat = maxlat = 0.0

    # -----------------------------
    # Build component objects for JS
    # -----------------------------
    comps_js = []
    for comp in floating_components or []:
        pole_ids = [str(x).strip() for x in (comp.get("pole_ids") or []) if str(x).strip()]
        comp_key = str(comp.get("comp_key", "") or "").strip()
        if not comp_key or not pole_ids:
            continue

        comp_pts = [pid_to_ll[pid] for pid in pole_ids if pid in pid_to_ll]

        comps_js.append({
            "comp_key": comp_key,
            "comp_id": str(comp.get("comp_id", "") or ""),
            "n_poles": int(comp.get("n_poles", len(pole_ids)) or len(pole_ids)),
            "n_cust": int(comp.get("n_cust", 0) or 0),
            "add_poles": int(comp.get("add_poles", 0) or 0),
            "pole_ids": pole_ids,
            "comp_pts": comp_pts,
        })

    js_rows = json.dumps(rows)
    js_comps = json.dumps(comps_js)
    rad = float(max_svc_m)

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Floating Pole Review</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<style>
  html, body {{ height: 100%; margin: 0; }}
  #map {{ height: 100%; width: 100%; }}
  .legendbox {{
    background: white; padding: 8px 10px; border-radius: 6px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.3);
    font-family: sans-serif; font-size: 12px; line-height: 1.2;
  }}
</style>
</head>
<body>
<div id="map"></div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const poles = {js_rows};
const comps = {js_comps};

const map = L.map('map', {{ preferCanvas: true }});

if (poles.length > 0) {{
  const bounds = L.latLngBounds(
    L.latLng({minlat}, {minlon}),
    L.latLng({maxlat}, {maxlon})
  );
  map.fitBounds(bounds.pad(0.1));
}} else {{
  map.setView([0, 0], 2);
}}

L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 22,
  attribution: '&copy; OpenStreetMap contributors'
}}).addTo(map);

// --------------------------------------------------
// Draw base poles
// --------------------------------------------------
poles.forEach((d) => {{
  const color = d.is_main ? '#666' : '#d00';
  const statusTxt = d.is_main ? "Connected (trunk/feeder)" : "FLOATING (no trunk/feeder)";

  const m = L.circleMarker([d.y, d.x], {{
    radius: 6,
    color: color,
    weight: 2,
    fillColor: color,
    fillOpacity: 0.8
  }});

  const popup =
    "<b>Pole:</b> " + d.pole_id + "<br/>" +
    "<b>Houses served:</b> " + d.houses_served + "<br/>" +
    "<b>Additional poles required:</b> " + d.additional_poles_required + "<br/>" +
    "<b>Status:</b> " + statusTxt;

  m.bindPopup(popup);
  m.addTo(map);

  if (!d.is_main) {{
    L.circle([d.y, d.x], {{
      radius: {rad:.6f},
      color: color,
      weight: 1,
      fillOpacity: 0.05
    }}).addTo(map);
  }}
}});

// --------------------------------------------------
// Component lookup
// --------------------------------------------------
const compLayers = {{}};
let activeSingleHighlight = null;
let activeMultiHighlights = [];

function clearSingleHighlight() {{
  if (activeSingleHighlight) {{
    try {{ map.removeLayer(activeSingleHighlight); }} catch (e) {{}}
    activeSingleHighlight = null;
  }}
}}

function clearMultiHighlights() {{
  activeMultiHighlights.forEach((lyr) => {{
    try {{ map.removeLayer(lyr); }} catch (e) {{}}
  }});
  activeMultiHighlights = [];
}}

function boundsForPoints(pts) {{
  if (!pts || !pts.length) return null;
  const latlngs = pts.map(pt => L.latLng(pt[1], pt[0]));
  return L.latLngBounds(latlngs);
}}

comps.forEach((c) => {{
  const grp = L.layerGroup();

  (c.comp_pts || []).forEach((pt) => {{
    L.circleMarker([pt[1], pt[0]], {{
      radius: 8,
      weight: 2,
      color: "#d00",
      fillColor: "#d00",
      fillOpacity: 0.15
    }}).addTo(grp);
  }});

  compLayers[c.comp_key] = {{
    comp: c,
    group: grp
  }};
}});

// --------------------------------------------------
// Hooks Stage 13 expects
// --------------------------------------------------
window.__highlightComp = function(compKey) {{
  clearSingleHighlight();

  const entry = compLayers[compKey];
  if (!entry) return;

  const c = entry.comp;
  const glow = L.layerGroup();

  (c.comp_pts || []).forEach((pt) => {{
    L.circleMarker([pt[1], pt[0]], {{
      radius: 13,
      weight: 3,
      color: "#00e5ff",
      fillColor: "#00e5ff",
      fillOpacity: 0.18
    }}).addTo(glow);
  }});

  glow.addTo(map);
  activeSingleHighlight = glow;

  const b = boundsForPoints(c.comp_pts || []);
  if (b && b.isValid()) {{
    map.fitBounds(b.pad(0.35));
  }}
}};

window.__highlightMultipleComps = function(compKeys) {{
  clearMultiHighlights();

  if (!Array.isArray(compKeys) || !compKeys.length) {{
    return;
  }}

  const allPts = [];

  compKeys.forEach((compKey) => {{
    const entry = compLayers[compKey];
    if (!entry) return;

    const c = entry.comp;
    const glow = L.layerGroup();

    (c.comp_pts || []).forEach((pt) => {{
      L.circleMarker([pt[1], pt[0]], {{
        radius: 11,
        weight: 3,
        color: "#ffd400",
        fillColor: "#ffd400",
        fillOpacity: 0.16
      }}).addTo(glow);

      allPts.push(pt);
    }});

    glow.addTo(map);
    activeMultiHighlights.push(glow);
  }});

  const b = boundsForPoints(allPts);
  if (b && b.isValid()) {{
    map.fitBounds(b.pad(0.25));
  }}
}};

const legend = L.control({{position: 'bottomleft'}});
legend.onAdd = function() {{
  const div = L.DomUtil.create('div', 'legendbox');
  div.innerHTML =
    "<b>Floating Pole Review</b><br/>" +
    "<span style='color:#666'>●</span> connected to trunk/feeder network<br/>" +
    "<span style='color:#d00'>●</span> floating pole<br/>" +
    "<span style='color:#00e5ff'>●</span> clicked row highlight<br/>" +
    "<span style='color:#ffd400'>●</span> checkbox multi-select highlight<br/>" +
    "Circle = service radius ({rad:.0f} m)";
  return div;
}};
legend.addTo(map);
</script>
</body>
</html>
"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

def _as_point(g: BaseGeometry | None) -> Point:
    """
    Convert any geometry to a representative Point (safe for Polygons/Lines),
    or a NaN-point if invalid.
    """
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


def _connect_or_drop_floating_service_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    connect_limit_m: float,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """
    Floating-component connectivity sweep.

    Rules:
      - Find pole components NOT connected to the MAIN network.
      - Auto-connect every disconnected component to the nearest reachable main-grid pole.
      - By the time trimming starts, no disconnected pole components should remain.
    """

    # If no net, we cannot evaluate connectivity; do nothing
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, svc_rows, cust_rows, 0, 0

    params = ctx.get("parameters") or {}
    pole_spac = U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=0.0)
    if pole_spac <= 0:
        pole_spac = 50.0  # safe fallback

    floating_min_cust = int(params.get("floating_min_cust", ctx.get("floating_min_cust", 3) or 3) or 3)
    floating_min_cust = max(1, int(floating_min_cust))
    floating_k_main_candidates = int(
        params.get("floating_k_main_candidates", ctx.get("floating_k_main_candidates", 3) or 3) or 3
    )
    floating_k_main_candidates = max(1, int(floating_k_main_candidates))
    floating_score_margin = float(params.get("floating_score_margin", ctx.get("floating_score_margin", 0.0) or 0.0) or 0.0)
    score_cust_prize = float(
        params.get(
            "floating_score_cust_prize",
            params.get("rpcst_prize_per_customer", ctx.get("floating_score_cust_prize", ctx.get("rpcst_prize_per_customer", 105.0) or 105.0)),
        )
        or 105.0
    )
    score_line_cost_per_m = float(
        params.get(
            "floating_score_line_cost_per_m",
            params.get("rpcst_service_cost_per_m", ctx.get("floating_score_line_cost_per_m", ctx.get("rpcst_service_cost_per_m", 1.0) or 1.0)),
        )
        or 1.0
    )
    score_fixed_cost = float(
        params.get(
            "floating_score_fixed_cost",
            params.get("rpcst_tap_connection_cost", ctx.get("floating_score_fixed_cost", ctx.get("rpcst_tap_connection_cost", 0.25 * pole_spac) or (0.25 * pole_spac))),
        )
        or (0.25 * pole_spac)
    )
    score_new_pole_cost = float(
        params.get(
            "floating_score_new_pole_cost",
            params.get("cost_new_pole", ctx.get("floating_score_new_pole_cost", ctx.get("cost_new_pole", 0.35 * pole_spac) or (0.35 * pole_spac))),
        )
        or (0.35 * pole_spac)
    )
    def _as_bool(v: Any, default: bool = False) -> bool:
        if v is None:
            return bool(default)
        if isinstance(v, bool):
            return bool(v)
        s = str(v).strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
        try:
            return bool(int(float(v)))
        except Exception:
            return bool(default)

    floating_force_resolve = _as_bool(
        params.get("floating_force_resolve", ctx.get("floating_force_resolve", 1)),
        default=True,
    )

    def _as_pid(v: Any) -> str:
        s = str(v or "").strip()
        if s.lower() in ("", "none", "nan", "null", "nat"):
            return ""
        return s

    def _is_finite_point(p: Point) -> bool:
        try:
            return p is not None and (not p.is_empty) and math.isfinite(float(p.x)) and math.isfinite(float(p.y))
        except Exception:
            return False

    def _safe_edge_len(rr: Dict[str, Any]) -> float:
        try:
            lm = float(rr.get("len_m", None))
            if math.isfinite(lm) and lm > 0:
                return float(lm)
        except Exception:
            pass
        try:
            g = rr.get("geometry", None)
            if g is not None:
                L = float(getattr(g, "length", 0.0) or 0.0)
                if math.isfinite(L) and L > 0:
                    return float(L)
        except Exception:
            pass
        return 1.0

    def _even_step_points(a: Point, b: Point, step: float, tol_frac: float = 0.10) -> List[Point]:
        # points from a->b excluding start, INCLUDING end
        if not (_is_finite_point(a) and _is_finite_point(b)):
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

    # Build pole_id -> Point (projected CRS)
    poles2 = poles.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    poles2["_pt"] = poles2.geometry.apply(_as_point)
    poles2 = poles2.loc[poles2["_pt"].apply(_is_finite_point)].copy()
    pole_pt: Dict[str, Point] = dict(zip(poles2["pole_id"].tolist(), poles2["_pt"].tolist()))
    existing_ids: Set[str] = set([str(x).strip() for x in poles2["pole_id"].tolist() if str(x).strip()])

    # Build pole -> customers from service lines (truth source in Stage 9)
    pole_to_customers: Dict[str, Set[str]] = {}
    for r in svc_rows:
        cid = _as_pid(r.get("cust_id"))
        pid = _as_pid(r.get("pole_id"))
        if cid and pid:
            pole_to_customers.setdefault(pid, set()).add(cid)

    # Normalize net endpoints (fixes KeyError: 'from_id')
    net2 = _normalize_net_endpoints(net)
    if "from_id" not in net2.columns or "to_id" not in net2.columns:
        return poles, net, svc_rows, cust_rows, 0, 0

    # Build graph of the network
    G = nx.Graph()
    for pid in sorted(pole_pt.keys()):
        G.add_node(str(pid))
    for rr in net2.to_dict("records"):
        a = _as_pid(rr.get("from_id"))
        b = _as_pid(rr.get("to_id"))
        if not a or not b or a == b:
            continue
        G.add_edge(a, b, weight=_safe_edge_len(rr))

    if G.number_of_edges() == 0:
        return poles, net, svc_rows, cust_rows, 0, 0

    # Choose MAIN component from rooted truth when possible; fallback to largest.
    comps = [set(c) for c in nx.connected_components(G)]
    if not comps:
        return poles, net, svc_rows, cust_rows, 0, 0

    root_ids = _get_root_pole_ids_for_service_validation(ctx)
    main_set, main_mode = _rooted_main_component_union(comps, root_ids)
    if not main_set:
        return poles, net, svc_rows, cust_rows, 0, 0
    try:
        U._log(ctx, f"Stage9 floating review: main_component_mode={main_mode} roots={len(root_ids)}")
    except Exception:
        pass

    comp_idx_by_node: Dict[str, int] = {}
    for ci, ns in enumerate(comps):
        for n in ns:
            comp_idx_by_node[str(n)] = int(ci)

    # Build floating components from ALL disconnected network components.
    # This keeps the whole grid radial from the GU before trimming starts.
    floating_comp_indices: Set[int] = set()
    for pid in sorted(pole_pt.keys()):
        spid = _as_pid(pid)
        if not spid or spid in main_set:
            continue
        ci = comp_idx_by_node.get(spid, None)
        if ci is not None:
            floating_comp_indices.add(int(ci))

    float_components: List[Set[str]] = []
    for ci in sorted(floating_comp_indices):
        try:
            comp_nodes = set(comps[int(ci)])
        except Exception:
            comp_nodes = set()
        if comp_nodes:
            float_components.append(comp_nodes)

    if not float_components:
        return poles, net, svc_rows, cust_rows, 0, 0

    # Create decision objects (score-based connect-or-drop policy)
    decisions: List[Dict[str, Any]] = []
    main_candidates = [p for p in main_set if p in pole_pt]

    for i, comp in enumerate(sorted(float_components, key=lambda s: (len(s), sorted(list(s))[0])), 1):
        comp_ids = sorted([_as_pid(x) for x in comp if _as_pid(x)])
        if not comp_ids:
            continue

        cset: Set[str] = set()
        for pid in comp_ids:
            cset |= pole_to_customers.get(pid, set())
        n_cust = int(len(cset))

        best_scored: Optional[Dict[str, Any]] = None
        best_nearest: Optional[Dict[str, Any]] = None
        for pid in comp_ids:
            pC = pole_pt.get(pid)
            if pC is None:
                continue
            cand_main: List[Tuple[float, str]] = []
            for mp in main_candidates:
                pM = pole_pt.get(mp)
                if pM is None:
                    continue
                try:
                    d = float(pC.distance(pM))
                except Exception:
                    continue
                if math.isfinite(d):
                    cand_main.append((float(d), str(mp)))
            cand_main.sort(key=lambda t: (t[0], t[1]))
            for d, mp in cand_main[:floating_k_main_candidates]:
                add_p = 0
                if pole_spac > 0:
                    add_p = int(max(0, math.ceil(float(d) / float(pole_spac)) - 1))
                bridge_cost_value = float(d) * float(score_line_cost_per_m)
                pole_cost_value = float(add_p) * float(score_new_pole_cost)
                fixed_cost_value = float(score_fixed_cost)
                total_connect_cost = bridge_cost_value + pole_cost_value + fixed_cost_value
                benefit_value = float(n_cust) * float(score_cust_prize)
                net_score = float(benefit_value - total_connect_cost)
                feasible_by_limit = bool(math.isfinite(float(d)) and float(d) <= float(connect_limit_m) + 1e-9)

                cand_row = {
                    "comp_pid": str(pid),
                    "main_pid": str(mp),
                    "bridge_m": float(d),
                    "add_poles": int(add_p),
                    "benefit_value": float(benefit_value),
                    "bridge_cost_value": float(bridge_cost_value),
                    "pole_cost_value": float(pole_cost_value),
                    "fixed_cost_value": float(fixed_cost_value),
                    "total_connect_cost": float(total_connect_cost),
                    "net_score": float(net_score),
                    "feasible_by_limit": bool(feasible_by_limit),
                }
                if best_nearest is None or (
                    float(cand_row["bridge_m"]),
                    int(cand_row["add_poles"]),
                    str(cand_row["main_pid"]),
                    str(cand_row["comp_pid"]),
                ) < (
                    float(best_nearest["bridge_m"]),
                    int(best_nearest["add_poles"]),
                    str(best_nearest["main_pid"]),
                    str(best_nearest["comp_pid"]),
                ):
                    best_nearest = dict(cand_row)
                if not feasible_by_limit:
                    continue
                if best_scored is None or (
                    float(cand_row["net_score"]),
                    -float(cand_row["bridge_m"]),
                    -int(cand_row["add_poles"]),
                    str(cand_row["main_pid"]),
                    str(cand_row["comp_pid"]),
                ) > (
                    float(best_scored["net_score"]),
                    -float(best_scored["bridge_m"]),
                    -int(best_scored["add_poles"]),
                    str(best_scored["main_pid"]),
                    str(best_scored["comp_pid"]),
                ):
                    best_scored = dict(cand_row)

        chosen = best_nearest if best_nearest is not None else best_scored
        if chosen is None:
            chosen = {
                "comp_pid": "",
                "main_pid": "",
                "bridge_m": float("inf"),
                "add_poles": 0,
                "benefit_value": float(n_cust) * float(score_cust_prize),
                "bridge_cost_value": float("inf"),
                "pole_cost_value": 0.0,
                "fixed_cost_value": float(score_fixed_cost),
                "total_connect_cost": float("inf"),
                "net_score": float("-inf"),
                "feasible_by_limit": False,
            }

        rec_action = "CONNECT"
        rec_reason = "auto_connect_nearest_main"
        if not bool(chosen.get("feasible_by_limit", False)):
            rec_reason = "auto_connect_nearest_main_beyond_legacy_limit"
        elif math.isfinite(float(chosen.get("net_score", float("-inf")))) and float(chosen.get("net_score", float("-inf"))) < float(floating_score_margin):
            rec_reason = "auto_connect_nearest_main_below_legacy_score"

        decisions.append(
            {
                "comp_id": f"FP{i:02d}",
                "comp_key": "|".join(comp_ids),
                "pole_ids": comp_ids,
                "n_cust": n_cust,
                "main_pid": str(chosen.get("main_pid", "") or ""),
                "comp_pid": str(chosen.get("comp_pid", "") or ""),
                "bridge_m": float(chosen.get("bridge_m", 0.0) or 0.0),
                "add_poles": int(chosen.get("add_poles", 0) or 0),
                "benefit_value": float(chosen.get("benefit_value", 0.0) or 0.0),
                "bridge_cost_value": float(chosen.get("bridge_cost_value", 0.0) or 0.0),
                "pole_cost_value": float(chosen.get("pole_cost_value", 0.0) or 0.0),
                "fixed_cost_value": float(chosen.get("fixed_cost_value", 0.0) or 0.0),
                "total_connect_cost": float(chosen.get("total_connect_cost", 0.0) or 0.0),
                "net_score": float(chosen.get("net_score", 0.0) or 0.0),
                "score_margin": float(floating_score_margin),
                "recommended_action": str(rec_action),
                "recommended_reason": str(rec_reason),
            }
        )

    current_run_id = str(ctx.get("run_id", "") or "").strip()
    eligible_comp_keys = sorted(
        [
            str(d.get("comp_key", "") or "").strip()
            for d in decisions
            if str(d.get("comp_key", "") or "").strip()
        ]
    )
    current_sig = _floating_component_signature(current_run_id, eligible_comp_keys)
    # -------------------------
    # APPLY decisions
    # -------------------------
    poles_out = poles.copy()
    net_out = net2.copy()
    svc_out = list(svc_rows)
    cust_out = list(cust_rows)

    connected_added = 0
    dropped_poles = 0

    def _connect_component(main_pid: str, comp_pid: str, bridge_m: float) -> bool:
        nonlocal poles_out, net_out, connected_added

        main_pid = _as_pid(main_pid)
        comp_pid = _as_pid(comp_pid)
        if not main_pid or not comp_pid:
            return False
        if main_pid not in pole_pt or comp_pid not in pole_pt:
            return False
        try:
            current_ids = set(poles_out["pole_id"].astype(str).str.strip().tolist())
            if main_pid not in current_ids or comp_pid not in current_ids:
                return False
        except Exception:
            pass

        a = pole_pt[main_pid]
        b = pole_pt[comp_pid]
        min_edge_len_m = float((ctx.get("parameters") or {}).get("min_edge_len_m", 0.5) or 0.5)
        try:
            if float(a.distance(b)) <= max(0.01, min_edge_len_m):
                return False
        except Exception:
            pass

        def _append_edge(fid: str, tid: str, p0: Point, p1: Point) -> bool:
            fid = _as_pid(fid)
            tid = _as_pid(tid)
            if not fid or not tid or fid == tid:
                return False
            try:
                seg = LineString([(float(p0.x), float(p0.y)), (float(p1.x), float(p1.y))])
            except Exception:
                return False
            try:
                if float(seg.length or 0.0) <= min_edge_len_m + 1e-9:
                    return False
            except Exception:
                return False
            nonlocal net_out
            net_out = pd.concat(
                [
                    net_out,
                    gpd.GeoDataFrame(
                        [{"from_id": fid, "to_id": tid, "ln_kind": "FEEDER", "geometry": seg}],
                        geometry="geometry",
                        crs=net_out.crs,
                    ),
                ],
                ignore_index=True,
            )
            return True

        # Build a spacing-compliant bridge. Intermediate poles are allowed here
        # to keep final network edge lengths aligned with user pole spacing.
        span_step = max(0.5, float(pole_spac))
        bridge_pts = _even_step_points(a, b, span_step, tol_frac=0.10)
        if not bridge_pts:
            bridge_pts = [Point(float(b.x), float(b.y))]

        prev_id = str(main_pid)
        prev_pt = Point(float(a.x), float(a.y))
        did_connect = False

        for i, pcur in enumerate(bridge_pts):
            is_last = i == (len(bridge_pts) - 1)
            if is_last:
                cur_id = str(comp_pid)
                cur_pt = Point(float(b.x), float(b.y))
            else:
                cur_id = _stable_new_pole_id(existing_ids, base="F")
                existing_ids.add(cur_id)
                cur_pt = Point(float(pcur.x), float(pcur.y))

                row = {c: None for c in poles_out.columns}
                row["pole_id"] = cur_id
                row["geometry"] = cur_pt
                if "ptype" in row:
                    row["ptype"] = "int"
                if "ptype_eng" in row:
                    row["ptype_eng"] = "int"
                if "is_feeder" in row:
                    row["is_feeder"] = 1
                if "pole_role" in row:
                    row["pole_role"] = "FEEDER"
                if "src_cust" in row:
                    row["src_cust"] = ""

                poles_out = pd.concat(
                    [poles_out, gpd.GeoDataFrame([row], geometry="geometry", crs=poles_out.crs)],
                    ignore_index=True,
                )
                pole_pt[cur_id] = cur_pt

            if _append_edge(prev_id, cur_id, prev_pt, cur_pt):
                did_connect = True
                prev_id = str(cur_id)
                prev_pt = Point(float(cur_pt.x), float(cur_pt.y))

        if did_connect:
            connected_added += 1
        return bool(did_connect)

    unresolved_components: List[Dict[str, Any]] = []
    for d in decisions:
        did_connect = _connect_component(
            main_pid=str(d.get("main_pid", "") or ""),
            comp_pid=str(d.get("comp_pid", "") or ""),
            bridge_m=float(d.get("bridge_m", 0.0) or 0.0),
        )
        if not did_connect:
            unresolved_components.append(
                {
                    "comp_id": str(d.get("comp_id", "") or ""),
                    "comp_key": str(d.get("comp_key", "") or ""),
                    "main_pid": str(d.get("main_pid", "") or ""),
                    "comp_pid": str(d.get("comp_pid", "") or ""),
                    "bridge_m": float(d.get("bridge_m", 0.0) or 0.0),
                }
            )

    # If we connected, return net with canonical endpoints and remove degenerate rows
    net_final = net_out
    try:
        net_final = _normalize_net_endpoints(net_out)
        if "from_id" in net_final.columns and "to_id" in net_final.columns:
            net_final = net_final.loc[
                net_final["from_id"].astype(str).str.strip() != net_final["to_id"].astype(str).str.strip()
            ].copy()
        if "geometry" in net_final.columns:
            net_final["_len"] = net_final.geometry.length
            min_edge_len_m = float((ctx.get("parameters") or {}).get("min_edge_len_m", 0.5) or 0.5)
            net_final = net_final.loc[net_final["_len"] > min_edge_len_m + 1e-9].copy()
            net_final = net_final.drop(columns=["_len"], errors="ignore")
    except Exception:
        pass

    try:
        net_check = _normalize_net_endpoints(net_final.copy())
        G2 = nx.Graph()
        for rr in net_check.to_dict("records"):
            a = _as_pid(rr.get("from_id"))
            b = _as_pid(rr.get("to_id"))
            if a and b and a != b:
                G2.add_edge(a, b, weight=_safe_edge_len(rr))

        comp2 = [set(c) for c in nx.connected_components(G2)] if G2.number_of_nodes() else []
        root_ids2 = _get_root_pole_ids_for_service_validation(ctx)
        main2, _main_mode2 = _rooted_main_component_union(comp2, root_ids2)
        if not main2 and comp2:
            main2 = set(max(comp2, key=lambda s: (len(s), sorted(list(s))[0] if s else "")))

        comp_index2: Dict[str, int] = {}
        for ci, ns in enumerate(comp2):
            for n in ns:
                comp_index2[str(n)] = int(ci)

        unresolved_idx: Set[int] = set()
        unresolved_singletons: List[Set[str]] = []
        current_ids = set(str(x).strip() for x in poles_out["pole_id"].astype(str).tolist() if str(x).strip())
        for pid in sorted(current_ids):
            if pid in main2:
                continue
            ci = comp_index2.get(pid, None)
            if ci is None:
                unresolved_singletons.append({pid})
            else:
                unresolved_idx.add(int(ci))

        unresolved_groups: List[Set[str]] = []
        for ci in sorted(unresolved_idx):
            try:
                unresolved_groups.append(set(comp2[int(ci)]))
            except Exception:
                pass
        unresolved_groups.extend(unresolved_singletons)

        if unresolved_components or unresolved_groups:
            unresolved_ids: Set[str] = set()
            for group in unresolved_groups:
                for pid in group:
                    spid = _as_pid(pid)
                    if spid and spid not in main2:
                        unresolved_ids.add(spid)
            for row in unresolved_components:
                spid = _as_pid(row.get("comp_pid"))
                if spid and spid not in main2:
                    unresolved_ids.add(spid)

            unresolved_desc = []
            for row in unresolved_components[:5]:
                unresolved_desc.append(
                    f"{row.get('comp_id') or '?'}:{row.get('comp_pid') or '?'}->{row.get('main_pid') or '?'}"
                )
            if unresolved_groups:
                unresolved_desc.append(f"groups_remaining={len(unresolved_groups)}")
            details_text = ", ".join(unresolved_desc) or "none"

            affected_cids: Set[str] = set()
            svc_keep: List[Dict[str, Any]] = []
            for row in svc_out:
                pid = _as_pid(row.get("pole_id"))
                cid = _as_pid(row.get("cust_id"))
                if pid in unresolved_ids:
                    if cid:
                        affected_cids.add(cid)
                    continue
                svc_keep.append(dict(row))

            still_served_cids = {
                _as_pid(row.get("cust_id"))
                for row in svc_keep
                if _as_pid(row.get("cust_id"))
            }
            cust_keep: List[Dict[str, Any]] = []
            demoted_cids: List[str] = []
            for row0 in cust_out:
                row = dict(row0)
                cid = _as_pid(row.get("cust_id"))
                pid = _as_pid(row.get("pole_id"))
                if ((pid and pid in unresolved_ids) or (cid and cid in affected_cids)) and cid not in still_served_cids:
                    row["served"] = 0
                    row["svc_exc"] = 1
                    row["status"] = "NO_PATH"
                    row["pole_id"] = ""
                    row["svc_len_m"] = None
                    if cid:
                        demoted_cids.append(cid)
                cust_keep.append(row)

            svc_out = svc_keep
            cust_out = cust_keep

            pruned_poles = 0
            pruned_edges = 0
            if floating_force_resolve and unresolved_ids:
                try:
                    before_poles = int(len(poles_out))
                    poles_out = poles_out.loc[~poles_out["pole_id"].astype(str).str.strip().isin(unresolved_ids)].copy()
                    pruned_poles = int(before_poles - len(poles_out))
                except Exception:
                    pruned_poles = 0
                try:
                    net_tmp = _normalize_net_endpoints(net_final.copy())
                    before_edges = int(len(net_tmp))
                    net_final = net_tmp.loc[
                        (~net_tmp["from_id"].astype(str).str.strip().isin(unresolved_ids))
                        & (~net_tmp["to_id"].astype(str).str.strip().isin(unresolved_ids))
                    ].copy()
                    pruned_edges = int(before_edges - len(net_final))
                except Exception:
                    pruned_edges = 0
                dropped_poles += int(pruned_poles)

            ctx["stage9_floating_unresolved_components"] = int(len(unresolved_components))
            ctx["stage9_floating_unresolved_groups"] = int(len(unresolved_groups))
            ctx["stage9_floating_unresolved_poles"] = int(len(unresolved_ids))
            ctx["stage9_floating_unresolved_services_demoted"] = int(len(dict.fromkeys(demoted_cids)))
            ctx["stage9_floating_unresolved_poles_pruned"] = int(pruned_poles)
            ctx["stage9_floating_unresolved_edges_pruned"] = int(pruned_edges)
            U._log(
                ctx,
                "Stage9 WARNING: floating auto-connect could not connect every disconnected component "
                f"(details={details_text}); demoted {len(dict.fromkeys(demoted_cids))} customer(s) to NO_PATH "
                f"and pruned poles={pruned_poles}, edges={pruned_edges}. Recalculation will continue without counting them as served.",
            )
    except Exception:
        raise

    if decisions:
        U._log(
            ctx,
            f"Stage9 FLOATING COMPONENTS: auto_connected={connected_added}, components_seen={len(decisions)}, dropped_poles={dropped_poles}",
        )
    try:
        rec_connect = 0
        rec_delete = 0
        sum_benefit = 0.0
        sum_cost = 0.0
        sum_net = 0.0
        for d in decisions:
            ra = str(d.get("recommended_action", "") or "").strip().upper()
            if ra == "CONNECT":
                rec_connect += 1
            elif ra == "DELETE":
                rec_delete += 1
            sum_benefit += float(d.get("benefit_value", 0.0) or 0.0)
            sum_cost += float(d.get("total_connect_cost", 0.0) or 0.0)
            sum_net += float(d.get("net_score", 0.0) or 0.0)
        ctx["stage9_floating_components_scored"] = int(len(decisions))
        ctx["stage9_floating_score_connect_count"] = int(len(decisions))
        ctx["stage9_floating_score_delete_count"] = int(0)
        ctx["stage9_floating_score_total_benefit"] = float(sum_benefit)
        ctx["stage9_floating_score_total_cost"] = float(sum_cost)
        ctx["stage9_floating_score_total_net"] = float(sum_net)
    except Exception:
        pass

    ctx["floating_component_actions"] = {}
    ctx["floating_component_actions_meta"] = {
        "run_id": str(current_run_id),
        "component_sig": str(current_sig),
        "component_count": int(len(eligible_comp_keys)),
    }

    return poles_out, net_final, svc_out, cust_out, int(connected_added), int(dropped_poles)


def _demote_served_customers_outside_main_component(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    tag: str,
    reason: str,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Final no-new-edges guard for served network islands.

    Earlier Stage9 passes may add bridges. Later strict topology passes may then
    remove a crossing/cycle edge and strand a served pole. At that point we
    should not silently add a new edge that could undo the topology decision;
    demote the stranded services instead.
    """
    stats: Dict[str, Any] = {
        "tag": str(tag),
        "main_component_mode": "empty",
        "groups": 0,
        "poles": 0,
        "services_demoted": 0,
        "poles_pruned": 0,
        "edges_pruned": 0,
        "demoted_customers": [],
    }
    if poles is None or poles.empty or net is None or net.empty or not svc_rows:
        return poles, net, svc_rows, cust_rows, stats
    if "pole_id" not in poles.columns:
        return poles, net, svc_rows, cust_rows, stats

    poles_out = poles.copy()
    poles_out["pole_id"] = poles_out["pole_id"].astype(str).str.strip()
    pole_ids = {_clean_stage9_pid(v) for v in poles_out["pole_id"].tolist()}
    pole_ids.discard("")
    if not pole_ids:
        return poles, net, svc_rows, cust_rows, stats

    try:
        net2 = _normalize_net_endpoints(net.copy(), pole_ids)
    except Exception:
        net2 = net.copy()
    if "from_id" not in net2.columns or "to_id" not in net2.columns:
        return poles, net, svc_rows, cust_rows, stats

    G = nx.Graph()
    G.add_nodes_from(sorted(pole_ids))
    for rr in net2.to_dict("records"):
        a = _clean_stage9_pid(rr.get("from_id"))
        b = _clean_stage9_pid(rr.get("to_id"))
        if a and b and a != b and a in pole_ids and b in pole_ids:
            G.add_edge(a, b)
    comps = [set(c) for c in nx.connected_components(G)]
    if not comps:
        return poles, net, svc_rows, cust_rows, stats

    root_ids = _get_root_pole_ids_for_service_validation(ctx)
    main_set, main_mode = _rooted_main_component_union(comps, root_ids)
    if not main_set and comps:
        main_set = set(max(comps, key=lambda s: (len(s), sorted(list(s))[0] if s else "")))
        main_mode = "largest"
    if not main_set:
        return poles, net, svc_rows, cust_rows, stats
    stats["main_component_mode"] = str(main_mode)

    comp_by_node: Dict[str, Set[str]] = {}
    for comp in comps:
        comp_set = set(comp)
        for pid in comp_set:
            comp_by_node[str(pid)] = comp_set

    served_poles = {
        _clean_stage9_pid(r.get("pole_id"))
        for r in svc_rows
        if _clean_stage9_pid(r.get("pole_id"))
    }
    affected_groups: List[Set[str]] = []
    seen_keys: Set[str] = set()
    for pid in sorted(served_poles):
        if pid in main_set:
            continue
        group = set(comp_by_node.get(pid) or {pid})
        group.discard("")
        if not group:
            continue
        key = "|".join(sorted(group))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        affected_groups.append(group)

    if not affected_groups:
        return poles, net, svc_rows, cust_rows, stats

    affected_poles: Set[str] = set().union(*affected_groups)
    affected_cids: Set[str] = set()
    svc_keep: List[Dict[str, Any]] = []
    for row0 in svc_rows:
        row = dict(row0)
        pid = _clean_stage9_pid(row.get("pole_id"))
        cid = _clean_stage9_pid(row.get("cust_id"))
        if pid in affected_poles:
            if cid:
                affected_cids.add(cid)
            continue
        svc_keep.append(row)

    still_served_cids = {
        _clean_stage9_pid(row.get("cust_id"))
        for row in svc_keep
        if _clean_stage9_pid(row.get("cust_id"))
    }
    cust_keep: List[Dict[str, Any]] = []
    demoted: List[str] = []
    for row0 in cust_rows:
        row = dict(row0)
        cid = _clean_stage9_pid(row.get("cust_id"))
        pid = _clean_stage9_pid(row.get("pole_id"))
        if ((pid in affected_poles) or (cid in affected_cids)) and cid not in still_served_cids:
            row["served"] = 0
            row["svc_exc"] = 1
            row["status"] = "NO_PATH"
            row["pole_id"] = ""
            row["svc_len_m"] = None
            if cid:
                demoted.append(cid)
        cust_keep.append(row)

    net_out: Optional[gpd.GeoDataFrame] = net2
    pruned_poles = 0
    pruned_edges = 0
    if _ctx_flag(ctx, "floating_force_resolve", default=True):
        try:
            before_poles = int(len(poles_out))
            poles_out = poles_out.loc[~poles_out["pole_id"].astype(str).str.strip().isin(affected_poles)].copy()
            pruned_poles = int(before_poles - len(poles_out))
        except Exception:
            pruned_poles = 0
        try:
            before_edges = int(len(net2))
            net_out = net2.loc[
                (~net2["from_id"].astype(str).str.strip().isin(affected_poles))
                & (~net2["to_id"].astype(str).str.strip().isin(affected_poles))
            ].copy()
            pruned_edges = int(before_edges - len(net_out))
        except Exception:
            net_out = net2
            pruned_edges = 0

    demoted_unique = list(dict.fromkeys(demoted))
    stats.update(
        {
            "groups": int(len(affected_groups)),
            "poles": int(len(affected_poles)),
            "services_demoted": int(len(demoted_unique)),
            "poles_pruned": int(pruned_poles),
            "edges_pruned": int(pruned_edges),
            "demoted_customers": demoted_unique,
            "affected_poles": sorted(affected_poles),
        }
    )
    try:
        U._log(
            ctx,
            "Stage9 WARNING: final topology guard found served customer(s) on disconnected "
            f"component(s) after strict cleanup ({tag}: groups={int(stats['groups'])}, "
            f"poles={int(stats['poles'])}); demoted {int(stats['services_demoted'])} "
            f"customer(s) to NO_PATH and pruned poles={int(stats['poles_pruned'])}, "
            f"edges={int(stats['edges_pruned'])}.",
        )
    except Exception:
        pass
    return poles_out, net_out, svc_keep, cust_keep, stats


def apply_floating_component_actions(ctx: Dict[str, Any]) -> None:
    """
    Apply floating-component popup decisions AFTER Stage 11.

    This is called by Stage 13 after the user chooses CONNECT / DELETE / LEAVE.
    It must:
      - load poles_all / net_lns / svc_cbl / cust_out from disk
      - apply the chosen actions using Stage 9 logic
      - write the updated shapefiles back to disk

    Important:
      - CONNECT / DELETE / LEAVE decisions are expected in:
            ctx["floating_component_actions"] = {comp_key: action, ...}
      - This function edits files in-place.
    """
    actions = ctx.get("floating_component_actions")
    if not isinstance(actions, dict) or not actions:
        try:
            U._log(ctx, "apply_floating_component_actions: no floating_component_actions found; nothing to do.")
        except Exception:
            pass
        return

    final_dir = str(ctx.get("final_dir") or "").strip()
    inter_dir = str(ctx.get("inter_dir") or "").strip()

    poles_path = os.path.join(final_dir, "poles_all.shp") if final_dir else ""
    svc_path = os.path.join(final_dir, "svc_cbl.shp") if final_dir else ""
    cust_path = os.path.join(final_dir, "cust_out.shp") if final_dir else ""

    net_path = ""
    if final_dir:
        cand = os.path.join(final_dir, "net_lns.shp")
        if os.path.exists(cand):
            net_path = cand
    if (not net_path) and inter_dir:
        for cand in (
            str(ctx.get("stage5_net_work_shp") or "").strip(),
            os.path.join(inter_dir, "net_lns_work.shp"),
            os.path.join(inter_dir, "net_work.shp"),
        ):
            if cand and os.path.exists(cand):
                net_path = cand
                break

    if not poles_path or not os.path.exists(poles_path):
        raise FileNotFoundError(f"apply_floating_component_actions: missing poles file: {poles_path}")
    if not net_path or not os.path.exists(net_path):
        raise FileNotFoundError(f"apply_floating_component_actions: missing net file: {net_path}")
    if not svc_path or not os.path.exists(svc_path):
        raise FileNotFoundError(f"apply_floating_component_actions: missing service cable file: {svc_path}")
    if not cust_path or not os.path.exists(cust_path):
        raise FileNotFoundError(f"apply_floating_component_actions: missing customer output file: {cust_path}")

    poles = gpd.read_file(poles_path)
    net = gpd.read_file(net_path)
    svc_gdf = gpd.read_file(svc_path)
    cust_gdf = gpd.read_file(cust_path)

    # Normalise / ensure expected columns
    poles = _ensure_valid_pole_ids(poles)
    poles["pole_id"] = poles["pole_id"].astype(str).str.strip()

    net = _normalize_net_endpoints(net)

    if "pole_id" in svc_gdf.columns:
        svc_gdf["pole_id"] = svc_gdf["pole_id"].astype(str).str.strip()
    if "cust_id" in svc_gdf.columns:
        svc_gdf["cust_id"] = svc_gdf["cust_id"].astype(str).str.strip()

    if "cust_id" in cust_gdf.columns:
        cust_gdf["cust_id"] = cust_gdf["cust_id"].astype(str).str.strip()
    if "pole_id" in cust_gdf.columns:
        cust_gdf["pole_id"] = cust_gdf["pole_id"].astype(str).str.strip()

    # Convert to row dicts for the existing Stage 9 helper
    svc_rows = svc_gdf.to_dict("records")
    cust_rows = cust_gdf.to_dict("records")

    connect_limit_m = float(
        (ctx.get("parameters") or {}).get(
            "floating_connect_limit_m",
            ctx.get("floating_connect_limit_m", 999999.0),
        ) or 999999.0
    )

    res = _connect_or_drop_floating_service_poles(
        ctx=ctx,
        poles=poles,
        net=net,
        svc_rows=svc_rows,
        cust_rows=cust_rows,
        connect_limit_m=connect_limit_m,
    )

    # If helper still requests input, auto-fill missing component keys and retry.
    # Some callers wrap components under need.payload, so parse both shapes.
    def _extract_need_components(d: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not isinstance(d, dict):
            return []
        need = d.get("need") or {}
        if not isinstance(need, dict):
            need = {}
        payload = need.get("payload") or {}
        if not isinstance(payload, dict):
            payload = {}
        cand = [
            need.get("components"),
            need.get("floating_components"),
            payload.get("components"),
            payload.get("floating_components"),
        ]
        for x in cand:
            if isinstance(x, list):
                return [r for r in x if isinstance(r, dict)]
        return []

    max_retries = 3
    retries = 0
    while isinstance(res, dict) and retries < max_retries:
        st = str(res.get("status", "") or "").strip().upper()
        if st != "NEED_USER_INPUT":
            break
        comps = _extract_need_components(res)
        patched_actions = dict(ctx.get("floating_component_actions") or actions or {})
        add_missing = 0
        for c in comps:
            ck = str(c.get("comp_key", "") or "").strip()
            if ck and ck not in patched_actions:
                rec = str(c.get("recommended_action", "DELETE") or "DELETE").strip().upper()
                if rec not in {"CONNECT", "DELETE"}:
                    rec = "DELETE"
                patched_actions[ck] = rec
                add_missing += 1
        if add_missing <= 0:
            break
        ctx["floating_component_actions"] = patched_actions
        actions = patched_actions
        retries += 1
        try:
            U._log(
                ctx,
                f"apply_floating_component_actions: auto-filled {add_missing} missing floating component action(s) using score recommendations; retrying apply ({retries}/{max_retries}).",
            )
        except Exception:
            pass
        res = _connect_or_drop_floating_service_poles(
            ctx=ctx,
            poles=poles,
            net=net,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            connect_limit_m=connect_limit_m,
        )

    if isinstance(res, dict):
        # Do not fail the full run. Keep existing outputs untouched and continue.
        try:
            U._log(
                ctx,
                "apply_floating_component_actions: WARNING: helper still requires user input after fallback fill; skipping post-Stage11 floating apply for this run.",
            )
        except Exception:
            pass
        ctx["stage9_floating_apply_skipped"] = 1
        return

    poles2, net2, svc_rows2, cust_rows2, n_conn, n_drop = res

    # If the user actions resulted in no topology edits, do NOT mutate files.
    # Post-Stage11 runs previously got fragmented because this function would
    # still run endpoint-prune/sweep and rewrite net_lns even when nothing changed.
    if int(n_conn) == 0 and int(n_drop) == 0:
        ctx["stage9_floating_poles_connected"] = 0
        ctx["stage9_floating_poles_dropped"] = 0
        ctx["stage9_floating_apply_noop"] = 1
        try:
            U._log(
                ctx,
                "apply_floating_component_actions: no floating topology changes requested; leaving net/poles unchanged.",
            )
        except Exception:
            pass
        return

    # Keep endpoint references consistent after post-Stage11 floating edits.
    try:
        net2, _ep_rep = _prune_net_endpoint_mismatches(ctx, poles2, net2, tag="post_stage11_floating_apply")
        svc_pids2 = {
            str(r.get("pole_id", "") or "").strip()
            for r in svc_rows2
            if str(r.get("pole_id", "") or "").strip()
        }
        root_keep = set(_get_root_pole_ids_for_service_validation(ctx))
        poles2, net2, _n_swept_post = _sweep_unconnected_poles(
            ctx,
            poles2,
            net2,
            svc_pids2,
            root_ids=root_keep,
        )
    except Exception:
        pass

    # Rebuild GeoDataFrames using original CRS
    svc_gdf2 = (
        gpd.GeoDataFrame(svc_rows2, geometry="geometry", crs=svc_gdf.crs)
        if svc_rows2 else
        _empty_gdf(["cust_id", "pole_id", "len_m", "geometry"], int(poles.crs.to_epsg()) if poles.crs else 4326)
    )

    cust_gdf2 = (
        gpd.GeoDataFrame(cust_rows2, geometry="geometry", crs=cust_gdf.crs)
        if cust_rows2 else
        _empty_gdf(["cust_id", "pole_id", "served", "svc_len_m", "svc_exc", "status", *CV.DERIVED_FIELDS, "geometry"], int(poles.crs.to_epsg()) if poles.crs else 4326)
    )

    # Write back to disk
    try:
        poles2, cust_poly_report = U.enforce_poles_outside_customer_polygons(
            poles2,
            ctx,
            int(poles2.crs.to_epsg()) if poles2.crs else 4326,
        )
        if int(cust_poly_report.get("moved_count", 0) or 0) > 0:
            U._log(
                ctx,
                "apply_floating_component_actions: moved "
                f"{int(cust_poly_report['moved_count'])} pole(s) outside customer polygon footprint(s) "
                f"(source={cust_poly_report.get('source_path', '')}).",
            )
    except Exception as _cust_poly_e:
        U._log(ctx, f"apply_floating_component_actions: WARNING: customer polygon pole guard skipped: {_cust_poly_e}")

    U._write_shp(poles2, poles_path)
    U._write_shp(net2, net_path)
    U._write_shp(svc_gdf2, svc_path)
    U._write_shp(cust_gdf2, cust_path)

    ctx["poles_shp"] = poles_path
    ctx["net_lns_shp"] = net_path
    ctx["svc_cbl_shp"] = svc_path
    ctx["cust_out_shp"] = cust_path
    ctx["stage9_floating_poles_connected"] = int(n_conn)
    ctx["stage9_floating_poles_dropped"] = int(n_drop)

    try:
        U._log(
            ctx,
            f"apply_floating_component_actions: applied popup choices successfully "
            f"(connected={int(n_conn)}, dropped={int(n_drop)})"
        )
    except Exception:
        pass


def _drop_redundant_service_poles_by_reassignment(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    thr_m: float,
    max_cust_per_pole: int,
    search_m: float,
    max_passes: int = 5,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Try to delete SERVICE poles by reassigning all their customers to another nearby SERVICE pole.
    This reduces 'two poles when one would do' even if poles are not within a tiny merge distance.
    """
    if poles is None or poles.empty:
        return poles, net, svc_rows, cust_rows, 0

    # identify service poles (same logic as your merge/drop helpers)
    def _is_service_row(rr) -> bool:
        try:
            if "is_feeder" in rr and int(rr.get("is_feeder", 0) or 0) == 1:
                return False
        except Exception:
            pass
        pr = str(rr.get("pole_role", "") or "").strip().upper()
        if pr == "SERVICE":
            return True
        pt = str(rr.get("ptype", "") or "").strip().lower()
        if pt == "svc":
            return True
        pe = str(rr.get("ptype_eng", "") or "").strip().lower()
        if pe == "svc":
            return True
        return False

    poles2 = poles.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    poles2["_pt"] = poles2.geometry.apply(_as_point)
    poles2 = poles2.loc[poles2["_pt"].apply(_is_finite_point)].copy()

    svc_mask = []
    for rr in poles2.to_dict("records"):
        svc_mask.append(_is_service_row(rr))
    svc_mask_s = pd.Series(svc_mask, index=poles2.index)

    svc_poles = poles2.loc[svc_mask_s].copy()
    if svc_poles.empty:
        return poles, net, svc_rows, cust_rows, 0

    # build pole -> customers list (from svc_rows)
    pole_to_cust: Dict[str, List[str]] = {}
    cust_to_row_idxs: Dict[str, List[int]] = {}
    for i, r in enumerate(svc_rows):
        cid = str(r.get("cust_id", "") or "").strip()
        pid = str(r.get("pole_id", "") or "").strip()
        if not cid or not pid:
            continue
        pole_to_cust.setdefault(pid, []).append(cid)
        cust_to_row_idxs.setdefault(cid, []).append(i)

    # quick access: customer point from cust_rows geometry
    cust_pt: Dict[str, Point] = {}
    for cr in cust_rows:
        cid = str(cr.get("cust_id", "") or "").strip()
        if not cid:
            continue
        p = _as_point(cr.get("geometry"))
        if _is_finite_point(p):
            cust_pt[cid] = p

    # iterative passes because removing one pole can enable more removals
    dropped_total = 0

    for _pass in range(int(max_passes)):
        dropped_this_pass = 0

        # current counts
        counts = {pid: len(cids) for pid, cids in pole_to_cust.items()}

        # deterministic order: try dropping smallest poles first
        candidates = sorted(
            [pid for pid in pole_to_cust.keys() if counts.get(pid, 0) > 0],
            key=lambda pid: (counts.get(pid, 0), pid),
        )

        svc_ids = svc_poles["pole_id"].astype(str).tolist()
        svc_pts = svc_poles["_pt"].tolist()

        # helper: find nearby service poles
        def _nearby_service_poles(src_pid: str) -> List[str]:
            try:
                i = svc_ids.index(src_pid)
            except Exception:
                return []
            sp = svc_pts[i]
            out = []
            for pid, pp in zip(svc_ids, svc_pts):
                if pid == src_pid:
                    continue
                try:
                    d = float(sp.distance(pp))
                except Exception:
                    continue
                if math.isfinite(d) and d <= float(search_m) + 1e-9:
                    out.append(pid)
            return out

        for drop_pid in candidates:
            drop_customers = pole_to_cust.get(drop_pid, [])
            if not drop_customers:
                continue

            # try reassign to some neighbor
            for keep_pid in _nearby_service_poles(drop_pid):
                keep_count = counts.get(keep_pid, 0)
                if keep_count + len(drop_customers) > int(max_cust_per_pole):
                    continue

                # ensure every customer is within service threshold to keep pole
                try:
                    keep_pt = svc_poles.loc[svc_poles["pole_id"] == keep_pid, "_pt"].iloc[0]
                except Exception:
                    continue

                feasible = True
                for cid in drop_customers:
                    cp = cust_pt.get(cid)
                    if cp is None:
                        feasible = False
                        break
                    try:
                        d = float(keep_pt.distance(cp))
                    except Exception:
                        feasible = False
                        break
                    if (not math.isfinite(d)) or d > float(thr_m) + 1e-9:
                        feasible = False
                        break

                if not feasible:
                    continue

                # --- do reassignment: rewrite svc_rows and cust_rows pole_id
                for cid in drop_customers:
                    # rewrite svc rows for this customer
                    for idx in cust_to_row_idxs.get(cid, []):
                        svc_rows[idx]["pole_id"] = str(keep_pid)
                        try:
                            cp = cust_pt.get(cid)
                            if cp is not None and _is_finite_point(cp) and _is_finite_point(keep_pt):
                                svc_rows[idx]["len_m"] = float(keep_pt.distance(cp))
                        except Exception:
                            pass

                    # rewrite customer output rows
                    for j in range(len(cust_rows)):
                        if str(cust_rows[j].get("cust_id", "") or "").strip() == cid:
                            cust_rows[j]["pole_id"] = str(keep_pid)

                # update pole_to_cust mapping
                pole_to_cust.setdefault(keep_pid, []).extend(drop_customers)
                pole_to_cust[drop_pid] = []

                # remove the drop pole from poles + net
                poles = poles.loc[poles["pole_id"].astype(str).str.strip() != str(drop_pid)].copy()
                if net is not None and not net.empty:
                    net = net.loc[
                        (~net["from_id"].astype(str).str.strip().eq(str(drop_pid)))
                        & (~net["to_id"].astype(str).str.strip().eq(str(drop_pid)))
                    ].copy()

                dropped_this_pass += 1
                break  # stop after first successful keep_pid

        if dropped_this_pass == 0:
            break

        dropped_total += dropped_this_pass

        # refresh svc_poles after edits
        poles2 = poles.copy()
        poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
        poles2["_pt"] = poles2.geometry.apply(_as_point)
        poles2 = poles2.loc[poles2["_pt"].apply(_is_finite_point)].copy()
        svc_mask = []
        for rr in poles2.to_dict("records"):
            svc_mask.append(_is_service_row(rr))
        svc_mask_s = pd.Series(svc_mask, index=poles2.index)
        svc_poles = poles2.loc[svc_mask_s].copy()
        if svc_poles.empty:
            break

    if dropped_total:
        U._log(ctx, f"Stage9: dropped redundant SERVICE poles by reassignment n={dropped_total}")

    return poles, net, svc_rows, cust_rows, int(dropped_total)


def _enforce_one_service_line_per_customer(
    ctx: Dict[str, Any],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    max_cust_per_pole: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    FINAL HARD GUARANTEE:
      - each customer appears at most once in svc_rows
      - if duplicates exist for a customer, choose the BEST pole using this rule:

          1) keep the pole with FEWER OTHER CUSTOMERS already attached
          2) if tied, keep the SHORTER service cable
          3) if still tied, keep the smaller pole_id (stable / deterministic)

      - rewrite cust_rows to match svc_rows exactly
      - correct stale served=1 flags if a customer ends with no service line

    IMPORTANT:
      "other customers" means we do not let the duplicated customer inflate the count.
      So if customer C123 is attached to both P1 and P2, we compare how many OTHER
      customers are on P1 and P2, not counting C123 itself.
    """
    max_cust_per_pole = max(1, int(max_cust_per_pole))

    def _norm_cid(x: Any) -> str:
        if x is None:
            return ""
        try:
            if isinstance(x, numbers.Number):
                xf = float(x)
                if math.isfinite(xf):
                    if abs(xf - round(xf)) < 1e-9:
                        return str(int(round(xf))).strip().upper()
                    return str(xf).strip().upper()
        except Exception:
            pass

        s = str(x).strip()
        s = s.replace("\u200b", "").replace("\ufeff", "")
        try:
            if re.fullmatch(r"[+-]?\d+(\.0+)?", s):
                return str(int(float(s))).strip().upper()
        except Exception:
            pass
        return s.upper()

    def _safe_pid(x: Any) -> str:
        return str(x or "").strip()

    def _safe_len(x: Any) -> float:
        try:
            v = float(x)
            return v if math.isfinite(v) else float("inf")
        except Exception:
            return float("inf")

    # Build pole -> set(customers)
    # This tells us pole loading using UNIQUE customers only.
    pole_to_custset: Dict[str, Set[str]] = {}
    for r in svc_rows:
        cid = _norm_cid(r.get("cust_id", ""))
        pid = _safe_pid(r.get("pole_id", ""))
        if cid and pid:
            pole_to_custset.setdefault(pid, set()).add(cid)

    # Group service rows by customer
    rows_by_cid: Dict[str, List[Dict[str, Any]]] = {}
    for r in svc_rows:
        cid = _norm_cid(r.get("cust_id", ""))
        if not cid:
            continue
        rows_by_cid.setdefault(cid, []).append(r)

    best_by_cid: Dict[str, Dict[str, Any]] = {}
    dropped = 0

    for cid, rows in rows_by_cid.items():
        if len(rows) == 1:
            best_by_cid[cid] = rows[0]
            continue

        chosen = _choose_best_service_row_for_customer(
            cid=cid,
            rows=rows,
            pole_to_custset=pole_to_custset,
        )
        best_by_cid[cid] = chosen
        dropped += (len(rows) - 1)

        try:
            U._log(
                ctx,
                (
                    f"Stage9 DUPLICATE CUSTOMER FIX: cust_id={cid} "
                    f"kept pole={_safe_pid(chosen.get('pole_id'))} "
                    f"removed={len(rows)-1} duplicate service line(s)"
                ),
            )
        except Exception:
            pass

    svc_fixed = list(best_by_cid.values())
    svc_fixed.sort(
        key=lambda rr: (
            _norm_cid(rr.get("cust_id", "")),
            _safe_pid(rr.get("pole_id", "")),
            _safe_len(rr.get("len_m", None)),
        )
    )

    # Build final chosen mapping from svc_fixed
    chosen: Dict[str, Tuple[str, Optional[float]]] = {}
    for r in svc_fixed:
        cid = _norm_cid(r.get("cust_id", ""))
        pid = _safe_pid(r.get("pole_id", ""))
        lm = _safe_len(r.get("len_m", None))
        chosen[cid] = (pid, lm if math.isfinite(lm) else None)

    # Rewrite customer output so it matches the final service-line truth exactly
    cust_fixed: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for cr in cust_rows:
        cid = _norm_cid(cr.get("cust_id", ""))
        if not cid:
            cust_fixed.append(cr)
            continue
        if cid in seen:
            continue
        seen.add(cid)

        if cid in chosen:
            pid, lm = chosen[cid]
            cr2 = dict(cr)
            cr2["cust_id"] = cid
            cr2["pole_id"] = pid
            cr2["served"] = 1
            cr2["svc_exc"] = 0
            cr2["status"] = "SERVED"
            cr2["svc_len_m"] = lm
            cust_fixed.append(cr2)
        else:
            # customer has no service line: ensure not incorrectly marked served
            cr2 = dict(cr)
            cr2["cust_id"] = cid
            pole_id_existing = str(cr2.get("pole_id", "") or "").strip()
            served_existing = int(cr2.get("served", 0) or 0)
            status_existing = str(cr2.get("status", "") or "").strip()

            if served_existing == 1 or pole_id_existing:
                cr2["served"] = 0
                cr2["pole_id"] = ""
                cr2["svc_exc"] = int(cr2.get("svc_exc", 1) or 1)

                if status_existing.upper() == "SERVED":
                    cr2["status"] = "OUTLIER"

            cust_fixed.append(cr2)

    if dropped > 0:
        U._log(
            ctx,
            f"Stage9 FINAL SWEEP: deduped service lines to 1/customer using pole-load-first rule; dropped={dropped}",
        )

    return svc_fixed, cust_fixed, int(dropped)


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


def _safe_linestring_xy(a: Point, b: Point) -> Optional[LineString]:
    """
    Shapely-2 safe line creation from coordinate tuples.
    """
    if (not _is_finite_point(a)) or (not _is_finite_point(b)):
        return None
    ax, ay = float(a.x), float(a.y)
    bx, by = float(b.x), float(b.y)
    if ax == bx and ay == by:
        return None
    return LineString([(ax, ay), (bx, by)])


def _service_drop_linestring_xy(a: Point, b: Point) -> Optional[LineString]:
    """
    Service-drop geometry builder.

    Unlike general network segments, a customer may sit exactly on its assigned
    pole. That is a valid zero-length service connection and must remain served.
    """
    if (not _is_finite_point(a)) or (not _is_finite_point(b)):
        return None
    ax, ay = float(a.x), float(a.y)
    bx, by = float(b.x), float(b.y)
    return LineString([(ax, ay), (bx, by)])


def _house_key_from_point(p: Point, snap_m: float) -> str:
    """
    Convert a customer point into a small snapped-grid key so that
    two customer features at effectively the same house location
    are treated as one physical house.

    snap_m should be tiny (for example 0.25 m), so we only collapse
    true duplicates / near-identical points, not neighbouring houses.
    """
    try:
        snap_m = float(snap_m)
    except Exception:
        snap_m = 0.25

    if snap_m <= 0:
        snap_m = 0.25

    if not _is_finite_point(p):
        return ""

    qx = int(round(float(p.x) / snap_m))
    qy = int(round(float(p.y) / snap_m))
    return f"{qx}|{qy}"


def _choose_best_service_row_for_house(
    house_rows: List[Dict[str, Any]],
    pole_to_custset: Dict[str, Set[str]],
    house_cids: Set[str],
) -> Dict[str, Any]:
    """
    Resolve duplicates that are really the SAME HOUSE LOCATION
    but may have different cust_id values.

    Priority:
      1) pole with fewer OTHER customers
      2) shorter service line
      3) smaller pole_id
    """
    def _safe_pid(x: Any) -> str:
        return str(x or "").strip()

    def _safe_len(x: Any) -> float:
        try:
            v = float(x)
            return v if math.isfinite(v) else float("inf")
        except Exception:
            return float("inf")

    cand = []
    for r in house_rows:
        pid = _safe_pid(r.get("pole_id", ""))
        lm = _safe_len(r.get("len_m", r.get("svc_len_m", None)))

        others_on_pole = 0
        if pid:
            others_on_pole = int(len(set(pole_to_custset.get(pid, set())) - set(house_cids)))

        cand.append((others_on_pole, lm, pid, r))

    cand.sort(key=lambda t: (t[0], t[1], t[2]))
    return cand[0][3]

# -----------------------------
# Empty GeoDataFrame helper
# -----------------------------

def _empty_gdf(columns: List[str], epsg: int) -> gpd.GeoDataFrame:
    if "geometry" not in columns:
        columns = columns + ["geometry"]
    data_cols = [c for c in columns if c != "geometry"]
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in data_cols})
    geom = gpd.GeoSeries([], crs=f"EPSG:{epsg}", name="geometry")
    gdf = gpd.GeoDataFrame(df, geometry=geom, crs=f"EPSG:{epsg}")
    return gdf.set_geometry("geometry")


# -----------------------------
# Nearest pole indexing (STRtree + fallback)
# -----------------------------

def _build_point_index(points: List[Point]):
    """
    Returns (tree, id_to_idx, valid_points, valid_idx) or (None, {}, [], []).
    """
    valid_idx = [i for i, p in enumerate(points) if _is_finite_point(p)]
    if not valid_idx:
        return None, {}, [], []

    valid_pts = [points[i] for i in valid_idx]
    try:
        from shapely.strtree import STRtree  # Shapely 2
        tree = STRtree(valid_pts)
        id_to_idx = {id(g): orig_i for g, orig_i in zip(valid_pts, valid_idx)}
        return tree, id_to_idx, valid_pts, valid_idx
    except Exception:
        return None, {}, [], []


def _nearest_point_idx(p: Point, idx_pack, all_points: List[Point]) -> Tuple[int, float]:
    """
    Returns (index_in_all_points, distance) or (-1, inf).

    STRtree.nearest may return:
      - a geometry
      - an integer index into valid points (common in Shapely 2 builds)
    """
    if not _is_finite_point(p) or not all_points:
        return -1, float("inf")

    tree, id_to_idx, _valid, valid_idx = idx_pack

    if tree is not None:
        try:
            ng = tree.nearest(p)

            if isinstance(ng, numbers.Integral):
                vi = int(ng)
                if 0 <= vi < len(valid_idx):
                    oi = int(valid_idx[vi])
                    try:
                        d = float(p.distance(all_points[oi]))
                    except Exception:
                        d = float("inf")
                    return oi, float(d)
                return -1, float("inf")

            oi = id_to_idx.get(id(ng))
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


# -----------------------------
# Customer ID handling
# -----------------------------

def _auto_detect_id_field(cols: List[str]) -> Optional[str]:
    prefs = ["cust_id", "customer_id", "id", "ID", "Id", "custid", "custID"]
    for p in prefs:
        if p in cols:
            return p
    return None


def _stable_sort_customers(cust: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if cust is None or cust.empty:
        return cust
    g = cust.copy()
    pts = g.geometry.apply(_as_point)
    g["_sx"] = [float(p.x) if _is_finite_point(p) else float("inf") for p in pts]
    g["_sy"] = [float(p.y) if _is_finite_point(p) else float("inf") for p in pts]
    g = g.sort_values(by=["_sx", "_sy"], kind="mergesort").drop(columns=["_sx", "_sy"], errors="ignore")
    return g.reset_index(drop=True)


def _assign_default_ids(cust: gpd.GeoDataFrame, prefix: str, start: int) -> gpd.GeoDataFrame:
    prefix = (prefix or "CUST_").strip() or "CUST_"
    start = int(start) if int(start) > 0 else 1
    cust2 = _stable_sort_customers(cust)
    ids = [f"{prefix}{start + i:05d}" for i in range(len(cust2))]
    cust2 = cust2.copy()
    cust2["cust_id"] = ids
    return cust2


def _validate_or_create_cust_id(ctx: Dict[str, Any], cust: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, Optional[Dict[str, Any]]]:
    cust = cust.copy()
    cols = list(cust.columns)

    if "cust_id" in cust.columns:
        cust["cust_id"] = cust["cust_id"].astype(str).str.strip()
    else:
        id_field = str(ctx.get("cust_id_field") or "").strip()
        if id_field and id_field in cust.columns:
            cust["cust_id"] = cust[id_field].astype(str).str.strip()
        else:
            auto = _auto_detect_id_field(cols)
            if auto and auto in cust.columns:
                cust["cust_id"] = cust[auto].astype(str).str.strip()
                ctx["cust_id_field"] = auto
            else:
                if bool(ctx.get("allow_default_cust_ids")):
                    prefix = str(ctx.get("default_cust_id_prefix") or "CUST_")
                    start = int(ctx.get("default_cust_id_start") or 1)
                    cust = _assign_default_ids(cust, prefix, start)
                    ctx["cust_id_field"] = "cust_id"
                    U._log(ctx, f"Stage9: cust_id missing; assigned default IDs prefix={prefix} start={start}.")
                    return cust, None

                return cust, {
                    "kind": "NEED_ASSIGN_DEFAULT_CUST_IDS",
                    "message": "Customer ID field is missing. Assign deterministic default customer IDs?",
                    "suggested_prefix": "CUST_",
                    "suggested_start": 1,
                    "reason": {"missing_field": 1},
                }

    s = cust["cust_id"].astype(str).str.strip()
    blank = s.isna() | (s == "")
    n_blank = int(blank.sum())
    nonblank = s.loc[~blank]
    n_dup = int(nonblank.duplicated().sum())

    if n_blank > 0 or n_dup > 0:
        if bool(ctx.get("allow_default_cust_ids")):
            prefix = str(ctx.get("default_cust_id_prefix") or "CUST_")
            start = int(ctx.get("default_cust_id_start") or 1)
            cust = _assign_default_ids(cust, prefix, start)
            ctx["cust_id_field"] = "cust_id"
            U._log(ctx, f"Stage9: cust_id had blanks/dups; assigned default IDs prefix={prefix} start={start} (blank={n_blank}, dup={n_dup}).")
            return cust, None

        return cust, {
            "kind": "NEED_ASSIGN_DEFAULT_CUST_IDS",
            "message": f"cust_id contains blank and/or duplicate values (blank={n_blank}, dup={n_dup}). Assign deterministic default customer IDs?",
            "suggested_prefix": "CUST_",
            "suggested_start": 1,
            "reason": {"blank": n_blank, "dup": n_dup},
        }

    cust["cust_id"] = s
    return cust, None


def _uniqueify_customer_ids(cust: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Hard-enforce unique cust_id (deterministic).
    If duplicates exist, append _0001, _0002... in stable order.
    """
    cust = cust.copy()
    cust["cust_id"] = cust["cust_id"].astype(str).str.strip()
    cust = cust.reset_index(drop=True)

    seen: Dict[str, int] = {}
    out = []
    for cid in cust["cust_id"].tolist():
        if cid not in seen:
            seen[cid] = 0
            out.append(cid)
        else:
            seen[cid] += 1
            out.append(f"{cid}_{seen[cid]:04d}")
    cust["cust_id"] = out
    return cust


# -----------------------------
# Exceptions (Stage 6 schema)
# -----------------------------

def _load_or_create_exceptions(ctx: Dict[str, Any], epsg: int) -> gpd.GeoDataFrame:
    ex_path = os.path.join(ctx["final_dir"], "exceptions.shp")
    if os.path.exists(ex_path):
        ex = gpd.read_file(ex_path)
        if ex.crs is None or ex.crs.to_epsg() != epsg:
            ex = U._reproject_to_epsg(ex, epsg, ctx, "exceptions")

        for c, dv in [
            ("cust_id", ""),
            ("status", ""),
            ("reason", ""),
            ("ext_m", 0.0),
            ("add_p", 0),
            ("dist_m", 0.0),
        ]:
            if c not in ex.columns:
                ex[c] = dv

        ex = ex[["cust_id", "status", "reason", "ext_m", "add_p", "dist_m", "geometry"]].copy()
        return ex.set_geometry("geometry")

    return gpd.GeoDataFrame(
        {"cust_id": [], "status": [], "reason": [], "ext_m": [], "add_p": [], "dist_m": [], "geometry": []},
        geometry="geometry",
        crs=f"EPSG:{epsg}",
    )


def _upsert_exception(ex: gpd.GeoDataFrame, rec: Dict[str, Any]) -> gpd.GeoDataFrame:
    cid = str(rec.get("cust_id", "")).strip()
    if not cid:
        return ex

    row = {
        "cust_id": cid,
        "status": str(rec.get("status", ""))[:10],
        "reason": str(rec.get("reason", ""))[:50],
        "ext_m": float(rec.get("ext_m", 0.0) or 0.0),
        "add_p": int(rec.get("add_p", 0) or 0),
        "dist_m": float(rec.get("dist_m", 0.0) or 0.0),
        "geometry": rec.get("geometry"),
    }

    ex2 = ex.copy()
    m = (ex2["cust_id"].astype(str) == cid)
    if m.any():
        ex2.loc[m, list(row.keys())] = list(row.values())
        return ex2

    add = gpd.GeoDataFrame([row], geometry="geometry", crs=ex2.crs)
    return pd.concat([ex2, add], ignore_index=True)


def _delete_exception_if_not_remote(ex: gpd.GeoDataFrame, cust_id: str) -> gpd.GeoDataFrame:
    """
    Remove any exception row for cust_id unless it is REMOTE.
    (Keeps REMOTE markers.)
    """
    cid = str(cust_id or "").strip()
    if not cid or ex.empty:
        return ex
    m = (ex["cust_id"].astype(str) == cid)
    if not m.any():
        return ex
    st = str(ex.loc[m, "status"].iloc[0]).strip().upper()
    if st == "REMOTE":
        return ex
    return ex.loc[~m].copy()


def _remote_excluded_from_ctx(ctx: Dict[str, Any], cust_id: str) -> bool:
    pol = str(ctx.get("remote_policy") or "").upper()
    if pol == "EXCLUDE_ALL":
        return True

    rd = ctx.get("remote_decisions")
    if isinstance(rd, dict):
        if cust_id in rd and bool(rd[cust_id]) is False:
            return True
        if "__ALL__" in rd and bool(rd["__ALL__"]) is False:
            return True
    return False


def _material_trim_excluded_from_ctx(ctx: Dict[str, Any], cust_id: str) -> bool:
    cid = str(cust_id or "").strip()
    if not cid:
        return False
    raw = ctx.get("stage10a_material_excluded_customer_ids")
    if isinstance(raw, dict):
        return bool(raw.get(cid))
    if isinstance(raw, (list, tuple, set)):
        try:
            return cid in {str(x).strip() for x in raw if str(x).strip()}
        except Exception:
            return False
    return False


def _remote_excluded_from_exceptions(ex: gpd.GeoDataFrame, cust_id: str) -> bool:
    """
    Only status == REMOTE is treated as explicit exclusion.
    """
    if ex.empty:
        return False
    m = ex["cust_id"].astype(str) == str(cust_id)
    if not m.any():
        return False
    st = str(ex.loc[m, "status"].iloc[0]).strip().upper()
    return st == "REMOTE"


# -----------------------------
# Customer input helper
# -----------------------------

def _read_customers_points(ctx: Dict[str, Any]) -> gpd.GeoDataFrame:
    # Prefer Stage2 standardized output (Stage2 writes this path by spec)
    cand = os.path.join(ctx.get("inter_dir", ""), "customers_pts.shp")
    if cand and os.path.exists(cand):
        U._log(ctx, f"Stage9: using standardized customers from Stage2: {cand}")
        return gpd.read_file(cand)

    cust_shp = ctx.get("cust_shp")
    if not cust_shp or not os.path.exists(str(cust_shp)):
        raise FileNotFoundError("Stage9: missing customer shapefile (cust_shp) and no customers_pts.shp found.")
    U._log(ctx, f"Stage9: using customers from input shapefile: {cust_shp}")
    return gpd.read_file(str(cust_shp))


# -----------------------------
# NEW: Pole ID generator (stable, avoids collisions)
# -----------------------------

def _stable_new_pole_id(existing_ids: set[str], base: str = "S") -> str:
    k = 1
    while True:
        cand = f"{base}{k:04d}"
        if cand not in existing_ids:
            existing_ids.add(cand)
            return cand
        k += 1


_POLE_NEW_TEXT_DEFAULTS: Dict[str, str] = {
    "ptype": "int",
    "ptype_eng": "int",
    "pole_role": "UNKNOWN",
    "src_cust": "",
    "tap_reason": "",
    "cable_mix": "",
    "support_required": "N",
    "drilling_required": "N",
    "qa_flag": "",
}

_POLE_NEW_NUMERIC_DEFAULTS: Dict[str, int] = {
    "is_feeder": 0,
    "tri_bal": 0,
    "pme": 0,
    "is_pme": 0,
    "needs_review": 0,
    "sup_req": 0,
    "sup_req2": 0,
    "sup_need": 0,
    "anch_req": 0,
    "man_calc": 0,
    "man_val": 0,
    "drill_req": 0,
    "keep_cls": 1,
    "on_net": 1,
    "ptype_ovrd": 0,
    "four_ok": 0,
    "four_fail": 0,
    "cross_like": 0,
    "acute": 0,
}


def _blank_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().upper() in {"NAN", "NONE", "NULL"}
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _default_new_pole_record(record: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(record)
    for col, default in _POLE_NEW_TEXT_DEFAULTS.items():
        if col in out and _blank_scalar(out.get(col)):
            out[col] = default
    for col, default in _POLE_NEW_NUMERIC_DEFAULTS.items():
        if col in out and _blank_scalar(out.get(col)):
            out[col] = int(default)
    return out


def _normalise_blank_pole_engineering_defaults(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = poles.copy()
    for col, default in _POLE_NEW_TEXT_DEFAULTS.items():
        if col in out.columns:
            ser = out[col]
            out[col] = ser.where(~ser.map(_blank_scalar), default)
    for col, default in _POLE_NEW_NUMERIC_DEFAULTS.items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(int(default)).astype(int)
    return out


# -----------------------------
# PATCH: Ensure pole_id exists and is unique + non-empty
# -----------------------------

def _normalised_stage9_attr_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    return "".join(ch for ch in text if ch.isalnum())


def _find_stage9_attr_column(gdf: gpd.GeoDataFrame, candidates: Tuple[str, ...]) -> str:
    if gdf is None or gdf.empty:
        return ""
    geom_name = str(gdf.geometry.name) if hasattr(gdf, "geometry") else "geometry"
    columns = [str(col) for col in gdf.columns if str(col) != geom_name]
    for candidate in candidates:
        if str(candidate) in columns:
            return str(candidate)
    normalised = {_normalised_stage9_attr_name(col): str(col) for col in columns}
    for candidate in candidates:
        found = normalised.get(_normalised_stage9_attr_name(candidate))
        if found:
            return found
    return ""


def _ensure_valid_pole_ids(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Ensure pole_id exists and is unique + non-empty.
    Fixes cases where pole_id is None/blank/duplicate.
    """
    poles = poles.copy()
    if "pole_id" not in poles.columns:
        public_id_col = _find_stage9_attr_column(
            poles,
            ("Pole ID", "Pole_ID", "PoleID", "POLE_ID", "auth_pid", "id", "ID"),
        )
        if public_id_col:
            poles["pole_id"] = poles[public_id_col]
        else:
            poles["pole_id"] = [f"P{i+1:06d}" for i in range(len(poles))]

    poles["pole_id"] = poles["pole_id"].astype(object)
    used: Set[str] = set()
    out_ids: List[str] = []

    for v in poles["pole_id"].tolist():
        s = "" if v is None else str(v).strip()
        if s == "" or s.lower() in {"none", "nan", "null", "nat"} or s in used:
            base = "X"
            k = 1
            while True:
                cand = f"{base}{k:06d}"
                if cand not in used:
                    s = cand
                    break
                k += 1
        used.add(s)
        out_ids.append(s)

    poles["pole_id"] = out_ids
    return poles


# -----------------------------
# PATCH: Avoid pole_id colliding with cust_id (prevents "customer acts like a pole")
# -----------------------------

def _avoid_pole_customer_id_collisions(poles: gpd.GeoDataFrame, cust_ids: Set[str]) -> gpd.GeoDataFrame:
    poles = poles.copy()
    if poles.empty or "pole_id" not in poles.columns or not cust_ids:
        return poles

    cust_ids_norm = set(str(x).strip() for x in cust_ids if str(x).strip())
    if not cust_ids_norm:
        return poles

    pole_ids = poles["pole_id"].astype(str).str.strip().tolist()
    used = set(pole_ids)

    changed = 0
    new_ids: List[str] = []
    for pid in pole_ids:
        if pid in cust_ids_norm:
            # deterministically rename to a unique X######
            base = "X"
            k = 1
            while True:
                cand = f"{base}{k:06d}"
                if cand not in used and cand not in cust_ids_norm:
                    used.add(cand)
                    new_ids.append(cand)
                    changed += 1
                    break
                k += 1
        else:
            new_ids.append(pid)

    if changed:
        poles["pole_id"] = new_ids
    return poles


# -----------------------------
# Assignment (min-cost flow)
# -----------------------------

def _k_nearest_poles_within_threshold(
    cpt: Point,
    pole_pts: List[Point],
    pole_ids: List[str],
    thr: float,
    k: int = 12,
) -> List[Tuple[str, float]]:
    cand: List[Tuple[str, float]] = []
    for pid, p in zip(pole_ids, pole_pts):
        if not _is_finite_point(p):
            continue
        try:
            d = float(cpt.distance(p))
        except Exception:
            continue
        if math.isfinite(d) and d <= float(thr) + 1e-9:
            cand.append((str(pid), d))
    cand.sort(key=lambda t: (t[1], t[0]))
    return cand[: max(1, int(k))]


def _min_cost_assign_customers_to_poles(
    cust_ids: List[str],
    cust_pts: List[Point],
    pole_ids: List[str],
    pole_pts: List[Point],
    thr: float,
    cap_per_pole: int,
    k_candidates: int = 12,
) -> Tuple[Dict[str, str], Set[str]]:
    """
    Min-cost flow assignment (ALWAYS FEASIBLE):
      - Each customer must be assigned to exactly 1 "pole" node
      - Real poles are only reachable if within thr
      - Each real pole has capacity cap_per_pole
      - Add a dummy UNASSIGNED pole with large cost to guarantee feasibility
    Returns:
      assign[cust_id] = pole_id  (real pole ids only; dummy assignments are excluded)
      unassigned cust_id set
    """
    cap_per_pole = max(1, int(cap_per_pole))
    thr = float(thr)
    k_candidates = max(1, int(k_candidates))

    n_cust = len(cust_ids)
    if n_cust <= 0:
        return {}, set()

    G = nx.DiGraph()

    SRC = "__SRC__"
    SNK = "__SNK__"
    G.add_node(SRC, demand=-n_cust)
    G.add_node(SNK, demand=+n_cust)

    for pid in pole_ids:
        G.add_node(f"p::{pid}", demand=0)
        G.add_edge(f"p::{pid}", SNK, capacity=cap_per_pole, weight=0)

    DUMMY_PID = "__UNASSIGNED__"
    DUMMY_NODE = f"p::{DUMMY_PID}"
    G.add_node(DUMMY_NODE, demand=0)
    G.add_edge(DUMMY_NODE, SNK, capacity=n_cust, weight=0)

    BIG_COST = int(round((max(1.0, thr) * 2.0 + 10000.0) * 1000.0))

    unassigned: Set[str] = set()
    assign_raw: Dict[str, str] = {}

    for cid, cpt in zip(cust_ids, cust_pts):
        cid = str(cid)
        cnode = f"c::{cid}"

        G.add_node(cnode, demand=0)
        G.add_edge(SRC, cnode, capacity=1, weight=0)

        # Always allow dummy as fallback
        G.add_edge(cnode, DUMMY_NODE, capacity=1, weight=BIG_COST)

        if not _is_finite_point(cpt):
            continue

        cands = _k_nearest_poles_within_threshold(cpt, pole_pts, pole_ids, thr=thr, k=k_candidates)
        for pid, d in cands:
            w = int(round(float(d) * 1000.0))
            G.add_edge(cnode, f"p::{pid}", capacity=1, weight=w)

    flow = nx.min_cost_flow(G)

    for cid in cust_ids:
        cid = str(cid)
        cnode = f"c::{cid}"
        if cnode not in flow:
            unassigned.add(cid)
            continue

        chosen_pid: Optional[str] = None
        for v, f in flow[cnode].items():
            if not f:
                continue
            if str(v).startswith("p::"):
                chosen_pid = str(v).split("p::", 1)[1]
                break

        if chosen_pid is None or chosen_pid == DUMMY_PID:
            unassigned.add(cid)
        else:
            assign_raw[cid] = chosen_pid

    return assign_raw, unassigned


# -----------------------------
# Network IO helpers (for connecting new service poles to feeder)
# -----------------------------

def _load_network_lines(ctx: Dict[str, Any], epsg: int) -> Tuple[Optional[gpd.GeoDataFrame], Optional[str]]:
    """
    Prefer final network first, then Stage6 working network as fallback.
    Stage 9 is a late-stage editor and should mutate the same net that Stage 10/11 consume.
    Returns (gdf, path) or (None, None).
    """
    cand1 = os.path.join(ctx.get("final_dir", ""), "net_lns.shp")
    cand2 = str(ctx.get("stage5_net_work_shp") or "").strip()
    cand3 = os.path.join(ctx.get("inter_dir", ""), "net_lns_work.shp")
    cand4 = os.path.join(ctx.get("inter_dir", ""), "net_work.shp")
    prefer_stage5_working = bool(
        _ctx_flag(ctx, "edited_grid_recalc", default=False)
        and _ctx_flag(ctx, "edited_grid_generated_poles", default=False)
    )
    ordered = (cand2, cand3, cand1, cand4) if prefer_stage5_working else (cand1, cand2, cand3, cand4)
    first_empty: Optional[Tuple[gpd.GeoDataFrame, str]] = None
    for cand in ordered:
        if cand and os.path.exists(cand):
            net = gpd.read_file(cand)
            if net.crs is None or net.crs.to_epsg() != epsg:
                net = U._reproject_to_epsg(net, epsg, ctx, "net_lines")
            if net.empty:
                if first_empty is None:
                    first_empty = (net, cand)
                continue
            if "ln_kind" not in net.columns:
                net["ln_kind"] = ""
            if "ln_type" not in net.columns:
                net["ln_type"] = ""
            if "is_trunk" not in net.columns:
                net["is_trunk"] = 0
            if "cust_id" not in net.columns:
                net["cust_id"] = ""
            if "backbone_id" not in net.columns:
                net["backbone_id"] = ""
            if "root_i" not in net.columns:
                net["root_i"] = 1
            net = _normalize_net_endpoints(net)
            return net, cand

    if first_empty is not None:
        net, use = first_empty
        return _normalize_net_endpoints(net), use
    return None, None


def _append_feeder_edge(
    ctx: Dict[str, Any],
    net: gpd.GeoDataFrame,
    epsg: int,
    from_id: str,
    to_id: str,
    from_pt: Point,
    to_pt: Point,
) -> gpd.GeoDataFrame:
    seg = _safe_linestring_xy(from_pt, to_pt)
    if seg is None:
        return net

    row = {
        "ln_type": "feeder",
        "ln_kind": "FEEDER",
        "is_trunk": 0,
        "backbone_id": str(net["backbone_id"].iloc[0])[:16] if (not net.empty and "backbone_id" in net.columns) else "",
        "root_i": int(net["root_i"].iloc[0]) if (not net.empty and "root_i" in net.columns) else 1,
        "from_id": str(from_id),
        "to_id": str(to_id),
        "cust_id": "",
        "geometry": seg,
    }

    add = gpd.GeoDataFrame([row], geometry="geometry", crs=f"EPSG:{epsg}")
    out = pd.concat([net, add], ignore_index=True)
    return out


def _enforce_max_span_by_edge_split(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    *,
    max_span_m: float,
    tol_frac: float,
    min_edge_len_m: float,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], Dict[str, Any]]:
    """
    Final compliance pass:
    split any net edge longer than max_span_m*(1+tol_frac) by inserting
    intermediate poles and replacing the edge with spacing-compliant segments.
    """
    stats = {
        "edges_before": 0,
        "edges_after": 0,
        "edges_split": 0,
        "new_poles_added": 0,
        "max_len_before_m": 0.0,
        "max_len_after_m": 0.0,
        "over_limit_after": 0,
    }
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, stats

    max_span_m = float(max_span_m)
    tol_frac = max(0.0, float(tol_frac))
    min_edge_len_m = max(0.0, float(min_edge_len_m))
    if (not math.isfinite(max_span_m)) or max_span_m <= 0.0:
        return poles, net, stats

    limit = float(max_span_m * (1.0 + tol_frac))

    poles2 = poles.copy()
    poles2 = _ensure_valid_pole_ids(poles2)
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    existing_ids: Set[str] = set([str(x).strip() for x in poles2["pole_id"].tolist() if str(x).strip()])

    net2 = _normalize_net_endpoints(net.copy())
    if "geometry" not in net2.columns:
        return poles2, net2, stats

    pole_pt: Dict[str, Point] = {}
    for _, rr in poles2.iterrows():
        pid = str(rr.get("pole_id", "") or "").strip()
        if not pid:
            continue
        p = _as_point(rr.geometry)
        if _is_finite_point(p):
            pole_pt[pid] = p

    out_rows: List[Dict[str, Any]] = []
    edge_lengths_before: List[float] = []
    edge_lengths_after: List[float] = []

    def _row_len(rr: Dict[str, Any]) -> float:
        try:
            lm = float(rr.get("len_m", None))
            if math.isfinite(lm) and lm > 0:
                return float(lm)
        except Exception:
            pass
        g = rr.get("geometry")
        try:
            if g is not None and (not g.is_empty):
                ll = float(g.length)
                if math.isfinite(ll) and ll > 0:
                    return float(ll)
        except Exception:
            pass
        return 0.0

    def _append_edge_row(base: Dict[str, Any], a_id: str, b_id: str, a_pt: Point, b_pt: Point) -> bool:
        if not a_id or not b_id or a_id == b_id:
            return False
        seg = _safe_linestring_xy(a_pt, b_pt)
        if seg is None:
            return False
        seg_len = float(seg.length or 0.0)
        if seg_len <= min_edge_len_m + 1e-9:
            return False
        row_new = dict(base)
        row_new["from_id"] = str(a_id)
        row_new["to_id"] = str(b_id)
        row_new["geometry"] = seg
        row_new["len_m"] = float(seg_len)
        out_rows.append(row_new)
        edge_lengths_after.append(float(seg_len))
        return True

    for rr in net2.to_dict("records"):
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if not a or not b or a == b:
            continue

        pa = pole_pt.get(a)
        pb = pole_pt.get(b)
        if pa is None or pb is None:
            # Keep row unchanged if endpoints cannot be located.
            g = rr.get("geometry")
            if isinstance(g, LineString) and (not g.is_empty):
                ll = float(g.length or 0.0)
                if ll > min_edge_len_m + 1e-9:
                    rr2 = dict(rr)
                    rr2["len_m"] = float(ll)
                    out_rows.append(rr2)
                    edge_lengths_after.append(float(ll))
            continue

        ll0 = float(pa.distance(pb))
        if (not math.isfinite(ll0)) or ll0 <= 0.0:
            continue
        edge_lengths_before.append(float(ll0))

        if ll0 <= limit + 1e-9:
            _append_edge_row(rr, a, b, pa, pb)
            continue

        # Split long edge into k segments with length <= max_span_m (pre-tolerance).
        k = max(2, int(math.ceil(ll0 / max_span_m)))
        chain_ids: List[str] = [a]
        chain_pts: List[Point] = [pa]
        line = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
        for j in range(1, k):
            t = float(j) / float(k)
            try:
                p_mid = line.interpolate(float(line.length) * t)
            except Exception:
                p_mid = Point(float(pa.x + (pb.x - pa.x) * t), float(pa.y + (pb.y - pa.y) * t))
            new_id = _stable_new_pole_id(existing_ids, base="F")
            chain_ids.append(str(new_id))
            chain_pts.append(Point(float(p_mid.x), float(p_mid.y)))

            role = "FEEDER"
            is_feeder = 1
            lk = str(rr.get("ln_kind", "") or "").strip().upper()
            try:
                it = int(rr.get("is_trunk", 0) or 0)
            except Exception:
                it = 0
            if lk == "TRUNK" or it == 1:
                role = "TRUNK"
                is_feeder = 0

            new_pole = {c: None for c in poles2.columns}
            new_pole["pole_id"] = str(new_id)
            new_pole["geometry"] = Point(float(p_mid.x), float(p_mid.y))
            if "ptype" in new_pole:
                new_pole["ptype"] = "int"
            if "ptype_eng" in new_pole:
                new_pole["ptype_eng"] = "int"
            if "is_feeder" in new_pole:
                new_pole["is_feeder"] = int(is_feeder)
            if "pole_role" in new_pole:
                new_pole["pole_role"] = str(role)
            if "src_cust" in new_pole:
                new_pole["src_cust"] = ""
            new_pole = _default_new_pole_record(new_pole)
            poles2 = pd.concat(
                [poles2, gpd.GeoDataFrame([new_pole], geometry="geometry", crs=poles2.crs)],
                ignore_index=True,
            )
            pole_pt[str(new_id)] = Point(float(p_mid.x), float(p_mid.y))
            stats["new_poles_added"] = int(stats["new_poles_added"]) + 1

        chain_ids.append(b)
        chain_pts.append(pb)
        split_ok = 0
        for u_id, v_id, u_pt, v_pt in zip(chain_ids[:-1], chain_ids[1:], chain_pts[:-1], chain_pts[1:]):
            if _append_edge_row(rr, str(u_id), str(v_id), u_pt, v_pt):
                split_ok += 1
        if split_ok > 0:
            stats["edges_split"] = int(stats["edges_split"]) + 1

    net_out = gpd.GeoDataFrame(out_rows, geometry="geometry", crs=net2.crs) if out_rows else net2.iloc[0:0].copy()
    net_out = _normalize_net_endpoints(net_out)

    if "from_id" in net_out.columns and "to_id" in net_out.columns:
        net_out = net_out.loc[
            net_out["from_id"].astype(str).str.strip() != net_out["to_id"].astype(str).str.strip()
        ].copy()
    if "geometry" in net_out.columns:
        net_out["_len_tmp"] = net_out.geometry.length
        net_out = net_out.loc[net_out["_len_tmp"] > min_edge_len_m + 1e-9].copy()
        net_out["len_m"] = net_out["_len_tmp"].astype(float)
        net_out = net_out.drop(columns=["_len_tmp"], errors="ignore")

    stats["edges_before"] = int(len(net2))
    stats["edges_after"] = int(len(net_out))
    stats["max_len_before_m"] = float(max(edge_lengths_before) if edge_lengths_before else 0.0)
    max_after = 0.0
    over_after = 0
    if "len_m" in net_out.columns:
        for v in net_out["len_m"].tolist():
            try:
                lv = float(v)
            except Exception:
                continue
            if not math.isfinite(lv):
                continue
            if lv > max_after:
                max_after = lv
            if lv > limit + 1e-9:
                over_after += 1
    stats["max_len_after_m"] = float(max_after)
    stats["over_limit_after"] = int(over_after)
    return poles2, net_out, stats


def _attach_service_pole_to_nearest_mainline(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    epsg: int,
    service_pid: str,
    service_pt: Point,
    existing_ids: Set[str],
    *,
    preferred_kind: str = "FEEDER",
    candidate_node_ids: Optional[Set[str]] = None,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], bool]:
    """
    Attach a service pole to the nearest mainline (prefer FEEDER) by either:
      - reusing a nearby existing pole on the line, or
      - inserting a junction pole on the nearest line and splitting that line.
    Returns (poles, net, connected_ok).
    """
    if net is None or net.empty or poles is None or poles.empty:
        return poles, net, False
    if not _is_finite_point(service_pt):
        return poles, net, False

    params = ctx.get("parameters") or {}
    snap_eps_m = float(params.get("junction_snap_eps_m", 0.75) or 0.75)
    min_edge_len_m = float(params.get("min_edge_len_m", 0.5) or 0.5)
    if not math.isfinite(snap_eps_m) or snap_eps_m < 0:
        snap_eps_m = 0.75
    if not math.isfinite(min_edge_len_m) or min_edge_len_m < 0:
        min_edge_len_m = 0.5

    poles2 = poles.copy()
    net2 = _normalize_net_endpoints(net.copy())
    if "pole_id" not in poles2.columns:
        return poles, net, False

    pole_xy: Dict[str, Point] = {}
    for _, rr in poles2.iterrows():
        pid = str(rr.get("pole_id", "") or "").strip()
        pt = _as_point(rr.geometry)
        if pid and _is_finite_point(pt):
            pole_xy[pid] = pt

    service_pid = str(service_pid or "").strip()
    if not service_pid:
        return poles, net, False
    pole_xy[service_pid] = Point(float(service_pt.x), float(service_pt.y))

    pref = str(preferred_kind or "FEEDER").strip().upper()
    candidate_nodes = set(str(x).strip() for x in (candidate_node_ids or set()) if str(x).strip())
    candidates: List[Tuple[int, float, float, int, str, str, str, LineString, Dict[str, Any]]] = []
    for idx, rr in net2.iterrows():
        rec = rr.to_dict()
        lk = _network_line_kind(rec)
        if lk not in {"TRUNK", "FEEDER"}:
            continue
        a = str(rec.get("from_id", "") or "").strip()
        b = str(rec.get("to_id", "") or "").strip()
        if not a or not b or a == b:
            continue
        if candidate_nodes and (a not in candidate_nodes or b not in candidate_nodes):
            continue
        pa = pole_xy.get(a)
        pb = pole_xy.get(b)
        if pa is None or pb is None or (not _is_finite_point(pa)) or (not _is_finite_point(pb)):
            continue
        g = rec.get("geometry")
        if not isinstance(g, LineString) or g.is_empty:
            continue
        try:
            d = float(service_pt.distance(g))
        except Exception:
            continue
        if not math.isfinite(d):
            continue
        rk = 0 if lk == pref else 1
        candidates.append((rk, d, float(g.length or 0.0), int(idx), lk, a, b, g, rec))

    if not candidates:
        return poles, net, False
    candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    _, _, _, hit_idx, _, a_id, b_id, hit_geom, hit_row = candidates[0]
    pa = pole_xy.get(a_id)
    pb = pole_xy.get(b_id)
    if pa is None or pb is None or (not _is_finite_point(pa)) or (not _is_finite_point(pb)):
        return poles, net, False

    try:
        q = hit_geom.interpolate(hit_geom.project(service_pt))
        q = Point(float(q.x), float(q.y))
    except Exception:
        return poles, net, False
    if not _is_finite_point(q):
        return poles, net, False

    # First try direct reuse of existing endpoint pole.
    anchor_id = ""
    anchor_pt = None
    try:
        if float(q.distance(pa)) <= float(snap_eps_m) + 1e-9:
            anchor_id = str(a_id)
            anchor_pt = pa
        elif float(q.distance(pb)) <= float(snap_eps_m) + 1e-9:
            anchor_id = str(b_id)
            anchor_pt = pb
    except Exception:
        anchor_id = ""

    # Then try any nearby existing pole.
    if (not anchor_id) and snap_eps_m > 0:
        best_pid = ""
        best_d = float("inf")
        for pid, pp in pole_xy.items():
            if not _is_finite_point(pp):
                continue
            try:
                d = float(q.distance(pp))
            except Exception:
                continue
            if d < best_d:
                best_d = d
                best_pid = str(pid)
        if best_pid and math.isfinite(best_d) and best_d <= float(snap_eps_m) + 1e-9:
            anchor_id = str(best_pid)
            anchor_pt = pole_xy.get(anchor_id)

    if anchor_id and anchor_pt is not None and _is_finite_point(anchor_pt):
        seg = _safe_linestring_xy(anchor_pt, service_pt)
        if seg is None:
            return poles, net, False
        try:
            if float(seg.length or 0.0) <= float(min_edge_len_m) + 1e-9:
                return poles, net, False
        except Exception:
            return poles, net, False
        net3 = _append_feeder_edge(
            ctx,
            net2,
            epsg,
            from_id=str(anchor_id),
            to_id=str(service_pid),
            from_pt=anchor_pt,
            to_pt=service_pt,
        )
        return poles2, net3, True

    # Insert a junction on the nearest line and split that line.
    j_id = _stable_new_pole_id(existing_ids, base="J")
    j_pt = Point(float(q.x), float(q.y))
    g1 = _safe_linestring_xy(pa, j_pt)
    g2 = _safe_linestring_xy(j_pt, pb)
    gj = _safe_linestring_xy(j_pt, service_pt)
    if g1 is None or g2 is None or gj is None:
        return poles, net, False
    try:
        if (
            float(g1.length or 0.0) <= float(min_edge_len_m) + 1e-9
            or float(g2.length or 0.0) <= float(min_edge_len_m) + 1e-9
            or float(gj.length or 0.0) <= float(min_edge_len_m) + 1e-9
        ):
            return poles, net, False
    except Exception:
        return poles, net, False

    j_row = {
        "pole_id": str(j_id),
        "ptype": "int",
        "ptype_eng": "int",
        "is_feeder": 1,
        "pole_role": "FEEDER",
        "src_cust": "",
        "geometry": j_pt,
    }
    poles2 = pd.concat([poles2, gpd.GeoDataFrame([j_row], geometry="geometry", crs=poles2.crs)], ignore_index=True)

    keep = net2.loc[net2.index != int(hit_idx)].copy()
    r1 = dict(hit_row)
    r1["from_id"] = str(a_id)
    r1["to_id"] = str(j_id)
    r1["geometry"] = g1
    r2 = dict(hit_row)
    r2["from_id"] = str(j_id)
    r2["to_id"] = str(b_id)
    r2["geometry"] = g2
    add = gpd.GeoDataFrame([r1, r2], geometry="geometry", crs=net2.crs if net2.crs is not None else f"EPSG:{epsg}")
    net3 = pd.concat([keep, add], ignore_index=True)
    net3 = _append_feeder_edge(
        ctx,
        net3,
        epsg,
        from_id=str(j_id),
        to_id=str(service_pid),
        from_pt=j_pt,
        to_pt=service_pt,
    )
    return poles2, net3, True


# -----------------------------
# NEW: Cluster pole placement rule (>=3 customers) + connect to feeder
# -----------------------------

def _place_cluster_service_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    pole_pts: List[Point],
    pole_ids: List[str],
    existing_ids: Set[str],
    net: Optional[gpd.GeoDataFrame],
    epsg: int,
    unserved_ids: List[str],
    unserved_pts: List[Point],
    radius_m: float,
    min_customers: int = 3,
    service_pole_policy: str = "exception_only",
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], int, Dict[str, str]]:
    """
    Greedy clustering:
      - pick an unserved customer
      - collect all unserved customers within radius_m of it
      - if count >= min_customers: place one service pole at centroid and connect to nearest FEEDER pole
      - mark those customers as "preferred" to this new pole (returned mapping)
    Returns updated (poles, net, n_added_poles, preferred_assign_map)
    """
    radius_m = float(radius_m)
    min_customers = max(1, int(min_customers))

    if not unserved_ids:
        return poles, net, 0, {}
    if net is None or net.empty:
        U._log(ctx, "Stage9: cluster-pole placement skipped (no network lines available for snapping/connection).")
        return poles, net, 0, {}

    # feeder poles (anchors to connect to)
    feeder_mask = None
    if "is_feeder" in poles.columns:
        feeder_mask = poles["is_feeder"].fillna(0).astype(int) == 1
    elif "pole_role" in poles.columns:
        feeder_mask = poles["pole_role"].astype(str).str.upper() == "FEEDER"
    else:
        feeder_mask = pd.Series([False] * len(poles))

    feeder_poles = poles.loc[feeder_mask].copy()
    feeder_ids = feeder_poles["pole_id"].astype(str).tolist()
    feeder_pts = [_as_point(g) for g in feeder_poles.geometry.tolist()]
    feeder_idx = _build_point_index(feeder_pts)

    if not feeder_ids:
        U._log(ctx, "Stage9: cluster-pole placement skipped (no feeder poles found to connect to).")
        return poles, net, 0, {}

    used = [False] * len(unserved_ids)
    n_added = 0
    preferred: Dict[str, str] = {}

    # PATCH: avoid creating multiple poles at the exact same coords (causes "double poles" + pointless feeders)
    # Keep a small deterministic nudge radius in metres (default 0.25m)
    nudge_r = float((ctx.get("parameters") or {}).get("cluster_pole_nudge_m", 0.25) or 0.25)
    min_edge_len_m = float((ctx.get("parameters") or {}).get("min_edge_len_m", 0.5) or 0.5)
    if (not math.isfinite(nudge_r)) or nudge_r < 0:
        nudge_r = 0.0
    if (not math.isfinite(min_edge_len_m)) or min_edge_len_m < 0:
        min_edge_len_m = 0.5

    for i in range(len(unserved_ids)):
        if used[i]:
            continue
        pi = unserved_pts[i]
        if not _is_finite_point(pi):
            used[i] = True
            continue

        group_idx: List[int] = []
        for j in range(len(unserved_ids)):
            if used[j]:
                continue
            pj = unserved_pts[j]
            if not _is_finite_point(pj):
                continue
            try:
                d = float(pi.distance(pj))
            except Exception:
                continue
            if math.isfinite(d) and d <= radius_m + 1e-9:
                group_idx.append(j)

        if len(group_idx) < min_customers:
            continue

        # centroid of the group
        xs = [float(unserved_pts[j].x) for j in group_idx]
        ys = [float(unserved_pts[j].y) for j in group_idx]
        cx = sum(xs) / float(len(xs))
        cy = sum(ys) / float(len(ys))
        new_pt = Point(float(cx), float(cy))

        # PATCH: if centroid lands exactly on/near an existing pole point, nudge it slightly
        # (prevents two poles on top of each other and reduces useless feeder stubs)
        if nudge_r > 0 and pole_pts:
            try:
                idx_pack = _build_point_index(pole_pts)
                ni, nd = _nearest_point_idx(new_pt, idx_pack, pole_pts)
                if ni >= 0 and math.isfinite(float(nd)) and float(nd) <= max(0.01, nudge_r):
                    # deterministic nudge based on i (seedless)
                    ang = (float(i % 360) * math.pi) / 180.0
                    new_pt = Point(float(new_pt.x + nudge_r * math.cos(ang)), float(new_pt.y + nudge_r * math.sin(ang)))
            except Exception:
                pass

        new_pid = _stable_new_pole_id(existing_ids, base="S")
        new_row = {
            "pole_id": new_pid,
            "ptype": "svc",
            "ptype_eng": "svc",
            "is_feeder": 0,
            "pole_role": "SERVICE",
            "src_cust": str(unserved_ids[i])[:20],
            "svc_reason": "cluster_group",
            "approved_policy": str(service_pole_policy)[:24],
            "trigger_rule": "cluster_service_min_n",
            "geometry": new_pt,
        }
        poles = pd.concat([poles, gpd.GeoDataFrame([new_row], geometry="geometry", crs=poles.crs)], ignore_index=True)
        pole_ids.append(new_pid)
        pole_pts.append(Point(float(new_pt.x), float(new_pt.y)))

        connected = False
        try:
            poles_try, net_try, connected = _attach_service_pole_to_nearest_mainline(
                ctx=ctx,
                poles=poles,
                net=net,
                epsg=epsg,
                service_pid=str(new_pid),
                service_pt=new_pt,
                existing_ids=existing_ids,
                preferred_kind="FEEDER",
            )
            if connected:
                poles = poles_try
                net = net_try
        except Exception:
            connected = False

        # Fallback: direct to nearest feeder pole if line-snap attach failed.
        if not connected:
            fi, fd = _nearest_point_idx(new_pt, feeder_idx, feeder_pts)
            if fi >= 0 and math.isfinite(float(fd)):
                anchor_id = str(feeder_ids[int(fi)])
                anchor_pt = feeder_pts[int(fi)]
                seg = _safe_linestring_xy(anchor_pt, new_pt) if _is_finite_point(anchor_pt) else None
                if seg is not None:
                    try:
                        if float(seg.length or 0.0) > float(min_edge_len_m) + 1e-9:
                            net = _append_feeder_edge(ctx, net, epsg, from_id=anchor_id, to_id=new_pid, from_pt=anchor_pt, to_pt=new_pt)
                            connected = True
                    except Exception:
                        connected = False

        # Hard guard: never keep a new service pole that could not be connected.
        if not connected:
            try:
                poles = poles.loc[poles["pole_id"].astype(str).str.strip() != str(new_pid)].copy()
            except Exception:
                pass
            if pole_ids and pole_ids[-1] == str(new_pid):
                pole_ids.pop()
            if pole_pts:
                pole_pts.pop()
            U._log(ctx, f"Stage9: skipped cluster service pole {new_pid} (could not connect to mainline).")
            continue

        # Keep local pole caches aligned (line-snap attach may insert junction poles).
        try:
            pole_ids[:] = poles["pole_id"].astype(str).str.strip().tolist()
            pole_pts[:] = [_as_point(g) for g in poles.geometry.tolist()]
        except Exception:
            pass

        # mark this group as served-by-candidate pole (preferred)
        for j in group_idx:
            used[j] = True
            preferred[str(unserved_ids[j])] = new_pid

        n_added += 1

    return poles, net, n_added, preferred


# -----------------------------
# Sweep: remove unconnected poles from poles_all
# -----------------------------

def _drop_poles_not_in_main_network_component(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    HARD FINAL SWEEP (matches what you described as 'floating poles'):
    - Build graph from net (from_id/to_id).
    - Keep ONLY the largest 'main' connected component.
    - Delete ALL poles that belong to any other component (even if they have edges between themselves).
    - Remove net edges referencing deleted poles.
    - Remove any service cables that reference deleted poles.
    - Any affected customers become OUTLIER_FLOATING_POLE (unless they still have another remaining svc line).
    """
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, svc_rows, cust_rows, 0

    def _pid(x: Any) -> str:
        return str(x or "").strip()

    net2 = net.copy()
    net2["from_id"] = net2["from_id"].astype(str).str.strip()
    net2["to_id"] = net2["to_id"].astype(str).str.strip()

    G = nx.Graph()
    for rr in net2.to_dict("records"):
        a = _pid(rr.get("from_id"))
        b = _pid(rr.get("to_id"))
        if not a or not b or a == b:
            continue
        G.add_edge(a, b)

    if G.number_of_nodes() == 0:
        return poles, net, svc_rows, cust_rows, 0

    comps = list(nx.connected_components(G))
    if not comps:
        return poles, net, svc_rows, cust_rows, 0

    # main component = most nodes (stable tie-break)
    comps_sorted = sorted(comps, key=lambda s: (-len(s), sorted(list(s))[0]))
    main_set = set(comps_sorted[0])

    # any pole that is in G but not in main_set is "floating"
    floating_ids = set(G.nodes()) - main_set
    if not floating_ids:
        return poles, net, svc_rows, cust_rows, 0

    # ---- drop from svc_rows, and mark customers as OUTLIER_FLOATING_POLE if needed
    affected_customers: Set[str] = set()
    svc_rows2: List[Dict[str, Any]] = []
    for r in svc_rows:
        pid = _pid(r.get("pole_id"))
        cid = _pid(r.get("cust_id"))
        if pid in floating_ids:
            if cid:
                affected_customers.add(cid)
            continue
        svc_rows2.append(r)
    svc_rows = svc_rows2

    # customers still served after removals
    still_served = set(_pid(r.get("cust_id")) for r in svc_rows if _pid(r.get("cust_id")))

    cust_rows2: List[Dict[str, Any]] = []
    for cr in cust_rows:
        cid = _pid(cr.get("cust_id"))
        if cid and cid in affected_customers and cid not in still_served:
            cr2 = dict(cr)
            cr2["served"] = 0
            cr2["pole_id"] = ""
            cr2["status"] = "OUTLIER_FLOATING_POLE"
            cr2["svc_exc"] = 1
            cust_rows2.append(cr2)
        else:
            cust_rows2.append(cr)
    cust_rows = cust_rows2

    # ---- drop poles
    poles2 = poles.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    before = len(poles2)
    poles2 = poles2.loc[~poles2["pole_id"].isin(floating_ids)].copy()
    dropped_poles = before - len(poles2)

    # ---- drop net edges
    net3 = net2.loc[(~net2["from_id"].isin(floating_ids)) & (~net2["to_id"].isin(floating_ids))].copy()

    U._log(ctx, f"Stage9 FINAL SWEEP: dropped poles not in main network component (n_drop={dropped_poles})")
    return poles2, net3, svc_rows, cust_rows, int(dropped_poles)


def _prune_non_rooted_network_components(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    root_pole_ids: List[str],
    demote_status: str = "NO_PATH",
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Drop any residual network components that are not connected to the rooted main grid.

    This is stricter than the old "largest component" sweep: when source roots are known,
    only components reachable from those roots are allowed to remain.
    """
    stats: Dict[str, Any] = {
        "main_component_mode": "empty",
        "dropped_poles": 0,
        "dropped_edges": 0,
        "dropped_service_rows": 0,
        "demoted_customers": [],
    }
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, svc_rows, cust_rows, stats

    pole_pt, net2, main_set, main_mode = _build_rooted_main_component_from_layers(poles, net, root_pole_ids)
    stats["main_component_mode"] = str(main_mode)
    if net2 is None or net2.empty or not pole_pt or not main_set:
        return poles, net, svc_rows, cust_rows, stats

    graph_nodes: Set[str] = set()
    for _, rr in net2.iterrows():
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if a:
            graph_nodes.add(a)
        if b:
            graph_nodes.add(b)
    floating_ids = {pid for pid in graph_nodes if pid not in main_set}
    if not floating_ids:
        return poles, net2, svc_rows, cust_rows, stats

    affected_cids: Set[str] = set()
    svc_out: List[Dict[str, Any]] = []
    for row in svc_rows:
        pid = str(row.get("pole_id", "") or "").strip()
        cid = str(row.get("cust_id", "") or "").strip()
        if pid in floating_ids:
            if cid:
                affected_cids.add(cid)
            continue
        svc_out.append(dict(row))
    stats["dropped_service_rows"] = int(len(svc_rows) - len(svc_out))

    still_served = {
        str(row.get("cust_id", "") or "").strip()
        for row in svc_out
        if str(row.get("cust_id", "") or "").strip()
    }

    demoted_cids: List[str] = []
    cust_out: List[Dict[str, Any]] = []
    for row0 in cust_rows:
        row = dict(row0)
        cid = str(row.get("cust_id", "") or "").strip()
        pid = str(row.get("pole_id", "") or "").strip()
        if ((pid and pid in floating_ids) or (cid and cid in affected_cids)) and cid not in still_served:
            row["served"] = 0
            row["svc_exc"] = 1
            row["status"] = str(demote_status)
            row["pole_id"] = ""
            row["svc_len_m"] = None
            if cid:
                demoted_cids.append(cid)
        cust_out.append(row)

    poles2 = poles.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    before_poles = int(len(poles2))
    poles2 = poles2.loc[~poles2["pole_id"].isin(floating_ids)].copy()
    stats["dropped_poles"] = int(before_poles - len(poles2))

    before_edges = int(len(net2))
    net3 = net2.loc[
        (~net2["from_id"].astype(str).isin(floating_ids))
        & (~net2["to_id"].astype(str).isin(floating_ids))
    ].copy()
    stats["dropped_edges"] = int(before_edges - len(net3))
    stats["demoted_customers"] = sorted(list(dict.fromkeys(demoted_cids)))

    if stats["dropped_poles"] > 0 or stats["dropped_edges"] > 0 or stats["dropped_service_rows"] > 0:
        U._log(
            ctx,
            "Stage9: pruned non-rooted network leftovers after rooted validation "
            f"(mode={main_mode}, poles={stats['dropped_poles']}, edges={stats['dropped_edges']}, "
            f"services={stats['dropped_service_rows']}, demoted={len(stats['demoted_customers'])}).",
        )
    return poles2, net3, svc_out, cust_out, stats


def _sweep_unconnected_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_pole_ids: Set[str],
    root_ids: Optional[Set[str]] = None,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], int]:
    """
    Remove poles that are:
      - not referenced by any network edge (from_id/to_id), AND
      - not used by any service cable (svc_pole_ids)
    Also remove edges that reference deleted poles.
    """
    poles = poles.copy()
    pole_ids_all = poles["pole_id"].astype(str).tolist()
    pole_set_all = set(pole_ids_all)
    if net is not None and (not net.empty):
        try:
            net = _normalize_net_endpoints(net.copy(), pole_set_all)
        except Exception:
            pass

    net_nodes: Set[str] = set()
    if net is not None and (not net.empty):
        try:
            a = net.get("from_id")
            b = net.get("to_id")
            if a is not None:
                net_nodes |= set(str(x).strip() for x in a.astype(str).tolist() if str(x).strip())
            if b is not None:
                net_nodes |= set(str(x).strip() for x in b.astype(str).tolist() if str(x).strip())
        except Exception:
            pass

    keep = set()
    keep |= (net_nodes & pole_set_all)
    keep |= (set(str(x) for x in svc_pole_ids) & pole_set_all)
    if root_ids:
        keep |= (set(str(x).strip() for x in root_ids if str(x).strip()) & pole_set_all)

    drop = pole_set_all - keep
    if not drop:
        return poles, net, 0

    U._log(ctx, f"Stage9: sweeping unconnected poles from poles_all (n_drop={len(drop)})")

    poles2 = poles.loc[~poles["pole_id"].astype(str).isin(drop)].copy()

    net2 = net
    if net is not None and (not net.empty):
        mask = (~net["from_id"].astype(str).isin(drop)) & (~net["to_id"].astype(str).isin(drop))
        net2 = net.loc[mask].copy()

    return poles2, net2, int(len(drop))


# -----------------------------
# PATCH: Remove SERVICE poles that serve nobody (prevents "feeder to nowhere")
# -----------------------------

def _drop_service_poles_with_zero_customers(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], int]:
    """
    Drop poles that are SERVICE-type but have zero customers in svc_rows.
    Also removes any net edges that reference dropped poles.
    """
    if poles is None or poles.empty:
        return poles, net, 0

    # count customers per pole from service cable outputs
    counts: Dict[str, int] = {}
    for r in svc_rows:
        pid = str(r.get("pole_id", "") or "").strip()
        if not pid:
            continue
        counts[pid] = int(counts.get(pid, 0)) + 1

    if not counts:
        # no served customers at all -> don't mass-delete; leave sweep to handle
        return poles, net, 0

    def _is_service_row(rr) -> bool:
        try:
            if "is_feeder" in rr and int(rr.get("is_feeder", 0) or 0) == 1:
                return False
        except Exception:
            pass
        try:
            pr = str(rr.get("pole_role", "") or "").strip().upper()
            if pr == "SERVICE":
                return True
        except Exception:
            pass
        try:
            pt = str(rr.get("ptype", "") or "").strip().lower()
            if pt == "svc":
                return True
        except Exception:
            pass
        try:
            pe = str(rr.get("ptype_eng", "") or "").strip().lower()
            if pe == "svc":
                return True
        except Exception:
            pass
        return False

    drop_ids: Set[str] = set()
    for rr in poles.to_dict("records"):
        pid = str(rr.get("pole_id", "") or "").strip()
        if not pid:
            continue
        if _is_service_row(rr) and int(counts.get(pid, 0)) <= 0:
            drop_ids.add(pid)

    if not drop_ids:
        return poles, net, 0

    U._log(ctx, f"Stage9: dropping SERVICE poles with zero customers (n_drop={len(drop_ids)})")
    poles2 = poles.loc[~poles["pole_id"].astype(str).isin(drop_ids)].copy()

    net2 = net
    if net is not None and (not net.empty):
        mask = (~net["from_id"].astype(str).isin(drop_ids)) & (~net["to_id"].astype(str).isin(drop_ids))
        net2 = net.loc[mask].copy()

    return poles2, net2, int(len(drop_ids))


def _prune_unserved_feeder_splinters(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    cust_out: gpd.GeoDataFrame,
    *,
    root_ids: Set[str],
    max_len_m: float,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], int, int]:
    """
    Remove short feeder leaf edges whose leaf endpoint serves no customer and is not a root.
    This is a final anti-splinter cleanup pass.
    """
    if net is None or net.empty:
        return poles, net, 0, 0
    if "from_id" not in net.columns or "to_id" not in net.columns:
        return poles, net, 0, 0

    thr = float(max_len_m)
    if not math.isfinite(thr) or thr <= 0:
        return poles, net, 0, 0

    served_poles: Set[str] = set()
    try:
        if not cust_out.empty and "served" in cust_out.columns and "pole_id" in cust_out.columns:
            sm = pd.to_numeric(cust_out["served"], errors="coerce").fillna(0).astype(int).eq(1)
            served_poles = set(cust_out.loc[sm, "pole_id"].astype(str).str.strip().tolist())
    except Exception:
        served_poles = set()

    net2 = _normalize_net_endpoints(net.copy())
    if "len_m" not in net2.columns:
        try:
            net2["len_m"] = net2.geometry.length.astype(float)
        except Exception:
            net2["len_m"] = 0.0

    def _is_feeder(rr) -> bool:
        lk = str(rr.get("ln_kind", "") or "").strip().upper()
        if lk:
            return lk != "TRUNK"
        try:
            return int(rr.get("is_trunk", 0) or 0) != 1
        except Exception:
            return True

    dropped_edges = 0
    changed = True
    while changed:
        changed = False
        deg: Dict[str, int] = {}
        edge_rows: List[Tuple[int, str, str, float, bool]] = []
        for i, rr in net2.iterrows():
            a = str(rr.get("from_id", "") or "").strip()
            b = str(rr.get("to_id", "") or "").strip()
            if not a or not b or a == b:
                continue
            ln = float(rr.get("len_m", 0.0) or 0.0)
            edge_rows.append((int(i), a, b, ln, _is_feeder(rr)))
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1

        to_drop: Set[int] = set()
        for idx, a, b, ln, is_feeder in edge_rows:
            if not is_feeder or ln > (thr + 1e-9):
                continue
            if deg.get(a, 0) == 1 and a not in served_poles and a not in root_ids:
                to_drop.add(idx)
                continue
            if deg.get(b, 0) == 1 and b not in served_poles and b not in root_ids:
                to_drop.add(idx)
                continue

        if to_drop:
            net2 = net2.loc[~net2.index.isin(to_drop)].copy()
            dropped_edges += int(len(to_drop))
            changed = True

    dropped_poles = 0
    try:
        if not poles.empty and "pole_id" in poles.columns:
            incident: Set[str] = set()
            for _, rr in net2.iterrows():
                incident.add(str(rr.get("from_id", "") or "").strip())
                incident.add(str(rr.get("to_id", "") or "").strip())
            keep_mask = []
            for _, rr in poles.iterrows():
                pid = str(rr.get("pole_id", "") or "").strip()
                keep = pid in incident or pid in served_poles or pid in root_ids
                keep_mask.append(bool(keep))
            dropped_poles = int(len(poles) - sum(1 for x in keep_mask if x))
            poles = poles.loc[keep_mask].copy()
    except Exception:
        dropped_poles = 0

    if dropped_edges > 0:
        U._log(
            ctx,
            f"Stage9: anti-splinter prune removed short unserved feeder leaves "
            f"(max_len_m={thr:.2f}, edges={dropped_edges}, poles={dropped_poles}).",
        )
    return poles, net2, int(dropped_edges), int(dropped_poles)


def _consolidate_overlapping_feeder_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    feeder_buffer_m: float,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """
    Merge feeder poles whose buffer zones overlap (distance <= 2*buffer).
    This collapses dense feeder corridors and delays branch-out.
    """
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, svc_rows, cust_rows, 0, 0
    radius_m = float(feeder_buffer_m)
    if not math.isfinite(radius_m) or radius_m <= 0:
        return poles, net, svc_rows, cust_rows, 0, 0
    if "pole_id" not in poles.columns:
        return poles, net, svc_rows, cust_rows, 0, 0

    poles2 = poles.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    net2 = _normalize_net_endpoints(net.copy())

    root_id_set: Set[str] = set(_get_root_pole_ids_for_service_validation(ctx))

    def _is_feeder_row(rr) -> bool:
        pid = str(rr.get("pole_id", "") or "").strip()
        role = str(rr.get("pole_role", "") or "").strip().upper()
        if pid in root_id_set:
            return False
        # Stage5 primary trunk poles are P* in this codebase; never merge them here.
        if pid.upper().startswith("P"):
            return False
        if role in ("TRUNK", "SERVICE", "SOURCE"):
            return False
        try:
            if role == "FEEDER":
                return True
        except Exception:
            pass
        try:
            if int(rr.get("is_feeder", 0) or 0) == 1:
                return True
        except Exception:
            pass
        return False

    feeder_ids: List[str] = []
    feeder_pts: List[Point] = []
    for rr in poles2.to_dict("records"):
        if not _is_feeder_row(rr):
            continue
        pid = str(rr.get("pole_id", "") or "").strip()
        if not pid:
            continue
        pt = _as_point(rr.get("geometry"))
        if not _is_finite_point(pt):
            continue
        feeder_ids.append(pid)
        feeder_pts.append(pt)
    if len(feeder_ids) < 2:
        return poles, net, svc_rows, cust_rows, 0, 0

    # Build overlap graph where buffers intersect.
    FG = nx.Graph()
    for pid in feeder_ids:
        FG.add_node(pid)
    for i in range(len(feeder_ids)):
        pa = feeder_pts[i]
        for j in range(i + 1, len(feeder_ids)):
            pb = feeder_pts[j]
            d = float(pa.distance(pb))
            if math.isfinite(d) and d <= (2.0 * radius_m + 1e-9):
                FG.add_edge(feeder_ids[i], feeder_ids[j], dist=d)

    comps = [set(c) for c in nx.connected_components(FG) if len(c) >= 2]
    if not comps:
        U._log(ctx, f"Stage9: feeder-buffer merge found 0 overlap groups at radius={radius_m:.2f}m.")
        return poles, net, svc_rows, cust_rows, 0, 0

    # Degree in current net helps pick a stable representative.
    deg: Dict[str, int] = {}
    for _, rr in net2.iterrows():
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if not a or not b or a == b:
            continue
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1

    # Build loser->winner rewrite map by component.
    rewrite: Dict[str, str] = {}
    groups = 0
    for comp in comps:
        ids = sorted([str(x) for x in comp])
        winner = sorted(ids, key=lambda pid: (-int(deg.get(pid, 0)), pid))[0]
        changed_here = False
        for pid in ids:
            if pid == winner:
                continue
            rewrite[pid] = winner
            changed_here = True
        if changed_here:
            groups += 1

    if not rewrite:
        return poles, net, svc_rows, cust_rows, 0, 0

    losers = set(rewrite.keys())
    merged_poles = len(losers)

    # Rewrite service assignments to keep references coherent.
    svc_rows2: List[Dict[str, Any]] = []
    for r0 in svc_rows:
        row_mut = dict(r0)
        pid = str(row_mut.get("pole_id", "") or "").strip()
        if pid in rewrite:
            row_mut["pole_id"] = rewrite[pid]
        svc_rows2.append(row_mut)
    cust_rows2: List[Dict[str, Any]] = []
    for r0 in cust_rows:
        row_mut = dict(r0)
        pid = str(row_mut.get("pole_id", "") or "").strip()
        if pid in rewrite:
            row_mut["pole_id"] = rewrite[pid]
        cust_rows2.append(row_mut)

    # Rewrite network endpoints.
    def _rw_pid(x: Any) -> str:
        s = str(x or "").strip()
        return str(rewrite.get(s, s))

    net2["from_id"] = net2["from_id"].apply(_rw_pid)
    net2["to_id"] = net2["to_id"].apply(_rw_pid)
    net2 = net2.loc[net2["from_id"].astype(str).str.strip() != net2["to_id"].astype(str).str.strip()].copy()

    # Drop duplicate edges created by endpoint rewrites, prefer shorter rows.
    if "len_m" not in net2.columns:
        try:
            net2["len_m"] = net2.geometry.length.astype(float)
        except Exception:
            net2["len_m"] = 0.0
    net2["_a"] = net2["from_id"].astype(str).str.strip()
    net2["_b"] = net2["to_id"].astype(str).str.strip()
    aa = net2[["_a", "_b"]].min(axis=1)
    bb = net2[["_a", "_b"]].max(axis=1)
    net2["_pair"] = aa.astype(str) + "|" + bb.astype(str)
    kind_col = "ln_kind" if "ln_kind" in net2.columns else None
    if kind_col:
        net2["_k"] = net2[kind_col].astype(str).str.upper().str.strip()
    else:
        net2["_k"] = net2.get("is_trunk", 0).fillna(0).astype(int).astype(str)
    net2 = net2.sort_values(by=["_pair", "_k", "len_m"], ascending=[True, True, True]).drop_duplicates(subset=["_pair", "_k"], keep="first").copy()
    net2 = net2.drop(columns=["_a", "_b", "_pair", "_k"], errors="ignore")

    # Remove loser poles.
    poles2 = poles2.loc[~poles2["pole_id"].astype(str).str.strip().isin(losers)].copy()

    # Rebuild merged-edge geometries from current pole coordinates to prevent micro-artifact segments.
    try:
        pole_xy: Dict[str, Point] = {}
        for _, pr in poles2.iterrows():
            pid = str(pr.get("pole_id", "") or "").strip()
            pt = _as_point(pr.geometry)
            if pid and _is_finite_point(pt):
                pole_xy[pid] = pt
        new_geoms = []
        new_len = []
        for _, rr in net2.iterrows():
            a = str(rr.get("from_id", "") or "").strip()
            b = str(rr.get("to_id", "") or "").strip()
            pa = pole_xy.get(a)
            pb = pole_xy.get(b)
            ls = _safe_linestring_xy(pa, pb) if (pa is not None and pb is not None) else None
            if ls is None:
                gg = rr.geometry
                new_geoms.append(gg)
                try:
                    new_len.append(float(getattr(gg, "length", 0.0) or 0.0))
                except Exception:
                    new_len.append(0.0)
            else:
                new_geoms.append(ls)
                new_len.append(float(ls.length))
        net2["geometry"] = new_geoms
        net2["len_m"] = new_len
    except Exception:
        pass

    U._log(
        ctx,
        f"Stage9: feeder-buffer merge consolidated overlap groups={groups}, merged_poles={merged_poles}, radius={radius_m:.2f}m.",
    )
    return poles2, net2, svc_rows2, cust_rows2, int(groups), int(merged_poles)


# -----------------------------
# PATCH: Merge very-close SERVICE poles if combined customers still fit (reduces double poles)
# -----------------------------

def _merge_close_service_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    max_cust_per_pole: int,
    merge_dist_m: float,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Merge SERVICE poles that are within merge_dist_m of each other when:
      - neither is feeder
      - combined served customers <= max_cust_per_pole
    Keeps the pole with higher customer count (tie: lexicographically smaller pole_id),
    moves kept pole geometry to weighted average of both.
    Rewrites svc_rows/cust_rows pole_id references and rewires net edges to kept pole.
    """
    if poles is None or poles.empty:
        return poles, net, svc_rows, cust_rows, 0

    if (not math.isfinite(float(merge_dist_m))) or float(merge_dist_m) <= 0:
        return poles, net, svc_rows, cust_rows, 0

    # customer count by pole from svc_rows
    counts: Dict[str, int] = {}
    for r in svc_rows:
        pid = str(r.get("pole_id", "") or "").strip()
        if not pid:
            continue
        counts[pid] = int(counts.get(pid, 0)) + 1

    # identify service poles
    poles2 = poles.copy()
    if "pole_id" not in poles2.columns:
        return poles, net, svc_rows, cust_rows, 0

    def _is_service_row(rr) -> bool:
        try:
            if "is_feeder" in rr and int(rr.get("is_feeder", 0) or 0) == 1:
                return False
        except Exception:
            pass
        try:
            pr = str(rr.get("pole_role", "") or "").strip().upper()
            if pr == "SERVICE":
                return True
        except Exception:
            pass
        try:
            pt = str(rr.get("ptype", "") or "").strip().lower()
            if pt == "svc":
                return True
        except Exception:
            pass
        try:
            pe = str(rr.get("ptype_eng", "") or "").strip().lower()
            if pe == "svc":
                return True
        except Exception:
            pass
        return False

    svc_mask = []
    for rr in poles2.to_dict("records"):
        svc_mask.append(_is_service_row(rr))
    svc_mask_s = pd.Series(svc_mask, index=poles2.index)

    svc_poles = poles2.loc[svc_mask_s].copy()
    if svc_poles.empty:
        return poles, net, svc_rows, cust_rows, 0

    svc_poles["pole_id"] = svc_poles["pole_id"].astype(str).str.strip()
    svc_poles["_pt"] = svc_poles.geometry.apply(_as_point)
    svc_poles = svc_poles.loc[svc_poles["_pt"].apply(_is_finite_point)].copy()
    if svc_poles.empty:
        return poles, net, svc_rows, cust_rows, 0

    svc_ids = svc_poles["pole_id"].tolist()
    svc_pts = svc_poles["_pt"].tolist()

    close_pairs = 0
    for i in range(len(svc_ids)):
        pi = svc_pts[i]
        for j in range(i + 1, len(svc_ids)):
            pj = svc_pts[j]
            try:
                d = float(pi.distance(pj))
            except Exception:
                d = float("inf")
            if math.isfinite(d) and d <= float(merge_dist_m) + 1e-9:
                close_pairs += 1
    U._log(
        ctx,
        f"Stage9: service-pole merge scan found {close_pairs} close pair(s) within {float(merge_dist_m):.2f} m.",
    )

    # index for nearest neighbor
    idx_pack = _build_point_index(svc_pts)

    # union-find merge mapping: loser -> winner
    rewrite: Dict[str, str] = {}
    merged = 0

    # deterministic traversal by pole_id
    order = sorted(range(len(svc_ids)), key=lambda i: str(svc_ids[i]))

    for ii in order:
        a_id = str(svc_ids[ii])
        if a_id in rewrite:
            continue
        a_pt = svc_pts[ii]
        if not _is_finite_point(a_pt):
            continue

        # find nearest neighbor (could be itself); brute check all within dist
        best_j = -1
        best_d = float("inf")
        for jj in order:
            if jj == ii:
                continue
            b_id = str(svc_ids[jj])
            if b_id in rewrite:
                continue
            b_pt = svc_pts[jj]
            if not _is_finite_point(b_pt):
                continue
            try:
                d = float(a_pt.distance(b_pt))
            except Exception:
                d = float("inf")
            if math.isfinite(d) and d < best_d:
                best_d = d
                best_j = jj

        if best_j < 0 or not math.isfinite(best_d) or best_d > float(merge_dist_m) + 1e-9:
            continue

        b_id = str(svc_ids[best_j])

        ca = int(counts.get(a_id, 0))
        cb = int(counts.get(b_id, 0))
        if ca <= 0 or cb <= 0:
            # don't merge poles that aren't actually serving (handled by zero-drop)
            continue
        if (ca + cb) > int(max_cust_per_pole):
            continue

        # decide winner/loser
        if ca > cb:
            win, lose = a_id, b_id
            wpt, lpt = a_pt, svc_pts[best_j]
            wca, lcb = ca, cb
        elif cb > ca:
            win, lose = b_id, a_id
            wpt, lpt = svc_pts[best_j], a_pt
            wca, lcb = cb, ca
        else:
            # tie -> smaller id wins
            if str(a_id) <= str(b_id):
                win, lose = a_id, b_id
                wpt, lpt = a_pt, svc_pts[best_j]
                wca, lcb = ca, cb
            else:
                win, lose = b_id, a_id
                wpt, lpt = svc_pts[best_j], a_pt
                wca, lcb = cb, ca

        # rewrite loser -> winner
        rewrite[lose] = win
        merged += 1

        # update winner point to weighted average (keeps things stable)
        try:
            wx = float(wpt.x) * float(wca)
            wy = float(wpt.y) * float(wca)
            lx = float(lpt.x) * float(lcb)
            ly = float(lpt.y) * float(lcb)
            nxp = (wx + lx) / float(wca + lcb)
            nyp = (wy + ly) / float(wca + lcb)
            new_geom = Point(float(nxp), float(nyp))
            poles2.loc[poles2["pole_id"].astype(str).str.strip() == win, "geometry"] = new_geom
        except Exception:
            pass

        # update counts
        counts[win] = int(ca + cb)

    if not rewrite:
        return poles, net, svc_rows, cust_rows, 0

    U._log(ctx, f"Stage9: merged close SERVICE poles (n_merges={merged}, dist_m={merge_dist_m})")

    # apply rewrite to svc_rows & cust_rows
    svc_rows2: List[Dict[str, Any]] = []
    for r in svc_rows:
        r2 = dict(r)
        pid = str(r2.get("pole_id", "") or "").strip()
        if pid in rewrite:
            r2["pole_id"] = rewrite[pid]
        svc_rows2.append(r2)

    cust_rows2: List[Dict[str, Any]] = []
    for r in cust_rows:
        r2 = dict(r)
        pid = str(r2.get("pole_id", "") or "").strip()
        if pid in rewrite:
            r2["pole_id"] = rewrite[pid]
        cust_rows2.append(r2)

    # drop loser poles from poles2
    losers = set(rewrite.keys())
    poles2 = poles2.loc[~poles2["pole_id"].astype(str).str.strip().isin(losers)].copy()

    # rewrite net edges
    net2 = net
    if net is not None and (not net.empty):
        net2 = net.copy()
        net2["from_id"] = net2["from_id"].astype(str)
        net2["to_id"] = net2["to_id"].astype(str)

        def _rw(x: str) -> str:
            xs = str(x).strip()
            return str(rewrite.get(xs, xs))

        net2["from_id"] = net2["from_id"].apply(_rw)
        net2["to_id"] = net2["to_id"].apply(_rw)

        # remove self-loops introduced by rewrites
        net2 = net2.loc[net2["from_id"].astype(str) != net2["to_id"].astype(str)].copy()

    return poles2, net2, svc_rows2, cust_rows2, int(merged)


# -----------------------------
# Stage 9 core
# -----------------------------

def _final_sanitize_service_outputs(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    thr_lenient_m: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """
    FINAL HARD SANITISER (Fix 3):

    Guarantees:
      1) Exactly ONE svc row per customer (drops extras).
      2) svc_cbl geometry is ALWAYS a straight 2-point LineString (pole->customer).
         This eliminates zigzags/loops/multi-vertex junk in svc output.
      3) Drops impossible/bad svc rows:
         - pole not found
         - bad customer geometry
         - bad pole geometry
         - zero-length service line
         - service length exceeds thr_lenient_m
      4) cust_rows is rewritten to match the final svc_rows exactly.

    Returns:
      (svc_rows_fixed, cust_rows_fixed, n_svc_dropped, n_geom_rebuilt)
    """

    thr_lenient_m = float(thr_lenient_m) if math.isfinite(float(thr_lenient_m)) else float("inf")

    def _canon_cid(x: Any) -> str:
        """Very aggressive customer-id normalisation to catch 'same id' variants."""
        if x is None:
            return ""
        # numeric types
        try:
            if isinstance(x, numbers.Number):
                xf = float(x)
                if math.isfinite(xf):
                    if abs(xf - round(xf)) < 1e-9:
                        return str(int(round(xf))).strip().upper()
                    return str(xf).strip().upper()
        except Exception:
            pass

        s = str(x).strip()
        s = s.replace("\u200b", "").replace("\ufeff", "")  # zero-width + BOM
        s = s.strip()
        # if it's "000123" or "123.0" -> normalise to "123"
        try:
            if re.fullmatch(r"[+-]?\d+(\.0+)?", s):
                return str(int(float(s))).strip().upper()
        except Exception:
            pass
        return s.upper()

    def _pid(x: Any) -> str:
        return str(x or "").strip()

    # --- build pole_id -> Point
    pole_pt: Dict[str, Point] = {}
    if poles is not None and (not poles.empty) and "pole_id" in poles.columns:
        tmp = poles.copy()
        tmp["pole_id"] = tmp["pole_id"].astype(str).str.strip()
        for pid, geom in zip(tmp["pole_id"].tolist(), tmp.geometry.tolist()):
            p = _as_point(geom)
            if _is_finite_point(p):
                pole_pt[str(pid).strip()] = p

    # --- build customer_id -> Point using cust_rows geometry
    cust_pt: Dict[str, Point] = {}
    for cr in cust_rows:
        cid = _canon_cid(cr.get("cust_id"))
        if not cid:
            continue
        p = _as_point(cr.get("geometry"))
        if _is_finite_point(p):
            cust_pt[cid] = p

    # --- group svc rows by canonical customer id
    rows_by_cid: Dict[str, List[Dict[str, Any]]] = {}
    for r in svc_rows:
        cid = _canon_cid(r.get("cust_id"))
        if not cid:
            continue
        rows_by_cid.setdefault(cid, []).append(r)

    # --- pick ONE row per customer (shortest valid by geometry rebuild candidate)
    def _safe_len(v: Any) -> float:
        try:
            x = float(v)
            return x if math.isfinite(x) else float("inf")
        except Exception:
            return float("inf")

    # Build pole -> unique customer set from CURRENT svc_rows
    pole_to_custset: Dict[str, Set[str]] = {}
    for r in svc_rows:
        cid2 = _canon_cid(r.get("cust_id"))
        pid2 = _pid(r.get("pole_id"))
        if cid2 and pid2:
            pole_to_custset.setdefault(pid2, set()).add(cid2)

    chosen_rows: List[Dict[str, Any]] = []
    dropped = 0

    for cid, rows in rows_by_cid.items():
        if len(rows) == 1:
            chosen_rows.append(rows[0])
            continue

        chosen = _choose_best_service_row_for_customer(
            cid=cid,
            rows=rows,
            pole_to_custset=pole_to_custset,
        )
        chosen_rows.append(chosen)
        dropped += (len(rows) - 1)

    same_house_tol_m = float((ctx.get("parameters") or {}).get("same_house_tol_m", 0.25) or 0.25)
    if (not math.isfinite(same_house_tol_m)) or same_house_tol_m <= 0:
        same_house_tol_m = 0.25

    rows_by_house: Dict[str, List[Dict[str, Any]]] = {}
    house_cids_by_key: Dict[str, Set[str]] = {}

    for rr in chosen_rows:
        cid = _canon_cid(rr.get("cust_id"))
        cp = cust_pt.get(cid)

        if cp is None or (not _is_finite_point(cp)):
            hk = f"CID::{cid}"
        else:
            hk = _house_key_from_point(cp, same_house_tol_m)

        rows_by_house.setdefault(hk, []).append(rr)
        house_cids_by_key.setdefault(hk, set()).add(cid)

    chosen_rows_house: List[Dict[str, Any]] = []
    dropped_same_house = 0
    house_winner_cid: Dict[str, str] = {}

    for hk, hrows in rows_by_house.items():
        if len(hrows) == 1:
            chosen_rows_house.append(hrows[0])
            only_cid = _canon_cid(hrows[0].get("cust_id"))
            house_winner_cid[hk] = only_cid
            continue

        chosen_house = _choose_best_service_row_for_house(
            house_rows=hrows,
            pole_to_custset=pole_to_custset,
            house_cids=house_cids_by_key.get(hk, set()),
        )
        chosen_rows_house.append(chosen_house)
        house_winner_cid[hk] = _canon_cid(chosen_house.get("cust_id"))
        dropped_same_house += (len(hrows) - 1)

    chosen_rows = chosen_rows_house
    dropped += dropped_same_house




    # --- rebuild geometry as straight line, validate everything
    svc_fixed: List[Dict[str, Any]] = []
    n_rebuilt = 0
    dropped_bad = 0

    # Track customer status updates we must apply
    bad_reason_by_cid: Dict[str, str] = {}


    # -----------------------------
    # NO-GO ZONES union (used only for strict "no crossing" service lines)
    # -----------------------------
    no_go_u = None
    no_go_mode = str(
        (ctx.get("parameters") or {}).get("no_go_interaction", ctx.get("no_go_interaction", "")) or ""
    ).strip().upper()

    ng_path = str(
        ctx.get("no_go_zones_shp")
        or ctx.get("no_go_shp")
        or ctx.get("exclusion_shp")
        or ""
    ).strip()

    if no_go_mode in {"NO_POLES_NO_CROSS", "NO_CROSS", "STRICT"}:
        if ng_path and os.path.exists(ng_path):
            try:
                ng = gpd.read_file(ng_path)
                # Match poles CRS if available
                try:
                    if poles is not None and poles.crs is not None and (ng.crs is None or ng.crs != poles.crs):
                        ng = ng.to_crs(poles.crs)
                except Exception:
                    pass

                if not ng.empty:
                    no_go_u = ng.unary_union
            except Exception as _ng_e:
                U._log(ctx, f"Stage9: WARNING: could not load no-go zones for strict service-line cross check: {_ng_e}")



    for rr in chosen_rows:
        cid = _canon_cid(rr.get("cust_id"))
        pid = _pid(rr.get("pole_id"))

        if not cid:
            dropped_bad += 1
            continue

        if not pid or pid not in pole_pt:
            dropped_bad += 1
            bad_reason_by_cid[cid] = "BAD_POLE_REF"
            continue

        cp = cust_pt.get(cid)
        if cp is None or (not _is_finite_point(cp)):
            dropped_bad += 1
            bad_reason_by_cid[cid] = "BAD_GEOM"
            continue

        pp = pole_pt.get(pid)
        if pp is None or (not _is_finite_point(pp)):
            dropped_bad += 1
            bad_reason_by_cid[cid] = "BAD_POLE_GEOM"
            continue



        # Build a clean 2-point straight line (kills zigzags/loops).
        # Coincident customer/pole points are valid zero-length services.
        ls = _service_drop_linestring_xy(pp, cp)

        # STRICT NO-GO: service lines may not cross no-go polygons
        if no_go_u is not None:
            try:
                if ls.intersects(no_go_u):
                    dropped_bad += 1
                    bad_reason_by_cid[cid] = "NO_GO_CROSS"
                    continue
            except Exception:
                # if intersection check fails for any weird geometry, don't crash the stage
                pass



        if ls is None:
            dropped_bad += 1
            bad_reason_by_cid[cid] = "GEOM_FAIL"
            continue

        try:
            dist = float(pp.distance(cp))
        except Exception:
            dist = float("inf")

        if not math.isfinite(dist):
            dropped_bad += 1
            bad_reason_by_cid[cid] = "BAD_DISTANCE"
            continue

        if dist > float(thr_lenient_m) + 1e-9:
            dropped_bad += 1
            bad_reason_by_cid[cid] = "TOO_LONG"
            continue

        out = dict(rr)
        out["cust_id"] = cid
        out["pole_id"] = pid
        out["geometry"] = ls
        out["len_m"] = float(dist)
        svc_fixed.append(out)
        n_rebuilt += 1

    # --- rewrite cust_rows to match svc_fixed exactly (and mark bad ones as OUTLIER)
    chosen_map: Dict[str, Tuple[str, float]] = {}
    for r in svc_fixed:
        cid = _canon_cid(r.get("cust_id"))
        pid = _pid(r.get("pole_id"))
        lm = _safe_len(r.get("len_m"))
        if cid and pid and math.isfinite(lm):
            chosen_map[cid] = (pid, float(lm))

    cust_fixed: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for cr in cust_rows:
        cid = _canon_cid(cr.get("cust_id"))
        if not cid:
            cust_fixed.append(cr)
            continue
        if cid in seen:
            continue
        seen.add(cid)
        cp0 = _as_point(cr.get("geometry"))
        hk0 = _house_key_from_point(cp0, same_house_tol_m) if _is_finite_point(cp0) else f"CID::{cid}"
        winner_cid_for_house = house_winner_cid.get(hk0, "")

        if winner_cid_for_house and winner_cid_for_house != cid:
            cr2 = dict(cr)
            cr2["cust_id"] = cid
            cr2["served"] = 0
            cr2["pole_id"] = ""
            cr2["svc_len_m"] = None
            cr2["svc_exc"] = 1
            cr2["status"] = "DUPLICATE_HOUSE"
            cust_fixed.append(cr2)
            continue




        if cid in chosen_map:
            pid, lm = chosen_map[cid]
            cr2 = dict(cr)
            cr2["cust_id"] = cid
            cr2["pole_id"] = pid
            cr2["served"] = 1
            cr2["svc_exc"] = 0
            cr2["status"] = "SERVED"
            cr2["svc_len_m"] = float(lm)
            cust_fixed.append(cr2)
        else:
            # Not served: mark why if we know it
            cr2 = dict(cr)
            cr2["cust_id"] = cid
            cr2["served"] = 0
            cr2["pole_id"] = ""
            cr2["svc_len_m"] = None
            cr2["svc_exc"] = 1

            reason = bad_reason_by_cid.get(cid, "")
            if reason == "BAD_POLE_REF":
                cr2["status"] = "OUTLIER_BAD_POLE"
            elif reason == "BAD_POLE_GEOM":
                cr2["status"] = "OUTLIER_BAD_POLE_GEOM"
            elif reason == "BAD_GEOM":
                cr2["status"] = "BAD_GEOM"
            elif reason == "ZERO_LEN":
                cr2["status"] = "OUTLIER_ZERO_LEN"
            elif reason == "TOO_LONG":
                cr2["status"] = "OUTLIER_TOO_LONG"
            elif reason == "GEOM_FAIL":
                cr2["status"] = "GEOM_FAIL"
            else:
                # keep whatever it was, unless it was incorrectly SERVED
                st0 = str(cr2.get("status", "") or "").strip().upper()
                if st0 == "SERVED":
                    cr2["status"] = "OUTLIER"
            cust_fixed.append(cr2)

    if dropped or dropped_bad:
        U._log(
            ctx,
            f"Stage9 FIX3: svc dedupe dropped={dropped}, invalid_dropped={dropped_bad}, rebuilt={n_rebuilt}, same_house_tol_m={same_house_tol_m}"
        )
    return svc_fixed, cust_fixed, int(dropped + dropped_bad), int(n_rebuilt)


def _resolve_effective_bend_threshold(
    ctx: Dict[str, Any],
    params: Dict[str, Any],
) -> float:
    """
    Final bend policy for Stage9 topology cleanup.
    Use the stricter of min_angle_deg and pole_bend_d so later edits cannot
    silently relax bend quality below the user intent.
    """
    try:
        min_angle = float(params.get("min_angle_deg", ctx.get("min_angle_deg", 0.0) or 0.0) or 0.0)
    except Exception:
        min_angle = 0.0
    try:
        pole_bend = float(params.get("pole_bend_d", ctx.get("pole_bend_d", 0.0) or 0.0) or 0.0)
    except Exception:
        pole_bend = 0.0
    min_angle = max(0.0, min(180.0, min_angle))
    pole_bend = max(0.0, min(180.0, pole_bend))
    if min_angle > 0.0 and pole_bend > 0.0 and abs(min_angle - pole_bend) > 0.5:
        U._log(
            ctx,
            "Stage9: bend-rule mismatch detected: "
            f"min_angle_deg={min_angle:.1f}, pole_bend_d={pole_bend:.1f}. "
            "Applying stricter final threshold."
        )
    eff = max(min_angle, pole_bend)
    ctx["stage9_effective_bend_deg"] = float(eff)
    return float(eff)


def _collapse_sharp_degree2_kinks(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    *,
    min_bend_deg: float,
    min_gain_m: float,
    root_ids: Set[str],
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], int]:
    """
    Collapse degree-2 sharp kinks into a single straighter edge when safe.
    Protected poles (roots + service-assigned poles) are never removed.
    """
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, 0
    if not math.isfinite(float(min_bend_deg)) or float(min_bend_deg) <= 0.0:
        return poles, net, 0

    net2 = _normalize_net_endpoints(net.copy()).reset_index(drop=True)
    poles2 = poles.copy()
    if "pole_id" not in poles2.columns:
        return poles, net, 0
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()

    pole_pt: Dict[str, Point] = {}
    for _, rr in poles2.iterrows():
        pid = str(rr.get("pole_id", "") or "").strip()
        pt = _as_point(rr.geometry)
        if pid and _is_finite_point(pt):
            pole_pt[pid] = pt

    adj: Dict[str, List[Tuple[str, int, float]]] = {}
    pair_to_idx: Dict[Tuple[str, str], List[int]] = {}
    for i, rr in net2.iterrows():
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if not a or not b or a == b:
            continue
        g = rr.geometry
        try:
            L = float(getattr(g, "length", 0.0) or 0.0)
        except Exception:
            L = 0.0
        if not math.isfinite(L) or L <= 0.0:
            continue
        adj.setdefault(a, []).append((b, int(i), float(L)))
        adj.setdefault(b, []).append((a, int(i), float(L)))
        key = tuple(sorted([a, b]))
        pair_to_idx.setdefault(key, []).append(int(i))

    protected: Set[str] = set([str(x).strip() for x in root_ids if str(x).strip()])
    protected |= set([str(r.get("pole_id", "") or "").strip() for r in svc_rows if str(r.get("pole_id", "") or "").strip()])

    remove_edge_idx: Set[int] = set()
    add_rows: List[Dict[str, Any]] = []
    drop_poles: Set[str] = set()
    changed = 0
    gain_req = max(0.0, float(min_gain_m))

    for pid, nbrs in sorted(adj.items(), key=lambda kv: kv[0]):
        if pid in protected:
            continue
        if len(nbrs) != 2:
            continue
        if pid not in pole_pt:
            continue
        (n1, e1, l1), (n2, e2, l2) = nbrs[0], nbrs[1]
        if e1 in remove_edge_idx or e2 in remove_edge_idx:
            continue
        if n1 == n2:
            continue
        if n1 not in pole_pt or n2 not in pole_pt:
            continue
        if tuple(sorted([n1, n2])) in pair_to_idx:
            continue

        p0 = pole_pt[pid]
        p1 = pole_pt[n1]
        p2 = pole_pt[n2]
        v1 = (float(p1.x - p0.x), float(p1.y - p0.y))
        v2 = (float(p2.x - p0.x), float(p2.y - p0.y))
        nrm1 = math.hypot(v1[0], v1[1])
        nrm2 = math.hypot(v2[0], v2[1])
        if nrm1 <= 0.0 or nrm2 <= 0.0:
            continue
        cosv = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (nrm1 * nrm2)))
        ang = float(math.degrees(math.acos(cosv)))
        if ang >= float(min_bend_deg):
            continue

        seg = _safe_linestring_xy(p1, p2)
        if seg is None:
            continue
        new_len = float(seg.length)
        old_len = float(l1 + l2)
        gain = float(old_len - new_len)
        if gain <= gain_req:
            continue

        rr = net2.iloc[int(e1)].to_dict()
        rr["from_id"] = str(n1)
        rr["to_id"] = str(n2)
        rr["geometry"] = seg
        if "len_m" in rr:
            rr["len_m"] = float(new_len)
        if "ln_id" in rr and rr.get("ln_id") not in (None, ""):
            rr["ln_id"] = f"{rr['ln_id']}_KINK"

        remove_edge_idx.add(int(e1))
        remove_edge_idx.add(int(e2))
        add_rows.append(rr)
        drop_poles.add(str(pid))
        changed += 1

    if changed <= 0:
        return poles2, net2, 0

    net3 = net2.loc[~net2.index.isin(remove_edge_idx)].copy()
    if add_rows:
        net_add = gpd.GeoDataFrame(add_rows, geometry="geometry", crs=net3.crs)
        net3 = gpd.GeoDataFrame(
            list(net3.to_dict("records")) + list(net_add.to_dict("records")),
            geometry="geometry",
            crs=net3.crs,
        )

    poles3 = poles2.loc[~poles2["pole_id"].astype(str).isin(drop_poles)].copy()
    U._log(
        ctx,
        f"Stage9: collapsed sharp degree-2 kinks (threshold={float(min_bend_deg):.1f}deg, changed={changed})."
    )
    return poles3, net3, int(changed)


def _collapse_short_served_leaf_edges(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    max_leaf_len_m: float,
    max_cust_per_pole: int,
    thr_lenient_m: float,
    root_ids: Set[str],
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """
    Collapse short served leaves by reassigning their customers to the parent pole
    only when capacity + service-length constraints still pass.
    """
    stats = {"leaf_edges_collapsed": 0, "leaf_poles_removed": 0, "customers_reassigned": 0}
    if poles is None or poles.empty or net is None or net.empty:
        return poles, net, svc_rows, cust_rows, stats
    if max_leaf_len_m <= 0.0:
        return poles, net, svc_rows, cust_rows, stats

    poles2 = poles.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    net2 = _normalize_net_endpoints(net.copy()).reset_index(drop=True)

    pole_pt: Dict[str, Point] = {}
    for _, rr in poles2.iterrows():
        pid = str(rr.get("pole_id", "") or "").strip()
        pt = _as_point(rr.geometry)
        if pid and _is_finite_point(pt):
            pole_pt[pid] = pt

    adj: Dict[str, List[Tuple[str, int, float]]] = {}
    for i, rr in net2.iterrows():
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if not a or not b or a == b:
            continue
        try:
            L = float(getattr(rr.geometry, "length", 0.0) or 0.0)
        except Exception:
            L = 0.0
        if not math.isfinite(L) or L <= 0.0:
            continue
        adj.setdefault(a, []).append((b, int(i), float(L)))
        adj.setdefault(b, []).append((a, int(i), float(L)))

    # customer point by id
    cust_pt: Dict[str, Point] = {}
    for cr in cust_rows:
        cid = str(cr.get("cust_id", "") or "").strip()
        if not cid:
            continue
        p = _as_point(cr.get("geometry"))
        if _is_finite_point(p):
            cust_pt[cid] = p

    # assignment and load
    pole_to_cids: Dict[str, List[str]] = {}
    for r in svc_rows:
        cid = str(r.get("cust_id", "") or "").strip()
        pid = str(r.get("pole_id", "") or "").strip()
        if cid and pid:
            pole_to_cids.setdefault(pid, []).append(cid)
    load = {pid: int(len(cids)) for pid, cids in pole_to_cids.items()}

    remove_edges: Set[int] = set()
    drop_poles: Set[str] = set()

    # Deterministic leaf order: shortest first.
    leaf_candidates: List[Tuple[float, str, str, int]] = []
    for pid, nbrs in adj.items():
        if len(nbrs) != 1:
            continue
        if pid in root_ids:
            continue
        nb, eidx, elen = nbrs[0]
        if float(elen) <= float(max_leaf_len_m) + 1e-9:
            leaf_candidates.append((float(elen), str(pid), str(nb), int(eidx)))
    leaf_candidates.sort(key=lambda t: (t[0], t[1], t[2]))

    for elen, leaf, hub, eidx in leaf_candidates:
        if eidx in remove_edges:
            continue
        if leaf in root_ids:
            continue
        if leaf not in pole_pt or hub not in pole_pt:
            continue
        leaf_cids = list(pole_to_cids.get(leaf, []))
        if not leaf_cids:
            continue
        if int(load.get(hub, 0)) + len(leaf_cids) > int(max_cust_per_pole):
            continue

        hub_pt = pole_pt[hub]
        feasible = True
        for cid in leaf_cids:
            cp = cust_pt.get(cid)
            if cp is None:
                feasible = False
                break
            try:
                d = float(hub_pt.distance(cp))
            except Exception:
                feasible = False
                break
            if (not math.isfinite(d)) or d > float(thr_lenient_m) + 1e-9:
                feasible = False
                break
        if not feasible:
            continue

        # Reassign all leaf customers to hub.
        for sr in svc_rows:
            cid = str(sr.get("cust_id", "") or "").strip()
            pid = str(sr.get("pole_id", "") or "").strip()
            if pid != leaf or cid not in leaf_cids:
                continue
            cp = cust_pt.get(cid)
            if cp is None:
                continue
            sr["pole_id"] = str(hub)
            try:
                sr["len_m"] = float(hub_pt.distance(cp))
            except Exception:
                pass
            ls = _safe_linestring_xy(hub_pt, cp)
            if ls is not None:
                sr["geometry"] = ls

        for cr in cust_rows:
            cid = str(cr.get("cust_id", "") or "").strip()
            pid = str(cr.get("pole_id", "") or "").strip()
            if pid != leaf or cid not in leaf_cids:
                continue
            cr["pole_id"] = str(hub)
            cr["served"] = 1
            cr["status"] = "SERVED"
            cr["svc_exc"] = 0
            cp = cust_pt.get(cid)
            if cp is not None:
                try:
                    cr["svc_len_m"] = float(hub_pt.distance(cp))
                except Exception:
                    pass

        load[hub] = int(load.get(hub, 0)) + len(leaf_cids)
        load[leaf] = 0
        pole_to_cids[hub] = pole_to_cids.get(hub, []) + leaf_cids
        pole_to_cids[leaf] = []
        remove_edges.add(int(eidx))
        drop_poles.add(str(leaf))
        stats["leaf_edges_collapsed"] += 1
        stats["customers_reassigned"] += int(len(leaf_cids))

    if remove_edges:
        net2 = net2.loc[~net2.index.isin(remove_edges)].copy()
    if drop_poles:
        poles2 = poles2.loc[~poles2["pole_id"].astype(str).isin(drop_poles)].copy()
        stats["leaf_poles_removed"] = int(len(drop_poles))

    if int(stats["leaf_edges_collapsed"]) > 0:
        U._log(
            ctx,
            "Stage9: collapsed short served leaves "
            f"(edges={stats['leaf_edges_collapsed']}, poles={stats['leaf_poles_removed']}, "
            f"customers_reassigned={stats['customers_reassigned']}, max_len_m={float(max_leaf_len_m):.2f})."
        )
    return poles2, net2, svc_rows, cust_rows, stats


def _enforce_pole_capacity_limits(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    max_cust_per_pole: int,
    thr_lenient_m: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int, List[str]]:
    """
    Final hard capacity reconciliation:
      - reassign overflow customers where possible
      - if no compliant alternative exists, demote to OUTLIER
    """
    cap = max(1, int(max_cust_per_pole))
    if poles is None or poles.empty or not svc_rows:
        return svc_rows, cust_rows, 0, 0, []

    pole_pt: Dict[str, Point] = {}
    if "pole_id" in poles.columns:
        for _, rr in poles.iterrows():
            pid = str(rr.get("pole_id", "") or "").strip()
            pt = _as_point(rr.geometry)
            if pid and _is_finite_point(pt):
                pole_pt[pid] = pt
    if not pole_pt:
        return svc_rows, cust_rows, 0, 0, []

    # Keep one service record per customer id in working map.
    by_cid: Dict[str, Dict[str, Any]] = {}
    for r in svc_rows:
        cid = str(r.get("cust_id", "") or "").strip()
        if not cid:
            continue
        if cid not in by_cid:
            by_cid[cid] = dict(r)
        else:
            try:
                cur = float(by_cid[cid].get("len_m", float("inf")) or float("inf"))
            except Exception:
                cur = float("inf")
            try:
                nxt = float(r.get("len_m", float("inf")) or float("inf"))
            except Exception:
                nxt = float("inf")
            if nxt < cur:
                by_cid[cid] = dict(r)

    cust_pt: Dict[str, Point] = {}
    cust_priority: Dict[str, float] = {}
    for cr in cust_rows:
        cid = str(cr.get("cust_id", "") or "").strip()
        if not cid:
            continue
        cp = _as_point(cr.get("geometry"))
        if _is_finite_point(cp):
            cust_pt[cid] = cp
        cust_priority[cid] = _customer_priority_weight_from_row(cr)

    load: Dict[str, int] = {}
    for cid, r in by_cid.items():
        pid = str(r.get("pole_id", "") or "").strip()
        if pid:
            load[pid] = int(load.get(pid, 0)) + 1

    moved = 0
    dropped: Set[str] = set()
    guard = 0
    max_guard = max(1000, len(by_cid) * 10)

    while guard < max_guard:
        guard += 1
        overloaded = sorted([(pid, int(cnt - cap)) for pid, cnt in load.items() if int(cnt) > cap], key=lambda t: (-t[1], t[0]))
        if not overloaded:
            break
        opid, overflow = overloaded[0]
        op_pt = pole_pt.get(opid)
        if op_pt is None:
            load[opid] = cap
            continue

        cands = [cid for cid, rr in by_cid.items() if str(rr.get("pole_id", "") or "").strip() == opid]
        cands.sort(
            key=lambda cid: (
                float(cust_priority.get(cid, CV.DEFAULT_WEIGHT)),
                -float(by_cid[cid].get("len_m", 0.0) or 0.0),
                str(cid),
            )
        )

        changed_here = False
        for cid in cands:
            if overflow <= 0:
                break
            cp = cust_pt.get(cid)
            if cp is None:
                continue

            best_pid = ""
            best_dist = float("inf")
            for pid, p in pole_pt.items():
                if pid == opid:
                    continue
                if int(load.get(pid, 0)) >= cap:
                    continue
                try:
                    d = float(p.distance(cp))
                except Exception:
                    continue
                if (not math.isfinite(d)) or d > float(thr_lenient_m) + 1e-9:
                    continue
                if d < best_dist:
                    best_dist = d
                    best_pid = pid

            if best_pid:
                sr = by_cid[cid]
                sr["pole_id"] = str(best_pid)
                sr["len_m"] = float(best_dist)
                ls = _safe_linestring_xy(pole_pt[best_pid], cp)
                if ls is not None:
                    sr["geometry"] = ls
                by_cid[cid] = sr
                load[opid] = int(load.get(opid, 0)) - 1
                load[best_pid] = int(load.get(best_pid, 0)) + 1
                overflow -= 1
                moved += 1
                changed_here = True
                continue

            # No compliant alternative: demote from served set.
            dropped.add(cid)
            by_cid.pop(cid, None)
            load[opid] = int(load.get(opid, 0)) - 1
            overflow -= 1
            changed_here = True

        if not changed_here:
            break

    svc_out = sorted(list(by_cid.values()), key=lambda rr: str(rr.get("cust_id", "") or ""))

    if dropped or moved:
        for cr in cust_rows:
            cid = str(cr.get("cust_id", "") or "").strip()
            if not cid:
                continue
            if cid in dropped:
                cr["served"] = 0
                cr["svc_exc"] = 1
                cr["status"] = "OUTLIER"
                cr["pole_id"] = ""
                cr["svc_len_m"] = None
            elif cid in by_cid:
                sr = by_cid[cid]
                cr["served"] = 1
                cr["svc_exc"] = 0
                cr["status"] = "SERVED"
                cr["pole_id"] = str(sr.get("pole_id", "") or "")
                cr["svc_len_m"] = sr.get("len_m")

    # Final guardrail metric.
    max_after = 0
    for rr in svc_out:
        pid = str(rr.get("pole_id", "") or "").strip()
        if not pid:
            continue
        max_after = max(max_after, int(sum(1 for x in svc_out if str(x.get("pole_id", "") or "").strip() == pid)))

    if moved or dropped:
        U._log(
            ctx,
            "Stage9: final capacity reconciliation "
            f"(cap={cap}, moved={moved}, dropped={len(dropped)}, max_after={max_after})."
        )
    return svc_out, cust_rows, int(moved), int(len(dropped)), sorted(list(dropped))


def _rescue_outliers_to_reachable_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    max_cust_per_pole: int,
    thr_lenient_m: float,
    eligible_status_prefixes: Tuple[str, ...] = ("OUTLIER",),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, List[str]]:
    """
    Late guardrail: before declaring final OUTLIERs, attach any remaining
    unserved customer to an already connected in-range pole with spare capacity.
    """
    if poles is None or poles.empty or net is None or net.empty or not cust_rows:
        return svc_rows, cust_rows, 0, []

    cap = max(1, int(max_cust_per_pole))
    try:
        thr = float(thr_lenient_m)
    except Exception:
        thr = 0.0
    if (not math.isfinite(thr)) or thr <= 0.0:
        return svc_rows, cust_rows, 0, []

    prefixes = tuple(
        str(x or "").strip().upper()
        for x in (eligible_status_prefixes or tuple())
        if str(x or "").strip()
    )
    if not prefixes:
        prefixes = ("OUTLIER",)

    pole_pt, _net2, main_set, main_mode = _build_rooted_main_component_from_layers(
        poles,
        net,
        _get_root_pole_ids_for_service_validation(ctx),
    )
    if not pole_pt or not main_set:
        return svc_rows, cust_rows, 0, []

    load: Dict[str, int] = {}
    served_cids: Set[str] = set()
    for sr in svc_rows:
        cid = str(sr.get("cust_id", "") or "").strip()
        pid = str(sr.get("pole_id", "") or "").strip()
        if cid:
            served_cids.add(cid)
        if pid:
            load[pid] = int(load.get(pid, 0)) + 1

    rescued = 0
    rescued_cids: List[str] = []
    svc_out = list(svc_rows)
    cust_out: List[Dict[str, Any]] = []

    for cr in cust_rows:
        row = dict(cr)
        cid = str(row.get("cust_id", "") or "").strip()
        if not cid or cid in served_cids:
            cust_out.append(row)
            continue
        try:
            is_served = int(row.get("served", 0) or 0) == 1
        except Exception:
            is_served = False
        status = str(row.get("status", "") or "").strip().upper()
        if is_served or (not any(status.startswith(prefix) for prefix in prefixes)):
            cust_out.append(row)
            continue

        cp = _as_point(row.get("geometry"))
        if not _is_finite_point(cp):
            cust_out.append(row)
            continue

        best_pid = ""
        best_dist = float("inf")
        for pid in sorted(main_set):
            pp = pole_pt.get(str(pid))
            if pp is None or not _is_finite_point(pp):
                continue
            if int(load.get(str(pid), 0)) >= cap:
                continue
            try:
                dist = float(pp.distance(cp))
            except Exception:
                continue
            if (not math.isfinite(dist)) or dist > thr + 1e-9:
                continue
            if (dist, str(pid)) < (best_dist, best_pid or str(pid)):
                best_pid = str(pid)
                best_dist = float(dist)

        if not best_pid:
            cust_out.append(row)
            continue

        ls = _service_drop_linestring_xy(pole_pt[best_pid], cp)
        if ls is None:
            cust_out.append(row)
            continue

        svc_out.append({"cust_id": cid, "pole_id": best_pid, "len_m": float(best_dist), "geometry": ls})
        row["pole_id"] = best_pid
        row["served"] = 1
        row["svc_len_m"] = float(best_dist)
        row["svc_exc"] = 0
        row["status"] = "SERVED"
        cust_out.append(row)
        load[best_pid] = int(load.get(best_pid, 0)) + 1
        served_cids.add(cid)
        rescued += 1
        rescued_cids.append(cid)

    if rescued > 0:
        U._log(
            ctx,
            "Stage9: rescued unserved customer(s) to reachable in-range existing poles "
            f"(rescued={rescued}, statuses={','.join(prefixes)}, main_component_mode={main_mode}, thr_m={thr:.2f}).",
        )
    return svc_out, cust_out, int(rescued), sorted(rescued_cids)


def _rescue_near_line_customers_with_inline_taps(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    epsg: int,
    thr_lenient_m: float,
    max_cust_per_pole: int,
    service_pole_policy: str,
    eligible_status_prefixes: Tuple[str, ...] = ("OUTLIER", "NO_PATH"),
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], int, List[str]]:
    """
    Rescue customers that are close to a live trunk/feeder span but not close
    enough to an existing pole.

    Normal Stage 9 assignment is pole-based. This pass fills the span-level
    blind spot by creating/reusing an inline tap pole on the rooted mainline,
    then drawing the service drop from that tap to the customer.
    """
    if poles is None or poles.empty or net is None or net.empty or not cust_rows:
        return poles, net, svc_rows, cust_rows, 0, []
    if str(service_pole_policy or "").strip().lower() == "forbidden":
        return poles, net, svc_rows, cust_rows, 0, []

    try:
        thr = float(thr_lenient_m)
    except Exception:
        thr = 0.0
    if (not math.isfinite(thr)) or thr <= 0.0:
        return poles, net, svc_rows, cust_rows, 0, []

    cap = max(1, int(max_cust_per_pole))
    params = ctx.get("parameters") or {}
    try:
        snap_eps_m = float(params.get("junction_snap_eps_m", ctx.get("junction_snap_eps_m", 0.75) or 0.75) or 0.75)
    except Exception:
        snap_eps_m = 0.75
    try:
        min_edge_len_m = float(params.get("min_edge_len_m", ctx.get("min_edge_len_m", 0.5) or 0.5) or 0.5)
    except Exception:
        min_edge_len_m = 0.5
    if (not math.isfinite(snap_eps_m)) or snap_eps_m < 0:
        snap_eps_m = 0.75
    if (not math.isfinite(min_edge_len_m)) or min_edge_len_m < 0:
        min_edge_len_m = 0.5

    prefixes = tuple(
        str(x or "").strip().upper()
        for x in (eligible_status_prefixes or tuple())
        if str(x or "").strip()
    )
    if not prefixes:
        prefixes = ("OUTLIER",)

    pole_pt, net2, main_set, main_mode = _build_rooted_main_component_from_layers(
        poles,
        net,
        _get_root_pole_ids_for_service_validation(ctx),
    )
    if net2 is None or net2.empty or not pole_pt or not main_set:
        return poles, net, svc_rows, cust_rows, 0, []

    no_go_union = _load_no_go_union(ctx, params, int(epsg))
    existing_service_lines = [
        geom
        for geom in [row.get("geometry") for row in svc_rows]
        if isinstance(geom, LineString) and (not geom.is_empty)
    ]

    poles_out = poles.copy()
    net_out = net2.copy()
    svc_out = list(svc_rows)
    cust_out: List[Dict[str, Any]] = []
    existing_ids: Set[str] = (
        set(poles_out["pole_id"].astype(str).str.strip().tolist())
        if "pole_id" in poles_out.columns
        else set()
    )

    load: Dict[str, int] = {}
    served_cids: Set[str] = set()
    for sr in svc_out:
        cid = str(sr.get("cust_id", "") or "").strip()
        pid = str(sr.get("pole_id", "") or "").strip()
        if cid:
            served_cids.add(cid)
        if pid:
            load[pid] = int(load.get(pid, 0)) + 1

    def _collect_mainline_edges() -> Tuple[gpd.GeoDataFrame, List[Tuple[int, str, str, str, LineString, Dict[str, Any]]], List[LineString]]:
        net_norm = _normalize_net_endpoints(net_out.copy(), set(pole_pt.keys())).reset_index(drop=True)
        edges: List[Tuple[int, str, str, str, LineString, Dict[str, Any]]] = []
        geoms: List[LineString] = []
        for idx, rr in net_norm.iterrows():
            rec = rr.to_dict()
            lk = _network_line_kind(rec)
            if lk not in {"TRUNK", "FEEDER"}:
                continue
            a = str(rec.get("from_id", "") or "").strip()
            b = str(rec.get("to_id", "") or "").strip()
            if not a or not b or a == b:
                continue
            if a not in main_set or b not in main_set:
                continue
            if a not in pole_pt or b not in pole_pt:
                continue
            geom = rec.get("geometry")
            if not isinstance(geom, LineString) or geom.is_empty:
                continue
            geoms.append(geom)
            edges.append((int(idx), lk, a, b, geom, rec))
        return net_norm, edges, geoms

    def _nearest_existing_tap(q: Point, a: str, b: str) -> Tuple[str, Optional[Point]]:
        candidates = [a, b]
        best_id = ""
        best_pt = None
        best_d = float("inf")
        for pid in candidates:
            pp = pole_pt.get(str(pid))
            if pp is None or not _is_finite_point(pp):
                continue
            try:
                d = float(q.distance(pp))
            except Exception:
                continue
            if d < best_d:
                best_id = str(pid)
                best_pt = pp
                best_d = float(d)
        if best_id and math.isfinite(best_d) and best_d <= float(snap_eps_m) + 1e-9:
            return best_id, best_pt

        for pid, pp in pole_pt.items():
            if pp is None or not _is_finite_point(pp):
                continue
            try:
                d = float(q.distance(pp))
            except Exception:
                continue
            if d < best_d:
                best_id = str(pid)
                best_pt = pp
                best_d = float(d)
        if best_id and math.isfinite(best_d) and best_d <= float(snap_eps_m) + 1e-9:
            return best_id, best_pt
        return "", None

    rescued = 0
    rescued_cids: List[str] = []

    for row0 in cust_rows:
        row = dict(row0)
        cid = str(row.get("cust_id", "") or "").strip()
        if not cid:
            cust_out.append(row)
            continue
        if cid in served_cids:
            cust_out.append(row)
            continue
        try:
            is_served = int(row.get("served", 0) or 0) == 1
        except Exception:
            is_served = False
        status = str(row.get("status", "") or "").strip().upper()
        if is_served or (not any(status.startswith(prefix) for prefix in prefixes)):
            cust_out.append(row)
            continue

        cp = _as_point(row.get("geometry"))
        if not _is_finite_point(cp):
            cust_out.append(row)
            continue

        net_current, edges, existing_network_lines = _collect_mainline_edges()
        if not edges:
            cust_out.append(row)
            continue

        best: Optional[Tuple[float, int, float, str, Dict[str, Any]]] = None
        for idx, lk, a_id, b_id, geom, rec in edges:
            try:
                q0 = geom.interpolate(geom.project(cp))
                q = Point(float(q0.x), float(q0.y))
                line_dist = float(q.distance(cp))
            except Exception:
                continue
            if (not math.isfinite(line_dist)) or line_dist > thr + 1e-9:
                continue

            anchor_id, anchor_pt = _nearest_existing_tap(q, a_id, b_id)
            tap_id = ""
            tap_pt = q
            mode = "split"
            if anchor_id and anchor_pt is not None and _is_finite_point(anchor_pt):
                tap_id = str(anchor_id)
                tap_pt = anchor_pt
                mode = "reuse"
                if int(load.get(tap_id, 0)) >= cap:
                    continue
            else:
                pa = pole_pt.get(a_id)
                pb = pole_pt.get(b_id)
                if pa is None or pb is None or (not _is_finite_point(pa)) or (not _is_finite_point(pb)):
                    continue
                g1 = _safe_linestring_xy(pa, q)
                g2 = _safe_linestring_xy(q, pb)
                if g1 is None or g2 is None:
                    continue
                try:
                    if (
                        float(g1.length or 0.0) <= float(min_edge_len_m) + 1e-9
                        or float(g2.length or 0.0) <= float(min_edge_len_m) + 1e-9
                    ):
                        # A split would make a micro-edge. Reuse the nearer
                        # endpoint if capacity and service length allow it.
                        endpoint_options = []
                        for pid, pp in ((a_id, pa), (b_id, pb)):
                            if int(load.get(str(pid), 0)) >= cap:
                                continue
                            try:
                                endpoint_options.append((float(pp.distance(cp)), str(pid), pp))
                            except Exception:
                                pass
                        if not endpoint_options:
                            continue
                        endpoint_options.sort(key=lambda t: (t[0], t[1]))
                        _, tap_id, tap_pt = endpoint_options[0]
                        mode = "reuse"
                except Exception:
                    continue

            svc_geom = _service_drop_linestring_xy(tap_pt, cp)
            if svc_geom is None:
                continue
            try:
                drop_len = float(tap_pt.distance(cp))
            except Exception:
                drop_len = float("inf")
            if (not math.isfinite(drop_len)) or drop_len > thr + 1e-9:
                continue
            if drop_len > 1e-9 and _service_line_conflicts_existing_geometry(
                svc_geom,
                existing_service_lines=existing_service_lines,
                existing_network_lines=existing_network_lines,
                no_go_union=no_go_union,
            ):
                continue

            kind_rank = 0 if str(lk).upper() == "FEEDER" else 1
            cand = (
                float(drop_len),
                int(kind_rank),
                float(line_dist),
                str(tap_id or ""),
                {
                    "mode": mode,
                    "idx": int(idx),
                    "kind": str(lk).upper(),
                    "a_id": str(a_id),
                    "b_id": str(b_id),
                    "tap_id": str(tap_id),
                    "tap_pt": tap_pt,
                    "q": q,
                    "row": dict(rec),
                    "svc_geom": svc_geom,
                    "drop_len": float(drop_len),
                    "net_current": net_current,
                },
            )
            if best is None or cand[:4] < best[:4]:
                best = cand

        if best is None:
            cust_out.append(row)
            continue

        choice = best[4]
        tap_id = str(choice.get("tap_id", "") or "").strip()
        tap_pt = choice.get("tap_pt")
        if choice.get("mode") == "split":
            q = choice.get("q")
            if not _is_finite_point(q):
                cust_out.append(row)
                continue
            tap_id = _stable_new_pole_id(existing_ids, base="J")
            lk = str(choice.get("kind", "FEEDER") or "FEEDER").upper()
            new_role = "TRUNK" if lk == "TRUNK" else "FEEDER"
            new_pole = {c: None for c in poles_out.columns}
            new_pole["pole_id"] = str(tap_id)
            new_pole["geometry"] = Point(float(q.x), float(q.y))
            if "ptype" in new_pole:
                new_pole["ptype"] = "int"
            if "ptype_eng" in new_pole:
                new_pole["ptype_eng"] = "int"
            if "is_feeder" in new_pole:
                new_pole["is_feeder"] = 0 if new_role == "TRUNK" else 1
            if "pole_role" in new_pole:
                new_pole["pole_role"] = str(new_role)
            if "src_cust" in new_pole:
                new_pole["src_cust"] = str(cid)[:20]
            new_pole["tap_reason"] = "near_line_inline_tap"
            new_pole = _default_new_pole_record(new_pole)
            poles_out = pd.concat(
                [poles_out, gpd.GeoDataFrame([new_pole], geometry="geometry", crs=poles_out.crs)],
                ignore_index=True,
            )
            pole_pt[str(tap_id)] = Point(float(q.x), float(q.y))
            main_set.add(str(tap_id))

            net_current = choice.get("net_current")
            if not isinstance(net_current, gpd.GeoDataFrame):
                net_current = _normalize_net_endpoints(net_out.copy(), set(pole_pt.keys())).reset_index(drop=True)
            hit_idx = int(choice.get("idx", -1))
            hit_row = dict(choice.get("row") or {})
            a_id = str(choice.get("a_id", "") or "").strip()
            b_id = str(choice.get("b_id", "") or "").strip()
            pa = pole_pt.get(a_id)
            pb = pole_pt.get(b_id)
            if pa is None or pb is None or not _is_finite_point(pa) or not _is_finite_point(pb):
                cust_out.append(row)
                continue
            g1 = _safe_linestring_xy(pa, pole_pt[str(tap_id)])
            g2 = _safe_linestring_xy(pole_pt[str(tap_id)], pb)
            if g1 is None or g2 is None:
                cust_out.append(row)
                continue

            keep = net_current.loc[net_current.index != hit_idx].copy()
            r1 = dict(hit_row)
            r1["from_id"] = a_id
            r1["to_id"] = str(tap_id)
            r1["geometry"] = g1
            r1["len_m"] = float(g1.length or 0.0)
            r2 = dict(hit_row)
            r2["from_id"] = str(tap_id)
            r2["to_id"] = b_id
            r2["geometry"] = g2
            r2["len_m"] = float(g2.length or 0.0)
            add = gpd.GeoDataFrame([r1, r2], geometry="geometry", crs=net_current.crs if net_current.crs is not None else f"EPSG:{epsg}")
            net_out = gpd.GeoDataFrame(
                list(keep.to_dict("records")) + list(add.to_dict("records")),
                geometry="geometry",
                crs=net_current.crs if net_current.crs is not None else f"EPSG:{epsg}",
            )
            net_out = _normalize_net_endpoints(net_out, set(pole_pt.keys()))
            tap_pt = pole_pt[str(tap_id)]

        if not tap_id or tap_pt is None or not _is_finite_point(tap_pt):
            cust_out.append(row)
            continue

        svc_geom = _service_drop_linestring_xy(tap_pt, cp)
        if svc_geom is None:
            cust_out.append(row)
            continue
        try:
            drop_len = float(tap_pt.distance(cp))
        except Exception:
            drop_len = float(best[4].get("drop_len", 0.0) or 0.0)

        svc_out.append({"cust_id": cid, "pole_id": str(tap_id), "len_m": float(drop_len), "geometry": svc_geom})
        existing_service_lines.append(svc_geom)
        row["pole_id"] = str(tap_id)
        row["served"] = 1
        row["svc_len_m"] = float(drop_len)
        row["svc_exc"] = 0
        row["status"] = "SERVED"
        cust_out.append(row)
        load[str(tap_id)] = int(load.get(str(tap_id), 0)) + 1
        served_cids.add(cid)
        rescued += 1
        rescued_cids.append(cid)

    if rescued > 0:
        U._log(
            ctx,
            "Stage9: rescued near-line customer(s) with inline mainline tap poles "
            f"(rescued={rescued}, main_component_mode={main_mode}, thr_m={thr:.2f}).",
        )
    return poles_out, net_out, svc_out, cust_out, int(rescued), sorted(rescued_cids)


def _service_line_conflicts_existing_geometry(
    line: LineString,
    *,
    existing_service_lines: List[LineString],
    existing_network_lines: List[LineString],
    no_go_union: Any,
) -> bool:
    if line is None or line.is_empty:
        return True
    try:
        if no_go_union is not None and line.intersects(no_go_union):
            return True
    except Exception:
        pass

    for other in existing_service_lines:
        if other is None or other.is_empty:
            continue
        try:
            if line.crosses(other) or line.overlaps(other):
                return True
            if line.intersects(other) and not line.touches(other):
                return True
        except Exception:
            continue

    for other in existing_network_lines:
        if other is None or other.is_empty:
            continue
        try:
            if line.crosses(other) or line.overlaps(other):
                return True
            if line.intersects(other) and not line.touches(other):
                return True
        except Exception:
            continue
    return False


def _rescue_near_line_customers_with_service_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: Optional[gpd.GeoDataFrame],
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    *,
    epsg: int,
    thr_lenient_m: float,
    service_pole_policy: str,
) -> Tuple[gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], List[Dict[str, Any]], List[Dict[str, Any]], int, List[str]]:
    """
    Density-spine only: when a customer sits just outside pole reach but close to a
    rooted feeder line, add one tightly-controlled service pole and branch.
    """
    if poles is None or poles.empty or net is None or net.empty or not cust_rows:
        return poles, net, svc_rows, cust_rows, 0, []
    if str(service_pole_policy or "").strip().lower() == "forbidden":
        return poles, net, svc_rows, cust_rows, 0, []

    try:
        thr = float(thr_lenient_m)
    except Exception:
        thr = 0.0
    if (not math.isfinite(thr)) or thr <= 0.0:
        return poles, net, svc_rows, cust_rows, 0, []

    params = ctx.get("parameters") or {}
    pole_spacing = U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0)
    min_edge_len_m = float(params.get("min_edge_len_m", ctx.get("min_edge_len_m", 0.5) or 0.5) or 0.5)
    if (not math.isfinite(min_edge_len_m)) or min_edge_len_m < 0.0:
        min_edge_len_m = 0.5

    extra_reach_default = max(5.0, min(10.0, float(pole_spacing) * 0.25))
    branch_target_default = max(2.0, min(4.0, float(pole_spacing) * 0.10))
    branch_cap_default = max(branch_target_default, min(10.0, float(pole_spacing) * 0.20))

    try:
        extra_reach_m = float(params.get("density_spine_near_line_extra_m", extra_reach_default) or extra_reach_default)
    except Exception:
        extra_reach_m = float(extra_reach_default)
    try:
        branch_target_m = float(params.get("density_spine_near_line_branch_offset_m", branch_target_default) or branch_target_default)
    except Exception:
        branch_target_m = float(branch_target_default)
    try:
        branch_cap_m = float(params.get("density_spine_near_line_branch_cap_m", branch_cap_default) or branch_cap_default)
    except Exception:
        branch_cap_m = float(branch_cap_default)

    if not math.isfinite(extra_reach_m) or extra_reach_m <= 0.0:
        extra_reach_m = float(extra_reach_default)
    if not math.isfinite(branch_target_m) or branch_target_m <= 0.0:
        branch_target_m = float(branch_target_default)
    if not math.isfinite(branch_cap_m) or branch_cap_m <= 0.0:
        branch_cap_m = float(branch_cap_default)

    pole_pt, net2, main_set, main_mode = _build_rooted_main_component_from_layers(
        poles,
        net,
        _get_root_pole_ids_for_service_validation(ctx),
    )
    if net2 is None or net2.empty or not pole_pt or not main_set:
        return poles, net, svc_rows, cust_rows, 0, []

    feeder_edges: List[Tuple[str, str, LineString, str]] = []
    existing_network_lines: List[LineString] = []
    for _, rr in net2.iterrows():
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        geom = rr.get("geometry")
        if isinstance(geom, LineString) and (not geom.is_empty):
            existing_network_lines.append(geom)
            lk = _network_line_kind(rr)
            if a in main_set and b in main_set and lk in {"TRUNK", "FEEDER"}:
                feeder_edges.append((a, b, geom, lk))
    if not feeder_edges:
        return poles, net2, svc_rows, cust_rows, 0, []

    no_go_union = _load_no_go_union(ctx, params, int(epsg))
    existing_service_lines = [
        geom
        for geom in [row.get("geometry") for row in svc_rows]
        if isinstance(geom, LineString) and (not geom.is_empty)
    ]

    rescued = 0
    rescued_cids: List[str] = []
    poles_out = poles.copy()
    net_out = net2.copy()
    svc_out = list(svc_rows)
    cust_out: List[Dict[str, Any]] = []
    existing_ids: Set[str] = set(poles_out["pole_id"].astype(str).str.strip().tolist()) if "pole_id" in poles_out.columns else set()

    def _nearest_rooted_pole_dist(cp: Point) -> float:
        best = float("inf")
        for pid in main_set:
            pp = pole_pt.get(str(pid))
            if pp is None or not _is_finite_point(pp):
                continue
            try:
                d = float(pp.distance(cp))
            except Exception:
                continue
            if math.isfinite(d) and d < best:
                best = d
        return best

    for row0 in cust_rows:
        row = dict(row0)
        cid = str(row.get("cust_id", "") or "").strip()
        if not cid:
            cust_out.append(row)
            continue
        try:
            is_served = int(row.get("served", 0) or 0) == 1
        except Exception:
            is_served = False
        status = str(row.get("status", "") or "").strip().upper()
        if is_served or not (status.startswith("OUTLIER") or status.startswith("NO_PATH")):
            cust_out.append(row)
            continue

        cp = _as_point(row.get("geometry"))
        if not _is_finite_point(cp):
            cust_out.append(row)
            continue

        nearest_pole_dist = _nearest_rooted_pole_dist(cp)
        if math.isfinite(nearest_pole_dist) and nearest_pole_dist <= thr + 1e-9:
            cust_out.append(row)
            continue

        best_edge = None
        for a_id, b_id, geom, lk in feeder_edges:
            try:
                d_line = float(cp.distance(geom))
            except Exception:
                continue
            if (not math.isfinite(d_line)) or d_line > (thr + extra_reach_m + 1e-9):
                continue
            try:
                q = geom.interpolate(geom.project(cp))
                q = Point(float(q.x), float(q.y))
            except Exception:
                continue
            if not _is_finite_point(q):
                continue
            kind_rank = 0 if str(lk).upper() == "FEEDER" else 1
            score = (float(d_line), int(kind_rank), float(geom.length or 0.0), str(a_id), str(b_id))
            if best_edge is None or score < best_edge[0]:
                best_edge = (score, q, d_line, str(lk).upper())

        if best_edge is None:
            cust_out.append(row)
            continue

        _, q_pt, line_dist, hit_kind = best_edge
        if line_dist <= min_edge_len_m + 0.05:
            cust_out.append(row)
            continue

        required_offset = max(0.0, float(line_dist) - float(thr) + 0.25)
        max_offset = min(float(branch_cap_m), max(0.0, float(line_dist) - 0.05))
        preferred_offset = max(float(min_edge_len_m) + 0.05, min(float(branch_target_m), max_offset))
        offset = max(required_offset, preferred_offset)
        if offset > max_offset + 1e-9:
            cust_out.append(row)
            continue

        ux = float(cp.x - q_pt.x)
        uy = float(cp.y - q_pt.y)
        ulen = math.hypot(ux, uy)
        if ulen <= 1e-9 or (not math.isfinite(ulen)):
            cust_out.append(row)
            continue
        service_pt = Point(float(q_pt.x + ux * (offset / ulen)), float(q_pt.y + uy * (offset / ulen)))
        if not _is_finite_point(service_pt):
            cust_out.append(row)
            continue

        svc_geom = _service_drop_linestring_xy(service_pt, cp)
        if svc_geom is None:
            cust_out.append(row)
            continue
        try:
            drop_len = float(svc_geom.length or 0.0)
        except Exception:
            drop_len = float("inf")
        if (not math.isfinite(drop_len)) or drop_len > (thr + 1e-9):
            cust_out.append(row)
            continue
        if _service_line_conflicts_existing_geometry(
            svc_geom,
            existing_service_lines=existing_service_lines,
            existing_network_lines=existing_network_lines,
            no_go_union=no_go_union,
        ):
            cust_out.append(row)
            continue

        poles_before = poles_out.copy()
        net_before = net_out.copy()
        new_pid = _stable_new_pole_id(existing_ids, base="S")
        new_row = {
            "pole_id": str(new_pid),
            "ptype": "svc",
            "ptype_eng": "svc",
            "is_feeder": 0,
            "pole_role": "SERVICE",
            "src_cust": str(cid)[:20],
            "svc_reason": "density_spine_near_line_rescue",
            "approved_policy": str(service_pole_policy)[:24],
            "trigger_rule": "density_spine_near_line_rescue",
            "geometry": service_pt,
        }
        poles_try = pd.concat(
            [poles_out, gpd.GeoDataFrame([new_row], geometry="geometry", crs=poles_out.crs)],
            ignore_index=True,
        )
        try:
            poles_try, net_try, connected = _attach_service_pole_to_nearest_mainline(
                ctx=ctx,
                poles=poles_try,
                net=net_out,
                epsg=epsg,
                service_pid=str(new_pid),
                service_pt=service_pt,
                existing_ids=existing_ids | {str(new_pid)},
                preferred_kind=str(hit_kind or "FEEDER"),
                candidate_node_ids=set(main_set),
            )
        except Exception:
            connected = False
            net_try = net_out
        if not connected or net_try is None or net_try.empty:
            cust_out.append(row)
            continue

        net_try2 = _normalize_net_endpoints(net_try.copy())
        new_edge_mask = (
            net_try2["from_id"].astype(str).str.strip().eq(str(new_pid))
            | net_try2["to_id"].astype(str).str.strip().eq(str(new_pid))
        )
        new_edge_geoms = [
            geom
            for geom in net_try2.loc[new_edge_mask, "geometry"].tolist()
            if isinstance(geom, LineString) and (not geom.is_empty)
        ]
        bad_new_edge = False
        for edge_geom in new_edge_geoms:
            try:
                if edge_geom.crosses(unary_union(existing_network_lines)) if existing_network_lines else False:
                    bad_new_edge = True
                    break
            except Exception:
                pass
        if bad_new_edge:
            poles_out = poles_before
            net_out = net_before
            cust_out.append(row)
            continue

        poles_out = poles_try
        net_out = net_try2
        existing_ids.add(str(new_pid))
        svc_out.append({"cust_id": cid, "pole_id": str(new_pid), "len_m": float(drop_len), "geometry": svc_geom})
        existing_service_lines.append(svc_geom)
        for geom in new_edge_geoms:
            existing_network_lines.append(geom)
        row["pole_id"] = str(new_pid)
        row["served"] = 1
        row["svc_len_m"] = float(drop_len)
        row["svc_exc"] = 0
        row["status"] = "SERVED"
        cust_out.append(row)
        rescued += 1
        rescued_cids.append(cid)

    if rescued > 0:
        U._log(
            ctx,
            "Stage9: rescued near-line customer(s) with tightly controlled service poles "
            f"(rescued={rescued}, main_component_mode={main_mode}, extra_reach_m={extra_reach_m:.2f}).",
        )
    return poles_out, net_out, svc_out, cust_out, int(rescued), sorted(rescued_cids)


def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        if not ctx.get("run_dir") or not ctx.get("final_dir") or not ctx.get("inter_dir"):
            return U._fail(ctx, "Missing run folders in context; run Stage 1 first via Stage 13.")

        if not ctx.get("run_settings_path"):
            ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; provide EPSG to reproject into metres.")

        max_svc_m = float(
            params.get(
                "max_svc_m",
                ctx.get(
                    "max_svc_m",
                    params.get("max_service_m", ctx.get("max_service_m", 0.0) or 0.0),
                ),
            )
            or 0.0
        )
        if max_svc_m <= 0:
            max_svc_m = float(params.get("max_service_m", ctx.get("max_service_m", 0.0) or 0.0) or 0.0)

        svc_allow_m = float(params.get("svc_allow_m", ctx.get("svc_allow_m", 0.0) or 0.0) or 0.0)
        if max_svc_m <= 0:
            return U._fail(ctx, f"Invalid max_svc_m={max_svc_m}. Must be > 0.")
        if svc_allow_m < 0:
            return U._fail(ctx, f"Invalid svc_allow_m={svc_allow_m}. Must be >= 0.")

        thr_strict = float(max_svc_m + svc_allow_m)
        thr_lenient = float(thr_strict * 1.10)  # 10% leniency requested
        U._log(ctx, f"Stage9: strict thr = {thr_strict:.3f} m ; lenient thr(+10%) = {thr_lenient:.3f} m")

        # Capacity controls
        max_cust_per_pole = int(params.get("max_cust_per_pole", ctx.get("max_cust_per_pole", 6) or 6) or 6)
        max_cust_per_pole = max(1, int(max_cust_per_pole))
        pole_spac_m = U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0)
        if (not math.isfinite(pole_spac_m)) or pole_spac_m <= 0:
            pole_spac_m = 40.0
        enforce_final_max_span = bool(
            int(params.get("enforce_final_max_span", ctx.get("enforce_final_max_span", 1) or 1) or 1)
        )
        final_max_span_m = float(params.get("final_max_span_m", ctx.get("final_max_span_m", 0.0) or 0.0) or 0.0)
        if (not math.isfinite(final_max_span_m)) or final_max_span_m <= 0:
            final_max_span_m = float(pole_spac_m)
        span_tol_frac = float(params.get("span_tol_frac", ctx.get("span_tol_frac", 0.10) or 0.10) or 0.10)
        if (not math.isfinite(span_tol_frac)) or span_tol_frac < 0:
            span_tol_frac = 0.10
        merge_dist_m = float(params.get("service_pole_merge_dist_m", ctx.get("service_pole_merge_dist_m", 2.0) or 2.0) or 2.0)
        feeder_merge_dist_m = float(params.get("feeder_pole_merge_dist_m", ctx.get("feeder_pole_merge_dist_m", 0.0) or 0.0) or 0.0)
        crossing_split_eps_m = float(params.get("crossing_split_eps_m", ctx.get("crossing_split_eps_m", 0.25) or 0.25) or 0.25)
        served_leaf_collapse_len_m = float(
            params.get("served_leaf_collapse_len_m", ctx.get("served_leaf_collapse_len_m", 20.0) or 20.0) or 20.0
        )
        service_pole_policy = str(params.get("service_pole_policy", ctx.get("service_pole_policy", "exception_only")) or "exception_only").strip().lower()
        if service_pole_policy not in {"forbidden", "exception_only", "allowed"}:
            return U._fail(ctx, f"Invalid service_pole_policy={service_pole_policy}. Must be forbidden|exception_only|allowed.")
        U._log(ctx, f"Stage9: service_pole_policy={service_pole_policy} (from Variables settings).")
        effective_bend_deg = _resolve_effective_bend_threshold(ctx, params)
        fixed_edited_grid_topology = _ctx_flag(ctx, "edited_grid_preserve_network_geometry", default=False)
        trim_freeze_topology = bool(
            _ctx_flag(ctx, "stage10a_freeze_topology", default=False)
            or fixed_edited_grid_topology
        )
        if fixed_edited_grid_topology:
            U._log(
                ctx,
                "Stage9: edited-grid recalc is preserving supplied trunk/feeder geometry; "
                "topology-changing network repair/prune/split passes are disabled.",
            )
        elif trim_freeze_topology:
            U._log(
                ctx,
                "Stage9: Stage10A trim refresh active; topology-changing passes are frozen and only service-state outputs will be rebuilt.",
            )

        # --------------------
        # Load poles
        # --------------------
        poles_path = os.path.join(ctx["final_dir"], "poles_all.shp")
        if not os.path.exists(poles_path):
            return U._fail(ctx, f"Missing poles_all.shp at {poles_path} (Stage 5/6 must run first).")

        poles = gpd.read_file(poles_path)
        if poles.empty:
            return U._fail(ctx, "poles_all.shp is empty.")
        if poles.crs is None or poles.crs.to_epsg() != epsg:
            poles = U._reproject_to_epsg(poles, epsg, ctx, "poles_all")
        if not any(str(t).lower().startswith("point") for t in poles.geom_type.unique()):
            return U._fail(ctx, f"poles_all must be Point. Got {poles.geom_type.unique().tolist()}")

        poles = poles.copy()
        poles = _ensure_valid_pole_ids(poles)
        poles["pole_id"] = poles["pole_id"].astype(str)

        # Ensure minimal columns exist if we append new poles
        if "ptype" not in poles.columns:
            poles["ptype"] = "unk"
        if "ptype_eng" not in poles.columns:
            poles["ptype_eng"] = "unk"
        if "is_feeder" not in poles.columns:
            poles["is_feeder"] = 0
        if "pole_role" not in poles.columns:
            poles["pole_role"] = "UNKNOWN"
        if "src_cust" not in poles.columns:
            poles["src_cust"] = ""
        poles = _normalise_blank_pole_engineering_defaults(poles)
        _ensure_stage9_root_ids_from_poles(ctx, poles)

        existing_ids: set[str] = set(poles["pole_id"].astype(str).tolist())

        pole_ids_list = poles["pole_id"].astype(str).str.strip().tolist()
        pole_pts_list: List[Point] = [_as_point(g) for g in poles.geometry.tolist()]
        pole_index_pack = _build_point_index(pole_pts_list)

        # --------------------
        # Load network lines (so we can connect new cluster service poles to feeder)
        # --------------------
        net, net_path = _load_network_lines(ctx, epsg)
        if net_path:
            U._log(ctx, f"Stage9: network file for connectivity edits = {os.path.basename(net_path)}")
        else:
            U._log(ctx, "Stage9: WARNING: no net_lns.shp, net_lns_work.shp, or net_work.shp found; floating-pole final sweep cannot run without a net graph.")

        preflight_rebuilt_endpoint_poles = 0
        reconnect_stats = {
            "components_requested": 0,
            "components_connected": 0,
            "components_failed": 0,
            "junction_poles_added": 0,
            "bridge_edges_added": 0,
        }
        if _ctx_flag(ctx, "edited_grid_recalc", default=False) and (not trim_freeze_topology) and net is not None and (not net.empty):
            try:
                poles, preflight_rebuilt_endpoint_poles = _ensure_network_endpoint_poles_present(
                    ctx,
                    poles,
                    net,
                    line_kinds={"TRUNK", "FEEDER"},
                )
                if int(preflight_rebuilt_endpoint_poles) > 0:
                    pole_ids_list = poles["pole_id"].astype(str).str.strip().tolist()
                    pole_pts_list = [_as_point(g) for g in poles.geometry.tolist()]
                    pole_index_pack = _build_point_index(pole_pts_list)
                    existing_ids = set(poles["pole_id"].astype(str).tolist())
                reconnect_need = _build_disconnected_span_reconnect_need(
                    ctx,
                    poles,
                    net,
                    reconstructed_endpoint_poles=int(preflight_rebuilt_endpoint_poles),
                )
                if reconnect_need:
                    payload = reconnect_need.get("payload") or {}
                    req_id = str(payload.get("request_id", "") or "").strip()
                    decisions = ctx.get("disconnected_span_reconnect_approvals")
                    if not isinstance(decisions, dict):
                        decisions = {}
                    decision = decisions.get(req_id) if req_id else None
                    approved = bool(
                        req_id
                        and isinstance(decision, dict)
                        and int((decision or {}).get("approved", 0) or 0) == 1
                    )
                    declined = bool(
                        req_id
                        and isinstance(decision, dict)
                        and int((decision or {}).get("declined", 0) or 0) == 1
                    )
                    ctx["stage9_disconnected_span_reconnect_pending"] = payload
                    if approved:
                        poles, net, reconnect_stats = _reconnect_disconnected_span_components(
                            ctx,
                            poles,
                            net,
                            component_rows=list(payload.get("disconnected_components") or []),
                            epsg=epsg,
                        )
                        U._log(
                            ctx,
                            "Stage9: applied approved disconnected-span reconnect repair "
                            f"(components_connected={int(reconnect_stats.get('components_connected', 0))}, "
                            f"components_failed={int(reconnect_stats.get('components_failed', 0))}, "
                            f"junction_poles_added={int(reconnect_stats.get('junction_poles_added', 0))}).",
                        )
                        pole_ids_list = poles["pole_id"].astype(str).str.strip().tolist()
                        pole_pts_list = [_as_point(g) for g in poles.geometry.tolist()]
                        pole_index_pack = _build_point_index(pole_pts_list)
                        existing_ids = set(poles["pole_id"].astype(str).tolist())
                    elif not declined:
                        return U._need_user_input(
                            ctx,
                            str(reconnect_need.get("kind") or "DISCONNECTED_SPAN_RECONNECT"),
                            str(reconnect_need.get("message") or "Disconnected edited-grid spans were detected."),
                            payload,
                        )
                    else:
                        U._log(
                            ctx,
                            "Stage9: disconnected-span reconnect repair was declined; continuing with the edited network unchanged.",
                        )
            except Exception as _reconnect_e:
                U._log(ctx, f"Stage9: disconnected-span preflight skipped due to error: {_reconnect_e}")

        # --------------------
        # Load customers
        # --------------------
        cust = _read_customers_points(ctx)
        if cust.empty:
            return U._fail(ctx, "Customer layer is empty (Stage9).")

        try:
            cust = U._ensure_customers_points_by_centroid(cust, ctx, label="customers_stage9")
        except Exception:
            pass

        if not any(str(t).lower().startswith("point") for t in cust.geom_type.unique()):
            return U._fail(ctx, f"Customer layer must be Point. Got {cust.geom_type.unique().tolist()}")

        if cust.crs is None or cust.crs.to_epsg() != epsg:
            cust = U._reproject_to_epsg(cust, epsg, ctx, "customers")

        cust, need = _validate_or_create_cust_id(ctx, cust)
        if need:
            return U._need_user_input(
                ctx,
                "NEED_ASSIGN_DEFAULT_CUST_IDS",
                need.get("message", "Customer ID issue."),
                payload=need,
            )

        cust2 = cust.copy()
        cust2["cust_id"] = cust2["cust_id"].astype(str).str.strip()
        cust2 = _stable_sort_customers(cust2)
        cust2 = cust2.sort_values(["cust_id"], kind="mergesort").reset_index(drop=True)
        cust2 = _uniqueify_customer_ids(cust2)
        cust2, value_stats = CV.apply_customer_value_config(cust2, ctx)
        ctx["customer_value_requested"] = int(value_stats.get("requested", 0) or 0)
        ctx["customer_value_enabled"] = int(value_stats.get("enabled", 0) or 0)
        ctx["customer_value_active_for_run"] = int(value_stats.get("active", 0) or 0)
        ctx["customer_value_type_field_used"] = str(value_stats.get("field_name", "") or "")
        ctx["customer_value_source"] = str(value_stats.get("source", "equal_priority") or "equal_priority")
        cust_value_fields = [name for name in CV.DERIVED_FIELDS if name in cust2.columns]
        cust_meta_by_id: Dict[str, Dict[str, Any]] = {}
        for row in cust2.itertuples(index=False):
            cid = str(getattr(row, "cust_id", "") or "").strip()
            if not cid:
                continue
            meta: Dict[str, Any] = {}
            for field_name in cust_value_fields:
                value = getattr(row, field_name, "")
                if field_name == CV.FIELD_WEIGHT:
                    try:
                        meta[field_name] = float(value or 0.0)
                    except Exception:
                        meta[field_name] = float(CV.DEFAULT_WEIGHT)
                else:
                    meta[field_name] = value
            cust_meta_by_id[cid] = meta

        def _cust_row(
            cid: str,
            pole_id: str,
            served_flag: int,
            svc_len_m: Optional[float],
            svc_exc: int,
            status: str,
            geom: Any,
        ) -> Dict[str, Any]:
            row_out: Dict[str, Any] = {
                "cust_id": cid,
                "pole_id": pole_id,
                "served": int(served_flag),
                "svc_len_m": svc_len_m,
                "svc_exc": int(svc_exc),
                "status": status,
                "geometry": geom,
            }
            meta = cust_meta_by_id.get(str(cid).strip()) or {}
            if meta:
                row_out.update(dict(meta))
            return row_out

        cust_ids_list = cust2["cust_id"].astype(str).str.strip().tolist()
        cust_pts_list = [_as_point(g) for g in cust2.geometry.tolist()]
        cust_geom_list = cust2.geometry.tolist()

        # PATCH: prevent any pole_id from equalling a cust_id (stops "customer chained as pole" pathologies)
        poles = _avoid_pole_customer_id_collisions(poles, set(cust_ids_list))
        poles["pole_id"] = poles["pole_id"].astype(str)
        pole_ids_list = poles["pole_id"].astype(str).str.strip().tolist()
        pole_pts_list = [_as_point(g) for g in poles.geometry.tolist()]
        pole_index_pack = _build_point_index(pole_pts_list)
        existing_ids = set(poles["pole_id"].astype(str).tolist())

        # --------------------
        # Load exceptions
        # --------------------
        ex = _load_or_create_exceptions(ctx, epsg)

        # --------------------
        # 1) Global assignment using LENIENT threshold
        # --------------------
        assign_map, unassigned_set = _min_cost_assign_customers_to_poles(
            cust_ids=cust_ids_list,
            cust_pts=cust_pts_list,
            pole_ids=pole_ids_list,
            pole_pts=pole_pts_list,
            thr=float(thr_lenient),
            cap_per_pole=int(max_cust_per_pole),
            k_candidates=int(params.get("svc_k_candidates", 12) or 12),
        )

        # --------------------
        # 2) First pass: serve those who can attach within lenient threshold
        #    Collect unserved (non-REMOTE) for cluster-pole consideration
        # --------------------
        svc_rows: List[Dict[str, Any]] = []
        cust_rows: List[Dict[str, Any]] = []

        served = 0
        remote_excluded = 0
        geom_fail = 0
        outliers = 0

        unserved_ids: List[str] = []
        unserved_pts: List[Point] = []
        unserved_geom: List[Any] = []

        for cid, cpt, cgeom in zip(cust_ids_list, cust_pts_list, cust_geom_list):
            cid = str(cid).strip()

            if _material_trim_excluded_from_ctx(ctx, cid):
                cust_rows.append(_cust_row(cid, "", 0, None, 1, "MATERIAL_TRIM", cgeom))
                continue

            if _remote_excluded_from_exceptions(ex, cid) or _remote_excluded_from_ctx(ctx, cid):
                remote_excluded += 1
                cust_rows.append(_cust_row(cid, "", 0, None, 0, "REMOTE_EX", cgeom))
                continue

            if not _is_finite_point(cpt):
                geom_fail += 1
                cust_rows.append(_cust_row(cid, "", 0, None, 1, "BAD_GEOM", cgeom))
                ex = _upsert_exception(
                    ex,
                    {"cust_id": cid, "status": "OUTLIER", "reason": "bad_geom", "ext_m": 0.0, "add_p": 0, "dist_m": 0.0, "geometry": cpt},
                )
                continue

            pole_id = ""
            ppt = Point(float("nan"), float("nan"))
            dist = float("inf")

            if (cid not in unassigned_set) and (cid in assign_map):
                pole_id = str(assign_map[cid]).strip()
                try:
                    j = pole_ids_list.index(pole_id)
                    ppt = pole_pts_list[j]
                    dist = float(ppt.distance(cpt)) if _is_finite_point(ppt) else float("inf")
                except Exception:
                    pole_id = ""
                    dist = float("inf")

            if (not pole_id) or (not math.isfinite(float(dist))) or (float(dist) > float(thr_lenient) + 1e-9):
                # Can't attach even with leniency -> candidate for group pole
                unserved_ids.append(cid)
                unserved_pts.append(cpt)
                unserved_geom.append(cgeom)
                continue

            ls = _service_drop_linestring_xy(ppt, cpt)
            if ls is None:
                geom_fail += 1
                cust_rows.append(_cust_row(cid, pole_id, 0, float(dist), 1, "GEOM_FAIL", cgeom))
                ex = _upsert_exception(
                    ex,
                    {"cust_id": cid, "status": "OUTLIER", "reason": "svc_geom_fail", "ext_m": 0.0, "add_p": 0, "dist_m": float(dist), "geometry": cpt},
                )
                continue

            served += 1
            svc_rows.append({"cust_id": cid, "pole_id": pole_id, "len_m": float(dist), "geometry": ls})
            cust_rows.append(_cust_row(cid, pole_id, 1, float(dist), 0, "SERVED", cgeom))
            ex = _delete_exception_if_not_remote(ex, cid)

        # --------------------
        # 3) If still unserved: ONLY place poles that serve >=3 customers, connect to nearest feeder pole
        # --------------------
        cluster_min_n = int(params.get("cluster_service_min_n", ctx.get("cluster_service_min_n", 3) or 3) or 3)
        cluster_min_n = max(1, int(cluster_min_n))

        added_cluster_poles = 0
        preferred_map: Dict[str, str] = {}

        if unserved_ids and service_pole_policy != "forbidden" and (not trim_freeze_topology):
            poles, net, added_cluster_poles, preferred_map = _place_cluster_service_poles(
                ctx=ctx,
                poles=poles,
                pole_pts=pole_pts_list,
                pole_ids=pole_ids_list,
                existing_ids=existing_ids,
                net=net,
                epsg=epsg,
                unserved_ids=unserved_ids,
                unserved_pts=unserved_pts,
                radius_m=float(thr_lenient),
                min_customers=int(cluster_min_n),
                service_pole_policy=service_pole_policy,
            )
            if added_cluster_poles:
                U._log(ctx, f"Stage9: added cluster service poles = {added_cluster_poles} (min_n={cluster_min_n})")
        elif unserved_ids and trim_freeze_topology:
            U._log(ctx, "Stage9: trim refresh freeze active; skipping cluster service-pole creation.")
        elif unserved_ids and service_pole_policy == "forbidden":
            U._log(ctx, "Stage9: service_pole_policy=forbidden, skipping service-pole creation.")

        # --------------------
        # 4) Re-run assignment after adding cluster poles, then finalise remaining as OUTLIER
        # --------------------
        if unserved_ids:
            # rebuild lists (new poles appended)
            pole_ids_list = poles["pole_id"].astype(str).str.strip().tolist()
            pole_pts_list = [_as_point(g) for g in poles.geometry.tolist()]
            pole_index_pack = _build_point_index(pole_pts_list)

            # run flow assignment for only the remaining unserved customers (lenient)
            assign2, unassigned2 = _min_cost_assign_customers_to_poles(
                cust_ids=unserved_ids,
                cust_pts=unserved_pts,
                pole_ids=pole_ids_list,
                pole_pts=pole_pts_list,
                thr=float(thr_lenient),
                cap_per_pole=int(max_cust_per_pole),
                k_candidates=int(params.get("svc_k_candidates", 12) or 12),
            )

            # If we created a cluster pole “for” these customers, bias them to that pole if within range
            # (we enforce by overriding flow result when it is feasible & within thr_lenient)
            for cid, cpt, cgeom in zip(unserved_ids, unserved_pts, unserved_geom):
                cid = str(cid).strip()

                if _material_trim_excluded_from_ctx(ctx, cid):
                    continue

                if _remote_excluded_from_exceptions(ex, cid) or _remote_excluded_from_ctx(ctx, cid):
                    # already handled earlier, but keep safe
                    continue

                pole_id = ""
                ppt = Point(float("nan"), float("nan"))
                dist = float("inf")

                pref = preferred_map.get(cid)
                if pref:
                    try:
                        j = pole_ids_list.index(str(pref))
                        ppt0 = pole_pts_list[j]
                        d0 = float(ppt0.distance(cpt)) if _is_finite_point(ppt0) else float("inf")
                        if math.isfinite(d0) and d0 <= float(thr_lenient) + 1e-9:
                            pole_id = str(pref)
                            ppt = ppt0
                            dist = float(d0)
                    except Exception:
                        pass

                if not pole_id:
                    if (cid not in unassigned2) and (cid in assign2):
                        pole_id = str(assign2[cid]).strip()
                        try:
                            j = pole_ids_list.index(pole_id)
                            ppt = pole_pts_list[j]
                            dist = float(ppt.distance(cpt)) if _is_finite_point(ppt) else float("inf")
                        except Exception:
                            pole_id = ""
                            dist = float("inf")

                if (not pole_id) or (not math.isfinite(float(dist))) or float(dist) > float(thr_lenient) + 1e-9:
                    # OUTLIER by your rule
                    outliers += 1
                    cust_rows.append(_cust_row(cid, "", 0, None, 1, "OUTLIER", cgeom))
                    ex = _upsert_exception(
                        ex,
                        {"cust_id": cid, "status": "OUTLIER", "reason": "no_attach_after_redraw", "ext_m": 0.0, "add_p": 0, "dist_m": 0.0, "geometry": cpt},
                    )
                    continue

                ls = _service_drop_linestring_xy(ppt, cpt)
                if ls is None:
                    geom_fail += 1
                    cust_rows.append(_cust_row(cid, pole_id, 0, float(dist), 1, "GEOM_FAIL", cgeom))
                    ex = _upsert_exception(
                        ex,
                        {"cust_id": cid, "status": "OUTLIER", "reason": "svc_geom_fail", "ext_m": 0.0, "add_p": 0, "dist_m": float(dist), "geometry": cpt},
                    )
                    continue

                served += 1
                svc_rows.append({"cust_id": cid, "pole_id": pole_id, "len_m": float(dist), "geometry": ls})
                cust_rows.append(_cust_row(cid, pole_id, 1, float(dist), 0, "SERVED", cgeom))
                ex = _delete_exception_if_not_remote(ex, cid)

        # --------------------
        # FINAL SWEEP ONLY (per user instruction):
        #   1) Drop floating poles that are serving customers (customers become OUTLIER_FLOATING_POLE if unserved after drop)
        #   2) Ensure strictly ONE service line per customer (capacity-aware)
        # No merges, no reassignment, no extra sweeps, no file-level shortest-only dedupe.
        # --------------------

        # 1) Floating served poles review (AUTO-CONNECT BEFORE TRIMMING)
        n_fix4_conn = 0
        n_fix4_drop = 0

        if trim_freeze_topology:
            U._log(ctx, "Stage9 FINAL SWEEP: trim refresh freeze active; skipping floating-component auto-connect.")
        elif net is not None and (not net.empty):
            net = _normalize_net_endpoints(net)

            res = _connect_or_drop_floating_service_poles(
                ctx=ctx,
                poles=poles,
                net=net,
                svc_rows=svc_rows,
                cust_rows=cust_rows,
                connect_limit_m=float((ctx.get("parameters") or {}).get("floating_connect_limit_m", 999999.0) or 999999.0),
            )

            # Otherwise, the function returns updated layers + stats
            poles, net, svc_rows, cust_rows, n_fix4_conn, n_fix4_drop = res
        else:
            U._log(ctx, "Stage9 FINAL SWEEP: skipping floating review (no net graph available).")





        # 2) Enforce exactly 1 service line per customer (capacity-aware)
        n_feed_groups = 0
        n_feed_poles_merged = 0
        if (not trim_freeze_topology) and net is not None and (not net.empty) and feeder_merge_dist_m > 0:
            try:
                net = _normalize_net_endpoints(net)
                poles_pre = poles.copy()
                net_pre = net.copy()
                svc_pre = list(svc_rows)
                cust_pre = list(cust_rows)
                poles_try, net_try, svc_try, cust_try, n_feed_groups_try, n_feed_poles_merged_try = _consolidate_overlapping_feeder_poles(
                    ctx=ctx,
                    poles=poles,
                    net=net,
                    svc_rows=svc_rows,
                    cust_rows=cust_rows,
                    feeder_buffer_m=float(feeder_merge_dist_m),
                )
                net_checked, rep_try = _prune_net_endpoint_mismatches(
                    ctx,
                    poles_try,
                    net_try,
                    tag="post_feeder_merge_check",
                )
                bad_after_merge = int(rep_try.get("dropped_missing_endpoint", 0)) + int(rep_try.get("dropped_unknown_endpoint", 0))
                if bad_after_merge > 0:
                    U._log(
                        ctx,
                        "Stage9: feeder-buffer merge rejected because it produced invalid endpoint references "
                        f"(invalid_edges={bad_after_merge}); reverting to pre-merge topology."
                    )
                    poles, net, svc_rows, cust_rows = poles_pre, net_pre, svc_pre, cust_pre
                    n_feed_groups, n_feed_poles_merged = 0, 0
                else:
                    poles, net, svc_rows, cust_rows = poles_try, net_checked, svc_try, cust_try
                    n_feed_groups, n_feed_poles_merged = int(n_feed_groups_try), int(n_feed_poles_merged_try)
            except Exception as _feed_merge_e:
                U._log(ctx, f"Stage9: feeder-buffer merge pass skipped due to error: {_feed_merge_e}")

        # 2) Enforce exactly 1 service line per customer (capacity-aware)
        n_merged = 0
        if (not trim_freeze_topology) and net is not None and (not net.empty) and float(merge_dist_m) > 0:
            try:
                net = _normalize_net_endpoints(net)
                poles_pre = poles.copy()
                net_pre = net.copy()
                svc_pre = list(svc_rows)
                cust_pre = list(cust_rows)
                poles_try, net_try, svc_try, cust_try, n_merged_try = _merge_close_service_poles(
                    ctx=ctx,
                    poles=poles,
                    net=net,
                    svc_rows=svc_rows,
                    cust_rows=cust_rows,
                    max_cust_per_pole=int(max_cust_per_pole),
                    merge_dist_m=float(merge_dist_m),
                )
                net_checked, rep_try = _prune_net_endpoint_mismatches(
                    ctx,
                    poles_try,
                    net_try,
                    tag="post_service_merge_check",
                )
                bad_after_merge = int(rep_try.get("dropped_missing_endpoint", 0)) + int(rep_try.get("dropped_unknown_endpoint", 0))
                if bad_after_merge > 0:
                    U._log(
                        ctx,
                        "Stage9: service-pole merge rejected because it produced invalid endpoint references "
                        f"(invalid_edges={bad_after_merge}); reverting to pre-merge topology."
                    )
                    poles, net, svc_rows, cust_rows = poles_pre, net_pre, svc_pre, cust_pre
                    n_merged = 0
                else:
                    poles, net, svc_rows, cust_rows = poles_try, net_checked, svc_try, cust_try
                    n_merged = int(n_merged_try)
            except Exception as _merge_e:
                U._log(ctx, f"Stage9: service-pole merge pass skipped due to error: {_merge_e}")

        # 2) Enforce exactly 1 service line per customer (capacity-aware)
        svc_rows, cust_rows, n_svc_dupes_final = _enforce_one_service_line_per_customer(
            ctx, svc_rows, cust_rows, int(max_cust_per_pole)
        )

        # 2b) Hard capacity reconciliation after all topology-affecting merges.
        svc_rows, cust_rows, n_cap_moved, n_cap_dropped, cap_dropped_cids = _enforce_pole_capacity_limits(
            ctx,
            poles,
            svc_rows,
            cust_rows,
            max_cust_per_pole=int(max_cust_per_pole),
            thr_lenient_m=float(thr_lenient),
        )
        for cid in cap_dropped_cids:
            crow = [r for r in cust_rows if str(r.get("cust_id", "") or "").strip() == str(cid)]
            cgeom = _as_point(crow[0].get("geometry")) if crow else Point(float("nan"), float("nan"))
            ex = _upsert_exception(
                ex,
                {
                    "cust_id": str(cid),
                    "status": "OUTLIER",
                    "reason": "capacity_limit_no_alternative",
                    "ext_m": 0.0,
                    "add_p": 0,
                    "dist_m": 0.0,
                    "geometry": cgeom,
                },
            )
        ctx["stage9_capacity_customers_reassigned"] = int(n_cap_moved)
        ctx["stage9_capacity_customers_dropped"] = int(n_cap_dropped)

        svc_rows, cust_rows, n_outlier_rescued, rescued_cids = _rescue_outliers_to_reachable_poles(
            ctx,
            poles,
            net,
            svc_rows,
            cust_rows,
            max_cust_per_pole=int(max_cust_per_pole),
            thr_lenient_m=float(thr_lenient),
        )
        ctx["stage9_outliers_rescued_to_existing_poles"] = int(n_outlier_rescued)
        if rescued_cids:
            for cid in rescued_cids:
                ex = _delete_exception_if_not_remote(ex, cid)

        n_inline_tap_rescued = 0
        inline_tap_rescued_cids: List[str] = []
        if trim_freeze_topology:
            ctx["stage9_near_line_inline_tap_rescued"] = 0
        else:
            poles, net, svc_rows, cust_rows, n_inline_tap_rescued, inline_tap_rescued_cids = _rescue_near_line_customers_with_inline_taps(
                ctx,
                poles,
                net,
                svc_rows,
                cust_rows,
                epsg=int(epsg),
                thr_lenient_m=float(thr_lenient),
                max_cust_per_pole=int(max_cust_per_pole),
                service_pole_policy=str(service_pole_policy),
            )
            ctx["stage9_near_line_inline_tap_rescued"] = int(n_inline_tap_rescued)
            for cid in inline_tap_rescued_cids:
                ex = _delete_exception_if_not_remote(ex, cid)

        # FIX 3: hard sanitise service outputs (rebuild straight lines, drop bad svc rows)
        svc_rows, cust_rows, n_svc_fix3_dropped, n_svc_fix3_rebuilt = _final_sanitize_service_outputs(
            ctx=ctx,
            poles=poles,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            thr_lenient_m=float(thr_lenient),
        )
        ctx["stage9_fix3_svc_dropped"] = int(n_svc_fix3_dropped)
        ctx["stage9_fix3_geom_rebuilt"] = int(n_svc_fix3_rebuilt)



        # 3) Sweep poles that are NOT connected to the net AND NOT used by service cables
        root_pole_ids = _get_root_pole_ids_for_service_validation(ctx)
        root_id_set_keep: Set[str] = set([str(x).strip() for x in root_pole_ids if str(x).strip()])

        svc_pole_ids = set(
            str(r.get("pole_id", "")).strip()
            for r in svc_rows
            if str(r.get("pole_id", "")).strip()
        )

        poles, net, n_swept = _sweep_unconnected_poles(
            ctx,
            poles,
            net,
            svc_pole_ids,
            root_ids=root_id_set_keep,
        )

        U._log(ctx, f"Stage9 FINAL SWEEP: removed totally unconnected poles (n_swept={n_swept})")

        # Preserve trunk continuity before endpoint-integrity pruning.
        if trim_freeze_topology:
            ctx["stage9_trunk_endpoint_poles_rebuilt"] = 0
        else:
            try:
                poles, n_trunk_rebuilt = _ensure_trunk_endpoint_poles_present(ctx, poles, net)
                ctx["stage9_trunk_endpoint_poles_rebuilt"] = int(n_trunk_rebuilt)
            except Exception as _trfix_e:
                U._log(ctx, f"Stage9: trunk endpoint pole reconstruction skipped due to error: {_trfix_e}")

        # Hard integrity gate: net endpoints must reference existing poles.
        try:
            net, ep_rep = _prune_net_endpoint_mismatches(ctx, poles, net, tag="post_sweep")
            ctx["stage9_endpoint_edges_before"] = int(ep_rep.get("edges_before", 0))
            ctx["stage9_endpoint_edges_after"] = int(ep_rep.get("edges_after", 0))
            ctx["stage9_endpoint_dropped_missing"] = int(ep_rep.get("dropped_missing_endpoint", 0))
            ctx["stage9_endpoint_dropped_unknown"] = int(ep_rep.get("dropped_unknown_endpoint", 0))
            ctx["stage9_endpoint_dropped_self"] = int(ep_rep.get("dropped_self_loop", 0))
            # Re-sweep poles after dropping invalid edges.
            poles, net, n_swept_ep = _sweep_unconnected_poles(
                ctx,
                poles,
                net,
                svc_pole_ids,
                root_ids=root_id_set_keep,
            )
            if int(n_swept_ep) > 0:
                U._log(ctx, f"Stage9: post-endpoint sweep removed {int(n_swept_ep)} additional pole(s).")
            ctx["stage9_swept_unconnected_poles_post_endpoint"] = int(n_swept_ep)
        except Exception as _ep_e:
            U._log(ctx, f"Stage9: endpoint-integrity gate skipped due to error: {_ep_e}")

        # 4) Final feeder geometry smoothing: collapse sharp degree-2 kinks where safe.
        if trim_freeze_topology:
            ctx["stage9_kinks_collapsed"] = 0
        else:
            try:
                root_ids_for_smooth = set([str(x).strip() for x in root_id_set_keep if str(x).strip()])
                poles, net, n_kinks = _collapse_sharp_degree2_kinks(
                    ctx,
                    poles,
                    net,
                    svc_rows,
                    min_bend_deg=float(effective_bend_deg),
                    min_gain_m=float(params.get("shortcut_min_gain_m", ctx.get("shortcut_min_gain_m", 5.0) or 5.0) or 5.0),
                    root_ids=root_ids_for_smooth,
                )
                ctx["stage9_kinks_collapsed"] = int(n_kinks)
            except Exception as _kink_e:
                U._log(ctx, f"Stage9: kink-collapse pass skipped due to error: {_kink_e}")

        # 5) Collapse short served leaves when all service and capacity checks still pass.
        if trim_freeze_topology:
            ctx["stage9_served_leaf_edges_collapsed"] = 0
            ctx["stage9_served_leaf_poles_removed"] = 0
            ctx["stage9_served_leaf_customers_reassigned"] = 0
        else:
            try:
                poles, net, svc_rows, cust_rows, leaf_stats = _collapse_short_served_leaf_edges(
                    ctx,
                    poles,
                    net,
                    svc_rows,
                    cust_rows,
                    max_leaf_len_m=float(served_leaf_collapse_len_m),
                    max_cust_per_pole=int(max_cust_per_pole),
                    thr_lenient_m=float(thr_lenient),
                    root_ids=set([str(x).strip() for x in root_id_set_keep if str(x).strip()]),
                )
                ctx["stage9_served_leaf_edges_collapsed"] = int(leaf_stats.get("leaf_edges_collapsed", 0))
                ctx["stage9_served_leaf_poles_removed"] = int(leaf_stats.get("leaf_poles_removed", 0))
                ctx["stage9_served_leaf_customers_reassigned"] = int(leaf_stats.get("customers_reassigned", 0))
            except Exception as _leaf_e:
                U._log(ctx, f"Stage9: served-leaf collapse pass skipped due to error: {_leaf_e}")

        # 6) Mandatory final span compliance pass (split overlong edges by inserting poles).
        span_stats = {
            "edges_before": 0,
            "edges_after": 0,
            "edges_split": 0,
            "new_poles_added": 0,
            "max_len_before_m": 0.0,
            "max_len_after_m": 0.0,
            "over_limit_after": 0,
        }
        if (not trim_freeze_topology) and net is not None and (not net.empty) and bool(enforce_final_max_span):
            try:
                min_edge_len_m = float(params.get("min_edge_len_m", ctx.get("min_edge_len_m", 0.5) or 0.5) or 0.5)
                poles, net, span_stats = _enforce_max_span_by_edge_split(
                    ctx,
                    poles,
                    net,
                    max_span_m=float(final_max_span_m),
                    tol_frac=float(span_tol_frac),
                    min_edge_len_m=float(min_edge_len_m),
                )
                if int(span_stats.get("edges_split", 0)) > 0:
                    U._log(
                        ctx,
                        "Stage9: final max-span enforcement split long edges "
                        f"(edges_split={int(span_stats.get('edges_split', 0))}, "
                        f"new_poles={int(span_stats.get('new_poles_added', 0))}, "
                        f"max_before_m={float(span_stats.get('max_len_before_m', 0.0)):.2f}, "
                        f"max_after_m={float(span_stats.get('max_len_after_m', 0.0)):.2f}).",
                    )
                if int(span_stats.get("over_limit_after", 0)) > 0:
                    limit_m = float(final_max_span_m) * (1.0 + float(span_tol_frac))
                    over_trunk = 0
                    over_feeder = 0
                    try:
                        net_over = _normalize_net_endpoints(net.copy())
                        for rec in net_over.to_dict("records"):
                            try:
                                edge_len = float(rec.get("len_m", 0.0) or 0.0)
                            except Exception:
                                edge_len = 0.0
                            if (not math.isfinite(edge_len)) or edge_len <= 0.0:
                                try:
                                    g = rec.get("geometry")
                                    edge_len = float(g.length or 0.0) if g is not None else 0.0
                                except Exception:
                                    edge_len = 0.0
                            if edge_len <= limit_m + 1e-9:
                                continue
                            if _network_line_kind(rec) == "TRUNK":
                                over_trunk += 1
                            else:
                                over_feeder += 1
                    except Exception:
                        over_trunk = 0
                        over_feeder = 0
                    span_stats["over_limit_trunk_after"] = int(over_trunk)
                    span_stats["over_limit_feeder_after"] = int(over_feeder)
                    ctx["stage9_span_over_limit_trunk_after"] = int(over_trunk)
                    ctx["stage9_span_over_limit_feeder_after"] = int(over_feeder)
                    ctx["stage9_span_limit_warning"] = (
                        f"{int(span_stats.get('over_limit_after', 0))} edge(s) exceed "
                        f"the final span limit of {limit_m:.2f}m"
                    )
                    kind_bits = []
                    if over_trunk > 0:
                        kind_bits.append(f"trunk={int(over_trunk)}")
                    if over_feeder > 0:
                        kind_bits.append(f"feeder={int(over_feeder)}")
                    kind_text = f" ({', '.join(kind_bits)})" if kind_bits else ""
                    U._log(
                        ctx,
                        "Stage9 WARNING: final max-span check found residual overlong network edges "
                        f"(count={int(span_stats.get('over_limit_after', 0))}, limit_m={limit_m:.2f}{kind_text}). "
                        "Recalculation will continue, but there may be excess trunk/feeder length that should be trimmed manually.",
                    )
            except Exception as _span_e:
                return U._fail(ctx, f"Stage9 final max-span enforcement failed: {_span_e}")


        # Optional: ensure exceptions reflect OUTLIER_FLOATING_POLE (only if needed)
        # (Keeps existing remote/bad geom exceptions intact.)
        served_cids = set(str(r.get("cust_id", "") or "").strip().upper() for r in svc_rows if str(r.get("cust_id", "") or "").strip())
        for cr in cust_rows:
            st = str(cr.get("status", "") or "").strip().upper()
            cid = str(cr.get("cust_id", "") or "").strip().upper()
            if not cid:
                continue
            if st == "OUTLIER_FLOATING_POLE" and cid not in served_cids:
                try:
                    cp = _as_point(cr.get("geometry"))
                except Exception:
                    cp = Point(float("nan"), float("nan"))
                ex = _upsert_exception(
                    ex,
                    {"cust_id": cid, "status": "OUTLIER", "reason": "floating_pole", "ext_m": 0.0, "add_p": 0, "dist_m": 0.0, "geometry": cp},
                )
            elif st == "NO_PATH" and cid not in served_cids:
                try:
                    has_existing = bool((ex["cust_id"].astype(str).str.upper() == cid).any()) if not ex.empty else False
                except Exception:
                    has_existing = False
                if not has_existing:
                    try:
                        cp = _as_point(cr.get("geometry"))
                    except Exception:
                        cp = Point(float("nan"), float("nan"))
                    ex = _upsert_exception(
                        ex,
                        {"cust_id": cid, "status": "NO_PATH", "reason": "no_source_path", "ext_m": 0.0, "add_p": 0, "dist_m": 0.0, "geometry": cp},
                    )

        # Stats placeholders (kept for compatibility with downstream logs/ctx fields)
        n_zero_dropped = 0
        n_reassign_drop = 0

        # --------------------
        # Write outputs (empty-safe)
        # --------------------
        svc_gdf = (
            gpd.GeoDataFrame(svc_rows, geometry="geometry", crs=f"EPSG:{epsg}")
            if svc_rows
            else _empty_gdf(["cust_id", "pole_id", "len_m", "geometry"], epsg)
        )


        # --- FINAL CHECK ONLY: do NOT override the earlier decision here ---
        # The real duplicate resolution has already been done in
        # _enforce_one_service_line_per_customer(), which also keeps cust_rows in sync.
        # Here we only LOG if duplicates somehow still slipped through.
        try:
            if not svc_gdf.empty and "cust_id" in svc_gdf.columns:
                dup_mask = svc_gdf.duplicated(subset=["cust_id"], keep=False)
                dup_customers = int(svc_gdf.loc[dup_mask, "cust_id"].astype(str).nunique())
                dup_rows = int(dup_mask.sum())
                if dup_rows > 0:
                    U._log(
                        ctx,
                        f"Stage9 WARNING: svc_cbl still contains duplicate customers after final sweep "
                        f"(duplicate_customers={dup_customers}, duplicate_rows={dup_rows})."
                    )
        except Exception as _e:
            U._log(ctx, f"Stage9: WARNING: final duplicate check failed: {_e}")


        cust_out = (
            gpd.GeoDataFrame(cust_rows, geometry="geometry", crs=f"EPSG:{epsg}")
            if cust_rows
            else _empty_gdf(["cust_id", "pole_id", "served", "svc_len_m", "svc_exc", "status", *CV.DERIVED_FIELDS, "geometry"], epsg)
        )

        # Hard gate: final service assignments must respect max customers per pole.
        try:
            if (not svc_gdf.empty) and ("pole_id" in svc_gdf.columns):
                pole_counts = svc_gdf["pole_id"].astype(str).str.strip()
                pole_counts = pole_counts[pole_counts != ""].value_counts()
                over = pole_counts[pole_counts > int(max_cust_per_pole)]
                ctx["stage9_capacity_over_limit_poles"] = int(len(over))
                if len(over) > 0:
                    top = ", ".join([f"{pid}:{int(cnt)}" for pid, cnt in over.head(10).items()])
                    return U._fail(
                        ctx,
                        "Stage9 capacity hard gate failed: "
                        f"{len(over)} pole(s) exceed max_cust_per_pole={int(max_cust_per_pole)} "
                        f"(sample: {top})",
                    )
        except Exception as _cap_gate_e:
            return U._fail(ctx, f"Stage9 capacity gate check failed: {_cap_gate_e}")

        # NOTE: Removed file-level shortest-only dedupe here because it can override capacity-aware decisions.
        # svc_rows/cust_rows are already hard-enforced in the final sweep.

        ex = ex.set_geometry("geometry")

        root_id_set: Set[str] = set(root_id_set_keep)
        splinter_max_m = min(15.0, max(5.0, U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0) * 0.4))
        if trim_freeze_topology:
            ctx["stage9_splinter_edges_dropped"] = 0
            ctx["stage9_splinter_poles_dropped"] = 0
        else:
            try:
                poles, net, n_splinter_edges, n_splinter_poles = _prune_unserved_feeder_splinters(
                    ctx,
                    poles,
                    net,
                    cust_out,
                    root_ids=root_id_set,
                    max_len_m=float(splinter_max_m),
                )
                ctx["stage9_splinter_edges_dropped"] = int(n_splinter_edges)
                ctx["stage9_splinter_poles_dropped"] = int(n_splinter_poles)
            except Exception as _sp_e:
                U._log(ctx, f"Stage9: anti-splinter prune skipped due to error: {_sp_e}")

        if (not trim_freeze_topology) and net is not None and not net.empty:
            try:
                net_preview_source = net.copy()
                # Cleanup rule: do not create junction poles in Stage9.
                ctx["stage9_crossings_detected_pre_split"] = 0
                ctx["stage9_crossings_split"] = 0
                ctx["stage9_crossing_junction_poles_added"] = 0
                U._log(ctx, "Stage9: crossing split into new junction poles is disabled (pole creation limited to Stage5/Stage6).")

                net, cycle_report = NTRUTH.enforce_radial_no_cycles(net, strict_trunk_priority=True)
                ctx["stage9_cycle_count_before"] = int(cycle_report.get("cycle_count_before", 0))
                ctx["stage9_cycle_edges_removed"] = int(cycle_report.get("cycle_edges_removed", 0))
                if int(cycle_report.get("cycle_edges_removed", 0)) > 0:
                    U._log(
                        ctx,
                        f"Stage9: removed cycle edges to enforce no-loop rule "
                        f"(cycles_before={cycle_report.get('cycle_count_before', 0)}, edges_removed={cycle_report.get('cycle_edges_removed', 0)}).",
                    )

                net_cross, cross_report = NTRUTH.enforce_no_unsnapped_crossings(net, strict_trunk_priority=True)
                net = net_cross
                ctx["stage9_crossing_pairs_detected"] = int(cross_report.get("crossing_pairs_detected", 0))
                ctx["stage9_crossing_edges_removed"] = int(cross_report.get("crossing_edges_removed", 0))
                if int(cross_report.get("crossing_edges_removed", 0)) > 0:
                    U._log(
                        ctx,
                        "Stage9: removed geometric crossing edges to enforce clean radial geometry "
                        f"(pairs_detected={cross_report.get('crossing_pairs_detected', 0)}, "
                        f"edges_removed={cross_report.get('crossing_edges_removed', 0)}).",
                    )

                cycle_trunk_removed = [
                    r
                    for r in (cycle_report.get("removed_edge_records") or [])
                    if int((r or {}).get("is_trunk", 0) or 0) == 1
                ]
                cross_trunk_removed = [
                    r
                    for r in (cross_report.get("removed_edge_records") or [])
                    if int((r or {}).get("is_trunk", 0) or 0) == 1
                ]
                total_trunk_removed = int(len(cycle_trunk_removed) + len(cross_trunk_removed))
                ctx["stage9_trunk_edges_removed_cycle"] = int(len(cycle_trunk_removed))
                ctx["stage9_trunk_edges_removed_crossing"] = int(len(cross_trunk_removed))
                if total_trunk_removed > 0:
                    def _lbl(rec: Dict[str, Any]) -> str:
                        a = str((rec or {}).get("a", "") or "").strip()
                        b = str((rec or {}).get("b", "") or "").strip()
                        reason = str((rec or {}).get("reason", "") or "").strip().lower()
                        return f"{reason}:{min(a, b)}<->{max(a, b)}"

                    remove_edges = []
                    for rec in (cycle_trunk_removed + cross_trunk_removed):
                        a = str((rec or {}).get("a", "") or "").strip()
                        b = str((rec or {}).get("b", "") or "").strip()
                        if a and b and a != b:
                            remove_edges.append(tuple(sorted([a, b])))

                    labels = sorted([_lbl(r) for r in cycle_trunk_removed + cross_trunk_removed])
                    req_raw = "STAGE9_TRUNK_REMOVAL|" + "|".join(labels)
                    req_id = "TRUNKMUT-" + hashlib.sha1(req_raw.encode("utf-8")).hexdigest()[:12]

                    approvals = ctx.get("trunk_mutation_approvals", {})
                    approved = bool(
                        isinstance(approvals, dict)
                        and (
                            (isinstance(approvals.get(req_id), dict) and int((approvals.get(req_id) or {}).get("approved", 0) or 0) == 1)
                            or (not isinstance(approvals.get(req_id), dict) and int(approvals.get(req_id) or 0) == 1)
                        )
                    )

                    payload = {
                        "request_id": req_id,
                        "stage": "Stage 9",
                        "add_count": 0,
                        "remove_count": int(total_trunk_removed),
                        "add_edges_sample": [],
                        "remove_edges_sample": labels[:12],
                    }
                    try:
                        preview_payload = TPVIEW.write_trunk_mutation_preview(
                            ctx,
                            net_preview_source,
                            request_id=req_id,
                            stage_label="Stage 9",
                            remove_edges=remove_edges,
                        )
                        if isinstance(preview_payload, dict) and preview_payload:
                            payload.update(preview_payload)
                    except Exception as _pv_e:
                        U._log(ctx, f"Stage9: trunk mutation preview generation skipped: {_pv_e}")
                    ctx["stage9_trunk_mutation_pending"] = payload
                    if not approved:
                        return U._need_user_input(
                            ctx,
                            "TRUNK_MUTATION_APPROVAL",
                            "Stage9 needs to remove trunk edge(s) while enforcing topology. Approval is required before continuing.",
                            payload,
                        )
                    U._log(
                        ctx,
                        f"Stage9: trunk mutation approval accepted (request_id={req_id}, remove={total_trunk_removed}).",
                    )

                # Hard gate: no residual unsnapped crossings.
                _tmp_net, rem_report = NTRUTH.enforce_no_unsnapped_crossings(net.copy(), strict_trunk_priority=True)
                rem_pairs = int(rem_report.get("crossing_pairs_detected", 0))
                ctx["stage9_residual_crossing_pairs"] = int(rem_pairs)
                if rem_pairs > 0:
                    return U._fail(
                        ctx,
                        "Stage9 strict topology gate failed: "
                        f"residual unsnapped crossings remain ({rem_pairs}).",
                    )

                # Re-run cycle prune after crossing operations and assert radial result.
                net, cycle_report_post = NTRUTH.enforce_radial_no_cycles(net, strict_trunk_priority=True)
                ctx["stage9_cycle_edges_removed_post_cross"] = int(cycle_report_post.get("cycle_edges_removed", 0))
                if int(cycle_report_post.get("cycle_edges_removed", 0)) > 0:
                    U._log(
                        ctx,
                        "Stage9: removed additional cycle edges after crossing handling "
                        f"(cycles_before={cycle_report_post.get('cycle_count_before', 0)}, "
                        f"edges_removed={cycle_report_post.get('cycle_edges_removed', 0)}).",
                    )
            except Exception as _cy_e:
                return U._fail(ctx, f"Stage9 strict topology enforcement failed: {_cy_e}")

        post_floating_topology_mutations = 0
        for _mut_key in (
            "stage9_endpoint_dropped_missing",
            "stage9_endpoint_dropped_unknown",
            "stage9_endpoint_dropped_self",
            "stage9_kinks_collapsed",
            "stage9_served_leaf_edges_collapsed",
            "stage9_splinter_edges_dropped",
            "stage9_cycle_edges_removed",
            "stage9_crossing_edges_removed",
            "stage9_cycle_edges_removed_post_cross",
        ):
            try:
                post_floating_topology_mutations += int(ctx.get(_mut_key, 0) or 0)
            except Exception:
                pass
        ctx["stage9_post_floating_topology_mutations"] = int(post_floating_topology_mutations)

        if (
            (not trim_freeze_topology)
            and int(post_floating_topology_mutations) > 0
            and net is not None
            and not net.empty
        ):
            try:
                poles, net, svc_rows, cust_rows, post_top_guard = _demote_served_customers_outside_main_component(
                    ctx,
                    poles,
                    net,
                    svc_rows,
                    cust_rows,
                    tag="post_strict_topology",
                    reason="post_strict_topology_disconnected",
                )
                ctx["stage9_post_topology_served_island_groups"] = int(post_top_guard.get("groups", 0))
                ctx["stage9_post_topology_served_island_poles"] = int(post_top_guard.get("poles", 0))
                ctx["stage9_post_topology_services_demoted"] = int(post_top_guard.get("services_demoted", 0))
                ctx["stage9_post_topology_poles_pruned"] = int(post_top_guard.get("poles_pruned", 0))
                ctx["stage9_post_topology_edges_pruned"] = int(post_top_guard.get("edges_pruned", 0))
                ctx["stage9_post_topology_main_component_mode"] = str(post_top_guard.get("main_component_mode", ""))
                for cid in post_top_guard.get("demoted_customers", []) or []:
                    crow = next((r for r in cust_rows if _clean_stage9_pid(r.get("cust_id")) == str(cid)), None)
                    geom = _as_point((crow or {}).get("geometry")) if crow else Point(float("nan"), float("nan"))
                    ex = _upsert_exception(
                        ex,
                        {
                            "cust_id": str(cid),
                            "status": "NO_PATH",
                            "reason": "post_strict_topology_disconnected",
                            "ext_m": 0.0,
                            "add_p": 0,
                            "dist_m": 0.0,
                            "geometry": geom,
                        },
                    )
                if int(post_top_guard.get("services_demoted", 0) or 0) > 0:
                    svc_gdf = (
                        gpd.GeoDataFrame(svc_rows, geometry="geometry", crs=f"EPSG:{epsg}")
                        if svc_rows
                        else _empty_gdf(["cust_id", "pole_id", "len_m", "geometry"], epsg)
                    )
                    cust_out = (
                        gpd.GeoDataFrame(cust_rows, geometry="geometry", crs=f"EPSG:{epsg}")
                        if cust_rows
                        else _empty_gdf(["cust_id", "pole_id", "served", "svc_len_m", "svc_exc", "status", *CV.DERIVED_FIELDS, "geometry"], epsg)
                    )
            except Exception as _guard_e:
                return U._fail(ctx, f"Stage9 final served-island topology guard failed: {_guard_e}")
        else:
            ctx["stage9_post_topology_served_island_groups"] = 0
            ctx["stage9_post_topology_served_island_poles"] = 0
            ctx["stage9_post_topology_services_demoted"] = 0
            ctx["stage9_post_topology_poles_pruned"] = 0
            ctx["stage9_post_topology_edges_pruned"] = 0

        # --------------------
        # Rooted reachability validation
        # --------------------
        enforce_rooted_service_validation = bool(
            int(
                params.get(
                    "enforce_rooted_service_validation",
                    ctx.get("enforce_rooted_service_validation", 0) or 0,
                )
                or 0
            )
        )
        ctx["stage9_enforce_rooted_service_validation"] = int(enforce_rooted_service_validation)
        if root_pole_ids:
            truth = NTRUTH.build_network_truth(poles, net, cust_out, root_pole_ids)
            unrooted_served = set(truth.get("served_customers_unrooted", []))
            if unrooted_served:
                if enforce_rooted_service_validation:
                    U._log(
                        ctx,
                        f"Stage9: rooted validation demoting {len(unrooted_served)} served customer(s) to NO_PATH because their assigned poles are not reachable from the source roots."
                    )
                    if not svc_gdf.empty and "cust_id" in svc_gdf.columns:
                        svc_gdf = svc_gdf.loc[~svc_gdf["cust_id"].astype(str).isin(unrooted_served)].copy()
                    if not cust_out.empty and "cust_id" in cust_out.columns:
                        mask = cust_out["cust_id"].astype(str).isin(unrooted_served)
                        cust_out.loc[mask, "served"] = 0
                        cust_out.loc[mask, "status"] = "NO_PATH"
                        if "svc_exc" in cust_out.columns:
                            cust_out.loc[mask, "svc_exc"] = 1
                        if "svc_len_m" in cust_out.columns:
                            cust_out.loc[mask, "svc_len_m"] = None
                        if "pole_id" in cust_out.columns:
                            cust_out.loc[mask, "pole_id"] = ""
                    for cid in sorted(unrooted_served):
                        crow = cust_out.loc[cust_out["cust_id"].astype(str) == cid]
                        geom = _as_point(crow.geometry.iloc[0]) if len(crow) > 0 else Point(float("nan"), float("nan"))
                        ex = _upsert_exception(
                            ex,
                            {
                                "cust_id": cid,
                                "status": "NO_PATH",
                                "reason": "rooted_validation_failed",
                                "ext_m": 0.0,
                                "add_p": 0,
                                "dist_m": 0.0,
                                "geometry": geom,
                            },
                        )
                    truth = NTRUTH.build_network_truth(poles, net, cust_out, root_pole_ids)
                else:
                    U._log(
                        ctx,
                        "Stage9 WARNING: rooted validation found "
                        f"{len(unrooted_served)} served customer(s) without source-root path; "
                        "keeping service cables because enforce_rooted_service_validation=0."
                    )
            if enforce_rooted_service_validation and (not trim_freeze_topology):
                svc_rows_root = svc_gdf.to_dict("records") if not svc_gdf.empty else []
                cust_rows_root = cust_out.to_dict("records") if not cust_out.empty else []
                poles, net, svc_rows_root, cust_rows_root, n_root_inline_rescued, root_inline_cids = _rescue_near_line_customers_with_inline_taps(
                    ctx,
                    poles,
                    net,
                    svc_rows_root,
                    cust_rows_root,
                    epsg=int(epsg),
                    thr_lenient_m=float(thr_lenient),
                    max_cust_per_pole=int(max_cust_per_pole),
                    service_pole_policy=str(service_pole_policy),
                    eligible_status_prefixes=("OUTLIER", "NO_PATH"),
                )
                ctx["stage9_root_validation_inline_tap_rescued"] = int(n_root_inline_rescued)
                for cid in root_inline_cids:
                    ex = _delete_exception_if_not_remote(ex, cid)
                if int(n_root_inline_rescued) > 0:
                    svc_rows_root, cust_rows_root, n_root_inline_drop, n_root_inline_rebuilt = _final_sanitize_service_outputs(
                        ctx=ctx,
                        poles=poles,
                        svc_rows=svc_rows_root,
                        cust_rows=cust_rows_root,
                        thr_lenient_m=float(thr_lenient),
                    )
                    ctx["stage9_root_inline_svc_dropped"] = int(n_root_inline_drop)
                    ctx["stage9_root_inline_geom_rebuilt"] = int(n_root_inline_rebuilt)
                    svc_gdf = (
                        gpd.GeoDataFrame(svc_rows_root, geometry="geometry", crs=f"EPSG:{epsg}")
                        if svc_rows_root
                        else _empty_gdf(["cust_id", "pole_id", "len_m", "geometry"], epsg)
                    )
                    cust_out = (
                        gpd.GeoDataFrame(cust_rows_root, geometry="geometry", crs=f"EPSG:{epsg}")
                        if cust_rows_root
                        else _empty_gdf(["cust_id", "pole_id", "served", "svc_len_m", "svc_exc", "status", *CV.DERIVED_FIELDS, "geometry"], epsg)
                    )
                    truth = NTRUTH.build_network_truth(poles, net, cust_out, root_pole_ids)
            else:
                ctx["stage9_root_validation_inline_tap_rescued"] = 0
            if enforce_rooted_service_validation and _current_feeder_generation_mode(ctx) == "DENSITY_SPINE":
                svc_rows_post = svc_gdf.to_dict("records") if not svc_gdf.empty else []
                cust_rows_post = cust_out.to_dict("records") if not cust_out.empty else []

                poles, net, svc_rows_post, cust_rows_post, prune_stats = _prune_non_rooted_network_components(
                    ctx,
                    poles,
                    net,
                    svc_rows_post,
                    cust_rows_post,
                    root_pole_ids=root_pole_ids,
                    demote_status="NO_PATH",
                )
                ctx["stage9_post_root_pruned_poles"] = int(prune_stats.get("dropped_poles", 0))
                ctx["stage9_post_root_pruned_edges"] = int(prune_stats.get("dropped_edges", 0))
                ctx["stage9_post_root_pruned_services"] = int(prune_stats.get("dropped_service_rows", 0))
                for cid in prune_stats.get("demoted_customers", []) or []:
                    crow = next((r for r in cust_rows_post if str(r.get("cust_id", "") or "") == str(cid)), None)
                    geom = _as_point((crow or {}).get("geometry")) if crow else Point(float("nan"), float("nan"))
                    ex = _upsert_exception(
                        ex,
                        {
                            "cust_id": str(cid),
                            "status": "NO_PATH",
                            "reason": "rooted_component_pruned",
                            "ext_m": 0.0,
                            "add_p": 0,
                            "dist_m": 0.0,
                            "geometry": geom,
                        },
                    )

                svc_rows_post, cust_rows_post, n_post_root_rescued, rescued_post_root_cids = _rescue_outliers_to_reachable_poles(
                    ctx,
                    poles,
                    net,
                    svc_rows_post,
                    cust_rows_post,
                    max_cust_per_pole=int(max_cust_per_pole),
                    thr_lenient_m=float(thr_lenient),
                    eligible_status_prefixes=("OUTLIER", "NO_PATH"),
                )
                ctx["stage9_post_root_existing_pole_rescued"] = int(n_post_root_rescued)
                for cid in rescued_post_root_cids:
                    ex = _delete_exception_if_not_remote(ex, cid)

                if trim_freeze_topology:
                    ctx["stage9_post_root_inline_tap_rescued"] = 0
                else:
                    poles, net, svc_rows_post, cust_rows_post, n_post_root_inline_rescued, post_root_inline_cids = _rescue_near_line_customers_with_inline_taps(
                        ctx,
                        poles,
                        net,
                        svc_rows_post,
                        cust_rows_post,
                        epsg=int(epsg),
                        thr_lenient_m=float(thr_lenient),
                        max_cust_per_pole=int(max_cust_per_pole),
                        service_pole_policy=str(service_pole_policy),
                        eligible_status_prefixes=("OUTLIER", "NO_PATH"),
                    )
                    ctx["stage9_post_root_inline_tap_rescued"] = int(n_post_root_inline_rescued)
                    for cid in post_root_inline_cids:
                        ex = _delete_exception_if_not_remote(ex, cid)

                poles, net, svc_rows_post, cust_rows_post, n_near_line_rescued, near_line_rescued_cids = _rescue_near_line_customers_with_service_poles(
                    ctx,
                    poles,
                    net,
                    svc_rows_post,
                    cust_rows_post,
                    epsg=int(epsg),
                    thr_lenient_m=float(thr_lenient),
                    service_pole_policy=str(service_pole_policy),
                )
                ctx["stage9_post_root_near_line_rescued"] = int(n_near_line_rescued)
                for cid in near_line_rescued_cids:
                    ex = _delete_exception_if_not_remote(ex, cid)

                svc_rows_post, cust_rows_post, n_post_root_drop, n_post_root_rebuilt = _final_sanitize_service_outputs(
                    ctx=ctx,
                    poles=poles,
                    svc_rows=svc_rows_post,
                    cust_rows=cust_rows_post,
                    thr_lenient_m=float(thr_lenient),
                )
                ctx["stage9_post_root_svc_dropped"] = int(n_post_root_drop)
                ctx["stage9_post_root_geom_rebuilt"] = int(n_post_root_rebuilt)

                svc_pole_ids_post = set(
                    str(r.get("pole_id", "") or "").strip()
                    for r in svc_rows_post
                    if str(r.get("pole_id", "") or "").strip()
                )
                poles, net, n_post_root_swept = _sweep_unconnected_poles(
                    ctx,
                    poles,
                    net,
                    svc_pole_ids_post,
                    root_ids=set(str(x).strip() for x in root_pole_ids if str(x).strip()),
                )
                ctx["stage9_post_root_swept_poles"] = int(n_post_root_swept)

                svc_gdf = (
                    gpd.GeoDataFrame(svc_rows_post, geometry="geometry", crs=f"EPSG:{epsg}")
                    if svc_rows_post
                    else _empty_gdf(["cust_id", "pole_id", "len_m", "geometry"], epsg)
                )
                cust_out = (
                    gpd.GeoDataFrame(cust_rows_post, geometry="geometry", crs=f"EPSG:{epsg}")
                    if cust_rows_post
                    else _empty_gdf(["cust_id", "pole_id", "served", "svc_len_m", "svc_exc", "status", *CV.DERIVED_FIELDS, "geometry"], epsg)
                )

                truth = NTRUTH.build_network_truth(poles, net, cust_out, root_pole_ids)
                residual_unrooted = set(truth.get("served_customers_unrooted", []))
                if residual_unrooted:
                    U._log(
                        ctx,
                        "Stage9: post-root density-spine rescue still left "
                        f"{len(residual_unrooted)} unrooted served customer(s); demoting and pruning them.",
                    )
                    if not svc_gdf.empty and "cust_id" in svc_gdf.columns:
                        svc_gdf = svc_gdf.loc[~svc_gdf["cust_id"].astype(str).isin(residual_unrooted)].copy()
                    if not cust_out.empty and "cust_id" in cust_out.columns:
                        mask = cust_out["cust_id"].astype(str).isin(residual_unrooted)
                        cust_out.loc[mask, "served"] = 0
                        cust_out.loc[mask, "status"] = "NO_PATH"
                        if "svc_exc" in cust_out.columns:
                            cust_out.loc[mask, "svc_exc"] = 1
                        if "svc_len_m" in cust_out.columns:
                            cust_out.loc[mask, "svc_len_m"] = None
                        if "pole_id" in cust_out.columns:
                            cust_out.loc[mask, "pole_id"] = ""
                    for cid in sorted(residual_unrooted):
                        crow = cust_out.loc[cust_out["cust_id"].astype(str) == cid]
                        geom = _as_point(crow.geometry.iloc[0]) if len(crow) > 0 else Point(float("nan"), float("nan"))
                        ex = _upsert_exception(
                            ex,
                            {
                                "cust_id": cid,
                                "status": "NO_PATH",
                                "reason": "rooted_validation_failed_post_rescue",
                                "ext_m": 0.0,
                                "add_p": 0,
                                "dist_m": 0.0,
                                "geometry": geom,
                            },
                        )

                    svc_rows_post = svc_gdf.to_dict("records") if not svc_gdf.empty else []
                    cust_rows_post = cust_out.to_dict("records") if not cust_out.empty else []
                    poles, net, svc_rows_post, cust_rows_post, prune_stats2 = _prune_non_rooted_network_components(
                        ctx,
                        poles,
                        net,
                        svc_rows_post,
                        cust_rows_post,
                        root_pole_ids=root_pole_ids,
                        demote_status="NO_PATH",
                    )
                    ctx["stage9_post_root_second_pruned_poles"] = int(prune_stats2.get("dropped_poles", 0))
                    ctx["stage9_post_root_second_pruned_edges"] = int(prune_stats2.get("dropped_edges", 0))
                    svc_rows_post, cust_rows_post, _, _ = _final_sanitize_service_outputs(
                        ctx=ctx,
                        poles=poles,
                        svc_rows=svc_rows_post,
                        cust_rows=cust_rows_post,
                        thr_lenient_m=float(thr_lenient),
                    )
                    svc_gdf = (
                        gpd.GeoDataFrame(svc_rows_post, geometry="geometry", crs=f"EPSG:{epsg}")
                        if svc_rows_post
                        else _empty_gdf(["cust_id", "pole_id", "len_m", "geometry"], epsg)
                    )
                    cust_out = (
                        gpd.GeoDataFrame(cust_rows_post, geometry="geometry", crs=f"EPSG:{epsg}")
                        if cust_rows_post
                        else _empty_gdf(["cust_id", "pole_id", "served", "svc_len_m", "svc_exc", "status", *CV.DERIVED_FIELDS, "geometry"], epsg)
                    )
                    truth = NTRUTH.build_network_truth(poles, net, cust_out, root_pole_ids)
            ctx["network_truth_path"] = NTRUTH.update_network_truth(
                ctx,
                {
                    "stage9": {
                        "root_pole_ids": truth["root_pole_ids"],
                        "served_rooted_count": truth["served_customers_rooted_count"],
                        "served_unrooted_count": truth["served_customers_unrooted_count"],
                        "components": truth["components"],
                    },
                    "network_truth": truth,
                },
            )
            ctx["stage9_rooted_served_count"] = int(truth["served_customers_rooted_count"])
            ctx["stage9_unrooted_served_count"] = int(truth["served_customers_unrooted_count"])
        else:
            U._log(ctx, "Stage9 WARNING: rooted validation skipped because no root pole ids were available from earlier stages.")

        out_svc = os.path.join(ctx["final_dir"], "svc_cbl.shp")
        out_cust = os.path.join(ctx["final_dir"], "cust_out.shp")
        out_ex = os.path.join(ctx["final_dir"], "exceptions.shp")

        # Write poles (always, because we may have dropped floating poles)
        try:
            try:
                poles, cust_poly_report = U.enforce_poles_outside_customer_polygons(poles, ctx, epsg)
                if int(cust_poly_report.get("moved_count", 0) or 0) > 0:
                    U._log(
                        ctx,
                        "Stage9: moved "
                        f"{int(cust_poly_report['moved_count'])} pole(s) outside customer polygon footprint(s) "
                        f"(source={cust_poly_report.get('source_path', '')}).",
                    )
            except Exception as _cust_poly_e:
                U._log(ctx, f"Stage9: WARNING: customer polygon pole guard skipped: {_cust_poly_e}")

            poles = _normalise_blank_pole_engineering_defaults(poles)
            U._write_shp(poles, poles_path)
            U._log(
                ctx,
                f"Stage9: updated poles_all.shp (cluster_poles_added={added_cluster_poles}, floating_served_poles_dropped={n_fix4_drop})",
            )
        except Exception as _pe:
            U._log(ctx, f"Stage9: WARNING: could not write poles_all.shp: {_pe}")

        # Write network if we edited it (floating drops remove edges)
        if net is not None and net_path:
            try:
                U._write_shp(net, net_path)
                ctx["net_lns_shp"] = net_path
                U._log(ctx, f"Stage9: updated network lines file after topology updates: {os.path.basename(net_path)}")
                mirror_paths = []
                final_dir = str(ctx.get("final_dir") or "").strip()
                inter_dir = str(ctx.get("inter_dir") or "").strip()
                if final_dir:
                    mirror_paths.append(os.path.join(final_dir, "net_lns.shp"))
                if inter_dir:
                    mirror_paths.append(os.path.join(inter_dir, "net_lns_work.shp"))
                    mirror_paths.append(os.path.join(inter_dir, "net_work.shp"))
                for mirror in mirror_paths:
                    if not mirror:
                        continue
                    if os.path.abspath(mirror) == os.path.abspath(net_path):
                        continue
                    try:
                        U._write_shp(net, mirror)
                    except Exception as _mirror_e:
                        U._log(
                            ctx,
                            f"Stage9: WARNING: could not mirror updated network lines to {os.path.basename(mirror)}: {_mirror_e}",
                        )
            except Exception as _ne:
                U._log(ctx, f"Stage9: WARNING: could not write network lines file: {_ne}")

        try:
            if not svc_gdf.empty and "cust_id" in svc_gdf.columns:
                vc = svc_gdf["cust_id"].astype(str).value_counts()
                dup_ids = vc[vc > 1].index.tolist()
                if dup_ids:
                    U._log(ctx, f"Stage9 ERROR-LIKE WARNING: duplicate cust_id(s) in final svc_gdf: {dup_ids[:20]}")
        except Exception as _e:
            U._log(ctx, f"Stage9: WARNING: duplicate-cust diagnostic failed: {_e}")


        U._write_shp(svc_gdf, out_svc)
        U._write_shp(cust_out, out_cust)
        U._write_shp(ex, out_ex)

        ctx["stage9_svc_cbl_shp"] = out_svc
        ctx["stage9_cust_out_shp"] = out_cust
        ctx["stage9_exceptions_shp"] = out_ex

        ctx["svc_cbl_shp"] = out_svc
        ctx["cust_out_shp"] = out_cust
        ctx["exceptions_shp"] = out_ex

        ctx["stage9_cluster_poles_added"] = int(added_cluster_poles)
        ctx["stage9_max_cust_per_pole"] = int(max_cust_per_pole)
        ctx["stage9_thr_strict_m"] = float(thr_strict)
        ctx["stage9_thr_lenient_m"] = float(thr_lenient)
        ctx["stage9_cluster_service_min_n"] = int(cluster_min_n)
        ctx["stage9_service_pole_policy"] = str(service_pole_policy)
        ctx["stage9_feeder_pole_merge_dist_m"] = float(feeder_merge_dist_m)
        ctx["stage9_crossing_split_eps_m"] = float(crossing_split_eps_m)
        ctx["stage9_served_leaf_collapse_len_m"] = float(served_leaf_collapse_len_m)
        ctx["stage9_feeder_overlap_groups_merged"] = int(n_feed_groups)
        ctx["stage9_feeder_poles_merged"] = int(n_feed_poles_merged)
        ctx["stage9_span_edges_before"] = int(span_stats.get("edges_before", 0))
        ctx["stage9_span_edges_after"] = int(span_stats.get("edges_after", 0))
        ctx["stage9_span_edges_split"] = int(span_stats.get("edges_split", 0))
        ctx["stage9_span_new_poles_added"] = int(span_stats.get("new_poles_added", 0))
        ctx["stage9_span_max_before_m"] = float(span_stats.get("max_len_before_m", 0.0))
        ctx["stage9_span_max_after_m"] = float(span_stats.get("max_len_after_m", 0.0))
        ctx["stage9_span_violations_after"] = int(span_stats.get("over_limit_after", 0))
        ctx["stage9_preflight_endpoint_poles_rebuilt"] = int(preflight_rebuilt_endpoint_poles)
        ctx["stage9_preflight_components_requested"] = int(reconnect_stats.get("components_requested", 0))
        ctx["stage9_preflight_components_connected"] = int(reconnect_stats.get("components_connected", 0))
        ctx["stage9_preflight_components_failed"] = int(reconnect_stats.get("components_failed", 0))
        ctx["stage9_preflight_junction_poles_added"] = int(reconnect_stats.get("junction_poles_added", 0))
        ctx["stage9_preflight_bridge_edges_added"] = int(reconnect_stats.get("bridge_edges_added", 0))

        # kept for compatibility
        ctx["stage9_service_pole_merge_dist_m"] = float(merge_dist_m)
        ctx["stage9_service_poles_merged"] = int(n_merged)
        ctx["stage9_service_poles_dropped_zero"] = int(n_zero_dropped)
        ctx["stage9_swept_unconnected_poles"] = int(n_swept)

        # final sweep stats
        ctx["stage9_floating_poles_connected"] = int(n_fix4_conn)
        ctx["stage9_floating_poles_dropped"] = int(n_fix4_drop)
        ctx["stage9_dupe_service_lines_dropped"] = int(n_svc_dupes_final)

        final_served_count = 0
        final_outlier_count = 0
        final_remote_count = 0
        final_no_path_count = 0
        if not cust_out.empty:
            if "served" in cust_out.columns:
                final_served_count = int(pd.to_numeric(cust_out["served"], errors="coerce").fillna(0).astype(int).eq(1).sum())
            if "status" in cust_out.columns:
                status_ser = cust_out["status"].astype(str).str.upper().str.strip()
                final_outlier_count = int(status_ser.isin(["OUTLIER", "OUTLIER_FLOATING_POLE"]).sum())
                final_remote_count = int((status_ser == "REMOTE_EX").sum())
                final_no_path_count = int((status_ser == "NO_PATH").sum())

        ctx["stage9_final_served_count"] = int(final_served_count)
        ctx["stage9_final_outlier_count"] = int(final_outlier_count)
        ctx["stage9_final_remote_count"] = int(final_remote_count)
        ctx["stage9_final_no_path_count"] = int(final_no_path_count)

        U._log(ctx, f"Stage9: wrote svc_cbl.shp (n={len(svc_gdf)})")
        U._log(ctx, f"Stage9: wrote cust_out.shp (n={len(cust_out)})")
        U._log(ctx, f"Stage9: wrote/updated exceptions.shp (n={len(ex)})")
        U._log(
            ctx,
            f"Stage9: served={final_served_count}, outliers={final_outlier_count}, remote_excluded={final_remote_count}, no_path={final_no_path_count}, geom_fail={geom_fail}, "
            f"cluster_poles_added={added_cluster_poles}, floating_poles_dropped={n_fix4_drop}, dup_svc_dropped={n_svc_dupes_final}",
        )

        U._write_json(ctx["run_settings_path"], ctx)
        return {**ctx, "status": "OK"}

    except Exception as e:
        try:
            U._log(ctx, f"Stage9 EXCEPTION: {type(e).__name__}: {e}")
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
        print("Stage 9 failed:", out.get("error"))
        return 1

    print("Stage 9 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
