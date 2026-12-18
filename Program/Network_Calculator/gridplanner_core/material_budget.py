from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import geopandas as gpd

from gridplanner_core import customer_value as CV


LIMIT_KEYS: Dict[str, Tuple[str, ...]] = {
    "trunk_cable_m": ("max_trunk_cable_m", "max_trunk_m"),
    "feeder_cable_m": ("max_feeder_cable_m", "max_feeder_m"),
    "service_cable_m": ("max_service_cable_m", "max_service_m_total", "max_total_service_m", "max_service_wire_m"),
    "total_poles": ("max_poles", "max_total_poles"),
    "trunk_poles": ("max_trunk_poles",),
    "feeder_poles": ("max_feeder_poles",),
    "service_poles": ("max_service_poles",),
    "stays": ("max_stay_assemblies", "max_stays"),
    "meters": ("max_customer_meters", "max_meters"),
    "pme_kits": ("max_pme_kits",),
    "surge_arrestor_kits": ("max_surge_arrestor_kits",),
    "one_phase_meters": ("max_1ph_meters",),
    "three_phase_meters": ("max_3ph_meters",),
    "ready_boards_1ph_16a": ("max_ready_boards_1ph_16a",),
    "ready_boards_1ph_32a": ("max_ready_boards_1ph_32a",),
    "ready_boards_3ph_32a": ("max_ready_boards_3ph_32a",),
    "struts": ("max_struts",),
    "security_lights": ("max_security_lights",),
}

MATERIAL_MODES = {"warn_only", "strict_cap", "maximize_coverage"}


def normalize_material_mode(params: Dict[str, Any] | None) -> str:
    params = params or {}
    mode = str(params.get("material_mode", "warn_only") or "warn_only").strip().lower()
    return mode if mode in MATERIAL_MODES else "warn_only"


def is_enforcing(params: Dict[str, Any] | None) -> bool:
    return normalize_material_mode(params) in {"strict_cap", "maximize_coverage"}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v in (None, ""):
            return default
        out = float(v)
        if not math.isfinite(out):
            return default
        return out
    except Exception:
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        if v in (None, ""):
            return default
        return int(float(v))
    except Exception:
        return default


def _first_present(params: Dict[str, Any], keys: Sequence[str]) -> Tuple[Optional[str], Any]:
    for key in keys:
        if key in params and params.get(key) not in (None, ""):
            return key, params.get(key)
    return None, 0


def _limit_value(params: Dict[str, Any], keys: Sequence[str]) -> Optional[float]:
    key, raw = _first_present(params, keys)
    val = _safe_float(raw, 0.0)
    if val <= 0.0:
        return None
    waste_pct = max(0.0, _safe_float(params.get("cable_waste_pct", params.get("material_waste_pct", 0.0)), 0.0))
    if key and (key.endswith("_m") or "cable_m" in key) and waste_pct > 0.0:
        val = val / (1.0 + waste_pct / 100.0)
    return float(val)


def limits_from_params(params: Dict[str, Any] | None) -> Dict[str, Optional[float]]:
    params = params or {}
    limits = {metric: _limit_value(params, param_keys) for metric, param_keys in LIMIT_KEYS.items()}
    reserve_poles = max(0, _safe_int(params.get("reserve_poles", 0), 0))
    reserve_cable_m = max(0.0, _safe_float(params.get("reserve_cable_m", 0.0), 0.0))
    for metric in ("total_poles", "trunk_poles", "feeder_poles", "service_poles"):
        if limits.get(metric) is not None:
            limits[metric] = max(0.0, float(limits[metric] or 0.0) - float(reserve_poles))
    for metric in ("trunk_cable_m", "feeder_cable_m", "service_cable_m"):
        if limits.get(metric) is not None:
            limits[metric] = max(0.0, float(limits[metric] or 0.0) - float(reserve_cable_m))
    return limits


def _sum_len(gdf: Optional[gpd.GeoDataFrame]) -> float:
    if gdf is None or gdf.empty:
        return 0.0
    try:
        return float(gdf.geometry.length.fillna(0).sum())
    except Exception:
        return 0.0


def _series_as_int(gdf: gpd.GeoDataFrame, name: str, default: int = 0):
    if name not in gdf.columns:
        return [default] * len(gdf)
    out: List[int] = []
    for v in gdf[name].tolist():
        out.append(_safe_int(v, default))
    return out


def _series_as_str(gdf: gpd.GeoDataFrame, name: str, default: str = ""):
    if name not in gdf.columns:
        return [default] * len(gdf)
    return [str(v if v is not None else default).strip() for v in gdf[name].tolist()]


def _truthy_count(gdf: Optional[gpd.GeoDataFrame], names: Iterable[str]) -> float:
    if gdf is None or gdf.empty:
        return 0.0
    for name in names:
        if name not in gdf.columns:
            continue
        count = 0
        for value in gdf[name].tolist():
            text = str(value if value is not None else "").strip().lower()
            if text in {"1", "true", "yes", "y", "required", "req", "security_light", "surge"}:
                count += 1
                continue
            if _safe_int(value, 0) > 0:
                count += 1
        return float(count)
    return 0.0


def _served_rows(cust_out: Optional[gpd.GeoDataFrame]) -> List[int]:
    if cust_out is None or cust_out.empty:
        return []
    if "served" in cust_out.columns:
        return [i for i, v in enumerate(cust_out["served"].tolist()) if _safe_int(v, 0) == 1]
    if "status" in cust_out.columns:
        return [i for i, s in enumerate(_series_as_str(cust_out, "status", "")) if s.upper() == "SERVED"]
    return list(range(len(cust_out)))


def _row_text(gdf: gpd.GeoDataFrame, row_index: int, names: Iterable[str]) -> str:
    parts: List[str] = []
    for name in names:
        if name in gdf.columns:
            try:
                parts.append(str(gdf.iloc[row_index][name] or ""))
            except Exception:
                pass
    return " ".join(parts).strip().lower()


def _count_phase_meters(cust_out: Optional[gpd.GeoDataFrame]) -> Tuple[float, float]:
    if cust_out is None or cust_out.empty:
        return 0.0, 0.0
    one_phase = 0
    three_phase = 0
    fields = ("phase", "phases", "meter_type", "connection_type", "conn_type", "service_type", "dw_type", "dwelling_type")
    for row_index in _served_rows(cust_out):
        text = _row_text(cust_out, row_index, fields)
        if any(token in text for token in ("3ph", "3-ph", "3 phase", "3-phase", "three", "commercial", "industrial")):
            three_phase += 1
        elif text:
            one_phase += 1
    return float(one_phase), float(three_phase)


def _count_ready_boards(cust_out: Optional[gpd.GeoDataFrame]) -> Tuple[float, float, float]:
    if cust_out is None or cust_out.empty:
        return 0.0, 0.0, 0.0
    rb_1ph_16a = 0
    rb_1ph_32a = 0
    rb_3ph_32a = 0
    fields = ("ready_board", "readyboard", "board_type", "connection_type", "conn_type", "service_type")
    for row_index in _served_rows(cust_out):
        text = _row_text(cust_out, row_index, fields)
        if not text:
            continue
        is_three = any(token in text for token in ("3ph", "3-ph", "3 phase", "3-phase", "three"))
        is_32 = "32" in text
        is_16 = "16" in text
        if is_three and is_32:
            rb_3ph_32a += 1
        elif is_16:
            rb_1ph_16a += 1
        elif is_32:
            rb_1ph_32a += 1
    return float(rb_1ph_16a), float(rb_1ph_32a), float(rb_3ph_32a)


def _count_support_types(
    supports_pts: Optional[gpd.GeoDataFrame],
    supports_lns: Optional[gpd.GeoDataFrame],
) -> Tuple[float, float]:
    support_layer = supports_lns if supports_lns is not None and not supports_lns.empty else supports_pts
    if support_layer is None or support_layer.empty:
        return 0.0, 0.0
    type_fields = [name for name in ("sup_type", "support_type", "type", "kind") if name in support_layer.columns]
    if not type_fields:
        return float(len(support_layer)), 0.0
    stays = 0
    struts = 0
    for row_index in range(len(support_layer)):
        text = _row_text(support_layer, row_index, type_fields)
        if "strut" in text:
            struts += 1
        else:
            stays += 1
    return float(stays), float(struts)


def usage_from_layers(
    *,
    poles: Optional[gpd.GeoDataFrame] = None,
    net: Optional[gpd.GeoDataFrame] = None,
    svc: Optional[gpd.GeoDataFrame] = None,
    supports_pts: Optional[gpd.GeoDataFrame] = None,
    supports_lns: Optional[gpd.GeoDataFrame] = None,
    pme_poles: Optional[gpd.GeoDataFrame] = None,
    cust_out: Optional[gpd.GeoDataFrame] = None,
) -> Dict[str, float]:
    stays, struts = _count_support_types(supports_pts, supports_lns)
    usage: Dict[str, float] = {
        "trunk_cable_m": 0.0,
        "feeder_cable_m": 0.0,
        "service_cable_m": _sum_len(svc),
        "total_poles": float(len(poles)) if poles is not None else 0.0,
        "trunk_poles": 0.0,
        "feeder_poles": 0.0,
        "service_poles": 0.0,
        "stays": stays,
        "meters": 0.0,
        "pme_kits": float(len(pme_poles)) if pme_poles is not None else 0.0,
        "surge_arrestor_kits": 0.0,
        "one_phase_meters": 0.0,
        "three_phase_meters": 0.0,
        "ready_boards_1ph_16a": 0.0,
        "ready_boards_1ph_32a": 0.0,
        "ready_boards_3ph_32a": 0.0,
        "struts": struts,
        "security_lights": 0.0,
    }
    if poles is not None and not poles.empty:
        roles = [s.upper() for s in _series_as_str(poles, "pole_role", "")]
        is_feeder = _series_as_int(poles, "is_feeder", 0)
        usage["trunk_poles"] = float(sum(1 for r in roles if r == "TRUNK"))
        usage["feeder_poles"] = float(sum(1 for r, f in zip(roles, is_feeder) if f == 1 or r == "FEEDER"))
        usage["service_poles"] = float(sum(1 for r in roles if r == "SERVICE"))
        if pme_poles is None:
            usage["pme_kits"] = _truthy_count(poles, ("pme", "is_pme", "pme_required", "earthing"))
        usage["surge_arrestor_kits"] = _truthy_count(poles, ("surge_arrestor", "surge_arrestor_required", "surge_required", "surge"))
        usage["security_lights"] = _truthy_count(poles, ("security_light", "security_lights", "light_required"))
    if net is not None and not net.empty:
        is_trunk = _series_as_int(net, "is_trunk", 0)
        kinds = [s.upper() for s in _series_as_str(net, "ln_kind", "")]
        for i, geom in enumerate(net.geometry.tolist()):
            try:
                length = float(getattr(geom, "length", 0.0) or 0.0)
            except Exception:
                length = 0.0
            trunk = (i < len(is_trunk) and is_trunk[i] == 1) or (i < len(kinds) and kinds[i] == "TRUNK")
            if trunk:
                usage["trunk_cable_m"] += length
            else:
                usage["feeder_cable_m"] += length
    if cust_out is not None and not cust_out.empty:
        usage["meters"] = float(len(_served_rows(cust_out)))
        usage["one_phase_meters"], usage["three_phase_meters"] = _count_phase_meters(cust_out)
        (
            usage["ready_boards_1ph_16a"],
            usage["ready_boards_1ph_32a"],
            usage["ready_boards_3ph_32a"],
        ) = _count_ready_boards(cust_out)
        usage["security_lights"] += _truthy_count(cust_out, ("security_light", "security_lights", "light_required"))
    return usage


def evaluate(usage: Dict[str, float], params: Dict[str, Any] | None) -> Dict[str, Any]:
    params = params or {}
    limits = limits_from_params(params)
    rows: Dict[str, Dict[str, Any]] = {}
    overages: Dict[str, float] = {}
    for metric, used in sorted(usage.items()):
        limit = limits.get(metric)
        remaining = None if limit is None else float(limit) - float(used)
        over = 0.0 if limit is None else max(0.0, float(used) - float(limit))
        rows[metric] = {
            "used": float(used),
            "limit": None if limit is None else float(limit),
            "remaining": remaining,
            "over": float(over),
        }
        if over > 1e-9:
            overages[metric] = float(over)
    status = "OVER_LIMIT" if overages else "OK"
    return {
        "mode": normalize_material_mode(params),
        "status": status,
        "limits": limits,
        "usage": usage,
        "items": rows,
        "overages": overages,
    }


def would_exceed(
    *,
    current: Dict[str, float],
    increments: Dict[str, float],
    params: Dict[str, Any] | None,
    metrics: Iterable[str],
) -> Tuple[bool, Dict[str, float]]:
    if not is_enforcing(params):
        return False, {}
    limits = limits_from_params(params)
    over: Dict[str, float] = {}
    for metric in metrics:
        limit = limits.get(metric)
        if limit is None:
            continue
        used = float(current.get(metric, 0.0) or 0.0) + float(increments.get(metric, 0.0) or 0.0)
        if used > float(limit) + 1e-9:
            over[metric] = used - float(limit)
    return bool(over), over


def write_reports(report: Dict[str, Any], final_dir: str) -> Tuple[str, str]:
    os.makedirs(final_dir, exist_ok=True)
    json_path = os.path.join(final_dir, "materials_budget_report.json")
    csv_path = os.path.join(final_dir, "materials_budget_report.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    try:
        if os.path.exists(csv_path):
            os.remove(csv_path)
    except Exception:
        pass
    return json_path, ""


def trim_service_rows_to_budget(
    *,
    svc_rows: List[Dict[str, Any]],
    cust_rows: List[Dict[str, Any]],
    params: Dict[str, Any] | None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    params = params or {}
    limits = limits_from_params(params)
    tracked_limits = {
        "service_cable_m": limits.get("service_cable_m"),
        "meters": limits.get("meters"),
        "one_phase_meters": limits.get("one_phase_meters"),
        "three_phase_meters": limits.get("three_phase_meters"),
        "ready_boards_1ph_16a": limits.get("ready_boards_1ph_16a"),
        "ready_boards_1ph_32a": limits.get("ready_boards_1ph_32a"),
        "ready_boards_3ph_32a": limits.get("ready_boards_3ph_32a"),
    }
    mode = normalize_material_mode(params)
    if mode == "warn_only" or all(limit is None for limit in tracked_limits.values()):
        return svc_rows, cust_rows, {
            "trimmed": 0,
            "limit": tracked_limits.get("service_cable_m"),
            "limits": tracked_limits,
            "used_before": sum(_safe_float(r.get("len_m"), 0.0) for r in svc_rows),
        }

    cust_by_id = {str(row.get("cust_id", "") or "").strip(): row for row in cust_rows}

    def _dict_text(row: Dict[str, Any], names: Iterable[str]) -> str:
        return " ".join(str(row.get(name, "") or "") for name in names).strip().lower()

    def _service_counts(row: Dict[str, Any]) -> Dict[str, float]:
        cid = str(row.get("cust_id", "") or "").strip()
        cust = cust_by_id.get(cid, {})
        phase_text = _dict_text(cust, ("phase", "phases", "meter_type", "connection_type", "conn_type", "service_type", "dw_type", "dwelling_type"))
        board_text = _dict_text(cust, ("ready_board", "readyboard", "board_type", "connection_type", "conn_type", "service_type"))
        counts = {
            "service_cable_m": max(0.0, _safe_float(row.get("len_m"), 0.0)),
            "meters": 1.0,
            "one_phase_meters": 0.0,
            "three_phase_meters": 0.0,
            "ready_boards_1ph_16a": 0.0,
            "ready_boards_1ph_32a": 0.0,
            "ready_boards_3ph_32a": 0.0,
        }
        is_three = any(token in phase_text for token in ("3ph", "3-ph", "3 phase", "3-phase", "three", "commercial", "industrial"))
        if is_three:
            counts["three_phase_meters"] = 1.0
        elif phase_text:
            counts["one_phase_meters"] = 1.0
        board_is_three = any(token in board_text for token in ("3ph", "3-ph", "3 phase", "3-phase", "three"))
        if board_text:
            if board_is_three and "32" in board_text:
                counts["ready_boards_3ph_32a"] = 1.0
            elif "16" in board_text:
                counts["ready_boards_1ph_16a"] = 1.0
            elif "32" in board_text:
                counts["ready_boards_1ph_32a"] = 1.0
        return counts

    def _priority_weight(row: Dict[str, Any]) -> float:
        cid = str(row.get("cust_id", "") or "").strip()
        cust = cust_by_id.get(cid, {})
        raw_weight = cust.get(CV.FIELD_WEIGHT, row.get(CV.FIELD_WEIGHT, CV.DEFAULT_WEIGHT))
        weight = _safe_float(raw_weight, CV.DEFAULT_WEIGHT)
        if weight > 0.0:
            return float(weight)
        band = cust.get(CV.FIELD_BAND, row.get(CV.FIELD_BAND, CV.DEFAULT_BAND))
        return float(CV.band_weight(band))

    ordered = sorted(
        list(enumerate(svc_rows)),
        key=lambda t: (
            -_priority_weight(t[1]),
            _safe_float(t[1].get("len_m"), 0.0),
            str(t[1].get("cust_id", "")),
            str(t[1].get("pole_id", "")),
        ),
    )
    keep_indices = set()
    used_by_metric = {metric: 0.0 for metric in tracked_limits}
    dropped_cids: List[str] = []
    for idx, row in ordered:
        increments = _service_counts(row)
        feasible = True
        for metric, limit in tracked_limits.items():
            if limit is None:
                continue
            if used_by_metric.get(metric, 0.0) + increments.get(metric, 0.0) > float(limit) + 1e-9:
                feasible = False
                break
        if feasible:
            keep_indices.add(idx)
            for metric, increment in increments.items():
                used_by_metric[metric] = used_by_metric.get(metric, 0.0) + float(increment or 0.0)
        else:
            cid = str(row.get("cust_id", "") or "").strip()
            if cid:
                dropped_cids.append(cid)

    dropped_set = set(dropped_cids)
    new_svc = [row for idx, row in enumerate(svc_rows) if idx in keep_indices]
    new_cust: List[Dict[str, Any]] = []
    for row in cust_rows:
        cid = str(row.get("cust_id", "") or "").strip()
        if cid in dropped_set:
            nr = dict(row)
            nr["served"] = 0
            nr["pole_id"] = ""
            nr["svc_len_m"] = None
            nr["svc_exc"] = 1
            nr["status"] = "MATERIAL_LIMIT"
            new_cust.append(nr)
        else:
            new_cust.append(row)
    return new_svc, new_cust, {
        "trimmed": int(len(dropped_cids)),
        "dropped_customer_ids": sorted(dropped_set),
        "limit": tracked_limits.get("service_cable_m"),
        "limits": tracked_limits,
        "used_before": sum(_safe_float(r.get("len_m"), 0.0) for r in svc_rows),
        "used_after": float(used_by_metric.get("service_cable_m", 0.0)),
        "used_after_by_metric": used_by_metric,
    }
