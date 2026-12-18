from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Tuple

import geopandas as gpd


PRIORITY_BANDS: List[str] = ["CRITICAL", "HIGH", "MEDIUM", "STANDARD", "LOW"]
DEFAULT_BAND = "STANDARD"
DEFAULT_WEIGHT = 1.0
DEFAULT_BAND_WEIGHTS: Dict[str, float] = {
    "CRITICAL": 100.0,
    "HIGH": 25.0,
    "MEDIUM": 8.0,
    "STANDARD": 1.0,
    "LOW": 0.5,
}

FIELD_RAW = "cv_raw"
FIELD_NORM = "cv_norm"
FIELD_BAND = "cv_band"
FIELD_WEIGHT = "cv_wt"
FIELD_SOURCE = "cv_src"
FIELD_TYPE = "cust_type"
FIELD_BAND_ALIAS = "cust_band"
FIELD_WEIGHT_ALIAS = "cust_wt"
DERIVED_FIELDS: List[str] = [
    FIELD_RAW,
    FIELD_NORM,
    FIELD_BAND,
    FIELD_WEIGHT,
    FIELD_SOURCE,
    FIELD_TYPE,
    FIELD_BAND_ALIAS,
    FIELD_WEIGHT_ALIAS,
]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        out = float(value)
        if out != out:
            return default
        return out
    except Exception:
        return default


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    try:
        return bool(int(float(value)))
    except Exception:
        return False


def normalize_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_key(value: Any) -> str:
    text = normalize_text(value).lower()
    return text


def normalize_band(value: Any) -> str:
    text = normalize_key(value).upper()
    if text in PRIORITY_BANDS:
        return text
    synonyms = {
        "VERY HIGH": "CRITICAL",
        "CRIT": "CRITICAL",
        "DEFAULT": "STANDARD",
        "NORMAL": "STANDARD",
        "MED": "MEDIUM",
    }
    return synonyms.get(text, DEFAULT_BAND)


def band_weight(band: Any) -> float:
    return float(DEFAULT_BAND_WEIGHTS.get(normalize_band(band), DEFAULT_WEIGHT))


def profiles_path(program_root: str) -> str:
    return os.path.join(str(program_root or "").strip(), "customer_value_profiles.json")


def load_profiles(path: str) -> List[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
    except Exception:
        return []
    return []


def save_profiles(path: str, profiles: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(list(profiles or []), handle, indent=2, sort_keys=True)
    os.replace(tmp, path)


def make_profile(*, profile_name: str, field_name: str, mapping: Dict[str, Dict[str, Any]], notes: str = "") -> Dict[str, Any]:
    cleaned_mapping: Dict[str, Dict[str, Any]] = {}
    for key, row in (mapping or {}).items():
        nkey = normalize_key(key)
        if not nkey:
            continue
        band = normalize_band((row or {}).get("band"))
        cleaned_mapping[nkey] = {
            "raw": normalize_text((row or {}).get("raw") or key),
            "band": band,
            "weight": float(_safe_float((row or {}).get("weight"), band_weight(band))),
        }
    return {
        "profile_name": normalize_text(profile_name),
        "field_name": normalize_text(field_name),
        "mapping": cleaned_mapping,
        "notes": normalize_text(notes),
    }


def available_customer_fields(gdf: gpd.GeoDataFrame) -> List[str]:
    if gdf is None or gdf.empty:
        return []
    return [str(col) for col in gdf.columns if str(col) != "geometry"]


def field_unique_values(gdf: gpd.GeoDataFrame, field_name: str, *, max_values: int = 500) -> List[str]:
    if gdf is None or gdf.empty or not field_name or field_name not in gdf.columns:
        return []
    seen = set()
    values: List[str] = []
    for raw in gdf[field_name].tolist():
        text = normalize_text(raw)
        if not text:
            continue
        key = normalize_key(text)
        if key in seen:
            continue
        seen.add(key)
        values.append(text)
        if len(values) >= max_values:
            break
    values.sort(key=lambda item: normalize_key(item))
    return values


def profile_mapping_from_rows(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows or []:
        raw = normalize_text((row or {}).get("raw"))
        key = normalize_key(raw or (row or {}).get("norm"))
        if not key:
            continue
        band = normalize_band((row or {}).get("band"))
        out[key] = {
            "raw": raw or key,
            "band": band,
            "weight": float(_safe_float((row or {}).get("weight"), band_weight(band))),
        }
    return out


def customer_priority_fields_present(gdf: gpd.GeoDataFrame) -> bool:
    if gdf is None or gdf.empty:
        return False
    return FIELD_WEIGHT in gdf.columns or FIELD_BAND in gdf.columns


def customer_priority_variation(gdf: gpd.GeoDataFrame) -> bool:
    if gdf is None or gdf.empty or FIELD_WEIGHT not in gdf.columns:
        return False
    vals = []
    for raw in gdf[FIELD_WEIGHT].tolist():
        vals.append(round(float(_safe_float(raw, DEFAULT_WEIGHT)), 6))
    return len(set(vals)) > 1


def apply_customer_value_config(
    customers: gpd.GeoDataFrame,
    ctx: Dict[str, Any],
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    cust = customers.copy()
    for field_name in DERIVED_FIELDS:
        if field_name not in cust.columns:
            cust[field_name] = ""
    cust[FIELD_WEIGHT] = float(DEFAULT_WEIGHT)
    cust[FIELD_BAND] = DEFAULT_BAND
    cust[FIELD_SOURCE] = "equal_priority"
    cust[FIELD_TYPE] = ""
    cust[FIELD_BAND_ALIAS] = DEFAULT_BAND
    cust[FIELD_WEIGHT_ALIAS] = float(DEFAULT_WEIGHT)

    enabled = truthy(ctx.get("customer_value_trim_enabled"))
    requested = truthy(ctx.get("customer_value_requested")) or enabled
    field_name = str(ctx.get("customer_value_type_field") or "").strip()
    mapping = ctx.get("customer_value_value_map")
    mapping = mapping if isinstance(mapping, dict) else {}
    fallback_band = normalize_band(ctx.get("customer_value_default_band") or DEFAULT_BAND)
    fallback_weight = float(_safe_float(ctx.get("customer_value_default_weight"), band_weight(fallback_band)))

    stats: Dict[str, Any] = {
        "requested": 1 if requested else 0,
        "enabled": 1 if enabled else 0,
        "active": 0,
        "field_name": field_name,
        "applied_count": 0,
        "missing_count": 0,
        "unknown_count": 0,
        "unknown_values": [],
        "source": "equal_priority",
    }

    if not enabled or not field_name or field_name not in cust.columns or not mapping:
        cust[FIELD_BAND] = fallback_band
        cust[FIELD_WEIGHT] = float(fallback_weight)
        cust[FIELD_SOURCE] = "equal_priority"
        cust[FIELD_TYPE] = cust[FIELD_TYPE].astype(str)
        cust[FIELD_BAND_ALIAS] = fallback_band
        cust[FIELD_WEIGHT_ALIAS] = float(fallback_weight)
        stats["source"] = "equal_priority"
        return cust, stats

    unknown_values: List[str] = []
    applied = 0
    missing = 0
    unknown = 0
    for idx, raw in cust[field_name].items():
        raw_text = normalize_text(raw)
        norm_text = normalize_key(raw_text)
        cust.at[idx, FIELD_RAW] = raw_text
        cust.at[idx, FIELD_NORM] = norm_text
        cust.at[idx, FIELD_TYPE] = raw_text
        if not raw_text:
            missing += 1
            cust.at[idx, FIELD_BAND] = fallback_band
            cust.at[idx, FIELD_WEIGHT] = float(fallback_weight)
            cust.at[idx, FIELD_SOURCE] = "missing_type_fallback"
            cust.at[idx, FIELD_BAND_ALIAS] = fallback_band
            cust.at[idx, FIELD_WEIGHT_ALIAS] = float(fallback_weight)
            continue
        mapped = mapping.get(norm_text)
        if not isinstance(mapped, dict):
            unknown += 1
            unknown_values.append(raw_text)
            cust.at[idx, FIELD_BAND] = fallback_band
            cust.at[idx, FIELD_WEIGHT] = float(fallback_weight)
            cust.at[idx, FIELD_SOURCE] = "unknown_type_fallback"
            cust.at[idx, FIELD_BAND_ALIAS] = fallback_band
            cust.at[idx, FIELD_WEIGHT_ALIAS] = float(fallback_weight)
            continue
        band = normalize_band(mapped.get("band"))
        weight = float(_safe_float(mapped.get("weight"), band_weight(band)))
        cust.at[idx, FIELD_BAND] = band
        cust.at[idx, FIELD_WEIGHT] = weight
        cust.at[idx, FIELD_SOURCE] = "mapped_type_field"
        cust.at[idx, FIELD_BAND_ALIAS] = band
        cust.at[idx, FIELD_WEIGHT_ALIAS] = float(weight)
        applied += 1

    stats.update(
        {
            "active": 1 if applied > 0 and customer_priority_variation(cust) else 0,
            "applied_count": int(applied),
            "missing_count": int(missing),
            "unknown_count": int(unknown),
            "unknown_values": sorted({normalize_text(v) for v in unknown_values if normalize_text(v)}),
            "source": "mapped_type_field" if applied > 0 else "equal_priority",
        }
    )
    return cust, stats
