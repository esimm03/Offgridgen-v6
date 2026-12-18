# ================================
# stage11a_final_pole_truth_and_boq.py
# ================================

from __future__ import annotations

import argparse
import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import pandas as pd

import stage01_setup_and_params as U
import stage08_supports as s08
from gridplanner_core import pole_truth_boq as PTB


PUBLIC_POLE_FIELDS: Tuple[str, ...] = ("Pole ID", "X coord", "Y Coord", "Pole Type", "PME (Y/N)", "Customers")


def _truthy(value: Any) -> bool:
    try:
        return int(float(value or 0)) != 0
    except Exception:
        return str(value or "").strip().lower() in {"true", "yes", "y", "on"}


def _review_enabled(ctx: Dict[str, Any]) -> bool:
    return _truthy(ctx.get("allow_interactive_prompts"))


def _pole_review_signature(authoritative: gpd.GeoDataFrame) -> str:
    if authoritative is None or authoritative.empty:
        return ""
    parts = []
    for _, row in authoritative.sort_values("pole_id", kind="mergesort").iterrows():
        parts.append(
            "|".join(
                [
                    str(row.get("pole_id", "") or "").strip(),
                    PTB.base_type_from_code(row.get("ptype", "")),
                    str(row.get(PTB.EXACT_FIELDS["Final_PME"], "") or "").strip(),
                    str(row.get("qa_flag", "") or "").strip(),
                ]
            )
        )
    return hashlib.sha1("||".join(parts).encode("utf-8")).hexdigest() if parts else ""


def _pole_review_rows(authoritative: gpd.GeoDataFrame) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    if authoritative is None or authoritative.empty:
        return rows
    work = authoritative.copy()
    if "pole_id" in work.columns:
        work["pole_id"] = work["pole_id"].astype(str)
    if "qa_flag" not in work.columns:
        work["qa_flag"] = ""
    if PTB.EXACT_FIELDS["Final_PME"] not in work.columns:
        work[PTB.EXACT_FIELDS["Final_PME"]] = "N"

    work["_needs_review"] = [
        1 if (PTB.base_type_from_code(row.get("ptype", "")) == "review" or "MANUAL_REVIEW_REQUIRED" in str(row.get("qa_flag", "") or "").split("|")) else 0
        for _, row in work.iterrows()
    ]
    work = work.sort_values(["_needs_review", "pole_id"], ascending=[False, True], kind="mergesort")
    for _, row in work.iterrows():
        geom = row.geometry if "geometry" in work.columns else None
        base_type = PTB.base_type_from_code(row.get("ptype", ""))
        is_pme = str(row.get(PTB.EXACT_FIELDS["Final_PME"], "") or "").strip().upper() == "Y"
        qa_flag = str(row.get("qa_flag", "") or "").strip()
        rows.append(
            {
                "pole_id": str(row.get("pole_id", "") or "").strip(),
                "pole_role": str(row.get("pole_role", "") or "").strip(),
                "current_type": base_type,
                "current_label": PTB.POLE_REVIEW_LABELS.get(base_type, base_type.title()),
                "is_pme": int(1 if is_pme else 0),
                "needs_review": int(1 if row.get("_needs_review", 0) else 0),
                "support_required": str(row.get(PTB.EXACT_FIELDS["Support_Required"], "") or "").strip(),
                "drilling_required": str(row.get(PTB.EXACT_FIELDS["Drilling_Required"], "") or "").strip(),
                "qa_flag": qa_flag,
                "x": float(getattr(geom, "x", 0.0) or 0.0) if geom is not None else 0.0,
                "y": float(getattr(geom, "y", 0.0) or 0.0) if geom is not None else 0.0,
            }
        )
    return rows


def _pole_review_payload(ctx: Dict[str, Any], authoritative: gpd.GeoDataFrame) -> Dict[str, Any]:
    rows = _pole_review_rows(authoritative)
    pole_keys = sorted([str(row.get("pole_id", "") or "").strip() for row in rows if str(row.get("pole_id", "") or "").strip()])
    review_sig = _pole_review_signature(authoritative)
    type_counts: Dict[str, int] = {ptype: 0 for ptype in PTB.POLE_REVIEWABLE_TYPES}
    pme_count = 0
    review_count = 0
    for row in rows:
        ptype = str(row.get("current_type", "") or "").strip()
        if ptype in type_counts:
            type_counts[ptype] += 1
        if PTB.safe_int(row.get("is_pme", 0), 0) == 1:
            pme_count += 1
        if PTB.safe_int(row.get("needs_review", 0), 0) == 1:
            review_count += 1
    return {
        "request_id": review_sig[:12] or "POLEREVIEW",
        "poles": rows,
        "summary": {
            "total_poles": int(len(rows)),
            "needs_review": int(review_count),
            "pme_poles": int(pme_count),
            "type_counts": dict(type_counts),
        },
        "type_labels": dict(PTB.POLE_REVIEW_LABELS),
        "type_colors": dict(PTB.POLE_REVIEW_COLORS),
        "actions_meta": {
            "run_id": str(ctx.get("run_id", "") or "").strip(),
            "review_sig": review_sig,
            "pole_count": int(len(rows)),
            "pole_keys": pole_keys,
        },
    }


def _validated_pole_review_overrides(ctx: Dict[str, Any], payload: Dict[str, Any]) -> Optional[Dict[str, str]]:
    meta = ctx.get("stage11a_pole_review_decision_meta")
    overrides = ctx.get("stage11a_pole_review_overrides")
    if not isinstance(meta, dict) or not isinstance(overrides, dict):
        return None

    expected_meta = payload.get("actions_meta") or {}
    if not isinstance(expected_meta, dict):
        return None
    run_id = str(expected_meta.get("run_id", ctx.get("run_id", "")) or "").strip()
    if str(meta.get("run_id", run_id) or "").strip() != run_id:
        return None
    if str(meta.get("review_sig", "") or "").strip() != str(expected_meta.get("review_sig", "") or "").strip():
        return None
    if int(meta.get("pole_count", -1) or -1) != int(expected_meta.get("pole_count", -2) or -2):
        return None
    keys_expected = sorted([str(x).strip() for x in (expected_meta.get("pole_keys") or []) if str(x).strip()])
    keys_actual = sorted([str(x).strip() for x in (meta.get("pole_keys") or []) if str(x).strip()])
    if keys_actual != keys_expected:
        return None

    normalized: Dict[str, str] = {}
    valid_ids = set(keys_expected)
    for pole_id, raw_type in overrides.items():
        pid = str(pole_id or "").strip()
        ptype = PTB.normalize_reviewable_pole_type(raw_type)
        if pid and pid in valid_ids and ptype:
            normalized[pid] = ptype
    return normalized


def _remove_shp_set(path_shp: str) -> None:
    base, _ = os.path.splitext(path_shp)
    for ext in [".shp", ".dbf", ".shx", ".prj", ".cpg", ".qpj", ".sbn", ".sbx"]:
        path = base + ext
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


def _write_gdf(gdf: gpd.GeoDataFrame, path: str, *, shapefile_safe: bool = False) -> None:
    out = PTB.shapefile_safe_copy(gdf) if shapefile_safe else gdf.copy()
    _remove_shp_set(path)
    U._write_shp(out, path)


def _write_public_gdf(gdf: gpd.GeoDataFrame, path: str) -> None:
    out = U._sanitize_fieldvalues_for_shapefile(gdf.copy())  # keep requested public field names intact
    _remove_shp_set(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_file(path, driver="ESRI Shapefile")


def _load_layer(path: str, epsg: int, ctx: Dict[str, Any], label: str, *, optional: bool = False) -> Optional[gpd.GeoDataFrame]:
    if not path or not os.path.exists(path):
        if optional:
            return None
        raise FileNotFoundError(f"Missing required layer for Stage11A: {path}")
    gdf = gpd.read_file(path)
    return U._reproject_to_epsg(gdf, epsg, ctx, label)


def _split_trunk_feeder(net: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    net2 = net.copy()
    if "is_trunk" in net2.columns:
        trunk_mask = net2["is_trunk"].fillna(0).astype(int) == 1
    elif "ln_kind" in net2.columns:
        trunk_mask = net2["ln_kind"].astype(str).str.strip().str.upper() == "TRUNK"
    else:
        trunk_mask = pd.Series([False] * len(net2), index=net2.index)
    return net2[trunk_mask].copy(), net2[~trunk_mask].copy()


def _load_canonical_mainlines(
    ctx: Dict[str, Any],
    *,
    final_dir: str,
    epsg: int,
    fallback_net: gpd.GeoDataFrame,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    frames: List[gpd.GeoDataFrame] = []
    for shp_name, kind, is_trunk_value in (
        ("trunk_line.shp", "TRUNK", 1),
        ("feeder_lines.shp", "FEEDER", 0),
    ):
        shp_path = os.path.join(final_dir, shp_name)
        if not os.path.exists(shp_path):
            continue
        try:
            layer = _load_layer(shp_path, epsg, ctx, shp_name, optional=True)
        except Exception as exc:
            U._log(ctx, f"Stage11A: WARNING: could not load canonical {shp_name}; falling back to net_lns ({exc}).")
            return (*_split_trunk_feeder(fallback_net), fallback_net)
        if layer is None or layer.empty:
            continue
        layer = layer.copy()
        layer["ln_kind"] = kind
        layer["is_trunk"] = int(is_trunk_value)
        frames.append(layer)

    if frames:
        combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=frames[0].crs)
        trunk, feeder = _split_trunk_feeder(combined)
        U._log(ctx, f"Stage11A: using canonical trunk/feeder line layers for exact pole truth (rows={len(combined)}).")
        return trunk, feeder, combined

    trunk, feeder = _split_trunk_feeder(fallback_net)
    return trunk, feeder, fallback_net


def _find_gu_path(ctx: Dict[str, Any]) -> str:
    for key in ("src_shp", "src_shp_original"):
        path = str(ctx.get(key) or "").strip()
        if path and os.path.exists(path):
            return path
    return ""


def _support_line_path(final_dir: str) -> str:
    path = os.path.join(final_dir, "stays_lines.shp")
    if not os.path.exists(path):
        path = os.path.join(final_dir, "supports_lines.shp")
    if not os.path.exists(path):
        path = os.path.join(final_dir, "supports_lns.shp")
    return path


def _support_point_path(final_dir: str) -> str:
    path = os.path.join(final_dir, "stays_points.shp")
    if not os.path.exists(path):
        path = os.path.join(final_dir, "supports_points.shp")
    if not os.path.exists(path):
        path = os.path.join(final_dir, "supports_pts.shp")
    return path


def _collect_root_pole_ids(ctx: Dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("stage10_root_pole_ids", "stage10_root_poles", "stage10_roots"):
        raw = ctx.get(key)
        if isinstance(raw, (list, tuple)):
            values.extend(str(item or "").strip() for item in raw)
    for key in ("stage10_root_pole_id", "stage10_assigned_root_id"):
        raw = str(ctx.get(key) or "").strip()
        if raw:
            values.append(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _subset_authoritative_from_full(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = poles.copy()
    keep_cls = out["keep_cls"].fillna(0).astype(int) if "keep_cls" in out.columns else pd.Series([0] * len(out), index=out.index)
    return out[keep_cls == 1].copy()


def _canonicalize_pole_rows_from_ptype(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = poles.copy()
    if out.empty or "ptype" not in out.columns:
        return out
    if PTB.EXACT_FIELDS["Final_PME"] not in out.columns:
        out[PTB.EXACT_FIELDS["Final_PME"]] = [
            "Y" if str(value or "").strip().lower().endswith("_pme") else "N"
            for value in out["ptype"].tolist()
        ]

    bases = [PTB.base_type_from_code(value) for value in out["ptype"].tolist()]
    finals = [str(value or "").strip().lower() for value in out["ptype"].tolist()]
    pme_flags = [
        "Y" if base == "term" or final.endswith("_pme") or str(flag or "").strip().upper() == "Y" else "N"
        for base, final, flag in zip(bases, finals, out[PTB.EXACT_FIELDS["Final_PME"]].tolist())
    ]
    finals = [PTB.final_type_code(base, flag) for base, flag in zip(bases, pme_flags)]

    out["ptype_base"] = bases
    out["ptype_fin"] = finals
    out["ptype"] = finals
    out["ptype_eng"] = [PTB.LEGACY_PTYPE_ENG.get(code, code) for code in finals]
    out["pteng_base"] = [PTB.LEGACY_PTYPE_ENG.get(base, base) for base in bases]
    out["pteng_fin"] = [PTB.LEGACY_PTYPE_ENG.get(code, code) for code in finals]
    out[PTB.EXACT_FIELDS["Final_PME"]] = pme_flags
    out[PTB.EXACT_FIELDS["Final_pole_type"]] = [PTB.final_type_label(code) for code in finals]
    if "pme" in out.columns:
        out["pme"] = [1 if flag == "Y" else 0 for flag in pme_flags]
    for col in ("auth_type", "auth_label", "auth_pme"):
        if col not in out.columns:
            out[col] = ""
    out["auth_type"] = bases
    out["auth_label"] = out[PTB.EXACT_FIELDS["Final_pole_type"]].astype(str)
    out["auth_pme"] = pme_flags
    if "auth_sup" in out.columns and PTB.EXACT_FIELDS["Support_Required"] in out.columns:
        out["auth_sup"] = out[PTB.EXACT_FIELDS["Support_Required"]].astype(str)
    if "auth_drill" in out.columns and PTB.EXACT_FIELDS["Drilling_Required"] in out.columns:
        out["auth_drill"] = out[PTB.EXACT_FIELDS["Drilling_Required"]].astype(str)
    return out


def _public_base_type(value: Any) -> str:
    code = PTB.normalize_reviewable_pole_type(value)
    if code:
        return code
    text = str(value or "").strip().lower().replace("_", " ")
    text = text.replace(" pole", "").replace("poles", "").strip()
    mapping = {
        "terminal": "term",
        "term": "term",
        "intermediate": "inter",
        "inter": "inter",
        "int": "inter",
        "section": "sect",
        "sect": "sect",
        "t off": "toff",
        "tee off": "toff",
        "toff": "toff",
        "3 way": "tri",
        "three way": "tri",
        "tri": "tri",
        "4 way": "four",
        "four way": "four",
        "four": "four",
        "manual review": "review",
        "review": "review",
        "service": "svc",
        "svc": "svc",
    }
    return mapping.get(text, "")


def _base_type_for_public_row(row: pd.Series) -> str:
    for col in ("ptype_base", "ptype", "ptype_fin", "Pole Type"):
        if col not in row.index:
            continue
        code = _public_base_type(row.get(col))
        if code:
            return code
    return ""


def _pole_type_public_label(row: pd.Series) -> str:
    code = _base_type_for_public_row(row)
    if code == "svc":
        return "Service"
    return PTB.POLE_REVIEW_LABELS.get(code, code.title() if code else "")


def _pme_public_flag(row: pd.Series) -> str:
    base = _base_type_for_public_row(row)
    if base == "term":
        return "Y"
    for col in (PTB.EXACT_FIELDS["Final_PME"], "PME (Y/N)", "pme", "is_pme", "pme_required"):
        if col not in row.index:
            continue
        raw = str(row.get(col) or "").strip().upper()
        if raw in {"Y", "YES", "TRUE", "1"}:
            return "Y"
        if raw in {"N", "NO", "FALSE", "0"}:
            return "N"
    ptype = str(row.get("ptype", row.get("ptype_fin", "")) or "").strip().lower()
    return "Y" if ptype.endswith("_pme") else "N"


def _pole_id_public_value(row: pd.Series) -> str:
    for col in ("pole_id", "Pole ID", "auth_pid"):
        if col in row.index:
            value = str(row.get(col) or "").strip()
            if value:
                return value
    return ""


def _customer_counts_from_layer(layer: Optional[gpd.GeoDataFrame], *, served_only: bool) -> Dict[str, int]:
    if layer is None or layer.empty or "pole_id" not in layer.columns:
        return {}
    work = layer.copy()
    work["_pole_count_pid"] = work["pole_id"].astype(str).str.strip()
    work = work[work["_pole_count_pid"] != ""].copy()
    if work.empty:
        return {}
    if served_only and "served" in work.columns:
        served = pd.to_numeric(work["served"], errors="coerce").fillna(0).astype(int) == 1
        work = work[served].copy()
    elif served_only and "status" in work.columns:
        status = work["status"].astype(str).str.upper().str.strip()
        work = work[status.isin({"SERVED", "CONNECTED", "Y", "YES", "TRUE", "1"})].copy()
    if work.empty:
        return {}
    if "cust_id" in work.columns:
        grouped = work.groupby("_pole_count_pid")["cust_id"].agg(lambda values: len({str(v).strip() for v in values if str(v).strip()}))
    else:
        grouped = work.groupby("_pole_count_pid").size()
    return {str(pid): int(count) for pid, count in grouped.items()}


def _customer_counts_by_pole(
    service_cable: Optional[gpd.GeoDataFrame],
    customers: Optional[gpd.GeoDataFrame],
) -> Dict[str, int]:
    counts = _customer_counts_from_layer(service_cable, served_only=False)
    if counts:
        return counts
    return _customer_counts_from_layer(customers, served_only=True)


def _optional_final_layer(final_dir: str, filename: str) -> Optional[gpd.GeoDataFrame]:
    path = os.path.join(final_dir, filename)
    if not os.path.exists(path):
        return None
    try:
        return gpd.read_file(path)
    except Exception:
        return None


def _public_pole_table(poles: gpd.GeoDataFrame, customer_counts: Optional[Dict[str, int]] = None) -> gpd.GeoDataFrame:
    customer_counts = customer_counts or {}
    if poles is None or poles.empty:
        return gpd.GeoDataFrame(columns=[*PUBLIC_POLE_FIELDS, "geometry"], geometry="geometry", crs=getattr(poles, "crs", None))
    rows: List[Dict[str, Any]] = []
    for _, row in poles.iterrows():
        geom = row.geometry if "geometry" in poles.columns else None
        pid = _pole_id_public_value(row)
        rows.append(
            {
                "Pole ID": pid,
                "X coord": float(getattr(geom, "x", 0.0) or 0.0) if geom is not None else 0.0,
                "Y Coord": float(getattr(geom, "y", 0.0) or 0.0) if geom is not None else 0.0,
                "Pole Type": _pole_type_public_label(row),
                "PME (Y/N)": _pme_public_flag(row),
                "Customers": int(customer_counts.get(pid, 0)),
                "geometry": geom,
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=poles.crs)


def _preserved_input_pole_ids(ctx: Dict[str, Any]) -> list[str]:
    raw = ctx.get("edited_grid_input_pole_ids") or []
    values: list[Any]
    if isinstance(raw, (list, tuple, set)):
        values = list(raw)
    else:
        values = [raw]
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        pid = str(value or "").strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        out.append(pid)
    return out


def _valid_preserved_base(out: gpd.GeoDataFrame, row_idx: Any, fallback: str = "review") -> str:
    for col in ("ptype_auto", "auth_type", "ptype_base", "ptype_fin", "ptype", "ptype_user"):
        if col not in out.columns:
            continue
        base = PTB.normalize_reviewable_pole_type(out.at[row_idx, col])
        if base:
            return base
    return fallback


def _yn_flag(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text in {"Y", "YES", "TRUE", "1"}:
        return "Y"
    if text in {"N", "NO", "FALSE", "0"}:
        return "N"
    return ""


def _restore_missing_preserved_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    missing_ids: list[str],
) -> gpd.GeoDataFrame:
    if not missing_ids:
        return poles
    snapshot_path = str(ctx.get("edited_grid_input_poles_snapshot_shp") or "").strip()
    if not snapshot_path or not os.path.exists(snapshot_path):
        return poles
    try:
        snapshot = gpd.read_file(snapshot_path)
        if poles.crs is not None and snapshot.crs is not None and snapshot.crs != poles.crs:
            snapshot = snapshot.to_crs(poles.crs)
    except Exception:
        return poles
    if snapshot.empty or "pole_id" not in snapshot.columns:
        return poles
    snapshot = snapshot.copy()
    snapshot["_preserve_pid"] = snapshot["pole_id"].astype(str).str.strip()
    restored = snapshot[snapshot["_preserve_pid"].isin(set(missing_ids))].drop(columns=["_preserve_pid"]).copy()
    if restored.empty:
        return poles
    out = poles.copy()
    for col in restored.columns:
        if col not in out.columns:
            out[col] = ""
    for col in out.columns:
        if col not in restored.columns:
            restored[col] = ""
    restored = restored[out.columns].copy()
    return gpd.GeoDataFrame(pd.concat([out, restored], ignore_index=True), geometry=out.geometry.name, crs=out.crs)


def _preserve_edited_grid_input_poles(
    ctx: Dict[str, Any],
    poles_all: gpd.GeoDataFrame,
    *,
    apply_review_overrides: bool = True,
) -> gpd.GeoDataFrame:
    if not _truthy(ctx.get("edited_grid_preserve_pole_rows")):
        return poles_all
    expected_ids = _preserved_input_pole_ids(ctx)
    if not expected_ids:
        return poles_all

    out = poles_all.copy()
    if out.empty or "pole_id" not in out.columns:
        return out
    actual_ids = out["pole_id"].astype(str).str.strip()
    missing_ids = [pid for pid in expected_ids if pid not in set(actual_ids.tolist())]
    out = _restore_missing_preserved_poles(ctx, out, missing_ids)
    actual_ids = out["pole_id"].astype(str).str.strip()
    preserve_mask = actual_ids.isin(set(expected_ids))
    if not preserve_mask.any():
        return out

    for field in (
        PTB.EXACT_FIELDS["Final_PME"],
        PTB.EXACT_FIELDS["Support_Required"],
        PTB.EXACT_FIELDS["Drilling_Required"],
    ):
        out = _ensure_exact_field_from_alias(out, field, "N")
        out[field] = out[field].astype(str).str.upper().replace({"1": "Y", "TRUE": "Y", "YES": "Y", "0": "N", "FALSE": "N", "NO": "N"})
    if "ptype" not in out.columns:
        out["ptype"] = "review"
    if "qa_flag" not in out.columns:
        out["qa_flag"] = ""
    if "keep_cls" not in out.columns:
        out["keep_cls"] = 1
    if "pme" not in out.columns:
        out["pme"] = 0
    if "sup_req2" not in out.columns:
        out["sup_req2"] = 0
    if "anch_req" not in out.columns:
        out["anch_req"] = 0
    if "drill_req" not in out.columns:
        out["drill_req"] = 0
    if "man_calc" not in out.columns:
        out["man_calc"] = 0
    if "man_val" not in out.columns:
        out["man_val"] = 0
    for col in ("auth_type", "auth_label", "auth_pme", "auth_sup", "auth_drill", "ptype_auto", "ptype_user", "ptype_src", "ptype_ovrd"):
        if col not in out.columns:
            out[col] = 0 if col == "ptype_ovrd" else ""

    overrides_raw = ctx.get("stage11a_pole_review_overrides") if apply_review_overrides else None
    overrides = (
        {
            str(pid or "").strip(): PTB.normalize_reviewable_pole_type(ptype)
            for pid, ptype in overrides_raw.items()
            if str(pid or "").strip()
        }
        if isinstance(overrides_raw, dict)
        else {}
    )
    overrides = {pid: ptype for pid, ptype in overrides.items() if ptype}

    forced_keep = 0
    review_defaults = 0
    for row_idx in out.index[preserve_mask]:
        pid = str(out.at[row_idx, "pole_id"] or "").strip()
        prior_keep = int(pd.to_numeric(pd.Series([out.at[row_idx, "keep_cls"]]), errors="coerce").fillna(0).iloc[0])
        if prior_keep != 1:
            forced_keep += 1
        out.at[row_idx, "keep_cls"] = 1

        auto_base = _valid_preserved_base(out, row_idx)
        requested = overrides.get(pid, "")
        base = requested or auto_base or "review"
        if base == "review" and not requested:
            review_defaults += 1

        pme_flag = (
            _yn_flag(out.at[row_idx, "auth_pme"])
            or _yn_flag(out.at[row_idx, PTB.EXACT_FIELDS["Final_PME"]])
            or "N"
        )
        if base == "term":
            pme_flag = "Y"
        support_flag = (
            _yn_flag(out.at[row_idx, "auth_sup"])
            or _yn_flag(out.at[row_idx, PTB.EXACT_FIELDS["Support_Required"]])
            or "N"
        )
        drill_flag = (
            _yn_flag(out.at[row_idx, "auth_drill"])
            or _yn_flag(out.at[row_idx, PTB.EXACT_FIELDS["Drilling_Required"]])
            or "N"
        )
        final = PTB.final_type_code(base, pme_flag)
        out.at[row_idx, "ptype_base"] = base
        out.at[row_idx, "ptype_fin"] = final
        out.at[row_idx, "ptype"] = final
        out.at[row_idx, "ptype_eng"] = PTB.LEGACY_PTYPE_ENG.get(final, final)
        out.at[row_idx, "pteng_base"] = PTB.LEGACY_PTYPE_ENG.get(base, base)
        out.at[row_idx, "pteng_fin"] = PTB.LEGACY_PTYPE_ENG.get(final, final)
        out.at[row_idx, PTB.EXACT_FIELDS["Final_pole_type"]] = PTB.final_type_label(final)
        out.at[row_idx, PTB.EXACT_FIELDS["Final_PME"]] = pme_flag
        out.at[row_idx, PTB.EXACT_FIELDS["Support_Required"]] = support_flag
        out.at[row_idx, PTB.EXACT_FIELDS["Drilling_Required"]] = drill_flag
        out.at[row_idx, "pme"] = 1 if pme_flag == "Y" else 0
        out.at[row_idx, "auth_type"] = base
        out.at[row_idx, "auth_label"] = PTB.final_type_label(final)
        out.at[row_idx, "auth_pme"] = pme_flag
        out.at[row_idx, "auth_sup"] = support_flag
        out.at[row_idx, "auth_drill"] = drill_flag
        out.at[row_idx, "sup_req2"] = 1 if out.at[row_idx, "auth_sup"] == "Y" else 0
        out.at[row_idx, "anch_req"] = out.at[row_idx, "sup_req2"]
        out.at[row_idx, "drill_req"] = 1 if out.at[row_idx, "auth_drill"] == "Y" else 0
        out.at[row_idx, "man_calc"] = 1 if base == "review" else 0
        out.at[row_idx, "man_val"] = out.at[row_idx, "man_calc"]
        out.at[row_idx, "ptype_auto"] = auto_base
        out.at[row_idx, "ptype_user"] = base
        out.at[row_idx, "ptype_src"] = "USER" if requested and requested != auto_base else "AUTO"
        out.at[row_idx, "ptype_ovrd"] = 1 if requested and requested != auto_base else 0
        qa_flag = str(out.at[row_idx, "qa_flag"] or "").strip()
        if qa_flag.lower() in {"nan", "none"}:
            qa_flag = ""
        qa_flag = PTB.append_qa_flag(qa_flag, "PRESERVED_RECLASSIFY")
        if base == "review":
            qa_flag = PTB.append_qa_flag(qa_flag, "MANUAL_REVIEW_REQUIRED")
        else:
            qa_flag = PTB.remove_qa_flag(qa_flag, "MANUAL_REVIEW_REQUIRED")
        if requested and requested != auto_base:
            qa_flag = PTB.append_qa_flag(qa_flag, "USER_RECLASSIFIED")
        out.at[row_idx, "qa_flag"] = qa_flag

    ctx["edited_grid_preserved_pole_count"] = int(preserve_mask.sum())
    ctx["edited_grid_restored_missing_poles"] = int(len(missing_ids))
    ctx["edited_grid_forced_kept_poles"] = int(forced_keep)
    ctx["edited_grid_review_defaulted_poles"] = int(review_defaults)
    if forced_keep or missing_ids:
        U._log(
            ctx,
            "Stage11A: preserved supplied edited-grid pole rows during reclassification "
            f"(forced_keep={forced_keep}, restored_missing={len(missing_ids)}).",
        )
    return out


def _refresh_preserved_pole_result(
    ctx: Dict[str, Any],
    result: PTB.PoleTruthResult,
    *,
    apply_review_overrides: bool = False,
) -> PTB.PoleTruthResult:
    if not _truthy(ctx.get("edited_grid_preserve_pole_rows")):
        return result
    result.full_poles = _preserve_edited_grid_input_poles(
        ctx,
        result.full_poles,
        apply_review_overrides=apply_review_overrides,
    )
    authoritative = _canonicalize_pole_rows_from_ptype(_subset_authoritative_from_full(result.full_poles))
    result.authoritative_poles = authoritative
    result.pme_poles = (
        authoritative[authoritative["pme"].fillna(0).astype(int) == 1].copy()
        if "pme" in authoritative.columns
        else authoritative[authoritative.get(PTB.EXACT_FIELDS["Final_PME"], "").astype(str).str.upper() == "Y"].copy()
    )
    result.per_type_layers = {
        ptype: authoritative[authoritative["ptype"].astype(str) == ptype].copy()
        for ptype in PTB.POLE_FILE_NAMES
    }
    return result


def _write_per_type_layers(final_dir: str, poles_all: gpd.GeoDataFrame) -> None:
    authoritative = _canonicalize_pole_rows_from_ptype(_subset_authoritative_from_full(poles_all))
    for ptype, shp_name in PTB.POLE_FILE_NAMES.items():
        subset = authoritative[authoritative["ptype"].astype(str) == ptype].copy()
        out_path = os.path.join(final_dir, shp_name)
        if subset.empty:
            _remove_shp_set(out_path)
            continue
        _write_gdf(subset, out_path, shapefile_safe=True)


def _write_service_layer(final_dir: str, poles_all: gpd.GeoDataFrame) -> None:
    subset = poles_all[PTB.detect_service_poles(poles_all)].copy()
    out_path = os.path.join(final_dir, PTB.SERVICE_LAYER_FILENAME)
    if subset.empty:
        _remove_shp_set(out_path)
        return
    _write_gdf(subset, out_path, shapefile_safe=True)


def _write_pme_subset(final_dir: str, poles_all: gpd.GeoDataFrame, *, customer_counts: Optional[Dict[str, int]] = None) -> None:
    authoritative = _canonicalize_pole_rows_from_ptype(_subset_authoritative_from_full(poles_all))
    if "pme" in authoritative.columns:
        subset = authoritative[authoritative["pme"].fillna(0).astype(int) == 1].copy()
    else:
        subset = authoritative[authoritative.get("Final_PME", "").astype(str).str.upper() == "Y"].copy()
    out_path = os.path.join(final_dir, "pme_poles.shp")
    if subset.empty:
        _remove_shp_set(out_path)
        return
    _write_public_gdf(_public_pole_table(subset, customer_counts), out_path)


def _ctx_bool(ctx: Dict[str, Any], key: str, default: bool = True) -> bool:
    value = ctx.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    try:
        return bool(int(value))
    except Exception:
        return bool(value)


def _ensure_exact_field_from_alias(gdf: gpd.GeoDataFrame, exact: str, default: Any = "") -> gpd.GeoDataFrame:
    out = gdf.copy()
    if exact in out.columns:
        return out
    alias = PTB.SHP_FIELDS.get(exact, "")
    candidates = [alias, exact[:10], exact.lower(), alias.lower()]
    for candidate in candidates:
        if candidate and candidate in out.columns:
            out[exact] = out[candidate]
            return out
    out[exact] = default
    return out


def _normalise_existing_poles_for_boq(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = poles.copy()
    if "keep_cls" in out.columns:
        keep = pd.to_numeric(out["keep_cls"], errors="coerce").fillna(1).astype(int) == 1
        out = out[keep].copy()

    if "pole_id" not in out.columns and "Pole ID" in out.columns:
        out["pole_id"] = out["Pole ID"].astype(str)
    if "ptype" not in out.columns:
        if "Pole Type" in out.columns:
            out["ptype"] = [_public_base_type(value) or "review" for value in out["Pole Type"].tolist()]
        else:
            out["ptype"] = "review"
    if "ptype_base" not in out.columns:
        out["ptype_base"] = [PTB.base_type_from_code(value) for value in out["ptype"]]
    if "ptype_fin" not in out.columns:
        out["ptype_fin"] = out["ptype"].astype(str)

    out = _ensure_exact_field_from_alias(out, PTB.EXACT_FIELDS["Support_Required"], "N")
    out = _ensure_exact_field_from_alias(out, PTB.EXACT_FIELDS["Drilling_Required"], "N")
    if PTB.EXACT_FIELDS["Final_PME"] not in out.columns and "PME (Y/N)" in out.columns:
        out[PTB.EXACT_FIELDS["Final_PME"]] = out["PME (Y/N)"]
    else:
        out = _ensure_exact_field_from_alias(out, PTB.EXACT_FIELDS["Final_PME"], "N")

    for field in (
        PTB.EXACT_FIELDS["Support_Required"],
        PTB.EXACT_FIELDS["Drilling_Required"],
        PTB.EXACT_FIELDS["Final_PME"],
    ):
        out[field] = out[field].astype(str).str.upper().replace({"1": "Y", "TRUE": "Y", "0": "N", "FALSE": "N"})
    return _canonicalize_pole_rows_from_ptype(out)


def _normalise_existing_network_for_boq(net_lns: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = net_lns.copy()
    if "is_trunk" not in out.columns:
        if "ln_kind" in out.columns:
            out["is_trunk"] = [1 if str(value).strip().upper() == "TRUNK" else 0 for value in out["ln_kind"]]
        else:
            out["is_trunk"] = 0
    out["is_trunk"] = pd.to_numeric(out["is_trunk"], errors="coerce").fillna(0).astype(int)
    return out


def _customer_summary_for_existing_boq(
    customers: Optional[gpd.GeoDataFrame],
    network: gpd.GeoDataFrame,
    service_cable: Optional[gpd.GeoDataFrame],
) -> Dict[str, float]:
    if customers is None or customers.empty:
        return {"served": 0.0, "outlying": 0.0}
    try:
        customer_points = PTB.normalize_customer_points(customers)
        return PTB.summarize_customer_service(
            customer_points,
            network,
            service_cable,
            float(PTB.RULES["customer_snap_tol_m"]),
        )
    except Exception:
        status_col = next((col for col in ("status", "served") if col in customers.columns), "")
        if status_col:
            values = customers[status_col].astype(str).str.upper().str.strip()
            served = int(values.isin({"1", "Y", "YES", "TRUE", "SERVED"}).sum())
            return {"served": float(served), "outlying": float(max(len(customers) - served, 0))}
    return {"served": 0.0, "outlying": float(len(customers))}


def _write_boq_from_existing_layers(
    ctx: Dict[str, Any],
    *,
    poles_all: gpd.GeoDataFrame,
    net_lns: gpd.GeoDataFrame,
    gu: gpd.GeoDataFrame,
    service_cable: Optional[gpd.GeoDataFrame],
    support_cable: Optional[gpd.GeoDataFrame],
    support_points: Optional[gpd.GeoDataFrame],
    customers: Optional[gpd.GeoDataFrame],
    boq_path: str,
) -> pd.DataFrame:
    poles_for_boq = _normalise_existing_poles_for_boq(poles_all)
    network_for_boq = _normalise_existing_network_for_boq(net_lns)
    gu_points = PTB.normalize_gu_points(gu)
    customer_summary = _customer_summary_for_existing_boq(customers, network_for_boq, service_cable)
    boq = PTB.build_boq(
        poles_for_boq,
        network_for_boq,
        gu_points,
        service_cable,
        support_cable,
        customer_summary,
        support_points=support_points,
    )
    boq.to_csv(boq_path, index=False)
    U._log(ctx, f"Stage11A: BOQ-only refresh complete ({len(boq)} row(s)).")
    return boq


def _sync_exact_output_layers(
    ctx: Dict[str, Any],
    *,
    final_dir: str,
    poles_all: gpd.GeoDataFrame,
    service_cable: Optional[gpd.GeoDataFrame] = None,
    customers: Optional[gpd.GeoDataFrame] = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    poles_path = os.path.join(final_dir, "poles_all.shp")
    preserved_poles = _preserve_edited_grid_input_poles(ctx, poles_all.copy())
    updated_poles = PTB.annotate_pme_type_overlay(preserved_poles, mutate_ptype=True)
    if service_cable is None:
        service_cable = _optional_final_layer(final_dir, "svc_cbl.shp")
    if customers is None:
        customers = _optional_final_layer(final_dir, "cust_out.shp")
    customer_counts = _customer_counts_by_pole(service_cable, customers)
    _write_public_gdf(_public_pole_table(updated_poles, customer_counts), poles_path)
    _write_per_type_layers(final_dir, updated_poles)
    _write_service_layer(final_dir, updated_poles)
    _write_pme_subset(final_dir, updated_poles, customer_counts=customer_counts)
    authoritative = _subset_authoritative_from_full(updated_poles)
    ctx["stage11a_total_poles_full"] = int(len(updated_poles))
    ctx["stage11a_service_poles"] = int(PTB.detect_service_poles(updated_poles).sum())
    ctx["stage11a_authoritative_poles"] = int(len(authoritative))
    base_review = (
        authoritative["ptype_base"].astype(str)
        if not authoritative.empty and "ptype_base" in authoritative.columns
        else authoritative["ptype"].astype(str)
        if not authoritative.empty
        else pd.Series([], dtype="object")
    )
    ctx["stage11a_manual_review"] = int((base_review == "review").sum()) if not authoritative.empty else 0
    ctx["stage11a_pme_total"] = (
        int((authoritative["pme"].fillna(0).astype(int) == 1).sum())
        if not authoritative.empty and "pme" in authoritative.columns
        else 0
    )
    return updated_poles, authoritative


def _repair_edited_grid_result_from_mainline_topology(
    ctx: Dict[str, Any],
    result: PTB.PoleTruthResult,
    net_lns: gpd.GeoDataFrame,
    params: Dict[str, Any],
) -> PTB.PoleTruthResult:
    if not (_truthy(ctx.get("edited_grid_recalc")) or _truthy(ctx.get("stage11a_repair_pole_truth_from_topology"))):
        return result
    repaired = s08.repair_poles_from_mainline_topology(ctx, result.full_poles, net_lns, params=params)
    authoritative = _subset_authoritative_from_full(repaired)
    result.full_poles = repaired
    result.authoritative_poles = authoritative
    result.pme_poles = (
        authoritative[authoritative["pme"].fillna(0).astype(int) == 1].copy()
        if "pme" in authoritative.columns
        else authoritative[authoritative.get("Final_PME", "").astype(str).str.upper() == "Y"].copy()
    )
    result.per_type_layers = {
        ptype: authoritative[authoritative["ptype"].astype(str) == ptype].copy()
        for ptype in PTB.POLE_FILE_NAMES
    }
    return result


def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        regenerate_poles = _ctx_bool(ctx, "stage11a_regen_poles", True)
        regenerate_boq = _ctx_bool(ctx, "stage11a_regen_boq", True)
        refresh_supports = _ctx_bool(ctx, "stage11a_refresh_supports", True)

        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._fail(ctx, "crs_epsg missing/invalid; cannot run Stage11A.")

        final_dir = str(ctx.get("final_dir") or "").strip()
        if not final_dir:
            return U._fail(ctx, "final_dir missing; cannot run Stage11A.")

        poles_path = os.path.join(final_dir, "poles_all.shp")
        net_path = os.path.join(final_dir, "net_lns.shp")
        svc_path = os.path.join(final_dir, "svc_cbl.shp")
        support_path = _support_line_path(final_dir)
        support_points_path = _support_point_path(final_dir)
        cust_path = os.path.join(final_dir, "cust_out.shp")
        gu_path = _find_gu_path(ctx)

        if (regenerate_poles or regenerate_boq) and not gu_path:
            return U._fail(ctx, "Missing GU/source layer (src_shp or src_shp_original) for Stage11A.")

        poles_all = _load_layer(poles_path, epsg, ctx, "poles_all")
        net_lns = _load_layer(net_path, epsg, ctx, "net_lns")
        svc_cbl = _load_layer(svc_path, epsg, ctx, "svc_cbl", optional=True)
        support_cbl = _load_layer(support_path, epsg, ctx, "supports_lines", optional=True)
        support_pts = _load_layer(support_points_path, epsg, ctx, "supports_points", optional=True)
        cust_out = _load_layer(cust_path, epsg, ctx, "cust_out", optional=True)
        gu = _load_layer(gu_path, epsg, ctx, "gu") if gu_path else None
        assert poles_all is not None and net_lns is not None
        truth_trunk, truth_feeder, analysis_net_lns = _load_canonical_mainlines(ctx, final_dir=final_dir, epsg=epsg, fallback_net=net_lns)

        boq_path = os.path.join(final_dir, "bill_of_quantities.csv")
        qa_summary_path = os.path.join(final_dir, "qa_summary.csv")
        field_map_path = os.path.join(final_dir, "field_name_map.csv")
        process_log_path = os.path.join(final_dir, "process_log.txt")

        if not regenerate_poles:
            if refresh_supports:
                U._log(ctx, "Stage11A: refreshing supports against existing pole truth.")
                support_ctx = dict(ctx)
                support_ctx["stage8_skip_pole_truth_repair"] = 1
                support_out = s08.run_stage(support_ctx)
                if not isinstance(support_out, dict):
                    return U._fail(ctx, "Stage11A: support refresh returned a non-dict response.")
                if str(support_out.get("status", "")).upper() != "OK":
                    return support_out
                ctx.update(support_out)
                poles_all = _load_layer(poles_path, epsg, ctx, "poles_all_after_support_refresh")
                support_path = _support_line_path(final_dir)
                support_points_path = _support_point_path(final_dir)
                support_cbl = _load_layer(support_path, epsg, ctx, "supports_lines_after_refresh", optional=True)
                support_pts = _load_layer(support_points_path, epsg, ctx, "supports_points_after_refresh", optional=True)
                assert poles_all is not None
                updated_poles, _authoritative = _sync_exact_output_layers(
                    ctx,
                    final_dir=final_dir,
                    poles_all=poles_all,
                    service_cable=svc_cbl,
                    customers=cust_out,
                )
            else:
                updated_poles = poles_all.copy()

            if regenerate_boq:
                assert gu is not None
                boq = _write_boq_from_existing_layers(
                    ctx,
                    poles_all=updated_poles,
                    net_lns=analysis_net_lns,
                    gu=gu,
                    service_cable=svc_cbl,
                    support_cable=support_cbl,
                    support_points=support_pts,
                    customers=cust_out,
                    boq_path=boq_path,
                )
                ctx["bill_of_quantities_csv"] = boq_path
                ctx["exact_bill_of_quantities_csv"] = boq_path
                ctx["stage11a_boq_rows"] = int(len(boq))
                ctx["stage11a_boq_only_refresh"] = 1
            elif not refresh_supports:
                U._log(ctx, "Stage11A: no pole or BOQ refresh requested; leaving pole truth and BOQ unchanged.")

            U._write_json(ctx["run_settings_path"], ctx)
            return {**ctx, "status": "OK"}

        trunk, feeder = truth_trunk, truth_feeder
        if trunk.empty and feeder.empty:
            return U._fail(ctx, "Stage11A: net_lns.shp has no usable network geometry.")
        root_pole_ids = _collect_root_pole_ids(ctx)
        assert gu is not None

        U._log(ctx, "Stage11A: running exact pole classification + PME + BOQ postprocessor.")
        result = PTB.run_pole_truth_pipeline(
            trunk=trunk,
            feeder=feeder,
            poles_all=poles_all,
            gu=gu,
            service_cable=svc_cbl,
            customers=cust_out,
            root_pole_ids=root_pole_ids,
            log=lambda msg: U._log(ctx, msg),
        )
        result = _repair_edited_grid_result_from_mainline_topology(ctx, result, analysis_net_lns, params)
        result = _refresh_preserved_pole_result(ctx, result, apply_review_overrides=False)

        review_payload = _pole_review_payload(ctx, result.authoritative_poles)
        review_overrides = _validated_pole_review_overrides(ctx, review_payload)
        if _review_enabled(ctx) and review_overrides is None:
            ctx["stage11a_pole_review_pending"] = review_payload
            U._write_json(ctx["run_settings_path"], ctx)
            return U._need_user_input(
                ctx,
                "POLE_CLASSIFICATION_REVIEW",
                "Review pole classifications before BOQ generation. Rows highlighted for manual review are unknown or ambiguous to the program and need attention, but you may reclassify any pole.",
                review_payload,
            )
        if review_overrides:
            U._log(ctx, f"Stage11A: applying {len(review_overrides)} user pole classification override(s) before BOQ generation.")
            result = PTB.run_pole_truth_pipeline(
                trunk=trunk,
                feeder=feeder,
                poles_all=poles_all,
                gu=gu,
                service_cable=svc_cbl,
                customers=cust_out,
                root_pole_ids=root_pole_ids,
                classification_overrides=review_overrides,
                log=lambda msg: U._log(ctx, msg),
            )
            result = _repair_edited_grid_result_from_mainline_topology(ctx, result, analysis_net_lns, params)
            result = _refresh_preserved_pole_result(ctx, result, apply_review_overrides=True)
        elif _review_enabled(ctx):
            U._log(ctx, "Stage11A: pole classification review confirmed with no user reclassifications.")

        _write_gdf(result.full_poles, poles_path, shapefile_safe=True)
        for key, shp_name in PTB.QA_LAYER_FILE_NAMES.items():
            layer = result.qa_layers.get(key)
            out_path = os.path.join(final_dir, shp_name)
            if layer is None or layer.empty:
                _remove_shp_set(out_path)
                continue
            _write_gdf(layer, out_path, shapefile_safe=True)

        if not regenerate_boq:
            U._log(ctx, "Stage11A: BOQ refresh not requested; existing bill_of_quantities.csv was left unchanged.")
        for legacy_csv in (qa_summary_path, field_map_path):
            try:
                if os.path.exists(legacy_csv):
                    os.remove(legacy_csv)
            except Exception:
                pass
        with open(process_log_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(result.log_lines) + "\n")

        if refresh_supports:
            U._log(ctx, "Stage11A: refreshing supports against exact final pole truth.")
            support_ctx = dict(ctx)
            support_ctx["stage8_skip_pole_truth_repair"] = 1
            support_out = s08.run_stage(support_ctx)
            if not isinstance(support_out, dict):
                return U._fail(ctx, "Stage11A: support refresh returned a non-dict response.")
            if str(support_out.get("status", "")).upper() != "OK":
                return support_out
            ctx.update(support_out)
            updated_poles = _load_layer(poles_path, epsg, ctx, "poles_all_after_support_refresh")
            assert updated_poles is not None
            support_path = _support_line_path(final_dir)
            support_points_path = _support_point_path(final_dir)
            support_cbl = _load_layer(support_path, epsg, ctx, "supports_lines_after_refresh", optional=True)
            support_pts = _load_layer(support_points_path, epsg, ctx, "supports_points_after_refresh", optional=True)
        else:
            updated_poles = result.full_poles.copy()
        updated_poles, authoritative = _sync_exact_output_layers(
            ctx,
            final_dir=final_dir,
            poles_all=updated_poles,
            service_cable=svc_cbl,
            customers=cust_out,
        )
        if regenerate_boq:
            assert gu is not None
            boq = _write_boq_from_existing_layers(
                ctx,
                poles_all=updated_poles,
                net_lns=analysis_net_lns,
                gu=gu,
                service_cable=svc_cbl,
                support_cable=support_cbl,
                support_points=support_pts,
                customers=cust_out,
                boq_path=boq_path,
            )
            ctx["stage11a_boq_rows"] = int(len(boq))
        if regenerate_boq or os.path.exists(boq_path):
            ctx["bill_of_quantities_csv"] = boq_path
            ctx["exact_bill_of_quantities_csv"] = boq_path
        ctx.pop("qa_summary_csv", None)
        ctx.pop("field_name_map_csv", None)
        ctx["pole_truth_process_log"] = process_log_path
        if regenerate_boq:
            ctx["stage11a_boq_rows"] = int(len(result.boq))
        ctx["stage11a_exact_truth_applied"] = 1
        ctx["stage11a_pole_review_count"] = int((result.authoritative_poles.get("ptype_ovrd", pd.Series([], dtype="int64")).fillna(0).astype(int) == 1).sum()) if not result.authoritative_poles.empty else 0
        U._log(
            ctx,
            "Stage11A: exact postprocessing complete "
            f"(authoritative_poles={ctx['stage11a_authoritative_poles']}, "
            f"manual_review={ctx['stage11a_manual_review']}, "
            f"pme={ctx['stage11a_pme_total']}, "
            f"boq_rows={ctx.get('stage11a_boq_rows', 'not refreshed')}).",
        )
        U._write_json(ctx["run_settings_path"], ctx)
        return {**ctx, "status": "OK"}
    except Exception as exc:
        return U._fail(ctx, f"Stage11A error: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_settings", required=True)
    args = parser.parse_args()
    ctx0 = U._read_json(os.path.abspath(args.run_settings))
    out0 = run_stage(ctx0)
    U._write_json(os.path.abspath(out0.get("run_settings_path", args.run_settings)), out0)
    if out0.get("status") != "OK":
        raise SystemExit(1)
