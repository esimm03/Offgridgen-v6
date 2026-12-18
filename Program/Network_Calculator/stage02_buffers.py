# ==================
# stage02_buffers.py
# ==================
"""
Stage 2 — customer buffers + road corridor buffer (Mode B), cust_id validation.

FIX:
- Customer buffering uses cov_rad_m (coverage/service radius).
- max_svc_m remains a Stage 9 constraint (service cable max length), NOT used here.
- If cov_rad_m is missing/invalid -> FAIL with a clear message (no fallback).

AMENDMENT (Customer IDs must persist for later stages):
- Stage 2 now ALWAYS writes a standardized customer POINT layer containing cust_id into:
    01_intermediate_layers/customers_pts.shp
- Stage 2 updates ctx["cust_shp"] to point to this standardized layer, so Stage 3+ always
  read a customer layer that contains cust_id.
- If cust_id is missing/blank/duplicate and user permission is required:
    returns NEED_USER_INPUT(kind=NEED_ASSIGN_DEFAULT_CUST_IDS)

IMPORTANT COMPATIBILITY FIX (for Stage 1 auto-written customer point copy):
- Stage 1 may write a working customer point shapefile with fieldname sanitization/truncation.
  This can break naive name-based auto-detection (e.g., "customer_id" -> "custome123").
- Stage 2 now includes robust, deterministic heuristic detection for:
    - customer ID field (unique/non-blank candidate selection)
    - dwelling type field (low-cardinality string-like candidate selection)
    - 3-phase field (boolean-like candidate selection)
  This preserves expected behavior when standard names exist, and prevents silent misbehavior
  when upstream fieldnames are sanitized.

BUGFIX (2026-01-25):
- Fix ambiguous truth-value crash:
    Stage2 previously called U._stable_sort_points(cust) where cust is a GeoDataFrame.
    Stage1 helper evaluates (points or []) which triggers GeoDataFrame truthiness and crashes:
        "The truth value of a GeoDataFrame is ambiguous"
  Stage2 now uses a local deterministic GeoDataFrame point-sort by (x,y) without boolean evaluation.

MINOR ROBUSTNESS FIX (2026-01-28):
- When summarizing ID issues, do NOT treat blanks/None/NaN as "duplicates".
  This prevents confusing "duplicate IDs" reports when the real issue is blanks.

CLI:
  python stage02_buffers.py --run_settings "<path_to_run_settings.json>"
"""

from __future__ import annotations

import argparse
from shapely.ops import unary_union
import os
import re
from typing import Any, Dict, Tuple, List, Optional

import geopandas as gpd

import stage01_setup_and_params as U
from gridplanner_core import customer_value as CV
from gridplanner_core import rules as core_rules


# -------------------------
# Field auto-detection helpers (robust to shapefile field truncation/sanitization)
# -------------------------

def _auto_detect_id_field(cols) -> str | None:
    prefs = ["cust_id", "customer_id", "id", "ID", "Id", "custid", "custID"]
    for p in prefs:
        if p in cols:
            return p
    return None


def _auto_detect_dw_field(cols) -> str | None:
    prefs = ["dw_type", "bld_type", "dwelling", "type", "bldtype", "use"]
    for p in prefs:
        if p in cols:
            return p
    return None


def _auto_detect_ph3_field(cols) -> str | None:
    prefs = ["ph3", "three_ph", "3phase", "threeph", "ph_3", "3_ph"]
    for p in prefs:
        if p in cols:
            return p
    return None


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())

def _load_no_go_union(ctx, params, epsg: int):
    p = str(ctx.get("exclusion_shp") or "").strip()
    if not p:
        return None
    if not os.path.exists(p):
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

def _pick_best_id_field_by_data(cust: gpd.GeoDataFrame) -> Optional[str]:
    """
    Deterministic heuristic:
      - consider all non-geometry columns
      - prefer columns with:
          * minimal blank/null after stripping
          * minimal duplicates (ideally 0 duplicate values)
          * many distinct values (ideally equals nonblank count)
      - soft-prefer names that contain 'id'/'cust'
    """
    if cust is None or cust.empty:
        return None

    candidates: List[str] = [c for c in cust.columns if c != "geometry"]
    if not candidates:
        return None

    n = int(len(cust))
    scored: List[Tuple[Tuple[int, int, int, int, str], str]] = []

    for c in candidates:
        try:
            s = cust[c]
        except Exception:
            continue

        try:
            s_str = s.astype(str)
        except Exception:
            s_str = s.apply(lambda x: "" if x is None else str(x))

        blanks = int(s.isna().sum() + (s_str.str.strip() == "").sum())
        nonblank_mask = ~(s.isna() | (s_str.str.strip() == ""))
        nonblank = int(nonblank_mask.sum())
        if nonblank == 0:
            continue

        vals = s_str[nonblank_mask].str.strip()
        try:
            unique = int(vals.nunique(dropna=True))
        except Exception:
            unique = len(set(vals.tolist()))
        dups = int(nonblank - unique)

        nm = _norm_name(str(c))
        name_penalty = 0
        if "id" in nm:
            name_penalty -= 2
        if "cust" in nm or "customer" in nm:
            name_penalty -= 1
        if "type" in nm or "dw" in nm or "phase" in nm or "ph3" in nm or "load" in nm:
            name_penalty += 2

        try:
            if s.dtype is not None and str(s.dtype).lower().startswith("float"):
                name_penalty += 1
        except Exception:
            pass

        if n > 1 and unique <= 1:
            continue

        score = (dups, blanks, -unique, name_penalty, str(c))
        scored.append((score, str(c)))

    if not scored:
        return None

    scored.sort(key=lambda x: x[0])
    return scored[0][1]


def _auto_detect_id_field_heuristic(cust: gpd.GeoDataFrame, ctx: Dict[str, Any]) -> str | None:
    cols = list(cust.columns)

    direct = _auto_detect_id_field(cols)
    if direct:
        return direct

    prefs_norm = [_norm_name(x) for x in ["cust_id", "customer_id", "custid", "customerid", "id"]]
    nm_to_col: Dict[str, str] = {_norm_name(c): c for c in cols if c != "geometry"}
    for pn in prefs_norm:
        if pn in nm_to_col:
            return nm_to_col[pn]

    pick = _pick_best_id_field_by_data(cust)
    if pick:
        U._log(ctx, f"Stage2: auto-detected customer ID field by heuristic: {pick}")
        return pick

    return None


def _is_boolish(v: Any) -> bool:
    if v is None:
        return True
    s = str(v).strip().lower()
    if s in ("", "0", "1", "y", "n", "yes", "no", "true", "false", "t", "f"):
        return True
    try:
        float(s)
        return True
    except Exception:
        return False


def _pick_best_bool_field(cust: gpd.GeoDataFrame) -> Optional[str]:
    cols = [c for c in cust.columns if c != "geometry"]
    if not cols:
        return None

    scored: List[Tuple[Tuple[int, int, int, str], str]] = []
    for c in cols:
        s = cust[c]
        try:
            ss = s.astype(str).str.strip()
        except Exception:
            ss = s.apply(lambda x: "" if x is None else str(x).strip())

        nonblank = ss[ss != ""]
        if len(nonblank) == 0:
            continue

        boolish = sum(1 for v in nonblank.tolist() if _is_boolish(v))
        ratio = boolish / max(1, len(nonblank))

        try:
            uniq = int(nonblank.nunique(dropna=True))
        except Exception:
            uniq = len(set(nonblank.tolist()))

        if ratio < 0.95:
            continue
        if uniq > 6:
            continue

        nm = _norm_name(str(c))
        name_bonus = 0
        if "ph3" in nm or "three" in nm or "3" in nm:
            name_bonus -= 2
        if "ph" in nm or "phase" in nm:
            name_bonus -= 1

        ratio_scaled = int(ratio * 1000)
        score = (uniq, -ratio_scaled, name_bonus, str(c))
        scored.append((score, str(c)))

    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    return scored[0][1]


def _pick_best_dwelling_field(cust: gpd.GeoDataFrame) -> Optional[str]:
    cols = [c for c in cust.columns if c != "geometry"]
    if not cols:
        return None

    scored: List[Tuple[Tuple[int, int, int, str], str]] = []
    n = int(len(cust))

    for c in cols:
        s = cust[c]
        try:
            ss = s.astype(str).str.strip()
        except Exception:
            ss = s.apply(lambda x: "" if x is None else str(x).strip())

        blanks = int((ss == "").sum())
        nonblank = ss[ss != ""]
        if len(nonblank) == 0:
            continue

        numericish = 0
        for v in nonblank.head(50).tolist():
            try:
                float(str(v))
                numericish += 1
            except Exception:
                pass
        if numericish / max(1, min(50, len(nonblank))) > 0.8:
            continue

        try:
            uniq = int(nonblank.nunique(dropna=True))
        except Exception:
            uniq = len(set(nonblank.tolist()))

        if uniq > max(30, int(0.5 * n)):
            continue

        nm = _norm_name(str(c))
        name_bonus = 0
        if "dw" in nm or "dwell" in nm:
            name_bonus -= 2
        if "bld" in nm or "build" in nm:
            name_bonus -= 1
        if "type" in nm or "use" in nm:
            name_bonus -= 1

        score = (uniq, blanks, name_bonus, str(c))
        scored.append((score, str(c)))

    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    return scored[0][1]


# -------------------------
# Value normalization
# -------------------------

def _normalize_ph3(val: Any) -> int:
    if val is None:
        return 0
    s = str(val).strip().lower()
    if s in ("1", "y", "yes", "true", "t"):
        return 1
    if s in ("0", "n", "no", "false", "f", ""):
        return 0
    try:
        return 1 if float(s) != 0.0 else 0
    except Exception:
        return 0


# -------------------------
# Deterministic sorting for GeoDataFrame Points (FIX for ambiguous truth value)
# -------------------------

def _geom_xy_safe(g) -> Tuple[float, float]:
    """
    Returns (x,y) for a geometry deterministically.
    Handles Point and MultiPoint (or odd cases) via centroid fallback.
    """
    if g is None:
        return (float("inf"), float("inf"))
    try:
        if g.is_empty:
            return (float("inf"), float("inf"))
    except Exception:
        pass

    try:
        return (float(g.x), float(g.y))
    except Exception:
        pass

    try:
        c = g.centroid
        return (float(c.x), float(c.y))
    except Exception:
        return (float("inf"), float("inf"))


def _stable_sort_customers_gdf(cust: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Deterministic stable ordering for customer GeoDataFrame by geometry coordinates.
    Uses mergesort for stability.
    """
    if cust is None or cust.empty:
        return cust

    g = cust.copy()
    xy = g.geometry.apply(_geom_xy_safe)
    g["_sx"] = [a for a, _b in xy]
    g["_sy"] = [_b for a, _b in xy]

    g = g.sort_values(by=["_sx", "_sy"], kind="mergesort").reset_index(drop=True)
    g = g.drop(columns=["_sx", "_sy"], errors="ignore")
    return g


def _assign_default_ids(
    cust: gpd.GeoDataFrame,
    prefix: str,
    start: int,
    ctx: Dict[str, Any],
) -> gpd.GeoDataFrame:
    """
    Deterministic ID assignment:
      - stable sort by coordinates (deterministic)
      - assigns cust_id = f"{prefix}{i:04d}" (i from start)
    """
    prefix = (prefix or "C").strip() or "C"
    if start < 1:
        start = 1

    cust_sorted = _stable_sort_customers_gdf(cust)

    n = int(len(cust_sorted))
    new_ids = [f"{prefix}{start + i:04d}" for i in range(n)]

    cust_sorted = cust_sorted.copy()
    cust_sorted["cust_id"] = new_ids
    U._log(ctx, f"Stage2: assigned deterministic default cust_id values (prefix={prefix}, start={start}, n={n})")
    return cust_sorted


# -------------------------
# ID issue summarizer (ROBUSTNESS FIX)
# -------------------------

def _summarise_id_issues(series) -> Tuple[int, int]:
    """
    Returns (blank_or_null_count, duplicate_count).
    Duplicate count ignores blanks/nulls/NAN-like strings.
    """
    s_raw = series
    try:
        s_str = series.astype(str)
    except Exception:
        s_str = series.apply(lambda x: "" if x is None else str(x))

    s_clean = s_str.str.strip()
    blank_mask = (
        s_raw.isna()
        | (s_clean == "")
        | (s_clean.str.lower().isin(["none", "null", "nan"]))
    )
    blank = int(blank_mask.sum())

    nonblank = s_clean[~blank_mask]
    dup = int(nonblank.duplicated().sum())

    return blank, dup


# -------------------------
# Stage 2 core
# -------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        if not ctx.get("run_dir"):
            return U._fail(ctx, "Missing run_dir; run Stage 1 first.")

        if not ctx.get("run_settings_path"):
            ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; Stage 13 must provide EPSG.")

        cust_shp = ctx.get("cust_shp")
        if not cust_shp or not os.path.exists(cust_shp):
            return U._fail(ctx, "Missing customer input shapefile path (cust_shp).")

        cust = gpd.read_file(cust_shp)
        if cust.empty:
            return U._fail(ctx, "Customer layer is empty.")

        cust = U._ensure_customers_points_by_centroid(cust, ctx, label="customers")

        if not any(t.lower().startswith("point") for t in cust.geom_type.unique()):
            return U._fail(ctx, f"Customer layer must be Point after conversion. Got {cust.geom_type.unique().tolist()}")

        if not U._crs_is_projected_m(cust.crs):
            if not ctx.get("crs_epsg") and not params.get("crs_epsg"):
                return U._need_user_input(ctx, "NEED_EPSG", "Customer CRS missing/not metres; provide crs_epsg.")
            cust = U._reproject_to_epsg(cust, int(params.get("crs_epsg", ctx.get("crs_epsg"))), ctx, "customers")
        else:
            cust = U._reproject_to_epsg(cust, epsg, ctx, "customers")

        cols = list(cust.columns)

        # -------------------------
        # Customer ID enforcement (robust)
        # -------------------------
        id_field = ctx.get("cust_id_field")
        if id_field and id_field not in cust.columns:
            U._log(ctx, f"WARNING: ctx['cust_id_field']='{id_field}' not found in customer columns; will auto-detect.")
            id_field = None

        if not id_field:
            id_field = _auto_detect_id_field_heuristic(cust, ctx)

        if not id_field or id_field not in cust.columns:
            U._log(ctx, f"ID check (customers): field '{id_field or 'cust_id'}' is MISSING. Stage 2/13 will ask to assign default IDs.")
            id_field = id_field or "cust_id"
            blank = int(len(cust))
            dup = 0
        else:
            blank, dup = _summarise_id_issues(cust[id_field])

        need_fix = (blank > 0) or (dup > 0)

        if need_fix:
            msg = (
                "Customer IDs are required. The customer ID field is missing or contains blank/duplicate IDs.\n"
                f"Detected issues: {blank} blank/null IDs, {dup} duplicates.\n"
                "May the program assign default IDs to fix this? (This will create/overwrite the internal 'cust_id' field.)\n"
                "If you choose 'no', you must correct the IDs in GIS and rerun."
            )
            U._log(ctx, "WARNING: " + msg.replace("\n", " "))

            allow = bool(ctx.get("allow_default_cust_ids", False))
            if not allow:
                return U._need_user_input(
                    ctx,
                    "NEED_ASSIGN_DEFAULT_CUST_IDS",
                    msg,
                    payload={
                        "suggested_prefix": ctx.get("default_cust_id_prefix", "C"),
                        "suggested_start": int(ctx.get("default_cust_id_start", 1)),
                        "detected": {"blank_or_null": int(blank), "duplicates": int(dup), "field": id_field},
                    },
                )

            prefix = str(ctx.get("default_cust_id_prefix", "C"))
            start = int(ctx.get("default_cust_id_start", 1))
            cust = _assign_default_ids(cust, prefix=prefix, start=start, ctx=ctx)

            kept_existing = 0
            assigned_new = int(len(cust))
            U._log(
                ctx,
                f"Stage2: default customer ID assignment applied — policy=assigned_default, "
                f"src_field={id_field}, kept_existing={kept_existing}, assigned_new={assigned_new}, "
                f"prefix={prefix}, start={start}"
            )
        else:
            cust = cust.copy()
            cust["cust_id"] = cust[id_field].astype(str).str.strip()

        if "cust_id" not in cust.columns:
            return U._fail(ctx, "Stage2 internal error: cust_id not created.")
        if cust["cust_id"].isna().any() or (cust["cust_id"].astype(str).str.strip() == "").any():
            return U._fail(ctx, "cust_id contains null/blank values after Stage2 ID handling.")
        dup_vals = cust["cust_id"][cust["cust_id"].duplicated()].tolist()
        if dup_vals:
            return U._fail(ctx, f"cust_id must be unique after Stage2. Duplicates (first 20): {dup_vals[:20]}")

        # -------------------------
        # Dwelling type (robust)
        # -------------------------
        dw_field = ctx.get("dw_type_field")
        if dw_field and dw_field not in cust.columns:
            U._log(ctx, f"WARNING: ctx['dw_type_field']='{dw_field}' not found; will auto-detect.")
            dw_field = None
        if not dw_field:
            dw_field = _auto_detect_dw_field(cols) or _pick_best_dwelling_field(cust)

        if dw_field and dw_field in cust.columns:
            cust["dw_type"] = cust[dw_field].astype(str)
        else:
            cust["dw_type"] = ""
            U._log(ctx, "WARNING: dwelling type field not detected; dw_type set to blank.")

        # -------------------------
        # 3-phase (robust)
        # -------------------------
        ph3_field = ctx.get("ph3_field")
        if ph3_field and ph3_field not in cust.columns:
            U._log(ctx, f"WARNING: ctx['ph3_field']='{ph3_field}' not found; will auto-detect.")
            ph3_field = None
        if not ph3_field:
            ph3_field = _auto_detect_ph3_field(cols) or _pick_best_bool_field(cust)

        if ph3_field and ph3_field in cust.columns:
            cust["ph3"] = cust[ph3_field].apply(_normalize_ph3).astype(int)
        else:
            cust["ph3"] = 0
            U._log(ctx, "ph3 field missing; created ph3=0 for all customers.")

        if "load_w" in cust.columns:
            try:
                cust["load_w"] = cust["load_w"].astype(float)
            except Exception:
                cust["load_w"] = float(params.get("def_load", 1500.0))

        cust, value_stats = CV.apply_customer_value_config(cust, ctx)
        ctx["customer_value_requested"] = int(value_stats.get("requested", 0) or 0)
        ctx["customer_value_enabled"] = int(value_stats.get("enabled", 0) or 0)
        ctx["customer_value_active_for_run"] = int(value_stats.get("active", 0) or 0)
        ctx["customer_value_type_field_used"] = str(value_stats.get("field_name", "") or "")
        ctx["customer_value_source"] = str(value_stats.get("source", "equal_priority") or "equal_priority")
        ctx["customer_value_missing_count"] = int(value_stats.get("missing_count", 0) or 0)
        ctx["customer_value_unknown_count"] = int(value_stats.get("unknown_count", 0) or 0)
        ctx["customer_value_unknown_values"] = list(value_stats.get("unknown_values", []) or [])
        if int(value_stats.get("active", 0) or 0) == 1:
            U._log(
                ctx,
                "Stage2: customer value weighting active "
                f"(field={ctx['customer_value_type_field_used'] or '(none)'}, "
                f"missing={ctx['customer_value_missing_count']}, "
                f"unknown={ctx['customer_value_unknown_count']}).",
            )
        elif int(ctx.get("customer_value_trim_enabled", 0) or 0) == 1:
            U._log(
                ctx,
                "Stage2: customer value weighting requested but equal-priority fallback is being used "
                f"(field={ctx['customer_value_type_field_used'] or '(none)'}, "
                f"missing={ctx['customer_value_missing_count']}, "
                f"unknown={ctx['customer_value_unknown_count']}).",
            )

        # -------------------------
        # NO-GO ZONES: customers inside are forced OUTLIER (removed from active set)
        # -------------------------
        use_no_go = str(params.get("plan_mode") or "").strip().upper() in {
            "RESPECT_NO_GO_ZONES",
            "RESPECT_NOGO",
            "RESPECT_NO_GO",
        }

        # Prefer the new key; fall back to existing optional exclusion_shp if you reuse it
        ng_path = str(
            ctx.get("no_go_zones_shp")
            or ctx.get("no_go_shp")
            or ctx.get("exclusion_shp")
            or ""
        ).strip()

        if use_no_go:
            if (not ng_path) or (not os.path.exists(ng_path)):
                return U._fail(
                    ctx,
                    "RESPECT_NO_GO_ZONES selected but no no-go zones shapefile was provided.\n"
                    "Expected ctx['no_go_zones_shp'] (or ctx['exclusion_shp'] as fallback)."
                )

            no_go = gpd.read_file(ng_path)
            if no_go.empty:
                U._log(ctx, "Stage2: no_go_zones layer is empty; no customers removed.")
            else:
                # Reproject to working EPSG if needed
                try:
                    if no_go.crs is None or no_go.crs.to_epsg() != epsg:
                        no_go = U._reproject_to_epsg(no_go, epsg, ctx, "no_go_zones")
                except Exception:
                    pass

                no_go_u = no_go.unary_union

                # Point is an outlier if it is inside OR exactly on the boundary
                inside = cust.geometry.within(no_go_u) | cust.geometry.intersects(no_go_u)
                n_in = int(inside.sum())

                if n_in > 0:
                    cust_in = cust.loc[inside].copy()
                    cust = cust.loc[~inside].copy()

                    out_ng = os.path.join(ctx["inter_dir"], "customers_no_go.shp")

                    keep_ng_cols = ["cust_id", "ph3", "dw_type", *CV.DERIVED_FIELDS]
                    if "load_w" in cust_in.columns:
                        keep_ng_cols.append("load_w")
                    keep_ng_cols.append("geometry")

                    cust_in = cust_in[keep_ng_cols].copy()
                    U._write_shp(cust_in, out_ng)

                    ctx["stage2_customers_no_go_shp"] = out_ng
                    ctx["stage2_no_go_cust_ids"] = cust_in["cust_id"].astype(str).tolist()

                    U._log(
                        ctx,
                        f"Stage2: removed {n_in} customers inside no_go_zones -> customers_no_go.shp. "
                        "These customers are treated as OUTLIERS."
                    )


        # -------------------------
        # Persist standardized customer points for later stages
        # -------------------------
        out_customers_pts = os.path.join(ctx["inter_dir"], "customers_pts.shp")

        keep_cols = ["cust_id", "ph3", "dw_type", *CV.DERIVED_FIELDS]
        if "load_w" in cust.columns:
            keep_cols.append("load_w")
        keep_cols.append("geometry")

        cust_pts = cust[keep_cols].copy()
        U._write_shp(cust_pts, out_customers_pts)
        U._log(ctx, f"Stage2: wrote customers_pts.shp (standardized customers with cust_id) (n={len(cust_pts)})")

        if "cust_shp_original" not in ctx:
            ctx["cust_shp_original"] = cust_shp
        ctx["customers_std_shp"] = out_customers_pts
        ctx["cust_shp"] = out_customers_pts

        # -------------------------
        # Buffer by cov_rad_m (STRICT)
        # -------------------------
        if "cov_rad_m" not in params:
            return U._fail(
                ctx,
                "Missing parameter cov_rad_m. Add cov_rad_m (coverage/service radius in metres) to parameters.txt / Stage 1 schema.",
            )

        cov_rad = float(params.get("cov_rad_m") or 0.0)
        if cov_rad <= 0:
            return U._fail(ctx, f"Invalid cov_rad_m={cov_rad}. Must be > 0 metres.")

        service_mode = str(params.get("dwelling_service_mode") or "global").strip().lower()
        buf = cust_pts.copy()
        if service_mode == "by_dwelling":
            buf["svc_rad_m"] = buf["dw_type"].apply(lambda v: float(core_rules.get_service_limit_for_dwelling(params, v)))
            bad = buf["svc_rad_m"].fillna(0).astype(float) <= 0
            if bool(bad.any()):
                return U._fail(ctx, "dwelling_service_mode=by_dwelling but one or more dwelling service radii resolved to <= 0.")
            U._log(ctx, "Stage2: buffering customers using dwelling-specific service radii from dwelling_service_rules/house_svc_m/business_svc_m/public_svc_m.")
            buf["geometry"] = [geom.buffer(float(rad)) for geom, rad in zip(buf.geometry.tolist(), buf["svc_rad_m"].tolist())]
        else:
            U._log(ctx, f"Stage2: buffering customers by cov_rad_m={cov_rad} m (coverage/service radius)")
            buf["svc_rad_m"] = float(cov_rad)
            buf["geometry"] = buf.geometry.buffer(cov_rad)
        buf = buf.set_geometry("geometry")

        out_cust_buf = os.path.join(ctx["inter_dir"], "cust_buf.shp")
        U._write_shp(buf, out_cust_buf)

        U._log(ctx, f"Stage2: wrote cust_buf.shp (n={len(buf)})")
        U._log(ctx, f"Stage2: three-phase customers (ph3=1): {int(buf['ph3'].sum())}")

        # -------------------------
        # Road-aware mode: roads corridor buffer
        # -------------------------
        if U._normalize_plan_mode(params.get("plan_mode")) == "RESPECT_ROADS":
            roads_shp = ctx.get("roads_shp")
            if not roads_shp or not os.path.exists(roads_shp):
                return U._fail(ctx, "Road-aware mode requires roads_shp input.")
            roads = gpd.read_file(roads_shp)
            if roads.empty:
                return U._fail(ctx, "Roads layer is empty.")
            if not any(t.lower().startswith("line") for t in roads.geom_type.unique()):
                return U._fail(ctx, f"Roads layer must be Line. Got {roads.geom_type.unique().tolist()}")

            if not U._crs_is_projected_m(roads.crs):
                if not ctx.get("crs_epsg") and not params.get("crs_epsg"):
                    return U._need_user_input(ctx, "NEED_EPSG", "Roads CRS missing/not metres; provide crs_epsg.")
                roads = U._reproject_to_epsg(roads, int(params.get("crs_epsg", ctx.get("crs_epsg"))), ctx, "roads")
            else:
                roads = U._reproject_to_epsg(roads, epsg, ctx, "roads")

            road_corr = float(params.get("road_corr_m", 0.0) or 0.0)
            roads_corr = roads[["geometry"]].copy()
            roads_corr["geometry"] = roads_corr.geometry.buffer(road_corr)

            out_roads_corr = os.path.join(ctx["inter_dir"], "roads_corr.shp")
            U._write_shp(roads_corr, out_roads_corr)
            U._log(ctx, f"Stage2: wrote roads_corr.shp (buffer={road_corr} m)")

        ctx["cust_id_field"] = id_field
        ctx["dw_type_field"] = dw_field or ""
        ctx["ph3_field"] = ph3_field or ""
        ctx["stage2_cov_rad_m_used"] = float(cov_rad)
        ctx["stage2_dwelling_service_mode"] = service_mode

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
        print("Stage 2 failed:", out.get("error"))
        return 1
    print("Stage 2 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
