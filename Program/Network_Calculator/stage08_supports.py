# ===============
# stage08_supports.py
# ===============
"""
Stage 8 — stays.

AMENDED TO ALIGN WITH REQUIREMENTS (Pole Type + Supports spec):

A) Support required rules (NO heuristic eligibility gating):
   - NOW: Stage 5 is the single source of truth.
     We DO NOT recompute support eligibility here.
     We only generate supports when:
        sup_need == 1  (from Stage 5)
        AND man_calc == 0 (Stage 5 says automatic placement allowed)

B) Stay direction method (REQUIRED):
   - Weighted resultant vector method:
        R = sum(tension_weight_i * unit_vector_i along incident mainline edges, away from the pole)
        support direction = -normalize(R)
        support point = pole + support_dir * sup_dist_m

   - tension_weight_i uses the line cable size (cbl_mm2) when available and falls back to
     trunk_mm2/feeder_mm2 or 1.0.
   - If |R| is near-zero (balanced), no stay is placed (and we log). The pole remains
     sup_need=1 and sup_req=0 for manual engineering review.

C) Mainline-only incident directions (ignore service cables):
   - Adjacency is built from trunk/feeder rows only.
   - Service/customer/drop rows are explicitly excluded and are never allowed back in as fallback.

D) Correct adjacency graph (FIX A):
   - Prefer authoritative topology fields from net_work/net_lns_work:
       * use from_id/to_id (or a_pid/b_pid) to connect poles directly
       * DO NOT infer adjacency using geometric tolerance (prevents false "balanced" terminals)
   - If topology fields are missing, fall back to the robust geometric method.

E) Outputs:
   - 02_final_layers/stays_points.shp
   - 02_final_layers/stays_lines.shp
     (canonical stay point/line layers; legacy supports_* aliases are not written)
   - 02_final_layers/poles_all.shp (updated:
         * sup_need = 1 if pole REQUIRES support by Stage 5 truth fields
         * sup_req  = 1 only for poles that have KEPT supports after validation)

CLI:
  python stage08_supports.py --run_settings "<path_to_run_settings.json>"
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Any, Dict, List, Tuple, Iterable, Optional

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union, linemerge

import stage01_setup_and_params as U
from gridplanner_core import pole_truth_boq as PTB


# ---------------------------
# FIX: normalize geometry column name to 'geometry'
# ---------------------------

def _ensure_geometry_named_geometry(ctx: Dict[str, Any], gdf: gpd.GeoDataFrame, label: str) -> gpd.GeoDataFrame:
    """
    Ensures:
      - gdf has a valid active geometry column
      - the active geometry column is named exactly 'geometry'
    This prevents: ValueError: Unknown column geometry
    when some upstream step changed geometry column name.
    """
    if gdf is None:
        return gdf

    try:
        geom_col = getattr(gdf, "_geometry_column_name", None)

        if geom_col and geom_col not in gdf.columns:
            for cand in ("geometry", "geom", "GEOMETRY", "Shape", "SHAPE", "wkb_geometry"):
                if cand in gdf.columns:
                    gdf = gdf.set_geometry(cand)
                    geom_col = cand
                    break

        geom_col = getattr(gdf, "_geometry_column_name", None)
        if not geom_col or geom_col not in gdf.columns:
            inferred = None
            for c in list(gdf.columns):
                if c.lower() in ("geometry", "geom", "shape", "wkb_geometry"):
                    inferred = c
                    break
            if inferred is None:
                for c in list(gdf.columns):
                    if str(getattr(gdf[c], "dtype", "")).lower() != "object":
                        continue
                    try:
                        s = gdf[c].dropna()
                        if len(s) and isinstance(s.iloc[0], BaseGeometry):
                            inferred = c
                            break
                    except Exception:
                        continue
            if inferred is not None:
                gdf = gdf.set_geometry(inferred)
                geom_col = inferred

        geom_col = getattr(gdf, "_geometry_column_name", None)
        if geom_col and geom_col != "geometry":
            gdf = gdf.copy()
            if "geometry" not in gdf.columns:
                gdf = gdf.rename(columns={geom_col: "geometry"})
                gdf = gdf.set_geometry("geometry")
            else:
                gdf = gdf.set_geometry("geometry")

        if "geometry" not in gdf.columns:
            U._log(ctx, f"Stage8: WARNING: {label} has no 'geometry' column after normalization. columns={list(gdf.columns)}")
        return gdf

    except Exception as e:
        U._log(ctx, f"Stage8: WARNING: geometry normalization failed for {label}: {e}")
        return gdf


# ---------------------------
# small geometry helpers
# ---------------------------

def _as_point(g: BaseGeometry) -> Point:
    if g is None or g.is_empty:
        return Point(float("nan"), float("nan"))
    if isinstance(g, Point):
        return g
    rp = g.representative_point()
    return Point(float(rp.x), float(rp.y))


def _is_valid_point(g) -> bool:
    try:
        return (g is not None) and (not g.is_empty) and (g.geom_type.lower() == "point") and bool(g.is_valid)
    except Exception:
        return False


def _bearing_deg(a: Point, b: Point) -> float:
    dx = float(b.x) - float(a.x)
    dy = float(b.y) - float(a.y)
    ang = math.degrees(math.atan2(dy, dx))
    return float(ang + 360.0 if ang < 0 else ang)


def _safe_linemerge(g):
    if g is None:
        return None
    if isinstance(g, LineString):
        return g
    try:
        return linemerge(g)
    except Exception:
        return g


def _iter_lines(geom) -> Iterable[LineString]:
    if geom is None:
        return []
    gt = getattr(geom, "geom_type", "").lower()
    if gt == "linestring":
        return [geom]
    if gt == "multilinestring":
        return list(getattr(geom, "geoms", []))
    return []


def _unit_vec_from_bearing_deg(b: float) -> Tuple[float, float]:
    r = math.radians(float(b) % 360.0)
    return (math.cos(r), math.sin(r))


def _bearing_deg_from_vec(x: float, y: float) -> Optional[float]:
    if _normalize_vec(x, y, eps=1e-12) is None:
        return None
    ang = math.degrees(math.atan2(float(y), float(x)))
    return float(ang + 360.0 if ang < 0 else ang)


def _angle_between_bearings_deg(a: float, b: float) -> float:
    diff = abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)
    return float(diff)


def _alignment_angle_deg(a: float, b: float) -> float:
    return _angle_between_bearings_deg(a, b)


def _circular_mean_deg(values: Iterable[float]) -> float:
    xs = 0.0
    ys = 0.0
    count = 0
    for value in values:
        try:
            b = float(value) % 360.0
        except Exception:
            continue
        if not math.isfinite(b):
            continue
        ux, uy = _unit_vec_from_bearing_deg(b)
        xs += ux
        ys += uy
        count += 1
    if count <= 0:
        return 0.0
    out = _bearing_deg_from_vec(xs, ys)
    return float(out if out is not None else 0.0)


def _cluster_bearings_circular(values: Iterable[float], tol_deg: float = 10.0) -> List[List[float]]:
    bearings: List[float] = []
    for value in values:
        try:
            b = float(value) % 360.0
        except Exception:
            continue
        if math.isfinite(b):
            bearings.append(b)
    if not bearings:
        return []

    tol = max(0.0, float(tol_deg))
    bearings.sort()
    clusters: List[List[float]] = [[bearings[0]]]
    for bearing in bearings[1:]:
        mean = _circular_mean_deg(clusters[-1])
        if _angle_between_bearings_deg(bearing, mean) <= tol:
            clusters[-1].append(bearing)
        else:
            clusters.append([bearing])

    if len(clusters) > 1:
        first_mean = _circular_mean_deg(clusters[0])
        last_mean = _circular_mean_deg(clusters[-1])
        if _angle_between_bearings_deg(first_mean, last_mean) <= tol:
            clusters[0] = clusters[-1] + clusters[0]
            clusters.pop()
    return clusters


def _normalize_vec(x: float, y: float, eps: float = 1e-9) -> Optional[Tuple[float, float]]:
    n = math.hypot(float(x), float(y))
    if not (math.isfinite(n) and n > eps):
        return None
    return (float(x) / n, float(y) / n)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    value = _scalarize(value)
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if math.isfinite(out) else float(default)


def _scalarize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bytes, int, float, bool, BaseGeometry)):
        return value
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return _scalarize(value[0])
    return value


def _safe_text(value: Any, default: str = "") -> str:
    raw = _scalarize(value)
    text = str(raw or "").strip()
    return text if text else str(default or "")


_BASE_POLE_TYPES = {"term", "inter", "sect", "toff", "tri", "four", "review"}
_BAD_TEXT_VALUES = {"", "nan", "none", "null", "<na>", "na", "n/a"}


def _base_pole_type(value: Any, default: str = "") -> str:
    text = _safe_text(value, "").strip().lower()
    if text in _BAD_TEXT_VALUES:
        return default
    aliases = {
        "terminal": "term",
        "terminal pole": "term",
        "int": "inter",
        "intermediate": "inter",
        "intermediate pole": "inter",
        "section": "sect",
        "section pole": "sect",
        "t_off": "toff",
        "t-off": "toff",
        "t off": "toff",
        "3way": "tri",
        "3-way": "tri",
        "3 way": "tri",
        "three_way": "tri",
        "three way": "tri",
        "4way": "four",
        "4-way": "four",
        "4 way": "four",
        "four_way": "four",
        "four way": "four",
        "manual_review": "review",
        "manual review": "review",
    }
    text = aliases.get(text, text)
    if text.endswith("_pme"):
        text = text[:-4]
    return text if text in _BASE_POLE_TYPES else default


def _normalised_attr_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    return "".join(ch for ch in text if ch.isalnum())


def _find_pole_attr_column(gdf: gpd.GeoDataFrame, candidates: Iterable[str]) -> str:
    if gdf is None or gdf.empty:
        return ""
    geom_name = str(gdf.geometry.name) if hasattr(gdf, "geometry") else "geometry"
    columns = [str(col) for col in gdf.columns if str(col) != geom_name]
    for candidate in candidates:
        if str(candidate) in columns:
            return str(candidate)
    normalised = {_normalised_attr_name(col): str(col) for col in columns}
    for candidate in candidates:
        found = normalised.get(_normalised_attr_name(candidate))
        if found:
            return found
    return ""


def _load_exact_poles_from_type_layers(ctx: Dict[str, Any], final_dir: str, epsg: int) -> Optional[gpd.GeoDataFrame]:
    exact_parts: List[gpd.GeoDataFrame] = []
    for shp_name in PTB.POLE_FILE_NAMES.values():
        shp_path = os.path.join(final_dir, shp_name)
        if not os.path.exists(shp_path):
            continue
        try:
            layer = gpd.read_file(shp_path)
            if layer is None or layer.empty:
                continue
            layer = U._reproject_to_epsg(layer, epsg, ctx, shp_name)
            layer = _ensure_geometry_named_geometry(ctx, layer, shp_name)
            exact_parts.append(layer)
        except Exception as exc:
            U._log(ctx, f"Stage8: WARNING: could not load exact pole layer {shp_name}: {exc}")
    if not exact_parts:
        return None
    exact = gpd.GeoDataFrame(pd.concat(exact_parts, ignore_index=True), geometry="geometry", crs=exact_parts[0].crs)
    if "pole_id" not in exact.columns or "ptype" not in exact.columns:
        return None
    try:
        exact = exact.drop_duplicates(subset=["pole_id"], keep="first").reset_index(drop=True)
    except Exception:
        exact = exact.reset_index(drop=True)
    U._log(ctx, f"Stage8: using exact per-type pole layers for support refresh (rows={len(exact)}).")
    return exact


def _normalise_poles_for_support_processing(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    *,
    final_dir: str,
    epsg: int,
) -> gpd.GeoDataFrame:
    if poles is None or poles.empty:
        return poles
    if "pole_id" in poles.columns and "ptype" in poles.columns:
        return poles

    exact = _load_exact_poles_from_type_layers(ctx, final_dir, epsg)
    if exact is not None and not exact.empty:
        return exact

    out = poles.copy()
    if "pole_id" not in out.columns:
        pole_id_col = _find_pole_attr_column(out, ("Pole ID", "Pole_ID", "PoleID", "POLE_ID", "auth_pid", "id", "ID"))
        if pole_id_col:
            out["pole_id"] = out[pole_id_col]
            U._log(ctx, f"Stage8: normalised public pole ID field '{pole_id_col}' to internal pole_id.")
    if "ptype" not in out.columns:
        pole_type_col = _find_pole_attr_column(out, ("Pole Type", "Pole_Type", "PoleType", "ptype_base", "ptype_fin", "ptype_eng"))
        if pole_type_col:
            out["ptype"] = [_base_pole_type(value, "review") for value in out[pole_type_col].tolist()]
            U._log(ctx, f"Stage8: normalised public pole type field '{pole_type_col}' to internal ptype.")
    if "Final_PME" not in out.columns:
        pme_col = _find_pole_attr_column(out, ("PME (Y/N)", "PME", "Final_PME", "FinalPME"))
        if pme_col:
            out["Final_PME"] = [
                "Y" if _safe_text(value, "").strip().lower() in {"y", "yes", "1", "true"} else "N"
                for value in out[pme_col].tolist()
            ]
    return gpd.GeoDataFrame(out, geometry=out.geometry.name, crs=poles.crs)


def _incident_circuit_kind(record: Dict[str, Any]) -> str:
    try:
        if int(float(record.get("is_trunk", 0) or 0)) == 1:
            return "TRUNK"
    except Exception:
        pass
    kind = _safe_text(record.get("ln_kind", record.get("source_layer", "")), "").strip().upper()
    if kind in {"TRUNK", "FEEDER"}:
        return kind
    return "FEEDER"


def _incident_cable_size(record: Dict[str, Any]) -> str:
    for key in ("cbl_mm2", "cable_size_norm", "cable_size", "size_mm2", "size"):
        raw = record.get(key)
        if raw is None:
            continue
        text = _safe_text(raw, "").strip().upper()
        if text.lower() in _BAD_TEXT_VALUES:
            continue
        try:
            f = float(text)
            if math.isfinite(f) and f > 0:
                return f"{f:g}"
        except Exception:
            pass
        text = text.replace("MM^2", "MM2").replace("MM\u00b2", "MM2").replace(" ", "")
        if text:
            return text
    return ""


def _cluster_incident_records_for_classification(records: List[Dict[str, Any]], tol_deg: float) -> List[Dict[str, Any]]:
    """
    Collapse incident evidence into physical trunk/feeder direction clusters.

    The LV pole drawing classifies the pole from the circuit directions meeting
    there, not from the number of shapefile rows used to represent those
    circuits. This keeps trunk and feeder unified for classification while
    retaining cable-size convergence metadata.
    """
    clean: List[Dict[str, Any]] = []
    for record in records or []:
        try:
            bearing = float(record.get("bearing"))
        except Exception:
            continue
        if not math.isfinite(bearing):
            continue
        rec = dict(record)
        rec["bearing"] = float(bearing) % 360.0
        rec["circuit_kind"] = _incident_circuit_kind(rec)
        rec["cable_size_key"] = _incident_cable_size(rec)
        clean.append(rec)
    if not clean:
        return []

    tol = max(0.0, float(tol_deg))
    clusters: List[List[Dict[str, Any]]] = []
    for rec in sorted(clean, key=lambda item: float(item["bearing"])):
        placed = False
        for cluster in clusters:
            center = _circular_mean_deg([float(item["bearing"]) for item in cluster])
            if _angle_between_bearings_deg(center, float(rec["bearing"])) <= tol:
                cluster.append(rec)
                placed = True
                break
        if not placed:
            clusters.append([rec])

    if len(clusters) > 1:
        first_mean = _circular_mean_deg([float(item["bearing"]) for item in clusters[0]])
        last_mean = _circular_mean_deg([float(item["bearing"]) for item in clusters[-1]])
        if _angle_between_bearings_deg(first_mean, last_mean) <= tol:
            clusters[0] = clusters[-1] + clusters[0]
            clusters.pop()

    out: List[Dict[str, Any]] = []
    for cluster in clusters:
        out.append(
            {
                "bearing": _circular_mean_deg([float(item["bearing"]) for item in cluster]),
                "records": cluster,
                "kinds": sorted({_safe_text(item.get("circuit_kind"), "FEEDER") for item in cluster}),
                "known_sizes": sorted({_safe_text(item.get("cable_size_key"), "") for item in cluster if _safe_text(item.get("cable_size_key"), "")}),
                "has_unknown_size": any(not _safe_text(item.get("cable_size_key"), "") for item in cluster),
                "max_length": max(_coerce_float(item.get("length"), 0.0) for item in cluster),
            }
        )
    return out


def _yn_flag(value: Any, default: str = "N") -> str:
    text = _safe_text(value, "").strip().upper()
    if text in {"1", "TRUE", "YES", "Y"}:
        return "Y"
    if text in {"0", "FALSE", "NO", "N"}:
        return "N"
    return default


# ---------------------------
# Resultant vector support direction (REQUIRED)
# ---------------------------

def _incident_tension_weight(record: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> Tuple[float, str]:
    """
    Horizontal stay design needs mechanical conductor tensions. The current model does
    not carry sag/tension tables, so use cable cross-section as the best available
    tension proxy and fall back to configured trunk/feeder sizes.
    """
    p = params if isinstance(params, dict) else {}
    mode = _safe_text(p.get("support_tension_weight_mode", "cable_size"), "cable_size").lower()
    if mode in {"equal", "unit", "none"}:
        return 1.0, "equal"

    cable_size = _coerce_float(record.get("cbl_mm2"), 0.0)
    if mode in {"auto", "cable", "cable_size", "cbl_mm2", "conductor", "conductor_size"} and cable_size > 0.0:
        return cable_size, "cbl_mm2"

    try:
        is_trunk = 1 if int(float(record.get("is_trunk", 0) or 0)) == 1 else 0
    except Exception:
        is_trunk = 0

    if is_trunk:
        fallback = _coerce_float(p.get("support_default_trunk_weight", p.get("trunk_mm2")), 0.0)
        if fallback > 0.0:
            return fallback, "trunk_mm2"
    fallback = _coerce_float(p.get("support_default_feeder_weight", p.get("feeder_mm2")), 0.0)
    if fallback > 0.0:
        return fallback, "feeder_mm2"
    return 1.0, "unit"


def _support_solution_by_weighted_resultant(
    pole: Point,
    records: List[Dict[str, Any]],
    sup_dist: float,
    params: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    p = params if isinstance(params, dict) else {}
    usable: List[Tuple[float, float, str]] = []
    for record in records or []:
        bearing = record.get("bearing")
        if bearing is None:
            continue
        try:
            b = float(bearing)
        except Exception:
            continue
        if not math.isfinite(b):
            continue
        weight, source = _incident_tension_weight(record, p)
        if not (math.isfinite(weight) and weight > 0.0):
            continue
        usable.append((b, float(weight), source))

    if not usable:
        return None

    rx = 0.0
    ry = 0.0
    wt_sum = 0.0
    max_wt = 0.0
    sources: List[str] = []
    for bearing, weight, source in usable:
        ux, uy = _unit_vec_from_bearing_deg(bearing)
        rx += ux * weight
        ry += uy * weight
        wt_sum += weight
        max_wt = max(max_wt, weight)
        if source not in sources:
            sources.append(source)

    if not (math.isfinite(wt_sum) and wt_sum > 0.0):
        return None

    res_mag = math.hypot(rx, ry)
    res_ratio = res_mag / wt_sum if wt_sum > 0.0 else 0.0
    ratio_min = _coerce_float(p.get("support_resultant_ratio_min"), 0.02)
    if ratio_min < 0.0:
        ratio_min = 0.0
    if ratio_min > 1.0:
        ratio_min = 1.0

    nrm = _normalize_vec(rx, ry, eps=max(1e-8, ratio_min * wt_sum))
    if nrm is None:
        return None

    sx, sy = (-nrm[0], -nrm[1])
    res_ang = _bearing_deg_from_vec(rx, ry)
    stay_ang = _bearing_deg_from_vec(sx, sy)
    sp = Point(float(pole.x) + sx * float(sup_dist), float(pole.y) + sy * float(sup_dist))
    ln = LineString([pole, sp])
    return {
        "point": sp,
        "line": ln,
        "edge_cnt": int(len(usable)),
        "res_mag": float(res_mag),
        "res_ratio": float(res_ratio),
        "res_ang": float(res_ang if res_ang is not None else 0.0),
        "stay_ang": float(stay_ang if stay_ang is not None else 0.0),
        "wt_sum": float(wt_sum),
        "max_wt": float(max_wt),
        "tens_src": ",".join(sources)[:24],
    }


def _support_point_by_resultant(pole: Point, bearings: List[float], sup_dist: float) -> Optional[Tuple[Point, LineString]]:
    """
    Given incident bearings (from pole to neighbors), compute resultant pull R = sum(u_i),
    then place support opposite: -normalize(R), at distance sup_dist.

    Returns (support_point, support_line) or None if direction undefined (balanced).
    """
    records = [{"bearing": b, "cbl_mm2": 1.0, "is_trunk": 0} for b in bearings or []]
    solution = _support_solution_by_weighted_resultant(
        pole,
        records,
        sup_dist,
        {"support_tension_weight_mode": "equal", "support_resultant_ratio_min": 0.0},
    )
    if solution is None:
        return None
    return solution["point"], solution["line"]


def _endpoint_tangent_bearing(line: LineString, use_start: bool, eps: float = 0.25) -> Optional[float]:
    try:
        if line is None or line.is_empty or float(line.length) <= 0:
            return None
        coords = list(line.coords)
        if len(coords) < 2:
            return None
        if use_start:
            pole_pt = Point(coords[0])
            sample_d = min(max(float(eps), float(line.length) * 0.05), float(line.length) / 2.0)
            sample_pt = line.interpolate(sample_d)
        else:
            pole_pt = Point(coords[-1])
            sample_d = max(float(line.length) - min(max(float(eps), float(line.length) * 0.05), float(line.length) / 2.0), 0.0)
            sample_pt = line.interpolate(sample_d)
        if pole_pt.equals(sample_pt):
            return None
        return _bearing_deg(pole_pt, sample_pt)
    except Exception:
        return None


def _dominant_incident_record(records: List[Dict[str, Any]], params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    usable = [record for record in records if record.get("bearing") is not None]
    if not usable:
        return None
    return max(
        usable,
        key=lambda record: (
            _incident_tension_weight(record, params)[0],
            int(record.get("is_trunk", 0) or 0),
            _coerce_float(record.get("cbl_mm2"), 0.0),
            _coerce_float(record.get("length"), 0.0),
        ),
    )


_STAY_KIND_FIELDS = {
    "ln_kind",
    "line_kind",
    "kind",
    "ln_type",
    "line_type",
    "type",
    "edge_kind",
    "edge_type",
    "network_ty",
    "network_type",
}
_STAY_SERVICE_FLAG_FIELDS = {
    "is_service",
    "service",
    "service_ca",
    "service_cbl",
    "svc",
    "is_svc",
    "svc_flag",
    "svc_line",
    "is_drop",
    "drop",
    "drop_line",
}
_STAY_CUSTOMER_ID_FIELDS = {
    "cust_id",
    "customer_i",
    "customer_id",
    "consumer_i",
    "consumer_id",
    "meter_id",
    "house_id",
    "hh_id",
}
_STAY_SERVICE_TOKENS = ("SERVICE", "SVC", "DROP", "CUSTOMER", "CONSUMER", "HOUSE", "METER")
_STAY_MAINLINE_TOKENS = ("TRUNK", "FEEDER")


def _norm_field_name(value: Any) -> str:
    return str(value or "").strip().lower()


def _is_blank_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        if isinstance(value, float) and math.isnan(value):
            return True
    except Exception:
        pass
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def _truthy_flag_value(value: Any) -> bool:
    if _is_blank_value(value):
        return False
    try:
        return abs(float(value)) > 0.0
    except Exception:
        pass
    text = str(value).strip().upper()
    return text in {"1", "Y", "YES", "TRUE", "T", "SERVICE", "SVC", "DROP"}


def _field_has_token(value: Any, tokens: Tuple[str, ...]) -> bool:
    if _is_blank_value(value):
        return False
    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    return any(token in text for token in tokens)


def _stay_kind_columns(columns: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for col in columns:
        name = _norm_field_name(col)
        if name in _STAY_KIND_FIELDS:
            out.append(str(col))
    return out


def _row_value(row: Any, col: str) -> Any:
    try:
        return row[col]
    except Exception:
        return None


def _classify_stay_net_row(row: Any, columns: Iterable[Any]) -> Tuple[bool, str]:
    """
    Return whether a net row is eligible for stay-vector calculation.

    Stays counteract mainline conductor tension only. Service/customer/drop rows are
    excluded before any trunk/feeder inference, so they cannot be reintroduced by
    endpoint or geometric fallback logic.
    """
    cols = [str(c) for c in columns]
    lower_by_col = {str(c): _norm_field_name(c) for c in cols}

    for col, lower in lower_by_col.items():
        value = _row_value(row, col)
        if lower in _STAY_SERVICE_FLAG_FIELDS and _truthy_flag_value(value):
            return False, "service_flag"
        if lower in _STAY_CUSTOMER_ID_FIELDS and not _is_blank_value(value):
            return False, "customer_endpoint"

    kind_cols = _stay_kind_columns(cols)
    kind_values = [_row_value(row, col) for col in kind_cols if not _is_blank_value(_row_value(row, col))]
    for value in kind_values:
        if _field_has_token(value, _STAY_SERVICE_TOKENS):
            return False, "service_kind"

    for col, lower in lower_by_col.items():
        if lower not in _STAY_KIND_FIELDS and lower not in {"cable_type", "cable_kind", "class", "category", "source", "src_layer", "layer"}:
            continue
        value = _row_value(row, col)
        if _field_has_token(value, _STAY_SERVICE_TOKENS):
            return False, "service_marker"

    for value in kind_values:
        if _field_has_token(value, _STAY_MAINLINE_TOKENS):
            return True, "explicit_trunk_feeder"

    # Explicit kind/type fields are authoritative. If they exist but do not say
    # trunk/feeder, including blank row values, the row is not allowed into stay
    # calculations.
    if kind_cols:
        return False, "non_mainline_kind"

    if "is_trunk" in lower_by_col.values():
        for col, lower in lower_by_col.items():
            if lower == "is_trunk" and not _is_blank_value(_row_value(row, col)):
                return True, "is_trunk_field"
    if "is_feeder" in lower_by_col.values():
        for col, lower in lower_by_col.items():
            if lower == "is_feeder" and _truthy_flag_value(_row_value(row, col)):
                return True, "is_feeder_field"

    # Legacy net_lns/net_work layers sometimes lack explicit kind fields. They are
    # still kept only after all known service/customer/drop markers were rejected.
    return True, "unclassified_legacy_net"


def _filter_net_for_stay_mainlines(ctx: Dict[str, Any], net: gpd.GeoDataFrame, *, log: bool = True) -> gpd.GeoDataFrame:
    if net is None or net.empty:
        return net

    keep_indices: List[Any] = []
    counts: Dict[str, int] = {
        "total": int(len(net)),
        "kept": 0,
        "excluded_service": 0,
        "excluded_non_mainline": 0,
        "unclassified_kept": 0,
    }

    for idx, row in net.iterrows():
        keep, reason = _classify_stay_net_row(row, net.columns)
        if keep:
            keep_indices.append(idx)
            counts["kept"] += 1
            if reason == "unclassified_legacy_net":
                counts["unclassified_kept"] += 1
        elif str(reason).startswith("service") or reason == "customer_endpoint":
            counts["excluded_service"] += 1
        else:
            counts["excluded_non_mainline"] += 1

    out = net.loc[keep_indices].copy() if keep_indices else net.iloc[0:0].copy()
    if log:
        kind_fields = _stay_kind_columns(net.columns)
        U._log(
            ctx,
            "Stage8: stay mainline filter "
            f"total={counts['total']} kept={counts['kept']} excluded_service={counts['excluded_service']} "
            f"excluded_non_mainline={counts['excluded_non_mainline']} unclassified_kept={counts['unclassified_kept']} "
            f"kind_fields={kind_fields}"
        )
        if out.empty:
            U._log(ctx, "Stage8: WARNING: no trunk/feeder rows available for stay calculations after excluding service/non-mainline rows.")
        ctx["stage8_stay_net_rows_total"] = int(counts["total"])
        ctx["stage8_stay_net_rows_used"] = int(counts["kept"])
        ctx["stage8_stay_net_rows_excluded_service"] = int(counts["excluded_service"])
        ctx["stage8_stay_net_rows_excluded_non_mainline"] = int(counts["excluded_non_mainline"])
        ctx["stage8_stay_net_rows_unclassified_kept"] = int(counts["unclassified_kept"])
    return out


def _pme_flag_for_row(row: Any) -> str:
    for col in ("Final_PME", "FinalPME", "pme"):
        try:
            if col in row.index:
                if col == "pme":
                    return "Y" if _coerce_float(row.get(col), 0.0) == 1.0 else "N"
                return _yn_flag(row.get(col), "N")
        except Exception:
            continue
    return "N"


def _final_pole_type_label(base: str, final_code: str) -> str:
    labels = {
        "term": "TERMINAL_POLE",
        "inter": "INTERMEDIATE_POLE",
        "sect": "SECTION_POLE",
        "toff": "T_OFF",
        "tri": "3_WAY_POLE",
        "four": "4_WAY_POLE",
        "review": "MANUAL_REVIEW",
    }
    label = labels.get(base, str(base or "").upper())
    return f"{label}_PME" if str(final_code).endswith("_pme") else label


def _append_qa_flag(existing: Any, flag: str) -> str:
    text = _safe_text(existing, "")
    if text.strip().lower() in _BAD_TEXT_VALUES:
        text = ""
    parts = [part for part in text.split("|") if part and part.strip().lower() not in _BAD_TEXT_VALUES]
    if flag and flag not in parts:
        parts.append(flag)
    return "|".join(parts)


def _support_truth_for_pole_type(base: str, values: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = params if isinstance(params, dict) else {}
    inter_straight_d = _coerce_float(p.get("anch_cnt_d"), 150.0)
    toff_drill_d = _coerce_float(p.get("toff_drill_d"), 75.0)
    support = "N"
    drill = "N"
    man_calc = 0
    man_val = 0

    if base == "review":
        support = "REVIEW"
        drill = "REVIEW"
        man_calc = 1
        man_val = 1
    elif base == "term":
        support = "Y"
    elif base == "inter":
        ang = values.get("ang_deg")
        support = "Y" if ang is not None and math.isfinite(_coerce_float(ang, float("nan"))) and _coerce_float(ang) < inter_straight_d else "N"
    elif base == "sect":
        support = "Y"
        drill = "Y"
    elif base == "toff":
        support = "Y"
        branch = values.get("branch_deg")
        drill = "Y" if branch is not None and math.isfinite(_coerce_float(branch, float("nan"))) and _coerce_float(branch) < toff_drill_d else "N"
    elif base == "tri":
        support = "N" if int(values.get("tri_bal", 0) or 0) == 1 else "Y"
        drill = "Y"
    elif base == "four":
        support = "N"
        drill = "N"

    return {
        "SupportReq": support,
        "DrillReq": drill,
        "sup_req2": 1 if support == "Y" else 0,
        "anch_req": 1 if support == "Y" else 0,
        "drill_req": 1 if drill == "Y" else 0,
        "man_calc": int(man_calc),
        "man_val": int(man_val),
    }


def _classify_mainline_pole_from_bearings(
    *,
    neighbor_degree: int,
    bearings: List[float],
    kinds: List[str],
    params: Optional[Dict[str, Any]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    p = params if isinstance(params, dict) else {}
    strict_dir_tol = 10.0
    toff_tol = _coerce_float(p.get("toff_tol_d"), 15.0)
    four_tol = _coerce_float(p.get("four_tol_d"), 15.0)
    inter_straight_d = _coerce_float(p.get("anch_cnt_d"), 150.0)
    toff_drill_d = _coerce_float(p.get("toff_drill_d"), 75.0)

    incident_records = list(records or [])
    if not incident_records:
        incident_records = [
            {"bearing": bearing, "ln_kind": kind}
            for bearing, kind in zip(list(bearings or []), list(kinds or []))
        ]
    direction_clusters = _cluster_incident_records_for_classification(incident_records, strict_dir_tol)
    if direction_clusters:
        means = [float(cluster["bearing"]) for cluster in direction_clusters]
    else:
        clusters = _cluster_bearings_circular(bearings, strict_dir_tol)
        means = [_circular_mean_deg(cluster) for cluster in clusters]
        direction_clusters = [{"bearing": mean, "kinds": [], "known_sizes": [], "has_unknown_size": True} for mean in means]
    deg = int(len(means))
    kinds_here = {
        str(kind or "").strip().upper()
        for cluster in direction_clusters
        for kind in (cluster.get("kinds") or [])
        if str(kind or "").strip()
    }
    if not kinds_here:
        kinds_here = {str(kind or "").strip().upper() for kind in kinds if str(kind or "").strip()}
    cable_mix = 1 if ("TRUNK" in kinds_here and "FEEDER" in kinds_here) else 0
    known_sizes = {
        str(size).strip().upper()
        for cluster in direction_clusters
        for size in (cluster.get("known_sizes") or [])
        if str(size).strip()
    }
    size_converges = len(known_sizes) >= 2
    size_eval = 0 if any(bool(cluster.get("has_unknown_size")) for cluster in direction_clusters) else 1
    size_override = 1 if size_converges else 0

    ptype = "inter"
    ptype_eng = "int"
    support = "N"
    drill = "N"
    man_calc = 0
    man_val = 0
    ang_deg: Optional[float] = None
    branch_deg: Optional[float] = None
    four_ok = 0
    tri_bal = 0

    if neighbor_degree <= 1:
        ptype = "term"
        ptype_eng = "term"
        deg = 1
        support = "Y" if neighbor_degree == 1 else "N"
    elif deg <= 0:
        ptype = "review"
        ptype_eng = "review"
        support = "REVIEW"
        drill = "REVIEW"
        man_calc = 1
        man_val = 1
    elif deg == 1:
        ptype = "inter"
        ptype_eng = "int"
        support = "Y"
    elif deg == 2:
        ang_deg = float(_alignment_angle_deg(means[0], means[1]))
        if size_converges or cable_mix == 1:
            ptype = "sect"
            ptype_eng = "sect"
            support = "Y"
            drill = "Y"
        elif ang_deg >= 120.0:
            ptype = "inter"
            ptype_eng = "int"
            support = "Y" if ang_deg < inter_straight_d else "N"
        elif ang_deg >= 60.0:
            ptype = "sect"
            ptype_eng = "sect"
            support = "Y"
            drill = "Y"
        else:
            ptype = "review"
            ptype_eng = "review"
            support = "REVIEW"
            drill = "REVIEW"
            man_calc = 1
            man_val = 1
    elif deg == 3:
        pair_angles: List[Tuple[int, int, float]] = []
        for a in range(3):
            for b in range(a + 1, 3):
                pair_angles.append((a, b, float(_alignment_angle_deg(means[a], means[b]))))
        tri_bal = 1 if pair_angles and all(abs(angle - 120.0) <= 15.0 for _, _, angle in pair_angles) else 0
        straight_pairs = [item for item in pair_angles if item[2] >= (180.0 - toff_tol)]
        if straight_pairs:
            a_idx, b_idx, _angle = max(straight_pairs, key=lambda item: item[2])
            branch_idx = next(item for item in range(3) if item not in {a_idx, b_idx})
            branch_deg = float(
                min(
                    _alignment_angle_deg(means[branch_idx], means[a_idx]),
                    _alignment_angle_deg(means[branch_idx], means[b_idx]),
                )
            )
            ptype = "toff"
            ptype_eng = "toff"
            support = "Y"
            drill = "Y" if branch_deg < toff_drill_d else "N"
        else:
            ptype = "tri"
            ptype_eng = "3way"
            support = "N" if tri_bal == 1 else "Y"
            drill = "Y"
    elif deg == 4:
        pairs = []
        for a in range(4):
            for b in range(a + 1, 4):
                angle = float(_alignment_angle_deg(means[a], means[b]))
                if angle >= (180.0 - four_tol):
                    pairs.append((a, b, angle))
        pairs.sort(key=lambda item: (-item[2], item[0], item[1]))
        second: Optional[Tuple[int, int, float]] = None
        first = pairs[0] if pairs else None
        if first is not None:
            for pair in pairs[1:]:
                if len({first[0], first[1], pair[0], pair[1]}) == 4:
                    second = pair
                    break
        if first is not None and second is not None:
            axis_diff = _angle_between_bearings_deg(means[first[0]], means[second[0]])
            axis_diff = min(axis_diff, 180.0 - axis_diff)
            if abs(axis_diff - 90.0) <= four_tol:
                ptype = "four"
                ptype_eng = "4way"
                four_ok = 1
                support = "N"
                drill = "N"
            else:
                ptype = "review"
                ptype_eng = "review"
                support = "REVIEW"
                drill = "REVIEW"
                man_calc = 1
                man_val = 1
        else:
            ptype = "review"
            ptype_eng = "review"
            support = "REVIEW"
            drill = "REVIEW"
            man_calc = 1
            man_val = 1
    else:
        ptype = "review"
        ptype_eng = "review"
        support = "REVIEW"
        drill = "REVIEW"
        man_calc = 1
        man_val = 1

    return {
        "ptype": ptype,
        "ptype_eng": ptype_eng,
        "deg": int(deg),
        "ang_deg": float(ang_deg) if ang_deg is not None else None,
        "branch_deg": float(branch_deg) if branch_deg is not None else None,
        "four_ok": int(four_ok),
        "tri_bal": int(tri_bal),
        "cable_mix": int(cable_mix),
        "size_ovrd": int(size_override),
        "size_eval": int(size_eval),
        **_support_truth_for_pole_type(
            ptype,
            {
                "ang_deg": ang_deg,
                "branch_deg": branch_deg,
                "tri_bal": tri_bal,
            },
            params=p,
        ),
    }


def repair_poles_from_mainline_topology(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    *,
    params: Optional[Dict[str, Any]] = None,
    graph: Optional[nx.Graph] = None,
    incident_records: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> gpd.GeoDataFrame:
    """
    Rebuild automatic pole classification from the current trunk/feeder topology.

    Edited-grid recalc can receive a stale or partially blank poles_all layer. This
    repair uses explicit line endpoint IDs from the current mainline graph, preserves
    user classification overrides, and refreshes the support/drilling truth fields
    consumed by stay generation and per-type pole exports.
    """
    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return poles
    if net is None or net.empty:
        return poles.copy()

    out = poles.copy()
    out["pole_id"] = [_safe_text(value) for value in out["pole_id"].tolist()]

    net_main = _filter_net_for_stay_mainlines(ctx, net, log=False)
    if net_main is None or net_main.empty:
        return out

    preserve_fixed_geometry = False
    try:
        preserve_fixed_geometry = str(ctx.get("edited_grid_preserve_network_geometry", "") or "").strip().lower() in {"1", "true", "yes", "y", "on"}
    except Exception:
        preserve_fixed_geometry = False

    if graph is None:
        if preserve_fixed_geometry:
            tol_m = _coerce_float((params or {}).get("sup_tol_m"), 0.0)
            if not (math.isfinite(tol_m) and tol_m > 0.0):
                tol_m = _coerce_float((params or {}).get("road_snap_m"), 3.0)
            tol_m = max(2.0, min(15.0, tol_m))
            graph, pole_pts, geom_incident_records = _graph_from_fixed_net_geometry_by_poles(ctx, out, net_main, tol_m=tol_m)
            if incident_records is None:
                incident_records = geom_incident_records
        else:
            graph, pole_pts, used_ids = _graph_from_net_by_ids(ctx, out, net_main)
            if not used_ids:
                fallback_graph, pole_pts = _graph_from_net_endpoints(ctx, out, net_main)
                graph = fallback_graph if fallback_graph is not None else graph
    else:
        pole_pts = {}
        for pid, geom in zip(out["pole_id"].tolist(), out.geometry.tolist()):
            pnt = _as_point(geom)
            if _is_valid_point(pnt):
                pole_pts[str(pid)] = pnt

    if incident_records is None:
        if preserve_fixed_geometry:
            incident_records = _incident_records_from_graph_edges(graph, pole_pts)
        else:
            incident_records = _incident_records_from_net_by_ids(ctx, out, net_main)
            if not any(incident_records.values()):
                fallback_graph, pole_pts = _graph_from_net_endpoints(ctx, out, net_main)
                if fallback_graph is not None:
                    graph = fallback_graph
                    incident_records = _incident_records_from_graph_edges(graph, pole_pts)

    endpoint_kind_by_pid: Dict[str, List[str]] = {}
    for record_pid, records in (incident_records or {}).items():
        for record in records or []:
            kind = "TRUNK" if int(record.get("is_trunk", 0) or 0) == 1 else "FEEDER"
            endpoint_kind_by_pid.setdefault(str(record_pid), []).append(kind)

    for col, default in (
        ("ptype", "review"),
        ("ptype_base", "review"),
        ("ptype_fin", "review"),
        ("ptype_eng", "review"),
        ("Final_PME", "N"),
        ("pme", 0),
        ("SupportReq", "N"),
        ("DrillReq", "N"),
        ("FinalType", ""),
        ("ptype_auto", ""),
        ("ptype_user", ""),
        ("ptype_src", "AUTO"),
        ("ptype_ovrd", 0),
        ("keep_cls", 0),
        ("auth_type", ""),
        ("auth_label", ""),
        ("auth_sup", ""),
        ("auth_drill", ""),
        ("auth_pme", ""),
        ("qa_flag", ""),
        ("sup_req2", 0),
        ("anch_req", 0),
        ("drill_req", 0),
        ("man_calc", 0),
        ("man_val", 0),
        ("sup_need", 0),
        ("sup_req", 0),
        ("deg", 0),
        ("ang_deg", None),
        ("branch_deg", None),
        ("four_ok", 0),
        ("tri_bal", 0),
        ("cable_mix", 0),
        ("size_ovrd", 0),
        ("size_eval", 1),
    ):
        if col not in out.columns:
            out[col] = default
        try:
            out[col] = out[col].astype("object")
        except Exception:
            pass

    changed = 0
    invalid_before = 0
    mainline_seen = 0
    preserved_overrides = 0
    rejected_overrides = 0
    pid_to_idx = {str(pid): idx for idx, pid in zip(out.index.tolist(), out["pole_id"].tolist()) if str(pid)}

    for pid in sorted(str(node) for node in graph.nodes):
        row_idx = pid_to_idx.get(str(pid))
        if row_idx is None:
            continue
        try:
            neighbor_degree = int(graph.degree(pid))
        except Exception:
            neighbor_degree = 0
        if neighbor_degree <= 0 and not incident_records.get(pid):
            continue

        mainline_seen += 1
        records = list(incident_records.get(pid, []) or [])
        bearings: List[float] = []
        for record in records:
            bearing = record.get("bearing")
            if bearing is None:
                continue
            try:
                b = float(bearing)
            except Exception:
                continue
            if math.isfinite(b):
                bearings.append(b)
        if not bearings:
            pnt = pole_pts.get(pid)
            if pnt is not None:
                for nb_pid in sorted(str(item) for item in graph.neighbors(pid)):
                    nbp = pole_pts.get(nb_pid)
                    if nbp is not None:
                        bearings.append(_bearing_deg(pnt, nbp))

        inferred = _classify_mainline_pole_from_bearings(
            neighbor_degree=neighbor_degree,
            bearings=bearings,
            kinds=endpoint_kind_by_pid.get(pid, []),
            params=params,
            records=records,
        )

        existing_base = _base_pole_type(out.at[row_idx, "ptype"], "")
        if not existing_base:
            invalid_before += 1
        override = False
        try:
            override = int(float(out.at[row_idx, "ptype_ovrd"] or 0)) == 1
        except Exception:
            override = False
        inferred_base = str(inferred["ptype"])
        row_override_preserved = False
        row_override_rejected = False
        if override and existing_base in _BASE_POLE_TYPES and inferred_base != "review":
            base = existing_base
            preserved_overrides += 1
            row_override_preserved = True
        else:
            base = inferred_base
            if override and existing_base in _BASE_POLE_TYPES and inferred_base == "review":
                rejected_overrides += 1
                row_override_rejected = True

        pme_flag = _pme_flag_for_row(out.loc[row_idx])
        final_code = f"{base}_pme" if pme_flag == "Y" else base
        previous_code = _safe_text(out.at[row_idx, "ptype"], "").lower()
        if previous_code != final_code:
            changed += 1

        support_truth = _support_truth_for_pole_type(base, inferred, params=params)
        final_label = _final_pole_type_label(base, final_code)

        out.at[row_idx, "ptype_base"] = base
        out.at[row_idx, "ptype_fin"] = final_code
        out.at[row_idx, "ptype"] = final_code
        out.at[row_idx, "ptype_eng"] = {
            "term": "term",
            "term_pme": "term_pme",
            "inter": "int",
            "inter_pme": "int_pme",
            "sect": "sect",
            "sect_pme": "sect_pme",
            "toff": "toff",
            "toff_pme": "toff_pme",
            "tri": "3way",
            "tri_pme": "3way_pme",
            "four": "4way",
            "four_pme": "4way_pme",
            "review": "review",
            "review_pme": "review_pme",
        }.get(final_code, final_code)
        out.at[row_idx, "Final_PME"] = pme_flag
        out.at[row_idx, "pme"] = 1 if pme_flag == "Y" else 0
        out.at[row_idx, "FinalType"] = final_label
        out.at[row_idx, "auth_type"] = base
        out.at[row_idx, "auth_label"] = final_label
        out.at[row_idx, "auth_sup"] = support_truth["SupportReq"]
        out.at[row_idx, "auth_drill"] = support_truth["DrillReq"]
        out.at[row_idx, "auth_pme"] = pme_flag
        out.at[row_idx, "ptype_auto"] = inferred_base
        if row_override_rejected:
            out.at[row_idx, "ptype_user"] = existing_base
            out.at[row_idx, "ptype_src"] = "AUTO"
            out.at[row_idx, "ptype_ovrd"] = 0
            out.at[row_idx, "qa_flag"] = _append_qa_flag(out.at[row_idx, "qa_flag"], "USER_OVERRIDE_REJECTED_INVALID_GEOMETRY")
        elif row_override_preserved:
            out.at[row_idx, "ptype_user"] = existing_base
            out.at[row_idx, "ptype_src"] = "USER"
            out.at[row_idx, "ptype_ovrd"] = 1
            if existing_base != inferred_base:
                out.at[row_idx, "qa_flag"] = _append_qa_flag(out.at[row_idx, "qa_flag"], "USER_RECLASSIFIED")
        else:
            out.at[row_idx, "ptype_user"] = base
            out.at[row_idx, "ptype_src"] = "AUTO"
            out.at[row_idx, "ptype_ovrd"] = 0

        if base == "review":
            out.at[row_idx, "qa_flag"] = _append_qa_flag(out.at[row_idx, "qa_flag"], "MANUAL_REVIEW_REQUIRED")
        elif _safe_text(out.at[row_idx, "qa_flag"], "").strip().lower() in _BAD_TEXT_VALUES:
            out.at[row_idx, "qa_flag"] = ""

        for col in ("deg", "ang_deg", "branch_deg", "four_ok", "tri_bal", "cable_mix", "size_ovrd", "size_eval"):
            out.at[row_idx, col] = inferred.get(col)
        for col in ("SupportReq", "DrillReq", "sup_req2", "anch_req", "drill_req", "man_calc", "man_val"):
            out.at[row_idx, col] = support_truth.get(col)
        out.at[row_idx, "keep_cls"] = 1
        out.at[row_idx, "sup_need"] = int(support_truth.get("sup_req2", 0) or 0)
        out.at[row_idx, "sup_req"] = 0

    for col in ("keep_cls", "sup_req2", "anch_req", "drill_req", "man_calc", "man_val", "sup_need", "sup_req", "ptype_ovrd", "size_ovrd", "size_eval"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)

    U._log(
        ctx,
        "Stage8: repaired pole classification from current trunk/feeder topology "
        f"(mainline_poles={mainline_seen}, changed={changed}, invalid_before={invalid_before}, "
        f"manual_overrides_preserved={preserved_overrides}, manual_overrides_rejected={rejected_overrides})."
    )
    ctx["stage8_pole_truth_topology_repair_mainline_poles"] = int(mainline_seen)
    ctx["stage8_pole_truth_topology_repair_changed"] = int(changed)
    ctx["stage8_pole_truth_topology_repair_invalid_before"] = int(invalid_before)
    ctx["stage8_pole_truth_topology_repair_overrides_preserved"] = int(preserved_overrides)
    ctx["stage8_pole_truth_topology_repair_overrides_rejected"] = int(rejected_overrides)
    return out


# ---------------------------
# Build adjacency graph (FIX A): from net IDs (from_id/to_id or a_pid/b_pid)
# ---------------------------

def _graph_from_net_by_ids(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
) -> Tuple[nx.Graph, Dict[str, Point], bool]:
    """
    Preferred adjacency builder:
      - uses topology fields from net:
          * from_id/to_id (or a_pid/b_pid)
      - uses only rows accepted by the stay mainline filter
      - no geometric tolerance inference
    Returns (G, pole_id->Point map, used_ids_bool)
    """
    poles = poles.copy()
    poles["pole_id"] = poles["pole_id"].astype(str)

    pole_pts: Dict[str, Point] = {}
    for pid, g in zip(poles["pole_id"].tolist(), poles.geometry.tolist()):
        p = _as_point(g)
        if _is_valid_point(p):
            pole_pts[str(pid)] = p

    G = nx.Graph()
    for pid in sorted(pole_pts.keys()):
        G.add_node(pid)

    if net is None or net.empty:
        U._log(ctx, "Stage8: WARNING: net is empty; cannot build adjacency from IDs.")
        return G, pole_pts, False

    cols = set(str(c) for c in net.columns)

    # Identify ID columns
    a_col = "from_id" if "from_id" in cols else ("a_pid" if "a_pid" in cols else "")
    b_col = "to_id" if "to_id" in cols else ("b_pid" if "b_pid" in cols else "")

    if not a_col or not b_col:
        return G, pole_pts, False

    # Defensive mainline filter. Do not fall back to the full net if service or
    # non-mainline rows were removed upstream.
    net_use = _filter_net_for_stay_mainlines(ctx, net, log=False)
    if net_use is None or net_use.empty:
        U._log(ctx, "Stage8: no trunk/feeder rows available for ID adjacency.")
        return G, pole_pts, True

    edges_added = 0
    edges_skipped_missing_pole = 0
    edges_skipped_bad_ids = 0
    edges_deduped = 0

    for r in net_use.itertuples(index=False):
        a = str(getattr(r, a_col, "") or "").strip()
        b = str(getattr(r, b_col, "") or "").strip()
        if not a or not b or a == b:
            edges_skipped_bad_ids += 1
            continue

        pa = pole_pts.get(a)
        pb = pole_pts.get(b)
        if pa is None or pb is None:
            edges_skipped_missing_pole += 1
            continue

        try:
            w = float(pa.distance(pb))
        except Exception:
            continue
        if not (math.isfinite(w) and w > 0):
            continue

        if G.has_edge(a, b):
            old = float(G[a][b].get("weight", w))
            if w < old:
                G[a][b]["weight"] = w
                edges_deduped += 1
        else:
            G.add_edge(a, b, weight=w)
            edges_added += 1

    degs: Dict[int, int] = {}
    for n in G.nodes:
        d = int(G.degree(n))
        degs[d] = degs.get(d, 0) + 1

    U._log(
        ctx,
        "Stage8: adjacency built FROM NET IDS "
        f"(a_col={a_col}, b_col={b_col}) edges_added={edges_added} edges_deduped={edges_deduped} "
        f"skipped_missing_pole={edges_skipped_missing_pole} skipped_bad_ids={edges_skipped_bad_ids}"
    )
    U._log(ctx, f"Stage8: adjacency degree distribution = {degs} (isolated={degs.get(0,0)})")
    return G, pole_pts, True


def _incident_records_from_net_by_ids(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
) -> Dict[str, List[Dict[str, Any]]]:
    poles = poles.copy()
    poles["pole_id"] = poles["pole_id"].astype(str)
    pole_pts: Dict[str, Point] = {}
    for pid, g in zip(poles["pole_id"].tolist(), poles.geometry.tolist()):
        p = _as_point(g)
        if _is_valid_point(p):
            pole_pts[str(pid)] = p

    incident: Dict[str, List[Dict[str, Any]]] = {pid: [] for pid in pole_pts.keys()}
    if net is None or net.empty:
        return incident

    net = _filter_net_for_stay_mainlines(ctx, net, log=False)
    if net is None or net.empty:
        U._log(ctx, "Stage8: incident tangent records skipped because no trunk/feeder rows remain.")
        return incident

    cols = set(str(c) for c in net.columns)
    a_col = "from_id" if "from_id" in cols else ("a_pid" if "a_pid" in cols else "")
    b_col = "to_id" if "to_id" in cols else ("b_pid" if "b_pid" in cols else "")
    if not a_col or not b_col:
        return incident

    for r in net.itertuples(index=False):
        a = str(getattr(r, a_col, "") or "").strip()
        b = str(getattr(r, b_col, "") or "").strip()
        if not a or not b or a == b:
            continue
        pa = pole_pts.get(a)
        pb = pole_pts.get(b)
        geom = getattr(r, "geometry", None)
        if pa is None or pb is None or geom is None or getattr(geom, "is_empty", False):
            continue
        line = geom if isinstance(geom, LineString) else _safe_linemerge(geom)
        if line is None or getattr(line, "is_empty", False) or getattr(line, "geom_type", "").lower() != "linestring":
            continue
        try:
            start_pt = Point(line.coords[0])
            end_pt = Point(line.coords[-1])
        except Exception:
            continue

        direct_err = pa.distance(start_pt) + pb.distance(end_pt)
        swapped_err = pa.distance(end_pt) + pb.distance(start_pt)
        use_swapped = swapped_err < direct_err

        bearing_a = _endpoint_tangent_bearing(line, use_start=not use_swapped)
        bearing_b = _endpoint_tangent_bearing(line, use_start=use_swapped)
        length = _coerce_float(getattr(r, "len_m", None), _coerce_float(getattr(line, "length", 0.0), 0.0))
        is_trunk = 0
        try:
            raw_is_trunk = getattr(r, "is_trunk", None)
            if raw_is_trunk not in (None, ""):
                is_trunk = 1 if int(float(raw_is_trunk)) == 1 else 0
            else:
                kind = str(getattr(r, "ln_kind", "") or "").strip().upper()
                is_trunk = 1 if kind == "TRUNK" else 0
        except Exception:
            is_trunk = 0
        cable_size = _coerce_float(getattr(r, "cbl_mm2", None), 0.0)

        if bearing_a is not None:
            incident.setdefault(a, []).append(
                {"bearing": bearing_a, "length": length, "is_trunk": is_trunk, "cbl_mm2": cable_size}
            )
        if bearing_b is not None:
            incident.setdefault(b, []).append(
                {"bearing": bearing_b, "length": length, "is_trunk": is_trunk, "cbl_mm2": cable_size}
            )

    total = sum(len(values) for values in incident.values())
    U._log(ctx, f"Stage8: incident tangent records built from net IDs = {total}")
    return incident


# ---------------------------
# Build adjacency graph by ordering poles along each net line (fallback)
# ---------------------------

def _normalize_net_lines(net: gpd.GeoDataFrame) -> List[LineString]:
    geoms = [g for g in net.geometry if g is not None and not g.is_empty]
    if not geoms:
        return []
    u = unary_union(geoms)
    m = _safe_linemerge(u)
    lines: List[LineString] = []
    for ls in _iter_lines(m):
        try:
            if ls is not None and (not ls.is_empty) and ls.geom_type.lower() == "linestring" and float(ls.length) > 0:
                lines.append(ls)
        except Exception:
            continue
    lines.sort(
        key=lambda g: (
            round(g.bounds[0], 3),
            round(g.bounds[1], 3),
            round(g.bounds[2], 3),
            round(g.bounds[3], 3),
            round(float(g.length), 3),
        )
    )
    return lines


def _graph_from_net_endpoints(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
) -> Tuple[Optional[nx.Graph], Dict[str, Point]]:
    """
    Prefer building adjacency from explicit endpoint fields in net:
      - from_id/to_id OR a_pid/b_pid
    Returns (G, pole_pts) if usable, else (None, pole_pts).
    """
    poles = poles.copy()
    poles["pole_id"] = poles["pole_id"].astype(str)

    pole_pts: Dict[str, Point] = {}
    for pid, g in zip(poles["pole_id"].tolist(), poles.geometry.tolist()):
        p = _as_point(g)
        if _is_valid_point(p):
            pole_pts[str(pid)] = p

    # detect endpoint fields
    a_col = None
    b_col = None
    if net is not None and (not net.empty):
        net = _filter_net_for_stay_mainlines(ctx, net, log=False)
        cols = [c for c in net.columns]
        if "from_id" in cols and "to_id" in cols:
            a_col, b_col = "from_id", "to_id"
        elif "a_pid" in cols and "b_pid" in cols:
            a_col, b_col = "a_pid", "b_pid"

    if not a_col or not b_col:
        return None, pole_pts

    G = nx.Graph()
    for pid in sorted(pole_pts.keys()):
        G.add_node(pid)

    used = 0
    skipped = 0

    for r in net.itertuples(index=False):
        try:
            a = str(getattr(r, a_col, "") or "").strip()
            b = str(getattr(r, b_col, "") or "").strip()
        except Exception:
            skipped += 1
            continue

        # hard reject junk ids
        if (not a) or (not b) or a.lower() == "none" or b.lower() == "none":
            skipped += 1
            continue

        # must be actual poles
        if a not in pole_pts or b not in pole_pts or a == b:
            skipped += 1
            continue

        pa = pole_pts[a]
        pb = pole_pts[b]
        w = float(pa.distance(pb))
        if not (math.isfinite(w) and w > 0):
            skipped += 1
            continue

        if G.has_edge(a, b):
            if w < float(G[a][b].get("weight", w)):
                G[a][b]["weight"] = w
        else:
            G.add_edge(a, b, weight=w)
        used += 1

    if G.number_of_edges() == 0:
        U._log(ctx, f"Stage8: endpoint-graph build found endpoint fields ({a_col},{b_col}) but produced 0 edges; falling back.")
        return None, pole_pts

    U._log(ctx, f"Stage8: endpoint-graph adjacency used ({a_col},{b_col}): edges={G.number_of_edges()} rows_used={used} rows_skipped={skipped}")
    return G, pole_pts



def _graph_from_net_by_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    tol_m: float,
) -> Tuple[nx.Graph, Dict[str, Point]]:
    """
    FALLBACK adjacency:
    Nodes: pole_id (string).
    Edges: poles consecutive along each normalized net LineString.
    Returns (graph, pole_id->Point map)
    """
    poles = poles.copy()
    poles["pole_id"] = poles["pole_id"].astype(str)

    pole_pts: Dict[str, Point] = {}
    for pid, g in zip(poles["pole_id"].tolist(), poles.geometry.tolist()):
        p = _as_point(g)
        if _is_valid_point(p):
            pole_pts[str(pid)] = p

    G = nx.Graph()
    for pid in sorted(pole_pts.keys()):
        G.add_node(pid)

    try:
        sidx = poles.sindex
    except Exception:
        sidx = None

    net = _filter_net_for_stay_mainlines(ctx, net, log=False)
    if net is None or net.empty:
        U._log(ctx, "Stage8: WARNING: no trunk/feeder rows remain for fallback geometric adjacency.")
        return G, pole_pts
    lines = _normalize_net_lines(net)
    if not lines:
        U._log(ctx, "Stage8: WARNING: normalized net lines are empty; adjacency may be incorrect.")
        return G, pole_pts

    edges_added = 0
    lines_used = 0
    poles_used_total = 0

    for ls in lines:
        if ls is None or ls.is_empty:
            continue

        minx, miny, maxx, maxy = ls.bounds
        bb = (minx - tol_m, miny - tol_m, maxx + tol_m, maxy + tol_m)

        if sidx is not None:
            try:
                cand_idx = list(sidx.intersection(bb))
            except Exception:
                cand_idx = list(range(len(poles)))
        else:
            cand_idx = list(range(len(poles)))

        candidates: List[Tuple[float, str]] = []
        for i in cand_idx:
            pid = str(poles["pole_id"].iloc[i])
            p = pole_pts.get(pid)
            if p is None:
                continue
            try:
                d = float(p.distance(ls))
            except Exception:
                continue
            if not (math.isfinite(d) and d <= tol_m):
                continue
            try:
                m = float(ls.project(p))
            except Exception:
                m = 0.0
            candidates.append((m, pid))

        if not candidates:
            continue

        best_by_pid: Dict[str, float] = {}
        for m, pid in candidates:
            if pid not in best_by_pid or m < best_by_pid[pid]:
                best_by_pid[pid] = m

        ordered = sorted([(best_by_pid[pid], pid) for pid in best_by_pid.keys()], key=lambda t: (t[0], t[1]))
        if len(ordered) < 2:
            continue

        lines_used += 1
        poles_used_total += len(ordered)

        for (_m1, a), (_m2, b) in zip(ordered[:-1], ordered[1:]):
            if a == b:
                continue
            pa = pole_pts.get(a)
            pb = pole_pts.get(b)
            if pa is None or pb is None:
                continue
            w = float(pa.distance(pb))
            if not (math.isfinite(w) and w > 0):
                continue
            if G.has_edge(a, b):
                if w < float(G[a][b].get("weight", w)):
                    G[a][b].update({"weight": w})
            else:
                G.add_edge(a, b, weight=w)
                edges_added += 1

    degs: Dict[int, int] = {}
    for n in G.nodes:
        d = int(G.degree(n))
        degs[d] = degs.get(d, 0) + 1

    U._log(ctx, f"Stage8: adjacency built (FALLBACK GEOM): tol={tol_m:.2f}m lines_used={lines_used}, edges_added={edges_added}, poles_used_total={poles_used_total}")
    U._log(ctx, f"Stage8: adjacency degree distribution = {degs} (isolated={degs.get(0,0)})")
    return G, pole_pts


def _graph_from_fixed_net_geometry_by_poles(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net: gpd.GeoDataFrame,
    tol_m: float,
) -> Tuple[nx.Graph, Dict[str, Point], Dict[str, List[Dict[str, Any]]]]:
    """
    Build an internal topology graph from fixed user-supplied line geometry.

    Unlike the endpoint-ID path, this handles long trunk/feeder polylines that
    pass through multiple poles. Unlike the old endpoint repair, it never changes
    or splits the output network geometry.
    """
    poles = poles.copy()
    poles["pole_id"] = poles["pole_id"].astype(str)

    pole_pts: Dict[str, Point] = {}
    for pid, g in zip(poles["pole_id"].tolist(), poles.geometry.tolist()):
        p = _as_point(g)
        if _is_valid_point(p):
            pole_pts[str(pid)] = p

    G = nx.Graph()
    for pid in sorted(pole_pts.keys()):
        G.add_node(pid)

    try:
        sidx = poles.sindex
    except Exception:
        sidx = None

    net = _filter_net_for_stay_mainlines(ctx, net, log=False)
    if net is None or net.empty:
        U._log(ctx, "Stage8: WARNING: no trunk/feeder rows remain for fixed-geometry adjacency.")
        return G, pole_pts, {pid: [] for pid in pole_pts.keys()}

    try:
        net_work = net.copy()
        if "is_trunk" in net_work.columns:
            trunk_mask = pd.to_numeric(net_work["is_trunk"], errors="coerce").fillna(0).astype(int) == 1
        elif "ln_kind" in net_work.columns:
            trunk_mask = net_work["ln_kind"].astype(str).str.strip().str.upper() == "TRUNK"
        else:
            trunk_mask = pd.Series([False] * len(net_work), index=net_work.index)
        trunk = net_work[trunk_mask].copy()
        feeder = net_work[~trunk_mask].copy()
        if not (trunk.empty and feeder.empty):
            analysis_poles = poles.copy().reset_index(drop=True)
            analysis_poles["on_net"] = 1
            network = PTB.build_noded_network(trunk, feeder)
            split_tol = max(0.05, min(float(tol_m), 0.5))
            segments = PTB.split_lines_at_poles(network, analysis_poles, split_tol)
            incidence_idx, edge_records, qa_messages = PTB.build_pole_incidence(analysis_poles, segments)
            idx_to_pid = {int(idx): str(pid) for idx, pid in enumerate(analysis_poles["pole_id"].astype(str).tolist())}
            seg_attrs: Dict[str, Dict[str, Any]] = {}
            for _, seg_row in segments.iterrows():
                seg_id = _safe_text(seg_row.get("seg_id"), "")
                if not seg_id:
                    continue
                seg_attrs[seg_id] = {
                    "cbl_mm2": _coerce_float(seg_row.get("cable_size_norm"), _coerce_float(seg_row.get("cbl_mm2"), 0.0)),
                    "ln_kind": "TRUNK" if int(seg_row.get("is_trunk", 0) or 0) == 1 else "FEEDER",
                }

            incident_records: Dict[str, List[Dict[str, Any]]] = {pid: [] for pid in pole_pts.keys()}
            for idx, records in incidence_idx.items():
                pid = idx_to_pid.get(int(idx), "")
                if not pid:
                    continue
                for record in records:
                    rec = dict(record)
                    seg_id = _safe_text(rec.get("seg_id"), "")
                    attrs = seg_attrs.get(seg_id, {})
                    rec["cbl_mm2"] = _coerce_float(rec.get("cbl_mm2"), _coerce_float(rec.get("cable_size_norm"), _coerce_float(attrs.get("cbl_mm2"), 0.0)))
                    rec["ln_kind"] = _safe_text(rec.get("ln_kind", attrs.get("ln_kind")), "TRUNK" if int(rec.get("is_trunk", 0) or 0) == 1 else "FEEDER")
                    incident_records.setdefault(pid, []).append(rec)

                    if int(rec.get("one_pole_segment", 0) or 0) == 1:
                        pole_pt = pole_pts.get(pid)
                        bearing = _coerce_float(rec.get("bearing"), float("nan"))
                        length = max(_coerce_float(rec.get("length"), 1.0), 1.0)
                        if pole_pt is not None and math.isfinite(bearing):
                            rad = math.radians(bearing)
                            synth_pid = f"__net_endpoint_{pid}_{seg_id}_{len(incident_records[pid])}"
                            synth_pt = Point(float(pole_pt.x) + math.cos(rad) * length, float(pole_pt.y) + math.sin(rad) * length)
                            pole_pts[synth_pid] = synth_pt
                            G.add_node(synth_pid)
                            G.add_edge(
                                pid,
                                synth_pid,
                                weight=float(length),
                                is_trunk=int(rec.get("is_trunk", 0) or 0),
                                cbl_mm2=float(rec["cbl_mm2"]),
                                ln_kind=rec["ln_kind"],
                            )

            for u_idx, v_idx, data in edge_records:
                a = idx_to_pid.get(int(u_idx), "")
                b = idx_to_pid.get(int(v_idx), "")
                if not a or not b or a == b:
                    continue
                seg_id = _safe_text(data.get("seg_id"), "")
                attrs = seg_attrs.get(seg_id, {})
                weight = _coerce_float(data.get("length"), 0.0)
                if not (math.isfinite(weight) and weight > 0.0):
                    continue
                edge_data = {
                    "weight": float(weight),
                    "is_trunk": int(data.get("is_trunk", 0) or 0),
                    "cbl_mm2": float(_coerce_float(attrs.get("cbl_mm2"), 0.0)),
                    "ln_kind": _safe_text(attrs.get("ln_kind"), "TRUNK" if int(data.get("is_trunk", 0) or 0) == 1 else "FEEDER"),
                }
                if G.has_edge(a, b):
                    if weight < float(G[a][b].get("weight", weight)):
                        G[a][b].update(edge_data)
                else:
                    G.add_edge(a, b, **edge_data)

            real_ids = set(idx_to_pid.values())
            degs: Dict[int, int] = {}
            for node in real_ids:
                degs[int(G.degree(node))] = degs.get(int(G.degree(node)), 0) + 1
            for message in qa_messages[:20]:
                U._log(ctx, f"Stage8: topology QA: {message}")
            if len(qa_messages) > 20:
                U._log(ctx, f"Stage8: topology QA: {len(qa_messages) - 20} additional one-pole/missing-link segment message(s) suppressed.")
            U._log(
                ctx,
                "Stage8: adjacency built from exact noded fixed geometry "
                f"(tol={split_tol:.2f}m segments={len(segments)}, edges={G.number_of_edges()}, "
                f"incident_records={sum(len(v) for k, v in incident_records.items() if k in real_ids)})",
            )
            U._log(ctx, f"Stage8: adjacency degree distribution = {degs} (isolated={degs.get(0,0)})")
            return G, pole_pts, incident_records
    except Exception as exc:
        U._log(ctx, f"Stage8: WARNING: exact noded fixed-geometry adjacency failed; falling back to local geometry path ({exc}).")

    edges_added = 0
    edges_updated = 0
    lines_used = 0
    poles_used_total = 0

    for row_idx, row in net.iterrows():
        geom = row.geometry
        for part_idx, line in enumerate(_iter_lines(_safe_linemerge(geom))):
            if line is None or line.is_empty or float(line.length or 0.0) <= 0.0:
                continue

            minx, miny, maxx, maxy = line.bounds
            bb = (minx - tol_m, miny - tol_m, maxx + tol_m, maxy + tol_m)
            if sidx is not None:
                try:
                    cand_idx = list(sidx.intersection(bb))
                except Exception:
                    cand_idx = list(range(len(poles)))
            else:
                cand_idx = list(range(len(poles)))

            best_by_pid: Dict[str, Tuple[float, float]] = {}
            for i in cand_idx:
                pid = str(poles["pole_id"].iloc[i])
                pnt = pole_pts.get(pid)
                if pnt is None:
                    continue
                try:
                    dist = float(pnt.distance(line))
                except Exception:
                    continue
                if not (math.isfinite(dist) and dist <= tol_m):
                    continue
                try:
                    measure = float(line.project(pnt))
                except Exception:
                    measure = 0.0
                prev = best_by_pid.get(pid)
                if prev is None or dist < prev[1]:
                    best_by_pid[pid] = (measure, dist)

            ordered = sorted([(measure, pid) for pid, (measure, _dist) in best_by_pid.items()], key=lambda item: (item[0], item[1]))
            if not ordered:
                continue

            poles_used_total += len(ordered)

            try:
                is_trunk = 1 if int(float(row.get("is_trunk", 0) or 0)) == 1 else 0
            except Exception:
                is_trunk = 1 if _safe_text(row.get("ln_kind", "")).upper() == "TRUNK" else 0
            cable_size = _coerce_float(row.get("cbl_mm2", row.get("cable_size", row.get("size_mm2", 0.0))), 0.0)
            ln_kind = "TRUNK" if is_trunk else "FEEDER"

            anchors: List[Dict[str, Any]] = [
                {
                    "measure": 0.0,
                    "pid": f"__net_endpoint_{row_idx}_{part_idx}_a",
                    "point": Point(line.coords[0]),
                    "synthetic": True,
                }
            ]
            anchors.extend(
                {
                    "measure": float(measure),
                    "pid": str(pid),
                    "point": pole_pts[str(pid)],
                    "synthetic": False,
                }
                for measure, pid in ordered
                if str(pid) in pole_pts
            )
            anchors.append(
                {
                    "measure": float(line.length),
                    "pid": f"__net_endpoint_{row_idx}_{part_idx}_b",
                    "point": Point(line.coords[-1]),
                    "synthetic": True,
                }
            )

            line_used = False
            for left, right in zip(anchors[:-1], anchors[1:]):
                if bool(left.get("synthetic")) and bool(right.get("synthetic")):
                    continue
                m1 = float(left["measure"])
                m2 = float(right["measure"])
                a = str(left["pid"])
                b = str(right["pid"])
                if a == b:
                    continue
                weight = abs(float(m2) - float(m1))
                if not (math.isfinite(weight) and weight > 0):
                    continue
                if not (math.isfinite(weight) and weight > 0):
                    continue
                for anchor in (left, right):
                    pid_anchor = str(anchor["pid"])
                    if pid_anchor not in pole_pts:
                        pnt = anchor.get("point")
                        if _is_valid_point(pnt):
                            pole_pts[pid_anchor] = pnt
                            G.add_node(pid_anchor)
                data = {"weight": float(weight), "is_trunk": int(is_trunk), "cbl_mm2": float(cable_size), "ln_kind": ln_kind}
                if G.has_edge(a, b):
                    if weight < float(G[a][b].get("weight", weight)):
                        G[a][b].update(data)
                        edges_updated += 1
                else:
                    G.add_edge(a, b, **data)
                    edges_added += 1
                line_used = True
            if line_used:
                lines_used += 1

    degs: Dict[int, int] = {}
    for node in G.nodes:
        degs[int(G.degree(node))] = degs.get(int(G.degree(node)), 0) + 1
    U._log(
        ctx,
        "Stage8: adjacency built from fixed user line geometry "
        f"(tol={tol_m:.2f}m lines_used={lines_used}, edges_added={edges_added}, "
        f"edges_updated={edges_updated}, poles_used_total={poles_used_total})",
    )
    U._log(ctx, f"Stage8: adjacency degree distribution = {degs} (isolated={degs.get(0,0)})")
    return G, pole_pts, _incident_records_from_graph_edges(G, pole_pts)


def _incident_records_from_graph_edges(G: nx.Graph, pole_pts: Dict[str, Point]) -> Dict[str, List[Dict[str, Any]]]:
    incident: Dict[str, List[Dict[str, Any]]] = {str(pid): [] for pid in pole_pts.keys()}
    for a, b, data in G.edges(data=True):
        pa = pole_pts.get(str(a))
        pb = pole_pts.get(str(b))
        if pa is None or pb is None:
            continue
        length = _coerce_float(data.get("weight"), _coerce_float(pa.distance(pb), 0.0))
        is_trunk = 1 if int(data.get("is_trunk", 0) or 0) == 1 else 0
        cbl_mm2 = _coerce_float(data.get("cbl_mm2"), 0.0)
        incident.setdefault(str(a), []).append(
            {"bearing": _bearing_deg(pa, pb), "length": length, "is_trunk": is_trunk, "cbl_mm2": cbl_mm2}
        )
        incident.setdefault(str(b), []).append(
            {"bearing": _bearing_deg(pb, pa), "length": length, "is_trunk": is_trunk, "cbl_mm2": cbl_mm2}
        )
    return incident


# ---------------------------
# Validations requested
# ---------------------------

def _extent_with_pad(poles: gpd.GeoDataFrame, pad: float) -> Tuple[float, float, float, float]:
    minx, miny, maxx, maxy = poles.total_bounds
    return (float(minx - pad), float(miny - pad), float(maxx + pad), float(maxy + pad))


def _in_extent(pt: Point, ext: Tuple[float, float, float, float]) -> bool:
    x, y = float(pt.x), float(pt.y)
    minx, miny, maxx, maxy = ext
    return (minx <= x <= maxx) and (miny <= y <= maxy)


def _validate_support_layers(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    spts: gpd.GeoDataFrame,
    slns: gpd.GeoDataFrame,
    epsg: int,
    pad_m: float,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Dict[str, int]]:
    counts = {
        "pts_in": int(len(spts)),
        "lns_in": int(len(slns)),
        "pts_invalid_geom": 0,
        "lns_invalid_geom": 0,
        "lns_zero_len": 0,
        "pts_outside_extent": 0,
        "lns_outside_extent": 0,
        "pts_kept": 0,
        "lns_kept": 0,
    }

    try:
        if spts.crs is None:
            spts = spts.set_crs(epsg=epsg)
        if slns.crs is None:
            slns = slns.set_crs(epsg=epsg)
        if spts.crs is not None and getattr(spts.crs, "to_epsg", lambda: None)() != epsg:
            spts = spts.to_crs(epsg=epsg)
        if slns.crs is not None and getattr(slns.crs, "to_epsg", lambda: None)() != epsg:
            slns = slns.to_crs(epsg=epsg)
    except Exception:
        pass

    ext = _extent_with_pad(poles, pad_m)

    keep_pts_rows = []
    for i, r in enumerate(spts.itertuples(index=False)):
        g = getattr(r, "geometry", None)
        if not _is_valid_point(g):
            counts["pts_invalid_geom"] += 1
            continue
        if not _in_extent(g, ext):
            counts["pts_outside_extent"] += 1
            continue
        keep_pts_rows.append(i)
    spts2 = spts.iloc[keep_pts_rows].copy() if keep_pts_rows else spts.iloc[0:0].copy()

    keep_lns_rows = []
    for i, r in enumerate(slns.itertuples(index=False)):
        g = getattr(r, "geometry", None)
        if g is None or (hasattr(g, "is_empty") and g.is_empty):
            counts["lns_invalid_geom"] += 1
            continue
        if g.geom_type.lower() != "linestring":
            counts["lns_invalid_geom"] += 1
            continue
        try:
            if not bool(g.is_valid):
                counts["lns_invalid_geom"] += 1
                continue
        except Exception:
            counts["lns_invalid_geom"] += 1
            continue
        try:
            ln = float(g.length)
        except Exception:
            ln = 0.0
        if not (math.isfinite(ln) and ln > 0.0):
            counts["lns_zero_len"] += 1
            continue
        try:
            a = Point(g.coords[0])
            b = Point(g.coords[-1])
            if not (_in_extent(a, ext) and _in_extent(b, ext)):
                counts["lns_outside_extent"] += 1
                continue
        except Exception:
            counts["lns_invalid_geom"] += 1
            continue

        keep_lns_rows.append(i)

    slns2 = slns.iloc[keep_lns_rows].copy() if keep_lns_rows else slns.iloc[0:0].copy()

    counts["pts_kept"] = int(len(spts2))
    counts["lns_kept"] = int(len(slns2))

    U._log(ctx, f"Stage8: stays_points validation -> input={counts['pts_in']} kept={counts['pts_kept']} (invalid_geom={counts['pts_invalid_geom']}, outside_extent={counts['pts_outside_extent']})")
    U._log(ctx, f"Stage8: stays_lines validation -> input={counts['lns_in']} kept={counts['lns_kept']} (invalid_geom={counts['lns_invalid_geom']}, zero_len={counts['lns_zero_len']}, outside_extent={counts['lns_outside_extent']})")

    return spts2, slns2, counts


def _remove_shapefile_bundle(ctx: Dict[str, Any], shp_path: str) -> int:
    root, ext = os.path.splitext(str(shp_path or ""))
    if ext.lower() != ".shp" or not root:
        return 0
    removed = 0
    for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".fix", ".sbn", ".sbx", ".shp.xml"):
        candidate = root + suffix
        if not os.path.exists(candidate):
            continue
        try:
            os.remove(candidate)
            removed += 1
        except Exception as exc:
            U._log(ctx, f"Stage8: WARNING: could not remove stale legacy support file {candidate}: {exc}")
    return removed


# ---------------------------
# Stage 5 truth-field helpers
# ---------------------------

def _get_int(poles: gpd.GeoDataFrame, idx: int, col: str, default: int = 0) -> int:
    try:
        v = _scalarize(poles.at[idx, col])
    except Exception:
        return int(default)
    try:
        if v is None or str(v).strip() == "":
            return int(default)
        return int(float(v))
    except Exception:
        return int(default)


def _truth_support_needed(poles: gpd.GeoDataFrame, idx: int) -> int:
    """
    Ultimate truth: Stage 5 decides support requirement.

    We prefer Stage 5's explicit fields:
      - sup_req2 (explicit truth support requirement)
      - else anch_req (if you ever used anchor-only, but here support implies anchor)
      - else legacy sup_req (older runs)

    Returns 0/1.
    """
    if "sup_req2" in poles.columns:
        return 1 if _get_int(poles, idx, "sup_req2", 0) == 1 else 0
    if "anch_req" in poles.columns:
        return 1 if _get_int(poles, idx, "anch_req", 0) == 1 else 0
    if "sup_req" in poles.columns:
        return 1 if _get_int(poles, idx, "sup_req", 0) == 1 else 0
    return 0


def _truth_manual_calc(poles: gpd.GeoDataFrame, idx: int) -> int:
    """
    Ultimate truth: if man_calc==1, Stage 8 must NOT auto-place supports/anchors.
    """
    if "man_calc" in poles.columns:
        return 1 if _get_int(poles, idx, "man_calc", 0) == 1 else 0
    return 0


# ---------------------------
# Stage runner
# ---------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        def _as_bool(v: Any, default: bool = False) -> bool:
            if isinstance(v, bool):
                return v
            if v is None:
                return default
            s = str(v).strip().lower()
            if s in {"1", "true", "yes", "y", "on"}:
                return True
            if s in {"0", "false", "no", "n", "off"}:
                return False
            return default

        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; Stage 13 must provide EPSG.")

        poles_path = os.path.join(ctx["final_dir"], "poles_all.shp")

        net_path_final = os.path.join(ctx["final_dir"], "net_lns.shp")
        net_path_a = os.path.join(ctx["inter_dir"], "net_work.shp")
        net_path_b = os.path.join(ctx["inter_dir"], "net_lns_work.shp")
        if os.path.exists(net_path_final):
            net_path = net_path_final
        elif os.path.exists(net_path_a):
            net_path = net_path_a
        else:
            net_path = net_path_b

        if not os.path.exists(poles_path):
            return U._fail(ctx, "Missing poles_all.shp.")
        if not os.path.exists(net_path):
            return U._fail(ctx, "Missing net_lns.shp (final), net_work.shp (Stage 6), and net_lns_work.shp (Stage 5).")

        poles = gpd.read_file(poles_path)
        poles = U._reproject_to_epsg(poles, epsg, ctx, "poles_all")
        poles = _ensure_geometry_named_geometry(ctx, poles, "poles_all")
        poles = _normalise_poles_for_support_processing(ctx, poles, final_dir=ctx["final_dir"], epsg=epsg)

        net = gpd.read_file(net_path)
        net = U._reproject_to_epsg(net, epsg, ctx, os.path.basename(net_path))
        net = _ensure_geometry_named_geometry(ctx, net, os.path.basename(net_path))
        if os.path.abspath(net_path) == os.path.abspath(net_path_final):
            mainline_frames: List[gpd.GeoDataFrame] = []
            for shp_name, kind, is_trunk_value in (
                ("trunk_line.shp", "TRUNK", 1),
                ("feeder_lines.shp", "FEEDER", 0),
            ):
                shp_path = os.path.join(ctx["final_dir"], shp_name)
                if not os.path.exists(shp_path):
                    continue
                try:
                    layer = gpd.read_file(shp_path)
                    layer = U._reproject_to_epsg(layer, epsg, ctx, shp_name)
                    layer = _ensure_geometry_named_geometry(ctx, layer, shp_name)
                    if layer.empty:
                        continue
                    layer = layer.copy()
                    layer["ln_kind"] = kind
                    layer["is_trunk"] = int(is_trunk_value)
                    mainline_frames.append(layer)
                except Exception as exc:
                    U._log(ctx, f"Stage8: WARNING: could not load canonical {shp_name}; using {os.path.basename(net_path)} ({exc}).")
            if mainline_frames:
                net = gpd.GeoDataFrame(pd.concat(mainline_frames, ignore_index=True), geometry="geometry", crs=mainline_frames[0].crs)
                ctx["stage8_mainline_source"] = "trunk_line_feeder_lines"
                U._log(ctx, f"Stage8: using canonical trunk/feeder line layers for stays/classification (rows={len(net)}).")

        if poles.empty:
            return U._fail(ctx, "poles_all.shp is empty.")
        if net.empty:
            return U._fail(ctx, f"{os.path.basename(net_path)} is empty.")

        if "pole_id" not in poles.columns:
            return U._fail(ctx, "poles_all.shp missing pole_id.")
        if "ptype" not in poles.columns:
            return U._fail(ctx, "poles_all.shp missing ptype (pole type).")
        poles = poles.copy()
        poles["pole_id"] = [_safe_text(value) for value in poles["pole_id"].tolist()]
        poles["ptype"] = [_safe_text(value, "review").lower() for value in poles["ptype"].tolist()]
        for col in ("sup_req2", "anch_req", "sup_req", "man_calc"):
            if col in poles.columns:
                poles[col] = [_get_int(poles, i, col, 0) for i in range(len(poles))]

        sup_dist = float(params.get("sup_dist_m", params.get("support_distance_m", 7.0)))
        if not math.isfinite(sup_dist) or sup_dist <= 0:
            sup_dist = 7.0
        try:
            params["sup_dist_m"] = float(sup_dist)
            if isinstance(ctx.get("parameters"), dict):
                ctx["parameters"]["sup_dist_m"] = float(sup_dist)
        except Exception:
            pass
        allow_flying_stays = _as_bool(params.get("allow_flying_stays", False), default=False)
        allow_double_anchors = _as_bool(params.get("allow_double_anchors", False), default=False)

        if "sup_need" not in poles.columns:
            poles["sup_need"] = 0
        poles["sup_need"] = 0

        if "sup_req" not in poles.columns:
            poles["sup_req"] = 0
        poles["sup_req"] = 0

        for i in range(len(poles)):
            poles.at[i, "sup_need"] = int(_truth_support_needed(poles, i))

        tol_m = float(params.get("sup_tol_m", 0.0) or 0.0)
        if not (math.isfinite(tol_m) and tol_m > 0):
            tol_m = float(params.get("road_snap_m", 3.0))
        tol_m = max(2.0, min(15.0, tol_m))

        # Stays counteract trunk/feeder conductor tension only. Service cables,
        # drops and customer endpoints must never affect stay direction.
        net_main = _filter_net_for_stay_mainlines(ctx, net, log=True)

        # -----------------------------
        # FIX A: Prefer adjacency from net IDs
        # -----------------------------
        preserve_fixed_geometry = _as_bool(ctx.get("edited_grid_preserve_network_geometry"), default=False)
        if preserve_fixed_geometry:
            G, pole_pts, incident_records = _graph_from_fixed_net_geometry_by_poles(ctx, poles, net_main, tol_m=tol_m)
            used_ids = False
        else:
            G, pole_pts, used_ids = _graph_from_net_by_ids(ctx, poles, net_main)
            incident_records = _incident_records_from_net_by_ids(ctx, poles, net_main) if used_ids else {}
        if not used_ids and not preserve_fixed_geometry:
            # fallback: geometric adjacency (old behavior)
            G2, pole_pts = _graph_from_net_endpoints(ctx, poles, net_main)
            if G2 is not None:
                G = G2
                incident_records = _incident_records_from_graph_edges(G, pole_pts)
            else:
                G, pole_pts = _graph_from_net_by_poles(ctx, poles, net_main, tol_m=tol_m)
                incident_records = _incident_records_from_graph_edges(G, pole_pts)

        repair_pole_truth = (
            not _as_bool(ctx.get("stage8_skip_pole_truth_repair"), default=False)
            and (
                _as_bool(ctx.get("edited_grid_recalc"), default=False)
                or _as_bool(ctx.get("stage8_repair_pole_truth_from_topology"), default=False)
                or _as_bool(params.get("stage8_repair_pole_truth_from_topology"), default=False)
            )
        )
        if repair_pole_truth:
            poles = repair_poles_from_mainline_topology(
                ctx,
                poles,
                net_main,
                params=params,
                graph=G,
                incident_records=incident_records,
            )
            if "sup_need" not in poles.columns:
                poles["sup_need"] = 0
            poles["sup_need"] = 0
            if "sup_req" not in poles.columns:
                poles["sup_req"] = 0
            poles["sup_req"] = 0
            for i in range(len(poles)):
                poles.at[i, "sup_need"] = int(_truth_support_needed(poles, i))

        if G.number_of_edges() == 0:
            U._log(ctx, "Stage8: WARNING: adjacency graph has 0 edges; supports will likely be sparse.")

        poles = poles.copy()
        poles["pole_id"] = poles["pole_id"].astype(str)
        pid_to_idx = {str(pid): i for i, pid in enumerate(poles["pole_id"].tolist())}

        supports_pts: List[Point] = []
        supports_lns: List[LineString] = []
        sup_pole_ids: List[str] = []
        sup_kind: List[str] = []
        sup_type_rows: List[str] = []
        sup_reason_rows: List[str] = []
        sup_blocked_density: List[int] = []
        sup_manual_required: List[int] = []
        sup_service_tension_ignored: List[int] = []
        sup_edge_cnt: List[int] = []
        sup_res_mag: List[float] = []
        sup_res_ratio: List[float] = []
        sup_res_ang: List[float] = []
        sup_stay_ang: List[float] = []
        sup_wt_sum: List[float] = []
        sup_max_wt: List[float] = []
        sup_tens_src: List[str] = []

        support_policy = str(params.get("support_type_policy", "anchors_only") or "anchors_only").strip().lower()
        if support_policy not in {"anchors_only", "anchors_and_struts"}:
            support_policy = "anchors_only"

        poles_considered = 0
        poles_need_support = 0
        poles_blocked_manual = 0
        poles_skipped_balanced = 0
        poles_no_bearings = 0
        poles_double_anchor_review = 0

        for pid in sorted(list(G.nodes)):
            idx = pid_to_idx.get(pid)
            if idx is None:
                continue

            nbrs = sorted([str(n) for n in G.neighbors(pid)])
            if not nbrs:
                continue

            pole_geom = _as_point(poles.geometry.iloc[idx])
            if not _is_valid_point(pole_geom):
                continue

            poles_considered += 1

            if int(poles.at[idx, "sup_need"]) != 1:
                continue
            poles_need_support += 1

            if _truth_manual_calc(poles, idx) == 1:
                poles_blocked_manual += 1
                continue

            bearing_records: List[Dict[str, Any]] = []
            for record in incident_records.get(pid, []):
                if record.get("bearing") is None:
                    continue
                bearing_records.append(dict(record))

            if not bearing_records:
                for nb_pid in nbrs:
                    nbp = pole_pts.get(nb_pid)
                    if nbp is None:
                        continue
                    bearing_records.append(
                        {
                            "bearing": _bearing_deg(pole_geom, nbp),
                            "length": _coerce_float(G.get_edge_data(pid, nb_pid, {}).get("weight", pole_geom.distance(nbp)), 0.0),
                            "is_trunk": 0,
                            "cbl_mm2": 0.0,
                        }
                    )

            if not [record for record in bearing_records if record.get("bearing") is not None]:
                poles_no_bearings += 1
                continue

            solution = _support_solution_by_weighted_resultant(pole_geom, bearing_records, sup_dist=sup_dist, params=params)
            if solution is None:
                poles_skipped_balanced += 1
                continue

            sp = solution["point"]
            ln = solution["line"]
            try:
                ptype_raw = _base_pole_type(poles.at[idx, "ptype"], "")
            except Exception:
                ptype_raw = ""

            blocked_by_density = 0
            try:
                for other_pid, other_pt in pole_pts.items():
                    if str(other_pid).startswith("__net_endpoint_"):
                        continue
                    if str(other_pid) == str(pid):
                        continue
                    if float(sp.distance(other_pt)) < max(1.5, float(sup_dist) * 0.5):
                        blocked_by_density = 1
                        break
            except Exception:
                blocked_by_density = 0

            if blocked_by_density == 1 and allow_flying_stays:
                sup_type_val = "stay_fly"
                sup_reason = "flying_stay_allowed"
            elif blocked_by_density == 1:
                poles_blocked_manual += 1
                continue
            elif ptype_raw in {"term", "sect", "toff", "tri", "four"}:
                sup_type_val = "stay"
                sup_reason = f"{ptype_raw}_resultant"
            else:
                sup_type_val = "stay"
                sup_reason = "stay_resultant"

            manual_required = 0
            supports_pts.append(sp)
            supports_lns.append(ln)
            sup_pole_ids.append(pid)
            sup_kind.append((ptype_raw[:10] if ptype_raw else "unk")[:10])
            sup_type_rows.append(sup_type_val[:10])
            sup_reason_rows.append(sup_reason[:24])
            sup_blocked_density.append(int(blocked_by_density))
            sup_manual_required.append(int(manual_required))
            sup_service_tension_ignored.append(1)
            sup_edge_cnt.append(int(solution["edge_cnt"]))
            sup_res_mag.append(float(solution["res_mag"]))
            sup_res_ratio.append(float(solution["res_ratio"]))
            sup_res_ang.append(float(solution["res_ang"]))
            sup_stay_ang.append(float(solution["stay_ang"]))
            sup_wt_sum.append(float(solution["wt_sum"]))
            sup_max_wt.append(float(solution["max_wt"]))
            sup_tens_src.append(str(solution["tens_src"])[:24])

            if allow_double_anchors and support_policy == "anchors_only" and ptype_raw in {"term", "toff", "four"}:
                poles_double_anchor_review += 1

        if supports_pts:
            spts = gpd.GeoDataFrame(
                {
                    "pole_id": sup_pole_ids,
                    "sup_typ": sup_kind,
                    "sup_type": sup_type_rows,
                    "sup_reason": sup_reason_rows,
                    "blocked_by": sup_blocked_density,
                    "manual_req": sup_manual_required,
                    "svc_t_ign": sup_service_tension_ignored,
                    "edge_cnt": sup_edge_cnt,
                    "res_mag": sup_res_mag,
                    "res_ratio": sup_res_ratio,
                    "res_ang": sup_res_ang,
                    "stay_ang": sup_stay_ang,
                    "wt_sum": sup_wt_sum,
                    "max_wt": sup_max_wt,
                    "tens_src": sup_tens_src,
                },
                geometry=supports_pts,
                crs=f"EPSG:{epsg}",
            )
        else:
            spts = gpd.GeoDataFrame(
                {
                    "pole_id": [],
                    "sup_typ": [],
                    "sup_type": [],
                    "sup_reason": [],
                    "blocked_by": [],
                    "manual_req": [],
                    "svc_t_ign": [],
                    "edge_cnt": [],
                    "res_mag": [],
                    "res_ratio": [],
                    "res_ang": [],
                    "stay_ang": [],
                    "wt_sum": [],
                    "max_wt": [],
                    "tens_src": [],
                },
                geometry=gpd.GeoSeries([], crs=f"EPSG:{epsg}"),
                crs=f"EPSG:{epsg}",
            )

        if supports_lns:
            slns = gpd.GeoDataFrame(
                {
                    "pole_id": sup_pole_ids,
                    "sup_typ": sup_kind,
                    "sup_type": sup_type_rows,
                    "sup_reason": sup_reason_rows,
                    "blocked_by": sup_blocked_density,
                    "manual_req": sup_manual_required,
                    "svc_t_ign": sup_service_tension_ignored,
                    "edge_cnt": sup_edge_cnt,
                    "res_mag": sup_res_mag,
                    "res_ratio": sup_res_ratio,
                    "res_ang": sup_res_ang,
                    "stay_ang": sup_stay_ang,
                    "wt_sum": sup_wt_sum,
                    "max_wt": sup_max_wt,
                    "tens_src": sup_tens_src,
                },
                geometry=supports_lns,
                crs=f"EPSG:{epsg}",
            )
        else:
            slns = gpd.GeoDataFrame(
                {
                    "pole_id": [],
                    "sup_typ": [],
                    "sup_type": [],
                    "sup_reason": [],
                    "blocked_by": [],
                    "manual_req": [],
                    "svc_t_ign": [],
                    "edge_cnt": [],
                    "res_mag": [],
                    "res_ratio": [],
                    "res_ang": [],
                    "stay_ang": [],
                    "wt_sum": [],
                    "max_wt": [],
                    "tens_src": [],
                },
                geometry=gpd.GeoSeries([], crs=f"EPSG:{epsg}"),
                crs=f"EPSG:{epsg}",
            )

        U._log(
            ctx,
            f"Stage8(ULT_TRUTH): supports proposed = {len(slns)} (before validation). "
            f"poles_considered={poles_considered} poles_need_support={poles_need_support} "
            f"blocked_manual={poles_blocked_manual} skipped_balanced={poles_skipped_balanced} poles_no_bearings={poles_no_bearings} "
            f"double_anchor_review={poles_double_anchor_review} "
            f"(sup_dist_m={sup_dist:.2f}, support_policy={support_policy}, allow_flying_stays={1 if allow_flying_stays else 0}, "
            f"allow_double_anchors={1 if allow_double_anchors else 0})"
        )

        pad_m = max(5.0, float(sup_dist) * 3.0)
        spts2, slns2, vcounts = _validate_support_layers(ctx, poles, spts, slns, epsg, pad_m=pad_m)

        ready_lns = slns2
        if len(ready_lns) and "manual_req" in ready_lns.columns:
            try:
                manual_flags = [1 if _coerce_float(value, 0.0) == 1.0 else 0 for value in ready_lns["manual_req"].tolist()]
                ready_lns = ready_lns[[flag == 0 for flag in manual_flags]].copy()
            except Exception:
                pass
        kept_ids = set(ready_lns["pole_id"].astype(str).tolist()) if len(ready_lns) else set()
        if kept_ids:
            poles.loc[poles["pole_id"].astype(str).isin(kept_ids), "sup_req"] = 1

        kept_list = sorted(list(kept_ids))
        if kept_list:
                U._log(ctx, f"Stage8(ULT_TRUTH): stays_kept = {len(kept_list)}; supported pole_id sample = {kept_list[:50]}")
        else:
            U._log(ctx, "Stage8(ULT_TRUTH): stays_kept = 0")

        try:
            by_type = (
                poles.loc[poles["pole_id"].astype(str).isin(kept_ids), "ptype"]
                .astype(str).str.lower().value_counts().to_dict()
            )
        except Exception:
            by_type = {}
        U._log(ctx, f"Stage8(ULT_TRUTH): stays by pole type (kept) = {by_type}")

        try:
            need_ids = set(poles.loc[poles["sup_need"] == 1, "pole_id"].astype(str).tolist())
            missing_kept = sorted(list(need_ids - kept_ids))
            if missing_kept:
                U._log(ctx, f"Stage8(ULT_TRUTH): sup_need=1 but sup_req=0 count = {len(missing_kept)}; sample = {missing_kept[:50]}")
            else:
                U._log(ctx, "Stage8(ULT_TRUTH): all sup_need poles received kept supports (sup_req=1).")
        except Exception:
            pass

        out_pts = os.path.join(ctx["final_dir"], "stays_points.shp")
        out_lns = os.path.join(ctx["final_dir"], "stays_lines.shp")

        spts2 = U._sanitize_fieldnames(spts2)
        slns2 = U._sanitize_fieldnames(slns2)
        poles_out = U._sanitize_fieldnames(poles)

        legacy_removed = 0
        legacy_removed += _remove_shapefile_bundle(ctx, os.path.join(ctx["final_dir"], "supports_points.shp"))
        legacy_removed += _remove_shapefile_bundle(ctx, os.path.join(ctx["final_dir"], "supports_lines.shp"))
        legacy_removed += _remove_shapefile_bundle(ctx, os.path.join(ctx["final_dir"], "supports_pts.shp"))
        legacy_removed += _remove_shapefile_bundle(ctx, os.path.join(ctx["final_dir"], "supports_lns.shp"))
        legacy_removed += _remove_shapefile_bundle(ctx, os.path.join(ctx["final_dir"], "stays_pts.shp"))
        legacy_removed += _remove_shapefile_bundle(ctx, os.path.join(ctx["final_dir"], "stays_lns.shp"))

        U._write_shp(spts2, out_pts)
        U._write_shp(slns2, out_lns)

        U._write_shp(poles_out, poles_path)

        U._log(
            ctx,
            f"Stage8(ULT_TRUTH): stays written: pts={len(spts2)} lns={len(slns2)} "
            f"(filtered_out_pts={vcounts['pts_in']-vcounts['pts_kept']} filtered_out_lns={vcounts['lns_in']-vcounts['lns_kept']})"
        )
        U._log(
            ctx,
            "Stage8(ULT_TRUTH): stay vectors used trunk/feeder-only net rows "
            f"(rows_used={ctx.get('stage8_stay_net_rows_used', 0)} "
            f"service_rows_excluded={ctx.get('stage8_stay_net_rows_excluded_service', 0)} "
            f"net file={os.path.basename(net_path)})"
        )
        adj_label = "FIXED_GEOM" if preserve_fixed_geometry else ("NET_IDS" if used_ids else "FALLBACK_GEOM")
        U._log(ctx, f"Stage8(ULT_TRUTH): adjacency method = {adj_label}; tol_m used (fallback/fixed geom) = {tol_m:.2f}m, extent pad_m = {pad_m:.2f}m")
        U._log(ctx, "Stage8(ULT_TRUTH): wrote stays_points.shp, stays_lines.shp, updated poles_all.shp")

        ctx["stage8_supports_written"] = int(len(slns2))
        ctx["stage8_stays_written"] = int(len(slns2))
        ctx["stage8_supports_ready"] = int(len(ready_lns))
        ctx["stage8_stays_ready"] = int(len(ready_lns))
        ctx["stage8_supports_filtered_lns"] = int(vcounts["lns_in"] - vcounts["lns_kept"])
        ctx["stage8_supports_filtered_pts"] = int(vcounts["pts_in"] - vcounts["pts_kept"])
        ctx["stage8_supports_tol_m"] = float(tol_m)
        ctx["stage8_supports_pad_m"] = float(pad_m)
        ctx["stage8_supports_need_support"] = int(poles_need_support)
        ctx["stage8_supports_blocked_manual"] = int(poles_blocked_manual)
        ctx["stage8_supports_skipped_balanced"] = int(poles_skipped_balanced)
        ctx["stage8_supports_double_anchor_review"] = int(poles_double_anchor_review)
        ctx["stage8_supports_legacy_files_removed"] = int(legacy_removed)
        ctx["stage8_supports_net_used"] = str(os.path.basename(net_path))
        ctx["stage8_supports_adj_method"] = str(adj_label)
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
        print("Stage 8 failed:", out.get("error"))
        return 1
    print("Stage 8 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
