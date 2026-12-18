# =============================
# stage01_setup_and_params.py
# =============================


from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
from typing import Any, Dict, List, Tuple, Union, Optional

import geopandas as gpd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from gridplanner_core import rules as RULES
from gridplanner_core import spec_profile as SPEC


# -----------------------------
# Shared helpers (used by all stages via import)
# -----------------------------

def _now_stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _log(ctx: Dict[str, Any], msg: str) -> None:
    run_dir = ctx.get("run_dir")
    if not run_dir:
        print(msg)
        return
    info_path = os.path.join(run_dir, "info.txt")
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    try:
        with open(info_path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        # Logging should never break planning logic.
        try:
            print(msg)
        except Exception:
            pass


def _fail(ctx: Dict[str, Any], msg: str) -> Dict[str, Any]:
    _log(ctx, "ERROR: " + msg)
    return {**ctx, "status": "FAIL", "error": msg}


def _ok(ctx: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
    """
    Standard success payload for all stages.
    Stages often check out.get("ok") to determine success.
    """
    d = {**ctx, "ok": True, "status": "OK"}
    d.update(extra)
    return d


def resolve_average_pole_spacing_m(
    ctx: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    default: float = 40.0,
) -> float:
    return SPEC.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=default)


def _need_user_input(
    ctx: Dict[str, Any],
    kind: str,
    message: str,
    payload: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    """
    Standard format:
      {
        status: NEED_USER_INPUT,
        need: { kind, message, payload: {...} }
      }
    """
    d = {**ctx}
    d["status"] = "NEED_USER_INPUT"
    d["need"] = {"kind": kind, "message": message, "payload": payload or {}}
    _log(ctx, f"NEED_USER_INPUT: {kind} — {message}")
    return d


def _has_shapefile_sidecars(shp_path: str) -> bool:
    base = os.path.splitext(shp_path)[0]
    required = [base + ".dbf", base + ".shx", base + ".prj"]
    return all(os.path.exists(p) for p in required)


def _reproject_to_epsg(gdf: gpd.GeoDataFrame, epsg: int, ctx: Dict[str, Any], label: str) -> gpd.GeoDataFrame:
    if gdf.crs is None or gdf.crs.to_epsg() != epsg:
        _log(ctx, f"Reprojecting {label} to EPSG:{epsg} (from {gdf.crs})")
        gdf = gdf.to_crs(epsg=epsg)
    return gdf


def _sanitize_fieldnames(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    cols = list(gdf.columns)
    if "geometry" not in cols:
        return gdf
    mapping: Dict[str, str] = {}
    used = set()
    for c in cols:
        if c == "geometry":
            continue
        cc = re.sub(r"[^A-Za-z0-9_]", "_", str(c))
        if len(cc) <= 10 and cc not in used:
            mapping[c] = cc
            used.add(cc)
            continue
        base = (cc[:7] if len(cc) >= 7 else cc.ljust(7, "_"))
        suffix = abs(hash(cc)) % 1000
        nn = f"{base}{suffix:03d}"[:10]
        while nn in used:
            suffix = (suffix + 1) % 1000
            nn = f"{base}{suffix:03d}"[:10]
        mapping[c] = nn
        used.add(nn)
    return gdf.rename(columns=mapping)


def _shapefile_safe_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, BaseGeometry):
        return value.wkt
    if hasattr(value, "item"):
        try:
            return _shapefile_safe_value(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        if not seq:
            return ""
        if len(seq) == 1:
            return _shapefile_safe_value(seq[0])
        return json.dumps([_shapefile_safe_value(v) for v in seq], ensure_ascii=False)
    if isinstance(value, dict):
        try:
            return json.dumps({str(k): _shapefile_safe_value(v) for k, v in value.items()}, ensure_ascii=False, sort_keys=True)
        except Exception:
            return str(value)
    return value


def _sanitize_fieldvalues_for_shapefile(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gdf
    out = gdf.copy()
    geom_col = getattr(out, "geometry", None)
    geom_name = getattr(geom_col, "name", "geometry")
    for col in list(out.columns):
        if col == geom_name:
            continue
        series = out[col]
        if str(getattr(series, "dtype", "")).lower() != "object":
            continue
        out[col] = [_shapefile_safe_value(value) for value in series.tolist()]
    return out


def _write_shp(gdf: gpd.GeoDataFrame, path: str) -> None:
    _ensure_dir(os.path.dirname(path))
    gdf = _sanitize_fieldvalues_for_shapefile(gdf)
    gdf = _sanitize_fieldnames(gdf)
    gdf.to_file(path, driver="ESRI Shapefile")


def _read_shp(path: str) -> gpd.GeoDataFrame:
    return gpd.read_file(path)


# -----------------------------
# Plan-mode normalization
# -----------------------------

def _normalize_plan_mode(v: Any) -> str:
    s = str(v or "CROW_FLIES").strip().upper()
    if s in ("RESPECT_ROADS", "RESPECT_INFRA"):
        return "RESPECT_ROADS"
    return "CROW_FLIES"


# -----------------------------
# Exclusion strictness (UI exact options) + normalization
# -----------------------------

_EXCLUSION_STRICTNESS_A = "Poles cannot be placed and lines cannot cross overhead"
_EXCLUSION_STRICTNESS_B = "Poles cannot be placed within, but lines may cross overhead"
_EXCLUSION_STRICTNESS_CHOICES = (_EXCLUSION_STRICTNESS_A, _EXCLUSION_STRICTNESS_B)


def _strictness_string_to_rule(s: str) -> str:
    """
    Converts exact UI strictness strings to internal codes.
    """
    if s == _EXCLUSION_STRICTNESS_A:
        return "NO_POLES_NO_CROSS"
    if s == _EXCLUSION_STRICTNESS_B:
        return "NO_POLES_ALLOW_CROSS"
    return ""


def _rule_to_strictness_string(rule: str) -> str:
    """
    Converts internal code to the exact UI strictness strings (for writing parameters.txt / snapshot).
    """
    r = str(rule or "").strip().upper()
    if r == "NO_POLES_ALLOW_CROSS":
        return _EXCLUSION_STRICTNESS_B
    return _EXCLUSION_STRICTNESS_A


# -----------------------------
# CRS helpers (compatibility for later stages)
# -----------------------------

def _crs_is_projected_m(crs) -> bool:
    """
    True if CRS is projected and uses metres as linear units.
    """
    if crs is None:
        return False
    try:
        from pyproj import CRS  # type: ignore
        c = CRS.from_user_input(crs)
        if not c.is_projected:
            return False

        # Try common properties
        try:
            lu = getattr(c, "linear_units", None)
            if isinstance(lu, str) and lu.lower() in ("metre", "meter", "metres", "meters", "m"):
                return True
        except Exception:
            pass

        # Axis units fallback
        try:
            if c.axis_info and len(c.axis_info) >= 1:
                u = (c.axis_info[0].unit_name or "").lower()
                if u in ("metre", "meter", "metres", "meters", "m"):
                    return True
        except Exception:
            pass

        # If it's projected and we can't determine otherwise, be conservative.
        return False
    except Exception:
        return False


# -----------------------------
# UTM helpers (compatibility for Stage 13)
# -----------------------------

def _is_utm_epsg(epsg: int | None) -> bool:
    if epsg is None:
        return False
    try:
        e = int(epsg)
    except Exception:
        return False
    return (32601 <= e <= 32660) or (32701 <= e <= 32760)


def _parse_utm_code(code: str) -> Tuple[int, str]:
    """
    Parses '35N' / '35S' (optionally with spaces, 'UTM 35N', 'zone 35N').
    Returns (zone, hemi) where hemi in {'N','S'}.
    Raises ValueError if invalid.
    """
    if not code:
        raise ValueError("Empty UTM zone code")
    s = str(code).strip().upper()
    s = s.replace("UTM", "").replace("ZONE", "").replace(" ", "")
    m = re.match(r"^(\d{1,2})([NS])$", s)
    if not m:
        raise ValueError(f"Invalid UTM zone code '{code}'. Expected like 35N or 35S.")
    zone = int(m.group(1))
    hemi = m.group(2)
    if zone < 1 or zone > 60:
        raise ValueError(f"UTM zone must be 1..60. Got {zone}.")
    return zone, hemi


def _utm_code_to_epsg(code: str) -> int:
    """
    Converts '35N'/'35S' to EPSG 32635 / 32735.
    Also accepts numeric strings like '32736' or 'EPSG:32736'.
    """
    if code is None:
        raise ValueError("UTM zone code is required")
    s = str(code).strip().upper()
    if s.startswith("EPSG:"):
        s = s.split(":", 1)[1].strip()
    # numeric EPSG direct
    if re.fullmatch(r"\d{4,6}", s):
        epsg = int(s)
        if epsg <= 0:
            raise ValueError("Invalid EPSG code")
        return epsg

    zone, hemi = _parse_utm_code(s)
    return (32600 + zone) if hemi == "N" else (32700 + zone)


# Backwards/alternate naming (in case Stage 13 expects these)
_utm_zone_to_epsg = _utm_code_to_epsg
_utm_zone_code_to_epsg = _utm_code_to_epsg


def _utm_prompt_message() -> str:
    return (
        "Input data is not in UTM. This program requires UTM (metres) to accurately calculate pole placements "
        "and distance-based rules (pole spacing, buffers, feeder thresholds).\n"
        "Please enter the UTM zone code for your project area (example: '35N' or '35S').\n"
        "You can obtain this easily by googling: 'UTM zone for <your location>'.\n"
        "If you enter the wrong UTM zone/hemisphere, your outputs may be misaligned and you may need to reproject manually later."
    )


def _try_read_crs_meta(shp_path: str):
    if not shp_path or not os.path.exists(shp_path):
        return None
    try:
        try:
            gdf = gpd.read_file(shp_path, rows=0)
        except TypeError:
            gdf = gpd.read_file(shp_path)
        return gdf.crs
    except Exception:
        return None


def _layer_input_epsg(shp_path: str) -> int | None:
    if not shp_path:
        return None
    crs_obj = _try_read_crs_meta(shp_path)
    if crs_obj is None:
        return None
    try:
        return crs_obj.to_epsg()
    except Exception:
        return None


# -----------------------------
# Spatial helpers used by other stages (safe wrappers)
# -----------------------------
# NOTE: These names are used by other stages. Keep them stable.

def _as_point(g: BaseGeometry) -> Point:
    if g is None or getattr(g, "is_empty", True):
        return Point(float("nan"), float("nan"))
    if isinstance(g, Point):
        return g
    rp = g.representative_point()
    return Point(float(rp.x), float(rp.y))


def _is_finite_point(p: Point) -> bool:
    try:
        import math
        return (
            p is not None
            and (not p.is_empty)
            and math.isfinite(float(p.x))
            and math.isfinite(float(p.y))
        )
    except Exception:
        return False


def _build_spatial_index(obj):
    """
    Build a nearest-search index.

    Supported inputs:
      - GeoPandas GeoDataFrame: returns ("gdf_sindex", sindex)
      - list[Point] or list[shapely geometries]: returns ("strtree", tree, id_to_orig, valid_geoms)
    Returns None if cannot build.
    """
    if obj is None:
        return None

    # GeoDataFrame path (original behavior)
    if isinstance(obj, gpd.GeoDataFrame):
        if getattr(obj, "empty", True):
            return None
        try:
            return ("gdf_sindex", obj.sindex)
        except Exception:
            return None

    # List-of-geoms path (new)
    if isinstance(obj, list):
        pts: List[Point] = []
        orig_idx: List[int] = []
        for i, g in enumerate(obj):
            try:
                p = _as_point(g) if not isinstance(g, Point) else g
            except Exception:
                continue
            if _is_finite_point(p):
                pts.append(p)
                orig_idx.append(i)

        if not pts:
            return None

        try:
            from shapely.strtree import STRtree  # Shapely 2
            tree = STRtree(pts)
            id_to_orig = {id(g): oi for g, oi in zip(pts, orig_idx)}
            return ("strtree", tree, id_to_orig, pts)
        except Exception:
            return None

    return None


def _nearest_index(sindex, geom) -> Optional[int]:
    """
    Returns the nearest geometry index from a GeoPandas sindex, or None.

    NOTE: This is kept for backward compatibility when callers still use the
    original GeoPandas sindex directly (not the new idx_pack format).
    """
    if sindex is None or geom is None:
        return None
    try:
        res = list(sindex.nearest(geom.bounds, 1))
        if not res:
            return None
        if isinstance(res[0], (list, tuple)):
            return int(res[0][0])
        return int(res[0])
    except Exception:
        try:
            res = list(sindex.nearest(geom, 1))
            if not res:
                return None
            if isinstance(res[0], (list, tuple)):
                return int(res[0][0])
            return int(res[0])
        except Exception:
            return None


def _nearest_geom(query_pt: Point, idx_pack, points: List[Point]) -> Tuple[int, float]:
    """
    Compatibility helper expected by some stages:
      returns (nearest_index_in_points, distance) or (-1, inf)

    idx_pack may be:
      - None (falls back to brute force)
      - ("gdf_sindex", sindex)  [not used with points list normally, but supported loosely]
      - ("strtree", tree, id_to_orig, valid_geoms)
    """
    import math

    if not _is_finite_point(query_pt) or not points:
        return -1, float("inf")

    if idx_pack is not None and isinstance(idx_pack, tuple) and len(idx_pack) >= 2:
        kind = idx_pack[0]

        # STRtree for list-of-points
        if kind == "strtree":
            try:
                _kind, tree, id_to_orig, _valid = idx_pack  # type: ignore[misc]
                ng = tree.nearest(query_pt)
                oi = id_to_orig.get(id(ng))
                if oi is None:
                    return -1, float("inf")
                try:
                    d = float(query_pt.distance(points[int(oi)]))
                except Exception:
                    d = float("inf")
                return int(oi), float(d)
            except Exception:
                pass

        # If someone passed ("gdf_sindex", sindex), attempt nearest via bounds
        if kind == "gdf_sindex":
            try:
                _kind, sidx = idx_pack  # type: ignore[misc]
                ni = _nearest_index(sidx, query_pt)
                if ni is None:
                    return -1, float("inf")
                try:
                    d = float(query_pt.distance(points[int(ni)]))
                except Exception:
                    d = float("inf")
                return int(ni), float(d)
            except Exception:
                pass

    # Brute-force fallback
    best_i = -1
    best_d = float("inf")
    for i, p in enumerate(points):
        if not _is_finite_point(p):
            continue
        try:
            d = float(query_pt.distance(p))
        except Exception:
            d = float("inf")
        if d < best_d:
            best_d = d
            best_i = i
            if best_d <= 0:
                break

    if best_i < 0 or not math.isfinite(best_d):
        return -1, float("inf")
    return int(best_i), float(best_d)


# -----------------------------
# Spatial helpers used by other stages
# -----------------------------

def _stable_sort_points(obj: Union[List[Point], gpd.GeoDataFrame]) -> Union[List[Point], gpd.GeoDataFrame]:
    """
    Deterministic ordering helper used across stages.
    """
    if obj is None:
        return obj

    if isinstance(obj, list):
        pts = [p for p in (obj or []) if p is not None and (not p.is_empty)]
        return sorted(pts, key=lambda p: (float(p.x), float(p.y)))

    if isinstance(obj, gpd.GeoDataFrame):
        gdf = obj
        if getattr(gdf, "empty", True):
            return gdf
        df = gdf.copy()

        xs: List[float] = []
        ys: List[float] = []
        for geom in df.geometry:
            try:
                if geom is None or geom.is_empty:
                    xs.append(float("inf"))
                    ys.append(float("inf"))
                    continue
                gt = str(getattr(geom, "geom_type", "")).lower()
                if gt == "point":
                    xs.append(float(geom.x))
                    ys.append(float(geom.y))
                else:
                    rp = geom.representative_point()
                    xs.append(float(rp.x))
                    ys.append(float(rp.y))
            except Exception:
                xs.append(float("inf"))
                ys.append(float("inf"))

        df["__sx"] = xs
        df["__sy"] = ys

        sort_cols: List[str] = []
        if "cust_id" in df.columns:
            df["cust_id"] = df["cust_id"].astype(str)
            sort_cols.append("cust_id")
        elif "id" in df.columns:
            df["id"] = df["id"].astype(str)
            sort_cols.append("id")

        sort_cols += ["__sy", "__sx"]
        df = df.sort_values(by=sort_cols, kind="mergesort").drop(columns=["__sx", "__sy"]).reset_index(drop=True)
        return gpd.GeoDataFrame(df, geometry="geometry", crs=getattr(gdf, "crs", None))

    raise TypeError(f"_stable_sort_points: unsupported type: {type(obj)}")


# -----------------------------
# Customer polygon -> point (centroid) auto-conversion
# -----------------------------

def _ensure_customers_points_by_centroid(
    customers: gpd.GeoDataFrame,
    ctx: Dict[str, Any],
    label: str = "customers"
) -> gpd.GeoDataFrame:
    if customers is None or customers.empty:
        return customers

    gtypes = set(customers.geometry.geom_type.dropna().unique())

    if gtypes.issubset({"Point"}):
        return customers

    if gtypes.issubset({"Point", "MultiPoint"}):
        msg = "Customer data submitted as multipoint, converting each feature to one representative point and copying over attribute table"
        print(msg)
        _log(ctx, msg)
        out = customers.copy()
        geom_types = out.geometry.geom_type
        multipoint_mask = geom_types == "MultiPoint"
        if bool(multipoint_mask.any()):
            out.loc[multipoint_mask, "geometry"] = out.loc[multipoint_mask, "geometry"].representative_point()
        return gpd.GeoDataFrame(out, geometry="geometry", crs=customers.crs)

    if gtypes.issubset({"Polygon", "MultiPolygon"}):
        msg = "Customer data submitted as polygon, converting to point data and copying over attribute table"
        print(msg)
        _log(ctx, msg)
        out = customers.copy()
        out["geometry"] = out.geometry.centroid
        return gpd.GeoDataFrame(out, geometry="geometry", crs=customers.crs)

    raise TypeError(f"{label} must be Point or Polygon (convertible to Point). Got geometry types: {sorted(gtypes)}")


def _iter_polygon_parts(geom: BaseGeometry | None) -> List[BaseGeometry]:
    if geom is None or getattr(geom, "is_empty", True):
        return []
    gt = str(getattr(geom, "geom_type", "") or "").lower()
    if gt == "polygon":
        return [geom]
    if gt == "multipolygon":
        try:
            return [g for g in list(geom.geoms) if g is not None and (not g.is_empty)]
        except Exception:
            return []
    return []


def _load_customer_polygon_footprints(
    ctx: Dict[str, Any],
    epsg: int,
) -> Tuple[List[BaseGeometry], str]:
    candidates = [
        str(ctx.get("cust_shp_original") or "").strip(),
        str(ctx.get("customer_polygon_source_shp") or "").strip(),
        str(ctx.get("customer_polygons_shp") or "").strip(),
        str(ctx.get("cust_shp") or "").strip(),
    ]
    seen: set[str] = set()
    for raw_path in candidates:
        if not raw_path:
            continue
        path = os.path.abspath(os.path.expanduser(raw_path))
        if path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        try:
            gdf = gpd.read_file(path)
        except Exception:
            continue
        if gdf is None or gdf.empty:
            continue
        try:
            if gdf.crs is None or gdf.crs.to_epsg() != int(epsg):
                gdf = _reproject_to_epsg(gdf, int(epsg), ctx, "customer_footprints")
        except Exception:
            continue
        parts: List[BaseGeometry] = []
        for geom in gdf.geometry.tolist():
            parts.extend(_iter_polygon_parts(geom))
        if parts:
            return parts, path
    return [], ""


def _load_customer_pole_exclusion_zones(
    ctx: Dict[str, Any],
    epsg: int,
    *,
    point_clearance_m: float,
) -> Tuple[List[BaseGeometry], str, int, int]:
    candidates = [
        str(ctx.get("cust_shp_original") or "").strip(),
        str(ctx.get("customer_polygon_source_shp") or "").strip(),
        str(ctx.get("customer_polygons_shp") or "").strip(),
        str(ctx.get("cust_shp") or "").strip(),
    ]
    seen: set[str] = set()
    point_clearance_m = max(0.0, float(point_clearance_m or 0.0))
    for raw_path in candidates:
        if not raw_path:
            continue
        path = os.path.abspath(os.path.expanduser(raw_path))
        if path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        try:
            gdf = gpd.read_file(path)
        except Exception:
            continue
        if gdf is None or gdf.empty:
            continue
        try:
            if gdf.crs is None or gdf.crs.to_epsg() != int(epsg):
                gdf = _reproject_to_epsg(gdf, int(epsg), ctx, "customer_pole_clearance")
        except Exception:
            continue

        zones: List[BaseGeometry] = []
        polygon_count = 0
        point_count = 0
        for geom in gdf.geometry.tolist():
            parts = _iter_polygon_parts(geom)
            if parts:
                zones.extend(parts)
                polygon_count += len(parts)
                continue

            pt = _as_point(geom)
            if _is_finite_point(pt) and point_clearance_m > 0.0:
                try:
                    zone = pt.buffer(point_clearance_m)
                    if zone is not None and not zone.is_empty:
                        zones.append(zone)
                        point_count += 1
                except Exception:
                    continue
        if zones:
            return zones, path, polygon_count, point_count
    return [], "", 0, 0


def _nudge_point_outside_polygon(pt: Point, geom: BaseGeometry, eps: float = 0.05) -> Point:
    try:
        boundary = geom.boundary
        bp = nearest_points(pt, boundary)[1]
        ref = geom.representative_point()
        dx = float(bp.x - ref.x)
        dy = float(bp.y - ref.y)
        n = float((dx * dx + dy * dy) ** 0.5)
        if n <= 1e-12:
            c = geom.centroid
            dx = float(bp.x - c.x)
            dy = float(bp.y - c.y)
            n = float((dx * dx + dy * dy) ** 0.5)
        if n <= 1e-12:
            dx = float(bp.x - pt.x)
            dy = float(bp.y - pt.y)
            n = float((dx * dx + dy * dy) ** 0.5)
        if n <= 1e-12:
            dx = 1.0
            dy = 0.0
            n = 1.0
        for mult in (1.0, 5.0, 20.0, 100.0):
            cand = Point(float(bp.x + eps * mult * (dx / n)), float(bp.y + eps * mult * (dy / n)))
            if not bool(geom.intersects(cand)):
                return cand
        return Point(float(bp.x + eps * (dx / n)), float(bp.y + eps * (dy / n)))
    except Exception:
        return pt


def enforce_poles_outside_customer_polygons(
    poles: gpd.GeoDataFrame,
    ctx: Dict[str, Any],
    epsg: int,
    *,
    eps: float = 0.05,
    point_clearance_m: float | None = None,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    report: Dict[str, Any] = {
        "moved_count": 0,
        "moved_pole_ids": [],
        "source_path": "",
        "active": 0,
        "polygon_count": 0,
        "point_count": 0,
        "point_clearance_m": 0.0,
    }
    if poles is None or poles.empty:
        return poles, report
    params = ctx.get("parameters", {}) if isinstance(ctx.get("parameters", {}), dict) else {}
    if point_clearance_m is None:
        try:
            point_clearance_m = float(
                params.get(
                    "customer_point_pole_clearance_m",
                    ctx.get("customer_point_pole_clearance_m", 2.0),
                )
                or 2.0
            )
        except Exception:
            point_clearance_m = 2.0
    point_clearance_m = max(0.0, float(point_clearance_m or 0.0))
    report["point_clearance_m"] = float(point_clearance_m)

    geoms, source_path, polygon_count, point_count = _load_customer_pole_exclusion_zones(
        ctx,
        int(epsg),
        point_clearance_m=float(point_clearance_m),
    )
    if not geoms:
        return poles, report
    report["source_path"] = source_path
    report["active"] = 1
    report["polygon_count"] = int(polygon_count)
    report["point_count"] = int(point_count)

    idx_pack = None
    try:
        idx_pack = gpd.GeoSeries(geoms, crs=poles.crs).sindex
        _ = idx_pack.size
    except Exception:
        idx_pack = None

    pole_ids = poles["pole_id"].astype(str).tolist() if "pole_id" in poles.columns else [f"P{i+1}" for i in range(len(poles))]
    moved_ids: List[str] = []
    new_geoms: List[Any] = []
    fixed_flags: List[int] = []

    for pid, geom in zip(pole_ids, poles.geometry.tolist()):
        pt = geom if isinstance(geom, Point) else None
        if pt is None or getattr(pt, "is_empty", True):
            new_geoms.append(geom)
            fixed_flags.append(0)
            continue
        cand_idx: List[int]
        if idx_pack is not None:
            try:
                cand_idx = list(idx_pack.intersection(pt.bounds))
            except Exception:
                cand_idx = list(range(len(geoms)))
        else:
            cand_idx = list(range(len(geoms)))
        cur_pt = Point(float(pt.x), float(pt.y))
        fixed_here = 0
        for _attempt in range(8):
            hit_geom = None
            if idx_pack is not None:
                try:
                    cand_idx = list(idx_pack.intersection(cur_pt.bounds))
                except Exception:
                    cand_idx = list(range(len(geoms)))
            else:
                cand_idx = list(range(len(geoms)))
            for i in cand_idx:
                try:
                    gg = geoms[int(i)]
                except Exception:
                    continue
                try:
                    if bool(gg.intersects(cur_pt)):
                        hit_geom = gg
                        break
                except Exception:
                    continue
            if hit_geom is None:
                break
            cur_pt = _nudge_point_outside_polygon(cur_pt, hit_geom, eps=max(0.001, float(eps)))
            fixed_here = 1

        if not fixed_here:
            new_geoms.append(geom)
            fixed_flags.append(0)
            continue
        new_geoms.append(cur_pt)
        fixed_flags.append(1)
        moved_ids.append(str(pid))

    if not moved_ids:
        return poles, report

    poles2 = poles.copy()
    poles2.set_geometry(new_geoms, inplace=True)
    poles2["custpolyfx"] = fixed_flags
    report["moved_count"] = int(len(moved_ids))
    report["moved_pole_ids"] = moved_ids
    return poles2, report


# -----------------------------
# Power source point -> polygon (1m buffer) auto-conversion
# -----------------------------

def _ensure_power_source_polygon_by_buffer_1m(
    src: gpd.GeoDataFrame,
    ctx: Dict[str, Any],
    label: str = "power_source"
) -> gpd.GeoDataFrame:
    """
    Ensures the power source layer is Polygon/MultiPolygon.

    If the user supplied Point/MultiPoint, convert it to polygon by buffering 1.0 (metres),
    copying over the attribute table.
    """
    if src is None or src.empty:
        return src

    gtypes = set(src.geometry.geom_type.dropna().unique())

    # Already polygonal -> OK
    if gtypes.issubset({"Polygon", "MultiPolygon"}):
        return src

    # Point input -> buffer to polygon
    if gtypes.issubset({"Point", "MultiPoint"}):
        msg = "Power source submitted as point, converting to polygon by buffering 1 metre and copying over attribute table"
        print(msg)
        _log(ctx, msg)

        out = src.copy()
        out["geometry"] = out.geometry.buffer(1.0)
        return gpd.GeoDataFrame(out, geometry="geometry", crs=src.crs)

    raise TypeError(
        f"{label} must be Polygon/MultiPolygon (or Point/MultiPoint convertible via buffer). "
        f"Got geometry types: {sorted(gtypes)}"
    )


# -----------------------------
# UTM enforcement helpers
# -----------------------------

def _required_layers_for_utm(ctx: Dict[str, Any]) -> List[Tuple[str, str]]:
    plan_mode = _normalize_plan_mode(ctx.get("plan_mode") or (ctx.get("parameters", {}) or {}).get("plan_mode"))
    out: List[Tuple[str, str]] = []
    if ctx.get("cust_shp"):
        out.append(("customers", ctx.get("cust_shp")))
    if ctx.get("src_shp"):
        out.append(("source", ctx.get("src_shp")))
    if plan_mode == "RESPECT_ROADS" and ctx.get("roads_shp"):
        out.append(("roads", ctx.get("roads_shp")))

    # USER TRUNK: include trunk layer in metres gate when enabled
    if int(ctx.get("user_trunk_enabled") or 0) == 1 and ctx.get("user_trunk_path"):
        out.append(("trunk_line", ctx.get("user_trunk_path")))

    # EXCLUSION ZONES: include polygon layer in metres gate when present
    if ctx.get("exclusion_shp"):
        out.append(("exclusion_zones", ctx.get("exclusion_shp")))

    return out


def _non_utm_required_layers(ctx: Dict[str, Any]) -> List[Tuple[str, int | None]]:
    bad: List[Tuple[str, int | None]] = []
    for label, shp in _required_layers_for_utm(ctx):
        epsg = _layer_input_epsg(shp)
        if not _is_utm_epsg(epsg):
            bad.append((label, epsg))
    return bad


def _non_projected_m_required_layers(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    FIX A helper:
    Returns required layers whose CRS is missing OR not projected metres-based.
    This is stricter/safer than checking for UTM EPSG codes.
    """
    out: List[Dict[str, Any]] = []
    for label, shp in _required_layers_for_utm(ctx):
        crs_obj = _try_read_crs_meta(shp)
        epsg = None
        try:
            epsg = crs_obj.to_epsg() if crs_obj is not None else None
        except Exception:
            epsg = None

        ok_m = _crs_is_projected_m(crs_obj)
        if not ok_m:
            out.append(
                {
                    "layer": label,
                    "path": shp,
                    "epsg_detected": epsg,
                    "crs": str(crs_obj) if crs_obj is not None else None,
                }
            )
    return out


# -----------------------------
# Parameters schema handling
# -----------------------------

def get_parameter_schema() -> Dict[str, Dict[str, Any]]:
    return SPEC.get_parameter_schema()
    return {
        "max_svc_m": {"type": "float", "min": 0.0001, "max": None, "default": 30.0, "help": "Max service cable length constraint (m) (Stage 9)."},
        "cov_rad_m": {"type": "float", "min": 0.0001, "max": None, "default": 30.0, "help": "Coverage/service radius used for Stage 2 customer buffers (m)."},
        "svc_allow_m": {"type": "float", "min": 0.0, "max": None, "default": 5.0, "help": "Service allowance added to measured service length (m)."},
        "average_pole_spacing_m": {"type": "float", "min": 0.0001, "max": None, "default": 40.0, "help": "Target average distance between generated poles (m)."},
        "sup_dist_m": {"type": "float", "min": 0.0001, "max": None, "default": 8.0, "help": "Support (anchor) distance from pole (m)."},
        "bend_cnt_d": {"type": "float", "min": 0.0, "max": 180.0, "default": 120.0, "help": "Count bends where angle < this (deg)."},
        "anch_cnt_d": {"type": "float", "min": 0.0, "max": 180.0, "default": 150.0, "help": "Anchor-relevant bend count threshold (deg)."},
        "pole_bend_d": {"type": "float", "min": 0.0, "max": 180.0, "default": 175.0, "help": "Pole required at vertex if angle < this (deg)."},
        "dense_min_c": {"type": "int", "min": 1, "max": None, "default": 5, "help": "Min customers in service area to be 'dense'."},
        "cov_tgt_p": {"type": "float", "min": 0.0, "max": 100.0, "default": 90.0, "help": "Coverage target percent."},
        "max_iter": {"type": "int", "min": 1, "max": None, "default": 6, "help": "Max QA iterations."},
        "min_gain": {"type": "float", "min": 0.0001, "max": 100.0, "default": 1.0, "help": "Min coverage gain per iter to continue (%)."},
        "remote_m": {"type": "float", "min": 0.0001, "max": None, "default": 250.0, "help": "Remote if extension length > this (m)."},
        "remote_n": {"type": "int", "min": 0, "max": None, "default": 6, "help": "Remote if additional poles > this."},
        "sys_v": {"type": "float", "min": 0.0001, "max": None, "default": 230.0, "help": "System voltage (V)."},
        "r_ohm_m": {"type": "float", "min": 0.0000001, "max": None, "default": 0.00082, "help": "Conductor resistance (ohm per metre)."},
        "pf": {"type": "float", "min": 0.0001, "max": 1.0, "default": 0.9, "help": "Power factor (0-1]."},
        "def_load": {"type": "float", "min": 0.0001, "max": None, "default": 1500.0, "help": "Default customer load (W) if none supplied."},
        "crs_epsg": {"type": "int", "min": 1, "max": None, "default": 32736, "help": "Target EPSG (metres)."},
        "out_fmt": {"type": "str", "min": None, "max": None, "default": "shp", "help": "Output format (fixed to shp)."},
        "plan_mode": {"type": "str", "min": None, "max": None, "default": "CROW_FLIES", "help": "CROW_FLIES or RESPECT_ROADS (legacy RESPECT_INFRA accepted)."},
        "road_corr_m": {"type": "float", "min": 0.0, "max": None, "default": 0.0, "help": "Road corridor distance (m) if RESPECT_ROADS."},
        "road_snap_m": {"type": "float", "min": 0.0, "max": None, "default": 3.0, "help": "Snap road endpoints within this distance (m)."},
        "road_dev_m": {"type": "float", "min": 0.0, "max": None, "default": 10.0, "help": "Allowed deviation beyond road corridor before flagging (m)."},
        "pme_n": {"type": "int", "min": 1, "max": None, "default": 4, "help": "PME frequency (every N poles along paths)."},
        "dir_mrg_d": {"type": "float", "min": 0.0, "max": 180.0, "default": 10.0, "help": "Direction clustering merge tolerance (deg)."},
        "toff_tol_d": {"type": "float", "min": 0.0, "max": 90.0, "default": 15.0, "help": "T-off near-straight tolerance (deg)."},
        "four_tol_d": {"type": "float", "min": 0.0, "max": 45.0, "default": 15.0, "help": "Four-way near-cross tolerance (deg)."},
        "tri_bal_d": {"type": "float", "min": 0.0, "max": 60.0, "default": 10.0, "help": "Tri-way balance tolerance around 120 deg (deg)."},
        "road_off_m": {"type": "float", "min": 0.0, "max": None, "default": 0.5, "help": "Offset of routed lines from road centerline (m) to avoid on-road placement."},

        # -----------------------------
        # Stage 6 – feeder generation controls
        # -----------------------------
        "min_cust_per_service_node": {
            "type": "int",
            "min": 1,
            "max": None,
            "default": 2,
            "help": "Minimum number of customer buffers a service node must cover to be placed."
        },
        "max_feeders_per_trunk_pole": {
            "type": "int",
            "min": 1,
            "max": 8,
            "default": 4,
            "help": "Maximum number of feeder lines allowed to originate from a single trunk pole."
        },
        "min_customers_per_tap": {
            "type": "int",
            "min": 1,
            "max": None,
            "default": 8,
            "help": "Minimum customer demand needed before opening a new trunk tap for feeder generation."
        },
        "max_taps_per_root": {
            "type": "int",
            "min": 1,
            "max": None,
            "default": 10,
            "help": "Hard cap on number of trunk tap-off poles feeder generation can open per source root."
        },
        "feeder_outward_tolerance_m": {
            "type": "float",
            "min": 0.0,
            "max": None,
            "default": 2.5,
            "help": "Allowed inward movement (m) when building outward feeder paths (prevents zig-zag rejection)."
        },
        "feeder_angle_penalty_weight": {
            "type": "float",
            "min": 0.0,
            "max": None,
            "default": 15.0,
            "help": "Penalty weight applied to sharp angle changes when selecting next feeder segment."
        },
        "feeder_max_edge_m": {
            "type": "float",
            "min": 0.0,
            "max": None,
            "default": 60.0,
            "help": "Maximum allowed feeder edge length (m). If unset, Stage 6 may derive from max_svc_m."
        },
        "rpcst_prize_per_customer": {
            "type": "float",
            "min": 0.0,
            "max": None,
            "default": 105.0,
            "help": "RPCST-C reward weight per covered customer. Higher values push Stage 6 to extend feeders to serve more customers."
        },
        "rpcst_service_cost_per_m": {
            "type": "float",
            "min": 0.0,
            "max": None,
            "default": 1.0,
            "help": "RPCST-C service-drop penalty per meter when scoring feeder branch additions."
        },
        "rpcst_tap_connection_cost": {
            "type": "float",
            "min": 0.0,
            "max": None,
            "default": 8.75,
            "help": "RPCST-C fixed penalty for opening/using a service tap node in branch scoring."
        },
        "rpcst_routing_mode": {
            "type": "str",
            "min": None,
            "max": None,
            "default": "hybrid",
            "help": "RPCST-C routing mode: road_only or hybrid (free maps to hybrid in this version)."
        },
        "coverage_mode": {
            "type": "str",
            "min": None,
            "max": None,
            "default": "prize",
            "help": "RPCST-C objective mode: prize or target."
        },
        "minimum_coverage_target": {
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "default": 0.0,
            "help": "Coverage target ratio (0..1) used when coverage_mode=target."
        },
        "geometry_tolerance_m": {
            "type": "float",
            "min": 0.01,
            "max": None,
            "default": 0.05,
            "help": "RPCST-C geometric tolerance (m)."
        },
        "candidate_spacing_m": {
            "type": "float",
            "min": 1.0,
            "max": None,
            "default": 20.0,
            "help": "RPCST-C candidate node spacing along roads (m)."
        },
        "offroad_k": {
            "type": "int",
            "min": 1,
            "max": None,
            "default": 3,
            "help": "RPCST-C number of nearest graph nodes used for each hybrid off-road connector."
        },
        "offroad_cost_multiplier": {
            "type": "float",
            "min": 1.0,
            "max": None,
            "default": 2.5,
            "help": "RPCST-C cost multiplier for hybrid off-road connector edges."
        },
        "radial_only": {
            "type": "int",
            "min": 0,
            "max": 1,
            "default": 1,
            "help": "RPCST-C radial constraint: 1 enforces radial tree topology."
        },
        "electrical_precheck_enabled": {
            "type": "int",
            "min": 0,
            "max": 1,
            "default": 1,
            "help": "Enable RPCST-C electrical proxy penalty during branch scoring."
        },
        "min_line_snap_dist": {
            "type": "float",
            "min": 0.0,
            "max": None,
            "default": 0.0,
            "help": "Minimum feeder-to-feeder proximity for post-generation snapping/merging (m). 0 disables."
        },

        # -----------------------------
        # POINT (3) — exclusion strictness (EXACT UI choices)
        # -----------------------------
        "exclusion_strictness": {
            "type": "str",
            "min": None,
            "max": None,
            "default": _EXCLUSION_STRICTNESS_A,
            "help": (
                "Exclusion strictness. EXACT options:\n"
                f"A) {_EXCLUSION_STRICTNESS_A}\n"
                f"B) {_EXCLUSION_STRICTNESS_B}"
            ),
        },
    }


_PARAM_ALIASES: Dict[str, str] = {
    "road_corr": "road_corr_m",
    "road_corridor_m": "road_corr_m",
    "svc_rad_m": "cov_rad_m",
    "service_rad_m": "cov_rad_m",
    "coverage_rad_m": "cov_rad_m",

    # tolerate legacy naming
    "exclusion_rule": "exclusion_strictness",
    "exclusion_rules": "exclusion_strictness",
    "exclusion_strict": "exclusion_strictness",

    # feeder snap distance legacy/UI naming
    "Min_line_snap_dist": "min_line_snap_dist",
}
_PARAM_ALIASES = SPEC.PARAMETER_ALIASES


def _parse_value(raw: str, spec: Dict[str, Any]) -> Any:
    t = spec["type"]
    if t == "float":
        return float(raw)
    if t == "int":
        return int(float(raw))
    if t == "bool":
        return RULES.parse_bool(raw)
    if t == "csv_str":
        return RULES.parse_csv_strings(raw)
    if t == "json":
        return RULES.parse_json_value(raw)
    if t == "str":
        return str(raw)
    raise ValueError(f"Unknown type {t}")


def _validate_value(name: str, val: Any, spec: Dict[str, Any]) -> Any:
    t = spec["type"]
    if t == "float":
        v = float(val)
        if spec.get("min") is not None and v < spec["min"]:
            raise ValueError(f"{name} must be >= {spec['min']}")
        if spec.get("max") is not None and v > spec["max"]:
            raise ValueError(f"{name} must be <= {spec['max']}")
        return v
    if t == "int":
        v = int(val)
        if spec.get("min") is not None and v < spec["min"]:
            raise ValueError(f"{name} must be >= {spec['min']}")
        if spec.get("max") is not None and v > spec["max"]:
            raise ValueError(f"{name} must be <= {spec['max']}")
        return v
    if t == "bool":
        return RULES.parse_bool(val)
    if t == "csv_str":
        vals = RULES.parse_csv_strings(val)
        if spec.get("choices"):
            allowed = {str(x).strip().lower() for x in spec["choices"]}
            bad = [v for v in vals if v.lower() not in allowed]
            if bad:
                raise ValueError(f"{name} has unsupported values: {', '.join(bad)}")
        return vals
    if t == "json":
        vv = RULES.parse_json_value(val)
        if not isinstance(vv, (dict, list)):
            raise ValueError(f"{name} must be a JSON object or array")
        return vv
    if t == "str":
        # plan_mode special handling (existing behavior)
        v = str(val).strip().upper() if name in ("plan_mode", "remote_rule_join") else str(val).strip()
        if name == "plan_mode":
            v2 = _normalize_plan_mode(v)
            if v2 not in ("CROW_FLIES", "RESPECT_ROADS"):
                raise ValueError("plan_mode must be CROW_FLIES or RESPECT_ROADS (legacy RESPECT_INFRA accepted)")
            return v2

        # out_fmt special handling (existing)
        if name == "out_fmt" and v != "shp":
            raise ValueError("out_fmt is fixed to shp")

        # POINT (3) strictness must be EXACT options
        if name == "exclusion_strictness":
            vv = str(val).strip()
            if vv not in _EXCLUSION_STRICTNESS_CHOICES:
                raise ValueError(
                    "exclusion_strictness must be one of the EXACT options:\n"
                    f"A) {_EXCLUSION_STRICTNESS_A}\n"
                    f"B) {_EXCLUSION_STRICTNESS_B}"
                )
            return vv

        if spec.get("choices"):
            choices = [str(c) for c in spec["choices"]]
            if v not in choices:
                raise ValueError(f"{name} must be one of: {', '.join(choices)}")

        return v
    raise ValueError(f"Unknown type {t}")


def read_parameters_txt(path: str) -> Dict[str, str]:
    if not os.path.exists(path):
        return {}
    d: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip()
            k_norm = _PARAM_ALIASES.get(k, k)
            if k_norm in d and k_norm != k:
                continue
            d[k_norm] = v
    return d


def write_parameters_txt(path: str, params: Dict[str, Any]) -> None:
    lines = []
    schema = get_parameter_schema()
    canonical_params: Dict[str, Any] = {}
    for k, v in params.items():
        k_norm = _PARAM_ALIASES.get(k, k)
        if k_norm in canonical_params and k_norm != k:
            continue
        canonical_params[k_norm] = v
    for k in sorted(canonical_params.keys()):
        spec = schema.get(k, {"type": "str"})
        lines.append(f"{k}={RULES.serialize_parameter_value(canonical_params[k], spec.get('type', 'str'))}")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def enforce_parameters(ctx: Dict[str, Any], allow_create: bool = True):
    schema = get_parameter_schema()
    p_path = os.path.join(ctx["program_root"], "parameters.txt")
    raw = read_parameters_txt(p_path)
    try:
        input_schema_version = int(float(raw.get("schema_version", 0) or 0))
    except Exception:
        input_schema_version = 0

    created = False
    if not raw and allow_create and not os.path.exists(p_path):
        created = True

    params: Dict[str, Any] = {}
    changed: Dict[str, Any] = {}

    overrides: Dict[str, Any] = {}
    for k in (
        "plan_mode",
        "road_corr_m",
        "road_dev_m",
        "feeder_road_mode",
        "feeder_generation_mode",
        "min_angle_deg",
        "crs_epsg",
        "exclusion_strictness",
        "run_mode",
        "spec_profile",
        "schema_version",
    ):
        if k in ctx and ctx[k] not in (None, ""):
            overrides[k] = ctx[k]

    for name, spec in schema.items():
        if name in overrides:
            val = overrides[name]
            val = _validate_value(name, val, spec)
            params[name] = val
            if raw.get(name) != str(val):
                changed[name] = val
            continue

        if name in raw:
            try:
                val = _parse_value(raw[name], spec)
                val = _validate_value(name, val, spec)
                params[name] = val
            except Exception:
                if spec.get("default") is None:
                    raise
                params[name] = _validate_value(name, spec["default"], spec)
                changed[name] = params[name]
        else:
            if spec.get("default") is None:
                raise KeyError(f"Missing parameter '{name}' with no default; Stage 13 must prompt.")
            params[name] = _validate_value(name, spec["default"], spec)
            changed[name] = params[name]

    if input_schema_version < 3:
        try:
            final_span = float(params.get("final_max_span_m", 0.0) or 0.0)
        except Exception:
            final_span = 0.0
        if abs(final_span - 40.0) <= 1e-9:
            params["final_max_span_m"] = _validate_value("final_max_span_m", 0.0, schema["final_max_span_m"])
            changed["final_max_span_m"] = params["final_max_span_m"]

    if input_schema_version < 4:
        cov_mode = str(params.get("coverage_mode", "") or "").strip().lower()
        try:
            target_cov = float(params.get("minimum_coverage_target", 0.0) or 0.0)
        except Exception:
            target_cov = 0.0
        if cov_mode == "target" and target_cov <= 0.0:
            params["minimum_coverage_target"] = _validate_value(
                "minimum_coverage_target",
                schema["minimum_coverage_target"]["default"],
                schema["minimum_coverage_target"],
            )
            changed["minimum_coverage_target"] = params["minimum_coverage_target"]
        try:
            min_tap = int(float(params.get("min_customers_per_tap", 0) or 0))
        except Exception:
            min_tap = 0
        if min_tap == 8:
            params["min_customers_per_tap"] = _validate_value(
                "min_customers_per_tap",
                schema["min_customers_per_tap"]["default"],
                schema["min_customers_per_tap"],
            )
            changed["min_customers_per_tap"] = params["min_customers_per_tap"]

    if input_schema_version < 5:
        mode = str(params.get("feeder_generation_mode", "") or "").strip().upper()
        if mode not in {"RPCST_C", "DENSITY_SPINE"}:
            params["feeder_generation_mode"] = _validate_value(
                "feeder_generation_mode",
                schema["feeder_generation_mode"]["default"],
                schema["feeder_generation_mode"],
            )
            changed["feeder_generation_mode"] = params["feeder_generation_mode"]

    current_schema_version = _validate_value("schema_version", SPEC.SCHEMA_VERSION, schema["schema_version"])
    if params.get("schema_version") != current_schema_version:
        params["schema_version"] = current_schema_version
        changed["schema_version"] = params["schema_version"]
    current_spec_profile = _validate_value("spec_profile", SPEC.SPEC_PROFILE_NAME, schema["spec_profile"])
    if params.get("spec_profile") != current_spec_profile:
        params["spec_profile"] = current_spec_profile
        changed["spec_profile"] = params["spec_profile"]

    if created:
        write_parameters_txt(p_path, params)
    else:
        if changed:
            write_parameters_txt(p_path, params)

    params["schema_version"] = _validate_value("schema_version", params.get("schema_version", SPEC.SCHEMA_VERSION), schema["schema_version"])
    params["spec_profile"] = _validate_value("spec_profile", params.get("spec_profile", SPEC.SPEC_PROFILE_NAME), schema["spec_profile"])

    return params, changed, schema


def _sync_user_editable_parameters_to_context(ctx: Dict[str, Any]) -> None:
    """
    Mirror user-editable parameter values into top-level context keys.
    This keeps legacy stage code paths aligned with canonical parameter values.
    """
    params = ctx.get("parameters") or {}
    if not isinstance(params, dict):
        return
    for key in SPEC.get_user_editable_parameter_names():
        if key in params:
            ctx[key] = params.get(key)
    avg_spacing = SPEC.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=40.0)
    ctx["average_pole_spacing_m"] = avg_spacing
    ctx["pole_spac_m"] = avg_spacing


# -----------------------------
# Folder structure
# -----------------------------

def _project_paths(ctx: Dict[str, Any]) -> Dict[str, str]:
    proj_name = ctx["project_name"]
    proj_dir = os.path.join(ctx["projects_dir"], f"{proj_name}_Project")
    inp_dir = os.path.join(proj_dir, "inputs")
    cust_dir = os.path.join(inp_dir, "customer_points")
    src_dir = os.path.join(inp_dir, "power_source")
    roads_dir = os.path.join(inp_dir, "roads")
    hwys_dir = os.path.join(inp_dir, "highways")
    trunk_dir = os.path.join(inp_dir, "trunk_line")  # USER TRUNK
    excl_dir = os.path.join(inp_dir, "exclusion_zones")  # EXCLUSIONS
    no_go_dir = os.path.join(inp_dir, "no_go_zones")  # NO-GO ZONES (NEW)
    out_root = os.path.join(proj_dir, f"{proj_name}_OUTPUT")
    runs_dir = os.path.join(out_root, "runs")
    return {
        "project_dir": proj_dir,
        "inputs_dir": inp_dir,
        "cust_in_dir": cust_dir,
        "src_in_dir": src_dir,
        "roads_in_dir": roads_dir,
        "highways_in_dir": hwys_dir,
        "trunk_in_dir": trunk_dir,  # USER TRUNK
        "excl_in_dir": excl_dir,    # EXCLUSIONS
        "no_go_in_dir": no_go_dir,  # NO-GO ZONES (NEW)
        "output_root": out_root,
        "runs_dir": runs_dir,
    }


def _create_project_structure(ctx: Dict[str, Any]) -> None:
    p = _project_paths(ctx)
    _ensure_dir(p["project_dir"])
    _ensure_dir(p["inputs_dir"])
    _ensure_dir(p["cust_in_dir"])
    _ensure_dir(p["src_in_dir"])
    _ensure_dir(p["roads_in_dir"])
    _ensure_dir(p["highways_in_dir"])
    _ensure_dir(p["trunk_in_dir"])  # USER TRUNK
    _ensure_dir(p["excl_in_dir"])   # EXCLUSIONS
    _ensure_dir(p["no_go_in_dir"])  # NO-GO ZONES (NEW)
    _ensure_dir(p["output_root"])
    _ensure_dir(p["runs_dir"])


def _ensure_run_structure(ctx: Dict[str, Any]) -> Dict[str, Any]:
    p = _project_paths(ctx)

    run_dir = str(ctx.get("run_dir") or "").strip()
    run_id = str(ctx.get("run_id") or "").strip()

    if run_dir and os.path.isdir(run_dir):
        inter_dir = os.path.join(run_dir, "01_intermediate_layers")
        final_dir = os.path.join(run_dir, "02_final_layers")
        maps_dir = os.path.join(run_dir, "03_maps")
        _ensure_dir(inter_dir)
        _ensure_dir(final_dir)
        _ensure_dir(maps_dir)
        if not run_id:
            run_id = os.path.basename(run_dir)
        ctx["run_id"] = run_id
        ctx["run_dir"] = run_dir
        ctx["inter_dir"] = inter_dir
        ctx["final_dir"] = final_dir
        ctx["maps_dir"] = maps_dir
        ctx["output_root"] = p["output_root"]
        return ctx

    run_id = f"RunID_{_now_stamp()}"
    run_dir = os.path.join(p["runs_dir"], run_id)
    inter_dir = os.path.join(run_dir, "01_intermediate_layers")
    final_dir = os.path.join(run_dir, "02_final_layers")
    maps_dir = os.path.join(run_dir, "03_maps")
    _ensure_dir(run_dir)
    _ensure_dir(inter_dir)
    _ensure_dir(final_dir)
    _ensure_dir(maps_dir)
    ctx["run_id"] = run_id
    ctx["run_dir"] = run_dir
    ctx["inter_dir"] = inter_dir
    ctx["final_dir"] = final_dir
    ctx["maps_dir"] = maps_dir
    ctx["output_root"] = p["output_root"]
    return ctx


# -----------------------------
# Input validation (Stage 1)
# -----------------------------

def _validate_layer_basic(path: str, geom_type: str, ctx: Dict[str, Any], label: str) -> gpd.GeoDataFrame:
    """
    Robust geometry-family acceptance:
      - geom_type="Point" accepts Point + MultiPoint
      - geom_type="Polygon" accepts Polygon + MultiPolygon
      - geom_type="Line" accepts LineString + MultiLineString
    """
    gdf = _read_shp(path)
    if gdf.empty:
        raise ValueError(f"{label} is empty: {path}")

    want = str(geom_type or "").strip().lower()
    gt_raw = gdf.geom_type.unique().tolist()
    gt = [str(t).strip().lower() for t in gt_raw]

    def _ok_one(t: str) -> bool:
        if want in ("point", "polygon", "line"):
            return want in t
        return t.startswith(want)

    ok = any(_ok_one(t) for t in gt)
    if not ok:
        raise TypeError(f"{label} must be {geom_type}, got geom types: {gt_raw}")
    return gdf


# -----------------------------
# Run settings snapshot
# -----------------------------

def _write_run_settings_snapshot(ctx: Dict[str, Any]) -> None:
    desired_rs = ctx.get("run_settings_path")
    if not desired_rs:
        desired_rs = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))
        ctx["run_settings_path"] = desired_rs

    payload = dict(ctx)
    _write_json(desired_rs, payload)
    _log(ctx, f"Wrote run_settings snapshot: {desired_rs}")


# -----------------------------
# Stage 1 core (NON-INTERACTIVE ONLY)
# -----------------------------

def _require_input_path(ctx: Dict[str, Any], key: str, label: str) -> str:
    p = (ctx.get(key) or "").strip()
    if not p:
        raise ValueError(f"Missing required input path '{key}' ({label}). Stage 13 must set this before Stage 1.")
    p = os.path.abspath(os.path.expanduser(p))
    if not os.path.exists(p) or not p.lower().endswith(".shp"):
        raise FileNotFoundError(f"{label} shapefile not found at: {p}")
    if not _has_shapefile_sidecars(p):
        raise FileNotFoundError(f"{label} shapefile missing sidecar files (.dbf/.shx/.prj): {p}")
    ctx[key] = p
    return p


def _resolve_target_epsg(ctx: Dict[str, Any]) -> int:
    """
    Prefer Stage13-supplied ctx["crs_epsg"] when present; then fall back to parameters["crs_epsg"].
    """
    if ctx.get("crs_epsg"):
        try:
            return int(ctx["crs_epsg"])
        except Exception:
            pass
    try:
        return int((ctx.get("parameters", {}) or {}).get("crs_epsg") or 0)
    except Exception:
        return 0


def _sync_target_epsg(ctx: Dict[str, Any], epsg: int) -> None:
    ctx["crs_epsg"] = int(epsg)
    if isinstance(ctx.get("parameters"), dict):
        ctx["parameters"]["crs_epsg"] = int(epsg)


def _normalize_exclusion_rule(ctx: Dict[str, Any]) -> None:
    """
    Normalizes exclusion strictness into ctx["exclusion_rule"] for downstream stages.

    Priority:
      1) parameters["exclusion_strictness"] exact string (preferred)
      2) ctx["exclusion_strictness"] exact string (legacy top-level)
      3) ctx["exclusion_rule"] internal code (legacy)
      4) default = strict (NO_POLES_NO_CROSS)
    """
    # Preferred: parameters strictness string
    strict_s = ""
    try:
        strict_s = str((ctx.get("parameters", {}) or {}).get("exclusion_strictness") or "").strip()
    except Exception:
        strict_s = ""

    # Legacy: top-level strictness string
    if not strict_s:
        strict_s = str(ctx.get("exclusion_strictness") or "").strip()

    # If we got the exact string, enforce it and convert
    if strict_s:
        if strict_s not in _EXCLUSION_STRICTNESS_CHOICES:
            # Don't throw here; Stage1 will catch and convert to NEED_USER_INPUT.
            # Keep it for run_stage to handle.
            ctx["exclusion_strictness"] = strict_s
            return
        ctx["exclusion_strictness"] = strict_s
        ctx["exclusion_rule"] = _strictness_string_to_rule(strict_s) or "NO_POLES_NO_CROSS"
        return

    # Legacy: internal rule code
    rule = str(ctx.get("exclusion_rule") or "").strip().upper()
    if rule not in ("NO_POLES_NO_CROSS", "NO_POLES_ALLOW_CROSS"):
        rule = "NO_POLES_NO_CROSS"
    ctx["exclusion_rule"] = rule
    # Also ensure strictness string is available for UI/snapshot
    ctx["exclusion_strictness"] = _rule_to_strictness_string(rule)
    if isinstance(ctx.get("parameters"), dict) and "exclusion_strictness" not in ctx["parameters"]:
        ctx["parameters"]["exclusion_strictness"] = ctx["exclusion_strictness"]


def _reproject_required_layers_if_possible(ctx: Dict[str, Any]) -> None:
    params = ctx.get("parameters", {}) or {}
    target = _resolve_target_epsg(ctx)
    if not _is_utm_epsg(target):
        return

    bad = _non_utm_required_layers(ctx)
    if not bad:
        return

    _log(ctx, f"Stage1: inputs not UTM but target EPSG:{target} is UTM; reprojecting working copies into run folder.")

    if ctx.get("cust_shp") and os.path.exists(str(ctx["cust_shp"])):
        g = gpd.read_file(str(ctx["cust_shp"]))
        g = _reproject_to_epsg(g, target, ctx, "customers_working")
        outp = os.path.join(ctx["inter_dir"], "customers_pts_utm.shp")
        _write_shp(gpd.GeoDataFrame(g, geometry="geometry", crs=g.crs), outp)
        ctx["cust_shp"] = os.path.abspath(outp)
        _log(ctx, f"Stage1: wrote customers UTM working copy: {ctx['cust_shp']}")

    if ctx.get("src_shp") and os.path.exists(str(ctx["src_shp"])):
        g = gpd.read_file(str(ctx["src_shp"]))
        g = _reproject_to_epsg(g, target, ctx, "source")
        outp = os.path.join(ctx["inter_dir"], "source_utm.shp")
        _write_shp(gpd.GeoDataFrame(g, geometry="geometry", crs=g.crs), outp)
        ctx["src_shp"] = os.path.abspath(outp)
        _log(ctx, f"Stage1: wrote source UTM working copy: {ctx['src_shp']}")

    plan_mode = _normalize_plan_mode(ctx.get("plan_mode") or params.get("plan_mode") or "CROW_FLIES")
    if plan_mode == "RESPECT_ROADS" and ctx.get("roads_shp") and os.path.exists(str(ctx["roads_shp"])):
        g = gpd.read_file(str(ctx["roads_shp"]))
        g = _reproject_to_epsg(g, target, ctx, "roads")
        outp = os.path.join(ctx["inter_dir"], "roads_utm.shp")
        _write_shp(gpd.GeoDataFrame(g, geometry="geometry", crs=g.crs), outp)
        ctx["roads_shp"] = os.path.abspath(outp)
        _log(ctx, f"Stage1: wrote roads UTM working copy: {ctx['roads_shp']}")

    # USER TRUNK: reproject working copy if enabled
    if int(ctx.get("user_trunk_enabled") or 0) == 1 and ctx.get("user_trunk_path") and os.path.exists(str(ctx["user_trunk_path"])):
        g = gpd.read_file(str(ctx["user_trunk_path"]))
        g = _reproject_to_epsg(g, target, ctx, "user_trunk_line")
        outp = os.path.join(ctx["inter_dir"], "user_trunk_utm.shp")
        _write_shp(gpd.GeoDataFrame(g, geometry="geometry", crs=g.crs), outp)
        ctx["user_trunk_path"] = os.path.abspath(outp)
        _log(ctx, f"Stage1: wrote user trunk UTM working copy: {ctx['user_trunk_path']}")

    # EXCLUSIONS: reproject working copy if provided
    if ctx.get("exclusion_shp") and os.path.exists(str(ctx["exclusion_shp"])):
        g = gpd.read_file(str(ctx["exclusion_shp"]))
        g = _reproject_to_epsg(g, target, ctx, "exclusion_zones")
        outp = os.path.join(ctx["inter_dir"], "exclusion_zones_utm.shp")
        _write_shp(gpd.GeoDataFrame(g, geometry="geometry", crs=g.crs), outp)
        ctx["exclusion_shp"] = os.path.abspath(outp)
        _log(ctx, f"Stage1: wrote exclusion zones UTM working copy: {ctx['exclusion_shp']}")

    _sync_target_epsg(ctx, target)


def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        if "program_root" not in ctx:
            ctx["program_root"] = os.path.abspath(os.getcwd())
        if "projects_dir" not in ctx:
            ctx["projects_dir"] = os.path.join(ctx["program_root"], "projects")
        _ensure_dir(ctx["projects_dir"])

        if not ctx.get("project_name"):
            return _fail(ctx, "project_name missing in run_settings (Stage 13 must set it).")

        _create_project_structure(ctx)

        params, changed_by_schema, _schema = enforce_parameters(ctx)
        ctx["parameters"] = params
        _sync_user_editable_parameters_to_context(ctx)

        # ensure plan_mode is mirrored at top-level for other stages
        if not ctx.get("plan_mode"):
            ctx["plan_mode"] = params.get("plan_mode")
        else:
            ctx["plan_mode"] = _normalize_plan_mode(ctx["plan_mode"])
        ctx["parameters"]["plan_mode"] = _normalize_plan_mode(ctx["parameters"].get("plan_mode"))

        # normalize exclusion rule early (so downstream stages can rely on it)
        _normalize_exclusion_rule(ctx)

        # If invalid strictness string was supplied, return NEED_USER_INPUT with exact choices.
        strict_s = str(ctx.get("exclusion_strictness") or "").strip()
        if strict_s and strict_s not in _EXCLUSION_STRICTNESS_CHOICES:
            _write_run_settings_snapshot(ctx)
            return _need_user_input(
                ctx,
                "NEED_EXCLUSION_STRICTNESS",
                "Invalid exclusion strictness. Please choose one of the EXACT options.",
                payload={
                    "choices": list(_EXCLUSION_STRICTNESS_CHOICES),
                    "provided": strict_s,
                    "expected_field": "exclusion_strictness",
                    "note": "Stage 13 should write the chosen string into parameters['exclusion_strictness'] (or ctx['exclusion_strictness']).",
                },
            )

        # ensure parameters contains the exact strictness string for persistence
        if isinstance(ctx.get("parameters"), dict):
            if "exclusion_strictness" not in ctx["parameters"] or ctx["parameters"]["exclusion_strictness"] not in _EXCLUSION_STRICTNESS_CHOICES:
                ctx["parameters"]["exclusion_strictness"] = ctx.get("exclusion_strictness") or _rule_to_strictness_string(ctx.get("exclusion_rule"))
        _sync_user_editable_parameters_to_context(ctx)

        # if Stage 13 provided ctx["crs_epsg"], ensure parameters uses it
        if ctx.get("crs_epsg"):
            try:
                ctx["parameters"]["crs_epsg"] = int(ctx["crs_epsg"])
            except Exception:
                pass

        ctx = _ensure_run_structure(ctx)
        ctx.update(_project_paths(ctx))

        info_path = os.path.join(ctx["run_dir"], "info.txt")
        if not os.path.exists(info_path):
            with open(info_path, "w", encoding="utf-8") as f:
                f.write("")

        _log(ctx, f"RUN START: {ctx['run_id']}")
        _log(ctx, f"Project: {ctx['project_name']}")
        _log(ctx, f"Program root: {ctx['program_root']}")
        _log(ctx, f"Plan mode: {ctx['parameters'].get('plan_mode')}")
        if ctx["parameters"].get("plan_mode") == "RESPECT_ROADS":
            _log(ctx, f"road_corr_m: {ctx['parameters'].get('road_corr_m')}")
        if ctx.get("exclusion_shp"):
            _log(ctx, f"exclusion_strictness: {ctx.get('exclusion_strictness')}")
            _log(ctx, f"exclusion_rule: {ctx.get('exclusion_rule')}")

        _log(ctx, "--- PARAMETERS (SCHEMA ENFORCEMENT / FILE SYNC) ---")
        if changed_by_schema:
            for k in sorted(changed_by_schema.keys()):
                _log(ctx, f"{k} = {changed_by_schema[k]}")
        else:
            _log(ctx, "(none)")

        # Respect an existing run_settings_path (do not force-run-dir snapshot path)
        if not ctx.get("run_settings_path"):
            ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        # -----------------------------
        # Inputs (SELF-HEAL for customers)
        # -----------------------------
        # Try cust_shp first. If it points to a missing working copy (e.g. customers_pts_auto.shp),
        # fall back to the original input customer shapefile.
        try:
            cust_shp = _require_input_path(ctx, "cust_shp", "Customers")
        except Exception:
            if ctx.get("cust_shp_original") and os.path.exists(ctx["cust_shp_original"]):
                _log(ctx, f"Stage1 self-heal: cust_shp invalid/missing, falling back to cust_shp_original: {ctx['cust_shp_original']}")
                ctx["cust_shp"] = os.path.abspath(ctx["cust_shp_original"])
                cust_shp = _require_input_path(ctx, "cust_shp", "Customers (fallback)")
            else:
                raise

        # Source + roads
        src_shp = _require_input_path(ctx, "src_shp", "Power source")

        plan_mode = _normalize_plan_mode(ctx["parameters"].get("plan_mode"))
        if plan_mode == "RESPECT_ROADS":
            # Optional: SELF-HEAL for roads too (helps if roads were previously written into inter_dir)
            try:
                _require_input_path(ctx, "roads_shp", "Roads")
            except Exception:
                if ctx.get("roads_shp_original") and os.path.exists(ctx["roads_shp_original"]):
                    _log(ctx, f"Stage1 self-heal: roads_shp invalid/missing, falling back to roads_shp_original: {ctx['roads_shp_original']}")
                    ctx["roads_shp"] = os.path.abspath(ctx["roads_shp_original"])
                    _require_input_path(ctx, "roads_shp", "Roads (fallback)")
                else:
                    raise

        # USER TRUNK: require trunk input when enabled
        if int(ctx.get("user_trunk_enabled") or 0) == 1:
            _require_input_path(ctx, "user_trunk_path", "User trunk line")

        # EXCLUSIONS: optional polygon layer when provided
        if ctx.get("exclusion_shp"):
            _require_input_path(ctx, "exclusion_shp", "Exclusion zones")

        # Keep originals for traceability
        if "cust_shp_original" not in ctx:
            ctx["cust_shp_original"] = cust_shp
        if "src_shp_original" not in ctx:
            ctx["src_shp_original"] = src_shp
        if plan_mode == "RESPECT_ROADS" and ctx.get("roads_shp") and "roads_shp_original" not in ctx:
            ctx["roads_shp_original"] = ctx["roads_shp"]
        if int(ctx.get("user_trunk_enabled") or 0) == 1 and ctx.get("user_trunk_path") and "user_trunk_path_original" not in ctx:
            ctx["user_trunk_path_original"] = ctx["user_trunk_path"]
        if ctx.get("exclusion_shp") and "exclusion_shp_original" not in ctx:
            ctx["exclusion_shp_original"] = ctx["exclusion_shp"]

        # Customers: allow point OR polygon, auto-convert polygons to points
        try:
            cust_gdf = _validate_layer_basic(cust_shp, "Point", ctx, "Customer points")
        except Exception:
            cust_gdf = _validate_layer_basic(cust_shp, "Polygon", ctx, "Customer polygons (will be auto-converted to points)")

        cust_gdf2 = _ensure_customers_points_by_centroid(cust_gdf, ctx, "customers")
        if not set(cust_gdf2.geometry.geom_type.dropna().unique()).issubset({"Point", "MultiPoint"}):
            raise TypeError("Customer conversion produced non-point geometry unexpectedly.")

        cust_pts_path = os.path.join(ctx["inter_dir"], "customers_pts_auto.shp")
        _write_shp(gpd.GeoDataFrame(cust_gdf2, geometry="geometry", crs=cust_gdf2.crs), cust_pts_path)
        ctx["cust_shp"] = os.path.abspath(cust_pts_path)
        _log(ctx, f"Customers layer (working copy): {ctx['cust_shp']}")

        # -----------------------------
        # POWER SOURCE: accept Polygon/MultiPolygon OR Point/MultiPoint
        # If point, buffer 1m to polygon AND replace ctx["src_shp"] with polygon working copy.
        # -----------------------------
        src_gdf: gpd.GeoDataFrame
        try:
            src_gdf = _validate_layer_basic(src_shp, "Polygon", ctx, "Power source polygons")
            ctx["source_is_point"] = 0
            _log(ctx, "Power source accepted as polygon/multipolygon.")
        except Exception:
            src_gdf = _validate_layer_basic(src_shp, "Point", ctx, "Power source points (will be buffered to polygon)")
            ctx["source_is_point"] = 1
            _log(ctx, "Power source accepted as point/multipoint; will buffer to polygon.")

        src_poly = _ensure_power_source_polygon_by_buffer_1m(src_gdf, ctx, "power_source")
        if not set(src_poly.geometry.geom_type.dropna().unique()).issubset({"Polygon", "MultiPolygon"}):
            raise TypeError("Power source conversion produced non-polygon geometry unexpectedly.")

        src_poly_path = os.path.join(ctx["inter_dir"], "power_source_poly_auto.shp")
        _write_shp(gpd.GeoDataFrame(src_poly, geometry="geometry", crs=src_poly.crs), src_poly_path)
        ctx["src_shp"] = os.path.abspath(src_poly_path)
        _log(ctx, f"Power source layer (working copy polygon): {ctx['src_shp']}")

        # Roads validation
        if plan_mode == "RESPECT_ROADS":
            _validate_layer_basic(ctx["roads_shp"], "Line", ctx, "Road lines")

        # USER TRUNK must be line
        if int(ctx.get("user_trunk_enabled") or 0) == 1:
            _validate_layer_basic(ctx["user_trunk_path"], "Line", ctx, "User trunk line")

        # EXCLUSIONS must be polygon
        if ctx.get("exclusion_shp"):
            _validate_layer_basic(ctx["exclusion_shp"], "Polygon", ctx, "Exclusion polygons")

        # ----------------------------
        # FIX A: metres-based CRS gate
        # ----------------------------
        target_epsg = _resolve_target_epsg(ctx)

        # If Stage 13 passed a UTM zone string, ALWAYS resolve it here (honor utm_zone_code whenever present).
        if ctx.get("utm_zone_code"):
            try:
                target_epsg = _utm_code_to_epsg(str(ctx["utm_zone_code"]))
                _sync_target_epsg(ctx, target_epsg)
                _log(ctx, f"Stage1: resolved utm_zone_code='{ctx['utm_zone_code']}' to EPSG:{target_epsg}")
            except Exception as e:
                _log(ctx, f"Stage1: failed to resolve utm_zone_code='{ctx.get('utm_zone_code')}': {e}")

        bad_m0 = _non_projected_m_required_layers(ctx)

        # If any required layer is not projected-metres and the user hasn't provided a zone code yet,
        # stop here so Stage 13 can prompt for 37N/37S.
        if bad_m0 and not ctx.get("utm_zone_code") and not ctx.get("crs_epsg_forced"):
            _write_run_settings_snapshot(ctx)
            return _need_user_input(
                ctx,
                "NEED_UTM_ZONE",
                _utm_prompt_message(),
                payload={
                    "expected_format": "##N or ##S (zone 1-60 + hemisphere N/S), e.g. 35N",
                    "non_metre_required_layers": bad_m0,
                    "current_target_epsg": target_epsg,
                    "suggestion": "In Stage 13, ask user for UTM zone code (e.g. 37N/37S), set ctx['utm_zone_code'], then rerun Stage 1.",
                },
            )

        # Attempt reprojection if possible (only when target is a UTM EPSG)
        _reproject_required_layers_if_possible(ctx)

        # After reprojection attempt, re-check metres gate (should now pass)
        bad_m = _non_projected_m_required_layers(ctx)
        if bad_m:
            _write_run_settings_snapshot(ctx)
            return _need_user_input(
                ctx,
                "NEED_UTM_ZONE",
                _utm_prompt_message(),
                payload={
                    "expected_format": "##N or ##S (zone 1-60 + hemisphere N/S), e.g. 35N",
                    "non_metre_required_layers": bad_m,
                    "current_target_epsg": _resolve_target_epsg(ctx),
                    "suggestion": "Stage 1 attempted reprojection but still detects CRS not projected-metres. Check .prj files and retry.",
                },
            )

        _write_run_settings_snapshot(ctx)
        return {**ctx, "status": "OK"}

    except Exception as e:
        # Convert strictness validation errors into NEED_USER_INPUT with exact choices
        msg = str(e)
        if "exclusion_strictness must be one of the EXACT options" in msg:
            try:
                _write_run_settings_snapshot(ctx)
            except Exception:
                pass
            return _need_user_input(
                ctx,
                "NEED_EXCLUSION_STRICTNESS",
                "Invalid exclusion strictness. Please choose one of the EXACT options.",
                payload={
                    "choices": list(_EXCLUSION_STRICTNESS_CHOICES),
                    "expected_field": "exclusion_strictness",
                    "note": "Write the chosen EXACT string into parameters.txt or into ctx['parameters']['exclusion_strictness'].",
                    "error": msg,
                },
            )

        try:
            if ctx.get("run_dir"):
                _write_run_settings_snapshot(ctx)
        except Exception:
            pass
        return _fail(ctx, msg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", required=True, help="Path to run_settings.json")
    args = ap.parse_args()
    ctx = _read_json(os.path.abspath(args.run_settings))
    out = run_stage(ctx)
    _write_json(os.path.abspath(out.get("run_settings_path", args.run_settings)), out)
    if out.get("status") != "OK":
        print("Stage 1 status:", out.get("status"))
        if out.get("status") == "NEED_USER_INPUT":
            print("Stage 1 needs user input:", out.get("need", {}).get("kind"))
            print(out.get("need", {}).get("message"))
            return 2
        print("Stage 1 failed:", out.get("error"))
        return 1
    print("Stage 1 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
