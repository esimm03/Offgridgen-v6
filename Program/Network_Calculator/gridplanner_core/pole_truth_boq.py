from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPoint, Point
from shapely.ops import nearest_points, substring, unary_union
from shapely.strtree import STRtree


RULES: Dict[str, Any] = {
    "classification_standard": "20230721 CAD LV Drawings - KPEA Pole Types",
    "dir_merge_deg": 10.0,
    "straight_pair_tol_deg": 15.0,
    "four_axis_tol_deg": 15.0,
    "tri_bal_target_deg": 120.0,
    "tri_bal_tol_deg": 15.0,
    "inter_min_deg": 120.0,
    "section_min_deg": 60.0,
    "inter_support_deg": 150.0,
    "toff_drill_deg": 75.0,
    "analysis_snap_tol_m": 2.0,
    "duplicate_snap_tol_m": 0.75,
    "topology_geom_tol_m": 0.05,
    "artifact_branch_tol_m": 0.5,
    "max_allowed_pole_span_m": 80.0,
    "customer_snap_tol_m": 2.0,
    "endpoint_tol_m": 0.35,
    "pme_interval": 4,
}

EXACT_FIELDS = {
    "Final_pole_type": "Final_pole_type",
    "Support_Required": "Support_Required",
    "Drilling_Required": "Drilling_Required",
    "Final_PME": "Final_PME",
}

SHP_FIELDS = {
    "Final_pole_type": "FinalType",
    "Support_Required": "SupportReq",
    "Drilling_Required": "DrillReq",
    "Final_PME": "Final_PME",
}

POLE_LABELS = {
    "term": "terminal pole",
    "inter": "intermediate pole",
    "sect": "section pole",
    "toff": "T off",
    "tri": "3 way pole",
    "four": "4 way pole",
    "review": "MANUAL_REVIEW",
}

POLE_REVIEWABLE_TYPES: Tuple[str, ...] = ("term", "inter", "sect", "toff", "tri", "four", "review")

POLE_REVIEW_LABELS: Dict[str, str] = {
    "term": "Terminal",
    "inter": "Intermediate",
    "sect": "Section",
    "toff": "T off",
    "tri": "3 way",
    "four": "4 way",
    "review": "Manual review",
}

POLE_REVIEW_COLORS: Dict[str, str] = {
    "term": "#f28b82",
    "inter": "#81c995",
    "sect": "#fbbc04",
    "toff": "#8ab4f8",
    "tri": "#c58af9",
    "four": "#76d7c4",
    "review": "#f6ad55",
}

POLE_FILE_NAMES = {
    "term": "terminal_poles.shp",
    "term_pme": "terminal_poles_pme.shp",
    "inter": "intermediate_poles.shp",
    "inter_pme": "intermediate_poles_pme.shp",
    "sect": "section_poles.shp",
    "sect_pme": "section_poles_pme.shp",
    "toff": "t_off_poles.shp",
    "toff_pme": "t_off_poles_pme.shp",
    "tri": "three_way_poles.shp",
    "tri_pme": "three_way_poles_pme.shp",
    "four": "four_way_poles.shp",
    "four_pme": "four_way_poles_pme.shp",
    "review": "manual_review_poles.shp",
    "review_pme": "manual_review_poles_pme.shp",
}

SERVICE_LAYER_FILENAME = "service_poles.shp"

QA_LAYER_FILE_NAMES = {
    "source_poles": "qa_input_poles.shp",
    "duplicate_poles": "qa_duplicate_poles.shp",
    "off_network_poles": "qa_off_network_poles.shp",
    "unresolved_poles": "qa_unresolved_poles.shp",
    "long_spans": "qa_long_spans.shp",
}

GU_GROUP_CANDIDATES = ["gu_type", "type", "item", "code", "gu_code", "description", "desc", "name"]
GU_QTY_CANDIDATES = ["qty", "quantity", "count", "no", "number"]
CABLE_SIZE_CANDIDATES = ["cable_size", "conductor_size", "size_mm2", "size", "csa", "cbl_mm2"]

LEGACY_PTYPE_ENG = {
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
}

INTERNAL_DROP_COLS = {"_full_idx", "_source_order"}


@dataclass
class PoleTruthResult:
    full_poles: gpd.GeoDataFrame
    authoritative_poles: gpd.GeoDataFrame
    pme_poles: gpd.GeoDataFrame
    per_type_layers: Dict[str, gpd.GeoDataFrame]
    qa_layers: Dict[str, gpd.GeoDataFrame]
    qa_summary: pd.DataFrame
    boq: pd.DataFrame
    field_name_map: pd.DataFrame
    log_lines: List[str]


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def base_type_from_code(code: Any) -> str:
    text = str(code or "").strip().lower()
    if text.endswith("_pme"):
        return text[:-4]
    return text


def final_type_code(base_code: Any, pme_flag: Any) -> str:
    base = base_type_from_code(base_code)
    if not base:
        return ""
    return f"{base}_pme" if str(pme_flag).strip().upper() == "Y" else base


def final_type_label(code: Any) -> str:
    base = base_type_from_code(code)
    if not base:
        return ""
    base_label = POLE_LABELS.get(base, base).replace(" ", "_").upper()
    return f"{base_label}_PME" if str(code).strip().lower().endswith("_pme") else base_label


def terminal_pole_mask(poles: gpd.GeoDataFrame) -> pd.Series:
    if poles.empty:
        return pd.Series([], index=poles.index, dtype=bool)
    type_col = "ptype_base" if "ptype_base" in poles.columns else "ptype" if "ptype" in poles.columns else "ptype_fin" if "ptype_fin" in poles.columns else ""
    if not type_col:
        return pd.Series([False] * len(poles), index=poles.index, dtype=bool)
    return pd.Series([base_type_from_code(value) == "term" for value in poles[type_col].tolist()], index=poles.index, dtype=bool)


def force_terminal_pme_flags(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = poles.copy()
    if out.empty:
        return out
    pme_col = EXACT_FIELDS["Final_PME"]
    if pme_col not in out.columns:
        out[pme_col] = "N"
    out[pme_col] = out[pme_col].astype(str).str.upper().replace(
        {"1": "Y", "TRUE": "Y", "YES": "Y", "0": "N", "FALSE": "N", "NO": "N"}
    )
    terminal_mask = terminal_pole_mask(out)
    if terminal_mask.any():
        out.loc[terminal_mask, pme_col] = "Y"
    return out


def pretty_name_for_export_code(code: str) -> str:
    stem = str(code or "").strip().lower()
    mapping = {
        "term": "Terminal poles",
        "term_pme": "Terminal PME poles",
        "inter": "Intermediate poles",
        "inter_pme": "Intermediate PME poles",
        "sect": "Section poles",
        "sect_pme": "Section PME poles",
        "toff": "T off poles",
        "toff_pme": "T off PME poles",
        "tri": "Three way poles",
        "tri_pme": "Three way PME poles",
        "four": "Four way poles",
        "four_pme": "Four way PME poles",
        "review": "Manual review poles",
        "review_pme": "Manual review PME poles",
        "svc": "Service poles",
    }
    return mapping.get(stem, stem.replace("_", " ").title())


def ensure_has_crs(gdf: gpd.GeoDataFrame, label: str) -> None:
    if gdf.crs is None:
        raise RuntimeError(f"{label} is missing a CRS. A valid CRS is required for automatic reprojection.")


def force_geometries_2d(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    if hasattr(out.geometry, "force_2d"):
        out.geometry = out.geometry.force_2d()
    return out


def working_crs_from_layers(layers: Sequence[gpd.GeoDataFrame]) -> CRS:
    non_empty = [g for g in layers if g is not None and not g.empty]
    if not non_empty:
        raise RuntimeError("No non-empty layers available for CRS selection.")

    first_crs = non_empty[0].crs
    same_crs = all(g.crs == first_crs for g in non_empty)
    if same_crs and first_crs is not None:
        crs_obj = CRS.from_user_input(first_crs)
        axis0 = crs_obj.axis_info[0].unit_name.lower() if crs_obj.axis_info else ""
        if crs_obj.is_projected and ("metre" in axis0 or "meter" in axis0):
            return crs_obj

    centroids_lonlat: List[Tuple[float, float]] = []
    for gdf in non_empty:
        ensure_has_crs(gdf, "Layer")
        temp = gdf.to_crs(4326)
        c = temp.unary_union.centroid
        centroids_lonlat.append((c.x, c.y))

    lon = float(np.mean([x for x, _ in centroids_lonlat]))
    lat = float(np.mean([y for _, y in centroids_lonlat]))
    if -80.0 <= lat <= 84.0:
        zone = int(math.floor((lon + 180.0) / 6.0) + 1)
        epsg = 32600 + zone if lat >= 0 else 32700 + zone
        return CRS.from_epsg(epsg)
    return CRS.from_epsg(3857)


def explode_lines(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.explode(index_parts=False, ignore_index=True)
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[gdf.length > 0].copy()
    return gdf.reset_index(drop=True)


def angle_of_vector(dx: float, dy: float) -> float:
    ang = math.degrees(math.atan2(dy, dx))
    return ang % 360.0


def circular_diff(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def alignment_angle(a: float, b: float) -> float:
    return circular_diff(a, b)


def circular_mean(angles: Sequence[float]) -> float:
    if not angles:
        return 0.0
    s = sum(math.sin(math.radians(a)) for a in angles)
    c = sum(math.cos(math.radians(a)) for a in angles)
    return math.degrees(math.atan2(s, c)) % 360.0


def axis_mean(angles: Sequence[float]) -> float:
    doubled = [(2.0 * a) % 360.0 for a in angles]
    return (0.5 * circular_mean(doubled)) % 180.0


def cluster_bearings(angles: Sequence[float], tol_deg: float) -> List[float]:
    if not angles:
        return []
    clusters: List[List[float]] = []
    for ang in sorted(angles):
        placed = False
        for cluster in clusters:
            center = circular_mean(cluster)
            if circular_diff(ang, center) <= tol_deg:
                cluster.append(ang)
                placed = True
                break
        if not placed:
            clusters.append([ang])

    changed = True
    while changed and len(clusters) > 1:
        changed = False
        merged: List[List[float]] = []
        used = [False] * len(clusters)
        for idx in range(len(clusters)):
            if used[idx]:
                continue
            cur = list(clusters[idx])
            used[idx] = True
            center_i = circular_mean(cur)
            for jdx in range(idx + 1, len(clusters)):
                if used[jdx]:
                    continue
                center_j = circular_mean(clusters[jdx])
                if circular_diff(center_i, center_j) <= tol_deg:
                    cur.extend(clusters[jdx])
                    used[jdx] = True
                    center_i = circular_mean(cur)
                    changed = True
            merged.append(cur)
        clusters = merged
    return [circular_mean(cluster) for cluster in clusters]


def cluster_incident_records(raws: Sequence[Dict[str, Any]], tol_deg: float) -> List[Dict[str, Any]]:
    if not raws:
        return []

    clusters: List[List[Dict[str, Any]]] = []
    for raw in sorted(raws, key=lambda record: float(record["bearing"])):
        placed = False
        for cluster in clusters:
            center = circular_mean([float(item["bearing"]) for item in cluster])
            if circular_diff(float(raw["bearing"]), center) <= tol_deg:
                cluster.append(raw)
                placed = True
                break
        if not placed:
            clusters.append([raw])

    changed = True
    while changed and len(clusters) > 1:
        changed = False
        merged: List[List[Dict[str, Any]]] = []
        used = [False] * len(clusters)
        for idx in range(len(clusters)):
            if used[idx]:
                continue
            cur = list(clusters[idx])
            used[idx] = True
            center_i = circular_mean([float(item["bearing"]) for item in cur])
            for jdx in range(idx + 1, len(clusters)):
                if used[jdx]:
                    continue
                center_j = circular_mean([float(item["bearing"]) for item in clusters[jdx]])
                if circular_diff(center_i, center_j) <= tol_deg:
                    cur.extend(clusters[jdx])
                    used[jdx] = True
                    center_i = circular_mean([float(item["bearing"]) for item in cur])
                    changed = True
            merged.append(cur)
        clusters = merged

    out: List[Dict[str, Any]] = []
    for cluster in clusters:
        known_sizes = sorted({str(item["cable_size_norm"]) for item in cluster if item.get("cable_size_norm")})
        network_classes = sorted({"TRUNK" if safe_int(item.get("is_trunk", 0), 0) == 1 else "FEEDER" for item in cluster})
        max_length = max(float(item.get("length", 0.0) or 0.0) for item in cluster) if cluster else 0.0
        total_length = sum(float(item.get("length", 0.0) or 0.0) for item in cluster)
        out.append(
            {
                "bearing": circular_mean([float(item["bearing"]) for item in cluster]),
                "records": cluster,
                "known_sizes": known_sizes,
                "network_classes": network_classes,
                "has_unknown_size": any(not item.get("cable_size_norm") for item in cluster),
                "max_length": max_length,
                "total_length": total_length,
            }
        )
    return out


def append_qa_flag(existing: str, flag: str) -> str:
    parts = [part for part in str(existing or "").split("|") if part]
    if flag and flag not in parts:
        parts.append(flag)
    return "|".join(parts)


def remove_qa_flag(existing: str, flag: str) -> str:
    parts = [part for part in str(existing or "").split("|") if part and part != flag]
    return "|".join(parts)


def normalize_reviewable_pole_type(value: Any) -> str:
    stem = base_type_from_code(value)
    return stem if stem in POLE_REVIEWABLE_TYPES else ""


def apply_classification_overrides(
    poles: gpd.GeoDataFrame,
    classification_overrides: Optional[Dict[str, Any]],
) -> gpd.GeoDataFrame:
    out = poles.copy()
    if out.empty or "pole_id" not in out.columns or not isinstance(classification_overrides, dict):
        return out

    overrides = {
        str(pid).strip(): normalize_reviewable_pole_type(raw)
        for pid, raw in classification_overrides.items()
        if str(pid).strip()
    }
    overrides = {pid: ptype for pid, ptype in overrides.items() if ptype}
    if not overrides:
        return out

    if "ptype_auto" not in out.columns:
        out["ptype_auto"] = [base_type_from_code(value) for value in out["ptype"]]
    if "ptype_user" not in out.columns:
        out["ptype_user"] = out["ptype_auto"].astype(str)
    if "ptype_src" not in out.columns:
        out["ptype_src"] = ["AUTO"] * len(out)
    if "ptype_ovrd" not in out.columns:
        out["ptype_ovrd"] = [0] * len(out)

    for row_idx, row in out.iterrows():
        pole_id = str(row.get("pole_id", "") or "").strip()
        requested = overrides.get(pole_id, "")
        if not requested:
            continue
        auto_type = normalize_reviewable_pole_type(row.get("ptype_auto", row.get("ptype", ""))) or base_type_from_code(row.get("ptype", ""))
        qa_flag = str(row.get("qa_flag", "") or "")

        out.at[row_idx, "ptype"] = requested
        out.at[row_idx, "ptype_user"] = requested
        out.at[row_idx, "ptype_src"] = "USER" if requested != auto_type else "AUTO"
        out.at[row_idx, "ptype_ovrd"] = 1 if requested != auto_type else 0

        if requested == "review":
            qa_flag = append_qa_flag(qa_flag, "MANUAL_REVIEW_REQUIRED")
        else:
            qa_flag = remove_qa_flag(qa_flag, "MANUAL_REVIEW_REQUIRED")

        if requested != auto_type:
            qa_flag = append_qa_flag(qa_flag, "USER_RECLASSIFIED")
        else:
            qa_flag = remove_qa_flag(qa_flag, "USER_RECLASSIFIED")
        out.at[row_idx, "qa_flag"] = qa_flag

    return out


def resolve_candidate_fields(columns: Iterable[str], candidates: Sequence[str]) -> List[str]:
    lookup = {str(col).lower(): col for col in columns}
    return [lookup[cand.lower()] for cand in candidates if cand.lower() in lookup]


def normalize_cable_size(value: Any) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "NULL"}:
        return None
    text = text.replace("MMÂ²", "MM2").replace("MM^2", "MM2")
    text = re.sub(r"[\s-]+", "", text)
    return text or None


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return int(default)
        if isinstance(value, str) and value.strip().upper() in {"", "NAN", "NONE", "NULL"}:
            return int(default)
        if pd.isna(value):
            return int(default)
        return int(float(value))
    except Exception:
        return int(default)


def cable_size_from_row(row: pd.Series, candidate_fields: Sequence[str]) -> Optional[str]:
    for field in candidate_fields:
        value = normalize_cable_size(row.get(field))
        if value:
            return value
    return None


def build_strtree(geoms: Sequence[Any]) -> Tuple[Optional[STRtree], List[Any]]:
    clean = [geom for geom in geoms if geom is not None and not geom.is_empty]
    if not clean:
        return None, []
    return STRtree(clean), clean


def tree_query_nearest_index(tree: STRtree, geom: Any) -> int:
    idx = tree.nearest(geom)
    if isinstance(idx, np.ndarray):
        return int(idx[0])
    return int(idx)


def tree_query_indices(tree: STRtree, geom: Any) -> List[int]:
    res = tree.query(geom)
    if isinstance(res, np.ndarray):
        return [int(x) for x in res.tolist()]
    return [int(x) for x in res]


def normalize_gu_points(gu: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gu.copy()
    geom_kinds = {str(kind) for kind in out.geom_type.dropna().unique()}
    if geom_kinds.issubset({"Point", "MultiPoint"}):
        out = out.explode(index_parts=False, ignore_index=True)
        records: List[Dict[str, Any]] = []
        for _, row in out.iterrows():
            attrs = row.drop(labels=[out.geometry.name]).to_dict()
            if isinstance(row.geometry, Point):
                records.append({**attrs, "geometry": row.geometry})
            elif isinstance(row.geometry, MultiPoint):
                for pt in row.geometry.geoms:
                    records.append({**attrs, "geometry": pt})
        return gpd.GeoDataFrame(records, geometry="geometry", crs=out.crs)

    out["geometry"] = out.geometry.representative_point()
    return gpd.GeoDataFrame(out, geometry="geometry", crs=out.crs)


def normalize_customer_points(customers: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = customers.copy()
    geom_kinds = {str(kind) for kind in out.geom_type.dropna().unique()}
    if geom_kinds.issubset({"Point", "MultiPoint"}):
        out = out.explode(index_parts=False, ignore_index=True)
        records: List[Dict[str, Any]] = []
        for _, row in out.iterrows():
            attrs = row.drop(labels=[out.geometry.name]).to_dict()
            if isinstance(row.geometry, Point):
                records.append({**attrs, "geometry": row.geometry})
            elif isinstance(row.geometry, MultiPoint):
                for pt in row.geometry.geoms:
                    records.append({**attrs, "geometry": pt})
        return gpd.GeoDataFrame(records, geometry="geometry", crs=out.crs)

    out["geometry"] = out.geometry.representative_point()
    return gpd.GeoDataFrame(out, geometry="geometry", crs=out.crs)


def extract_line_parts(geom: Any) -> List[LineString]:
    parts: List[LineString] = []
    if geom is None or geom.is_empty:
        return parts
    if isinstance(geom, LineString):
        if geom.length > 0:
            parts.append(geom)
    elif isinstance(geom, MultiLineString):
        for item in geom.geoms:
            parts.extend(extract_line_parts(item))
    elif isinstance(geom, GeometryCollection):
        for item in geom.geoms:
            parts.extend(extract_line_parts(item))
    return parts


def prepare_network_lines(trunk: gpd.GeoDataFrame, feeder: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    prepared_frames: List[gpd.GeoDataFrame] = []
    for source_layer, source_gdf, is_trunk in (("trunk", trunk, 1), ("feeder", feeder, 0)):
        work = source_gdf.copy().reset_index(drop=True)
        if work.empty:
            continue
        work["_orig_row_id"] = [f"{source_layer.upper()}_{idx + 1:06d}" for idx in range(len(work))]
        work = explode_lines(work).reset_index(drop=True)
        if work.empty:
            continue
        non_geom = [col for col in work.columns if col != work.geometry.name]
        size_fields = resolve_candidate_fields(non_geom, CABLE_SIZE_CANDIDATES)

        records: List[Dict[str, Any]] = []
        for _, row in work.iterrows():
            rec = row.drop(labels=[work.geometry.name]).to_dict()
            rec["source_layer"] = source_layer
            rec["source_feature_id"] = row["_orig_row_id"]
            rec["cable_size_norm"] = cable_size_from_row(row, size_fields)
            rec["is_trunk"] = is_trunk
            rec["geometry"] = row.geometry
            records.append(rec)

        if records:
            prepared_frames.append(gpd.GeoDataFrame(records, geometry="geometry", crs=work.crs))

    if not prepared_frames:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=trunk.crs or feeder.crs)

    merged = pd.concat(prepared_frames, ignore_index=True)
    out = gpd.GeoDataFrame(merged, geometry="geometry", crs=trunk.crs)
    out["line_uid"] = [f"L{idx + 1:06d}" for idx in range(len(out))]
    out["seg_len_m"] = out.length
    return out


def unique_points(points: Sequence[Point], precision: int = 8) -> List[Point]:
    seen = set()
    out: List[Point] = []
    for pt in points:
        key = (round(float(pt.x), precision), round(float(pt.y), precision))
        if key in seen:
            continue
        seen.add(key)
        out.append(Point(key[0], key[1]))
    return out


def build_network_node_points(lines: gpd.GeoDataFrame) -> List[Point]:
    all_union = unary_union(list(lines.geometry))
    pieces = extract_line_parts(all_union)
    if not pieces:
        return []

    endpoints: List[Point] = []
    for piece in pieces:
        endpoints.append(Point(piece.coords[0]))
        endpoints.append(Point(piece.coords[-1]))
    return unique_points(endpoints)


def build_noded_network(trunk: gpd.GeoDataFrame, feeder: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    source_lines = prepare_network_lines(trunk, feeder)
    node_points = build_network_node_points(source_lines)
    if not node_points:
        raise RuntimeError("No usable network line geometry found after merging trunk and feeder.")

    point_tree, point_geoms = build_strtree(node_points)
    split_tol = 1e-6
    records: List[Dict[str, Any]] = []

    for _, row in source_lines.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty or geom.length == 0:
            continue
        candidate_idxs = tree_query_indices(point_tree, geom.buffer(split_tol)) if point_tree else []
        distances: List[float] = []
        for idx in candidate_idxs:
            pt = point_geoms[idx]
            if geom.distance(pt) <= split_tol:
                distances.append(geom.project(pt))
        pieces = cut_line_by_distances(geom, distances, tol=split_tol)
        for piece in pieces:
            rec = row.drop(labels=[source_lines.geometry.name]).to_dict()
            rec["geometry"] = piece
            records.append(rec)

    if not records:
        raise RuntimeError("No usable network line geometry found after network noding.")

    out = gpd.GeoDataFrame(records, geometry="geometry", crs=trunk.crs).reset_index(drop=True)
    out["seg_src_id"] = [f"N{idx + 1:06d}" for idx in range(len(out))]
    out["seg_len_m"] = out.length
    return out


def dedupe_pole_markers(markers: Sequence[Dict[str, Any]], line_length: float, tol_m: float) -> List[Dict[str, Any]]:
    if not markers:
        return []

    ordered = sorted(markers, key=lambda item: (float(item["distance"]), int(item["pole_idx"])))
    out: List[Dict[str, Any]] = []
    for marker in ordered:
        dist = min(max(float(marker["distance"]), 0.0), float(line_length))
        pole_idx = int(marker["pole_idx"])
        if out and pole_idx == int(out[-1]["pole_idx"]) and abs(dist - float(out[-1]["distance"])) <= tol_m:
            continue
        if out and abs(dist - float(out[-1]["distance"])) <= tol_m:
            prev = out[-1]
            prev_dist = float(prev["distance"])
            if prev_dist <= tol_m:
                prev["distance"] = 0.0
            elif abs(line_length - prev_dist) <= tol_m:
                prev["distance"] = float(line_length)
            continue
        out.append({"distance": dist, "pole_idx": pole_idx, "point": marker["point"]})

    for marker in out:
        dist = float(marker["distance"])
        if dist <= tol_m:
            marker["distance"] = 0.0
        elif abs(line_length - dist) <= tol_m:
            marker["distance"] = float(line_length)
    return out


def apply_analysis_geometry(poles: gpd.GeoDataFrame, analysis_poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = poles.copy()
    out["orig_x"] = [float(geom.x) if isinstance(geom, Point) else np.nan for geom in poles.geometry]
    out["orig_y"] = [float(geom.y) if isinstance(geom, Point) else np.nan for geom in poles.geometry]
    out["snap_x"] = [float(geom.x) if isinstance(geom, Point) else np.nan for geom in analysis_poles.geometry]
    out["snap_y"] = [float(geom.y) if isinstance(geom, Point) else np.nan for geom in analysis_poles.geometry]
    out["snap_m"] = [float(value) for value in analysis_poles["snap_m"]]
    out["on_net"] = [int(value) for value in analysis_poles["on_net"]]
    out["geom_src"] = ["SNAPPED" if int(value) == 1 else "ORIGINAL" for value in analysis_poles["on_net"]]
    out.geometry = [
        analysis_poles.geometry.iloc[idx] if int(analysis_poles.iloc[idx]["on_net"]) == 1 else poles.geometry.iloc[idx]
        for idx in range(len(out))
    ]
    return out


def cluster_nearby_points(points: Sequence[Point], tol_m: float) -> List[List[int]]:
    if not points:
        return []
    tree, tree_points = build_strtree(points)
    if tree is None:
        return []

    graph = nx.Graph()
    graph.add_nodes_from(range(len(points)))
    for idx, pt in enumerate(points):
        for other_idx in tree_query_indices(tree, pt.buffer(tol_m)):
            if other_idx <= idx:
                continue
            if pt.distance(tree_points[other_idx]) <= tol_m:
                graph.add_edge(idx, other_idx)
    return [sorted(component) for component in nx.connected_components(graph)]


def resolve_source_poles(
    poles: gpd.GeoDataFrame,
    network: gpd.GeoDataFrame,
    snap_tol_m: float,
    duplicate_tol_m: float,
    log: Callable[[str], None],
) -> gpd.GeoDataFrame:
    line_tree, line_geoms = build_strtree(list(network.geometry))
    if line_tree is None:
        raise RuntimeError("No network line geometry available for pole analysis.")

    records: List[Dict[str, Any]] = []
    on_net_indices: List[int] = []
    snapped_points: List[Point] = []

    for idx, row in poles.reset_index(drop=True).iterrows():
        geom = row.geometry
        nearest_idx = tree_query_nearest_index(line_tree, geom)
        nearest_line = line_geoms[nearest_idx]
        nearest_pt = nearest_points(geom, nearest_line)[1]
        snap_dist = float(geom.distance(nearest_pt))
        on_net = int(snap_dist <= snap_tol_m)
        qa_flag = ""
        res_stat = "RESOLVED"
        res_reason = ""
        node_id = ""
        dup_grp = ""
        keep_cls = 1

        if on_net:
            snapped_geom = nearest_pt
            on_net_indices.append(idx)
            snapped_points.append(nearest_pt)
        else:
            snapped_geom = geom
            keep_cls = 0
            qa_flag = "POLE_OFF_NETWORK"
            res_stat = "OFF_NETWORK"
            res_reason = "POLE_OFF_NETWORK"
            log(
                f"Warning: pole {idx + 1} is {snap_dist:.3f} m from the nearest network line; "
                "excluded from classification and kept in QA outputs."
            )

        record = row.drop(labels=[poles.geometry.name]).to_dict()
        record.update(
            {
                "geometry": geom,
                "src_idx": int(idx + 1),
                "orig_x": float(geom.x) if isinstance(geom, Point) else np.nan,
                "orig_y": float(geom.y) if isinstance(geom, Point) else np.nan,
                "snap_x": float(snapped_geom.x) if isinstance(snapped_geom, Point) else np.nan,
                "snap_y": float(snapped_geom.y) if isinstance(snapped_geom, Point) else np.nan,
                "snap_m": snap_dist,
                "on_net": on_net,
                "node_id": node_id,
                "dup_grp": dup_grp,
                "keep_cls": keep_cls,
                "res_stat": res_stat,
                "res_reason": res_reason,
                "qa_flag": qa_flag,
                "auth_pid": "",
                "auth_type": "",
            }
        )
        records.append(record)

    resolved = gpd.GeoDataFrame(records, geometry="geometry", crs=poles.crs)
    if on_net_indices:
        local_components = cluster_nearby_points(snapped_points, duplicate_tol_m)
        for comp_num, local_component in enumerate(local_components, start=1):
            source_component = [on_net_indices[local_idx] for local_idx in local_component]
            node_id = f"N{comp_num:06d}"
            dup_grp = f"D{comp_num:06d}" if len(source_component) > 1 else ""
            keep_idx = min(
                source_component,
                key=lambda src_idx: (
                    float(resolved.iloc[src_idx]["snap_m"]),
                    int(resolved.iloc[src_idx]["src_idx"]),
                ),
            )
            for src_idx in source_component:
                resolved.at[src_idx, "node_id"] = node_id
                resolved.at[src_idx, "dup_grp"] = dup_grp
                resolved.at[src_idx, "keep_cls"] = int(src_idx == keep_idx)
                if len(source_component) > 1:
                    if src_idx == keep_idx:
                        resolved.at[src_idx, "res_stat"] = "RESOLVED_PRIMARY"
                        resolved.at[src_idx, "res_reason"] = "DUPLICATE_CLUSTER_PRIMARY"
                        resolved.at[src_idx, "qa_flag"] = append_qa_flag(
                            resolved.iloc[src_idx]["qa_flag"], "DUPLICATE_CLUSTER_PRIMARY"
                        )
                    else:
                        resolved.at[src_idx, "res_stat"] = "DUPLICATE_SUPPRESSED"
                        resolved.at[src_idx, "res_reason"] = "SAME_NODE_NEAR_DUPLICATE"
                        resolved.at[src_idx, "qa_flag"] = append_qa_flag(
                            resolved.iloc[src_idx]["qa_flag"], "DUPLICATE_SUPPRESSED"
                        )

    return resolved


def build_authoritative_pole_sets(source_poles: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    retained = source_poles[(source_poles["on_net"] == 1) & (source_poles["keep_cls"] == 1)].copy().reset_index(drop=True)
    if retained.empty:
        raise RuntimeError("No on-network poles remain after pole resolution. Check the input pole layer against the network geometry.")

    retained_original = retained.copy()
    retained_analysis = retained.copy()
    retained_analysis.geometry = [Point(float(row["snap_x"]), float(row["snap_y"])) for _, row in retained.iterrows()]
    retained_analysis["qa_flag"] = retained_analysis["qa_flag"].fillna("")
    return retained_original, retained_analysis


def enrich_source_poles_with_authoritative_results(
    source_poles: gpd.GeoDataFrame,
    authoritative_poles: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    out = source_poles.copy()
    out = out.drop(
        columns=[col for col in ["auth_pid", "auth_type", "auth_label", "auth_sup", "auth_drill", "auth_pme"] if col in out.columns]
    )
    merge_cols = [
        "node_id",
        "pole_id",
        "ptype",
        EXACT_FIELDS["Final_pole_type"],
        EXACT_FIELDS["Support_Required"],
        EXACT_FIELDS["Drilling_Required"],
        EXACT_FIELDS["Final_PME"],
    ]
    available_cols = [col for col in merge_cols if col in authoritative_poles.columns]
    if "node_id" not in available_cols:
        return out

    joined = authoritative_poles[available_cols].rename(
        columns={
            "pole_id": "auth_pid",
            "ptype": "auth_type",
            EXACT_FIELDS["Final_pole_type"]: "auth_label",
            EXACT_FIELDS["Support_Required"]: "auth_sup",
            EXACT_FIELDS["Drilling_Required"]: "auth_drill",
            EXACT_FIELDS["Final_PME"]: "auth_pme",
        }
    )
    out = out.merge(joined, on="node_id", how="left", suffixes=("", "_auth"))
    for col in ["auth_pid", "auth_type", "auth_label", "auth_sup", "auth_drill", "auth_pme"]:
        if col in out.columns:
            out[col] = out[col].fillna("")
    return out


def summarize_customer_service(
    customer_points: gpd.GeoDataFrame,
    network: gpd.GeoDataFrame,
    service_cable: Optional[gpd.GeoDataFrame],
    snap_tol_m: float,
) -> Dict[str, float]:
    line_frames: List[gpd.GeoDataFrame] = []
    if network is not None and not network.empty:
        line_frames.append(network[["geometry"]].copy())
    if service_cable is not None and not service_cable.empty:
        service_lines = explode_lines(service_cable.copy())
        if not service_lines.empty:
            line_frames.append(service_lines[["geometry"]].copy())

    if not line_frames:
        return {"served": 0.0, "outlying": float(len(customer_points))}

    reference_lines = gpd.GeoDataFrame(pd.concat(line_frames, ignore_index=True), geometry="geometry", crs=line_frames[0].crs)
    line_tree, line_geoms = build_strtree(list(reference_lines.geometry))
    if line_tree is None:
        return {"served": 0.0, "outlying": float(len(customer_points))}

    served = 0
    outlying = 0
    for geom in customer_points.geometry:
        idx = tree_query_nearest_index(line_tree, geom)
        nearest_line = line_geoms[idx]
        nearest_pt = nearest_points(geom, nearest_line)[1]
        dist = geom.distance(nearest_pt)
        if dist <= snap_tol_m:
            served += 1
        else:
            outlying += 1
    return {"served": float(served), "outlying": float(outlying)}


def cut_line_by_distances(line: LineString, distances: Sequence[float], tol: float = 1e-8) -> List[LineString]:
    if line.length == 0:
        return []
    effective_tol = max(float(tol), 1e-4)
    dists = sorted(set(float(dist) for dist in distances if effective_tol < dist < line.length - effective_tol))
    if not dists:
        return [line]
    pieces: List[LineString] = []
    prev = 0.0
    for dist in dists:
        seg = substring(line, prev, dist)
        for piece in extract_line_parts(seg):
            if piece.length > effective_tol:
                pieces.append(piece)
        prev = dist
    seg = substring(line, prev, line.length)
    for piece in extract_line_parts(seg):
        if piece.length > effective_tol:
            pieces.append(piece)
    return pieces


def split_lines_at_poles(lines: gpd.GeoDataFrame, poles: gpd.GeoDataFrame, split_tol_m: float) -> gpd.GeoDataFrame:
    active_pole_ids = [int(idx) for idx, row in poles.iterrows() if safe_int(row.get("on_net", 0), 0) == 1]
    active_pole_geoms = [poles.geometry.iloc[idx] for idx in active_pole_ids]
    pole_tree, pole_geoms = build_strtree(active_pole_geoms)
    records: List[Dict[str, Any]] = []
    effective_tol = max(float(split_tol_m), 0.05)

    for _, row in lines.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        parts = [geom] if isinstance(geom, LineString) else list(geom.geoms)
        for part in parts:
            if part.length == 0:
                continue
            candidate_idxs = tree_query_indices(pole_tree, part.buffer(split_tol_m)) if pole_tree else []
            markers: List[Dict[str, Any]] = []
            for local_idx in candidate_idxs:
                pole_pt = pole_geoms[local_idx]
                if part.distance(pole_pt) <= split_tol_m:
                    markers.append(
                        {
                            "distance": float(part.project(pole_pt)),
                            "pole_idx": active_pole_ids[local_idx],
                            "point": pole_pt,
                        }
                    )
            markers = dedupe_pole_markers(markers, float(part.length), effective_tol)
            if not markers:
                continue

            anchors: List[Dict[str, Any]] = [{"distance": 0.0, "pole_idx": None, "point": Point(part.coords[0])}]
            anchors.extend(markers)
            anchors.append({"distance": float(part.length), "pole_idx": None, "point": Point(part.coords[-1])})

            for start_marker, end_marker in zip(anchors[:-1], anchors[1:]):
                start_dist = float(start_marker["distance"])
                end_dist = float(end_marker["distance"])
                start_idx = start_marker.get("pole_idx")
                end_idx = end_marker.get("pole_idx")
                if start_idx is None and end_idx is None:
                    continue
                if start_idx is not None and end_idx is not None and int(start_idx) == int(end_idx):
                    continue
                if abs(end_dist - start_dist) <= effective_tol:
                    continue
                if end_dist < start_dist:
                    start_dist, end_dist = end_dist, start_dist
                    start_idx, end_idx = end_idx, start_idx
                seg = substring(part, start_dist, end_dist)
                for piece in extract_line_parts(seg):
                    if piece.length <= effective_tol:
                        continue
                    rec = row.drop(labels=[lines.geometry.name]).to_dict()
                    rec["geometry"] = piece
                    rec["start_pole_idx"] = int(start_idx) if start_idx is not None else None
                    rec["end_pole_idx"] = int(end_idx) if end_idx is not None else None
                    records.append(rec)

    if not records:
        return gpd.GeoDataFrame(
            columns=list(lines.columns) + ["start_pole_idx", "end_pole_idx"],
            geometry="geometry",
            crs=lines.crs,
        )

    segs = gpd.GeoDataFrame(records, geometry="geometry", crs=lines.crs).reset_index(drop=True)
    segs["seg_id"] = [f"S{idx + 1:06d}" for idx in range(len(segs))]
    segs["seg_len_m"] = segs.length
    return segs


def segment_endpoint_bearings(seg: LineString, start_pt: Point, end_pt: Point, eps: float = 0.25) -> Tuple[float, float]:
    if seg.length == 0:
        return 0.0, 0.0
    dist = min(max(eps, seg.length * 0.05), seg.length / 2.0)
    p0 = seg.interpolate(dist)
    p1 = seg.interpolate(seg.length - dist)
    a0 = angle_of_vector(p0.x - start_pt.x, p0.y - start_pt.y)
    a1 = angle_of_vector(p1.x - end_pt.x, p1.y - end_pt.y)
    return a0, a1


def segment_single_endpoint_bearing(seg: LineString, pole_pt: Point, *, at_start: bool, eps: float = 0.25) -> float:
    if seg.length == 0:
        return 0.0
    dist = min(max(eps, seg.length * 0.05), seg.length / 2.0)
    ref = seg.interpolate(dist if at_start else seg.length - dist)
    return angle_of_vector(ref.x - pole_pt.x, ref.y - pole_pt.y)


def build_pole_incidence(
    analysis_poles: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
) -> Tuple[Dict[int, List[Dict[str, Any]]], List[Tuple[int, int, Dict[str, Any]]], List[str]]:
    incidence: Dict[int, List[Dict[str, Any]]] = {idx: [] for idx in range(len(analysis_poles))}
    edge_records: List[Tuple[int, int, Dict[str, Any]]] = []
    qa_messages: List[str] = []

    for _, row in segments.iterrows():
        seg = row.geometry
        if seg is None or seg.is_empty or seg.length == 0:
            continue
        start_raw = row.get("start_pole_idx")
        end_raw = row.get("end_pole_idx")
        start_missing = start_raw is None or pd.isna(start_raw)
        end_missing = end_raw is None or pd.isna(end_raw)
        if start_missing and end_missing:
            qa_messages.append(f"Segment {row['seg_id']} is missing pole linkage after splitting.")
            continue
        base_record = {
            "seg_id": row["seg_id"],
            "is_trunk": safe_int(row.get("is_trunk", 0), 0),
            "length": float(seg.length),
            "source_layer": row.get("source_layer"),
            "source_feature_id": row.get("source_feature_id"),
            "line_uid": row.get("line_uid"),
            "cable_size_norm": row.get("cable_size_norm"),
        }
        if not start_missing and not end_missing:
            s_idx = int(start_raw)
            e_idx = int(end_raw)
            if s_idx == e_idx:
                continue
            start_pt = analysis_poles.geometry.iloc[s_idx]
            end_pt = analysis_poles.geometry.iloc[e_idx]
            a0, a1 = segment_endpoint_bearings(seg, start_pt, end_pt)
            incidence[s_idx].append({**base_record, "bearing": a0})
            incidence[e_idx].append({**base_record, "bearing": a1})
            edge_records.append((s_idx, e_idx, {"seg_id": row["seg_id"], "length": float(seg.length), "is_trunk": safe_int(row.get("is_trunk", 0), 0)}))
            continue

        pole_idx = int(end_raw) if start_missing else int(start_raw)
        pole_pt = analysis_poles.geometry.iloc[pole_idx]
        bearing = segment_single_endpoint_bearing(seg, pole_pt, at_start=not start_missing)
        incidence[pole_idx].append({**base_record, "bearing": bearing, "one_pole_segment": 1})
        qa_messages.append(
            f"Segment {row['seg_id']} has one pole endpoint; counted for pole classification but excluded from pole-to-pole graph."
        )

    return incidence, edge_records, qa_messages


def classify_poles(
    original_poles: gpd.GeoDataFrame,
    analysis_poles: gpd.GeoDataFrame,
    incidence: Dict[int, List[Dict[str, Any]]],
) -> gpd.GeoDataFrame:
    tol = float(RULES["dir_merge_deg"])
    straight_min = 180.0 - float(RULES["straight_pair_tol_deg"])
    four_axis_tol = float(RULES["four_axis_tol_deg"])
    inter_min = float(RULES["inter_min_deg"])
    section_min = float(RULES["section_min_deg"])
    artifact_branch_tol = float(RULES["artifact_branch_tol_m"])

    out = original_poles.copy()
    ptypes: List[str] = []
    degs: List[int] = []
    angs: List[Optional[float]] = []
    branch_angs: List[Optional[float]] = []
    four_ok_flags: List[int] = []
    tri_balanced_flags: List[int] = []
    size_override_flags: List[int] = []
    size_eval_ok_flags: List[int] = []
    qa_flags: List[str] = []

    for idx in range(len(out)):
        raws = incidence.get(idx, [])
        raw_direction_clusters = cluster_incident_records(raws, tol)
        ignored_short = [cluster for cluster in raw_direction_clusters if float(cluster.get("max_length", 0.0)) < artifact_branch_tol]
        direction_clusters = [cluster for cluster in raw_direction_clusters if float(cluster.get("max_length", 0.0)) >= artifact_branch_tol]
        bearings = [float(cluster["bearing"]) for cluster in direction_clusters]
        network_classes_here = {
            str(network_class).strip().upper()
            for cluster in direction_clusters
            for network_class in (cluster.get("network_classes") or [])
            if str(network_class).strip()
        }
        trunk_feeder_converge = "TRUNK" in network_classes_here and "FEEDER" in network_classes_here
        deg = len(direction_clusters)
        ptype = "review"
        ang_deg: Optional[float] = None
        branch_deg: Optional[float] = None
        four_ok = 0
        tri_balanced = 0
        size_override = 0
        size_eval_ok = 1
        qa = analysis_poles.iloc[idx].get("qa_flag", "") or ""
        if ignored_short:
            qa = append_qa_flag(qa, "IGNORED_SHORT_BRANCH")
        if any(safe_int(record.get("one_pole_segment", 0), 0) == 1 for record in raws):
            qa = append_qa_flag(qa, "ONE_POLE_NETWORK_SEGMENT")

        if int(analysis_poles.iloc[idx].get("on_net", 0)) != 1:
            qa = append_qa_flag(qa, "MANUAL_REVIEW_REQUIRED")
        elif deg == 0:
            qa = append_qa_flag(qa, "DEGREE_0_INVALID")
            qa = append_qa_flag(qa, "MANUAL_REVIEW_REQUIRED")
        elif deg == 1:
            ptype = "term"
        elif deg == 2:
            incomplete_size_eval = any(cluster["has_unknown_size"] or not cluster["known_sizes"] for cluster in direction_clusters)
            if incomplete_size_eval:
                if trunk_feeder_converge:
                    size_override = 1
                    ptype = "sect"
                    size_eval_ok = 0
                    qa = append_qa_flag(qa, "SIZE_INFERRED_FROM_LINE_CLASS")
                else:
                    size_eval_ok = 0
                    qa = append_qa_flag(qa, "SIZE_OVERRIDE_NOT_EVALUATED")
            else:
                all_sizes = sorted({size for cluster in direction_clusters for size in cluster["known_sizes"]})
                if len(all_sizes) >= 2:
                    size_override = 1
                    ptype = "sect"

            if ptype != "sect":
                ang_deg = alignment_angle(bearings[0], bearings[1])
                if ang_deg >= inter_min:
                    ptype = "inter"
                elif ang_deg >= section_min:
                    ptype = "sect"
                else:
                    ptype = "review"
                    qa = append_qa_flag(qa, "TWO_WAY_ANGLE_LT_60")
                    qa = append_qa_flag(qa, "MANUAL_REVIEW_REQUIRED")
        elif deg == 3:
            incomplete_size_eval = any(cluster["has_unknown_size"] or not cluster["known_sizes"] for cluster in direction_clusters)
            if incomplete_size_eval:
                size_eval_ok = 0
                if trunk_feeder_converge:
                    size_override = 1
                    qa = append_qa_flag(qa, "SIZE_INFERRED_FROM_LINE_CLASS")
                else:
                    qa = append_qa_flag(qa, "SIZE_OVERRIDE_NOT_EVALUATED")
            else:
                all_sizes = sorted({size for cluster in direction_clusters for size in cluster["known_sizes"]})
                if len(all_sizes) >= 2:
                    size_override = 1

            pair_angles = [(a_idx, b_idx, alignment_angle(bearings[a_idx], bearings[b_idx])) for a_idx in range(3) for b_idx in range(a_idx + 1, 3)]
            tri_balanced = int(
                all(abs(angle - float(RULES["tri_bal_target_deg"])) <= float(RULES["tri_bal_tol_deg"]) for _, _, angle in pair_angles)
            )

            if ptype != "tri":
                straight_pairs = [(a_idx, b_idx, angle) for a_idx, b_idx, angle in pair_angles if angle >= straight_min]
                if len(straight_pairs) > 1:
                    best_pair = max(
                        straight_pairs,
                        key=lambda pair: float(direction_clusters[pair[0]].get("max_length", 0.0))
                        + float(direction_clusters[pair[1]].get("max_length", 0.0)),
                    )
                    ptype = "toff"
                    qa = append_qa_flag(qa, "TOFF_RESOLVED_BY_LENGTH")
                    a_idx, b_idx, _ = best_pair
                    branch_idx = next(item for item in range(3) if item not in {a_idx, b_idx})
                    branch_deg = min(
                        alignment_angle(bearings[branch_idx], bearings[a_idx]),
                        alignment_angle(bearings[branch_idx], bearings[b_idx]),
                    )
                elif len(straight_pairs) == 1:
                    ptype = "toff"
                    a_idx, b_idx, _ = straight_pairs[0]
                    branch_idx = next(item for item in range(3) if item not in {a_idx, b_idx})
                    branch_deg = min(
                        alignment_angle(bearings[branch_idx], bearings[a_idx]),
                        alignment_angle(bearings[branch_idx], bearings[b_idx]),
                    )
                else:
                    ptype = "tri"
        elif deg == 4:
            pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
            valid_cross = False
            for first_pair, second_pair in pairings:
                ang_a = alignment_angle(bearings[first_pair[0]], bearings[first_pair[1]])
                ang_b = alignment_angle(bearings[second_pair[0]], bearings[second_pair[1]])
                if ang_a < straight_min or ang_b < straight_min:
                    continue
                axis_a = axis_mean([bearings[first_pair[0]], bearings[first_pair[1]]])
                axis_b = axis_mean([bearings[second_pair[0]], bearings[second_pair[1]]])
                axis_diff = abs(axis_a - axis_b)
                axis_diff = min(axis_diff, 180.0 - axis_diff)
                if abs(axis_diff - 90.0) <= four_axis_tol:
                    valid_cross = True
                    break
            if valid_cross:
                ptype = "four"
                four_ok = 1
            else:
                ptype = "review"
                qa = append_qa_flag(qa, "INVALID_FOUR_WAY_GEOMETRY")
                qa = append_qa_flag(qa, "MANUAL_REVIEW_REQUIRED")
        else:
            ptype = "review"
            qa = append_qa_flag(qa, "DEGREE_GT_4")
            qa = append_qa_flag(qa, "MANUAL_REVIEW_REQUIRED")

        if ptype == "review" and "MANUAL_REVIEW_REQUIRED" not in qa.split("|"):
            qa = append_qa_flag(qa, "MANUAL_REVIEW_REQUIRED")

        ptypes.append(ptype)
        degs.append(deg)
        angs.append(ang_deg)
        branch_angs.append(branch_deg)
        four_ok_flags.append(four_ok)
        tri_balanced_flags.append(tri_balanced)
        size_override_flags.append(size_override)
        size_eval_ok_flags.append(size_eval_ok)
        qa_flags.append(qa)

    if "pole_id" not in out.columns:
        out["pole_id"] = [f"P{idx + 1:06d}" for idx in range(len(out))]
    else:
        pole_ids = out["pole_id"].astype(str).tolist()
        filled: List[str] = []
        for idx, pid in enumerate(pole_ids, start=1):
            text = str(pid or "").strip()
            filled.append(text or f"P{idx:06d}")
        out["pole_id"] = filled

    out["ptype"] = ptypes
    out["deg"] = degs
    out["ang_deg"] = angs
    out["branch_deg"] = branch_angs
    out["four_ok"] = four_ok_flags
    out["tri_bal"] = tri_balanced_flags
    out["size_ovrd"] = size_override_flags
    out["size_eval"] = size_eval_ok_flags
    out["qa_flag"] = qa_flags
    out[EXACT_FIELDS["Final_pole_type"]] = [POLE_LABELS[ptype] for ptype in ptypes]
    return apply_analysis_geometry(out, analysis_poles)


def add_support_and_drilling_flags(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    inter_sup = float(RULES["inter_support_deg"])
    toff_drill = float(RULES["toff_drill_deg"])

    out = poles.copy()
    support_flags: List[str] = []
    drill_flags: List[str] = []

    for _, row in out.iterrows():
        ptype = row["ptype"]
        support = "N"
        drill = "N"

        if ptype == "review":
            support = "REVIEW"
            drill = "REVIEW"
        elif ptype == "term":
            support = "Y"
            drill = "N"
        elif ptype == "inter":
            ang = row["ang_deg"]
            support = "Y" if pd.notna(ang) and float(ang) < inter_sup else "N"
            drill = "N"
        elif ptype == "sect":
            support = "Y"
            drill = "Y"
        elif ptype == "toff":
            support = "Y"
            branch_deg = row.get("branch_deg")
            drill = "Y" if pd.notna(branch_deg) and float(branch_deg) < toff_drill else "N"
        elif ptype == "tri":
            support = "N" if safe_int(row.get("tri_bal", 0), 0) == 1 else "Y"
            drill = "Y"
        elif ptype == "four":
            support = "N"
            drill = "N"

        support_flags.append(support)
        drill_flags.append(drill)

    out[EXACT_FIELDS["Support_Required"]] = support_flags
    out[EXACT_FIELDS["Drilling_Required"]] = drill_flags
    return out


def build_graph(num_poles: int, edge_records: List[Tuple[int, int, Dict[str, Any]]]) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(num_poles))
    for u_idx, v_idx, data in edge_records:
        length = float(data.get("length", 0.0))
        if graph.has_edge(u_idx, v_idx):
            if length < graph[u_idx][v_idx].get("length", float("inf")):
                graph[u_idx][v_idx].update(data)
        else:
            graph.add_edge(u_idx, v_idx, **data)
    return graph


def resolve_root_candidates_by_id(
    root_pole_ids: Optional[Sequence[str]],
    source_poles: gpd.GeoDataFrame,
    poles: gpd.GeoDataFrame,
) -> Tuple[List[Tuple[int, float, str]], List[str]]:
    if not root_pole_ids:
        return [], []

    candidates: List[Tuple[int, float, str]] = []
    missing: List[str] = []
    pole_idx_by_pid = {str(pid).strip(): idx for idx, pid in enumerate(poles["pole_id"].astype(str).tolist())} if "pole_id" in poles.columns else {}
    pole_idx_by_node = {str(node).strip(): idx for idx, node in enumerate(poles["node_id"].astype(str).tolist())} if "node_id" in poles.columns else {}

    source_pid_to_node: Dict[str, str] = {}
    if "pole_id" in source_poles.columns and "node_id" in source_poles.columns:
        for _, row in source_poles.iterrows():
            pid = str(row.get("pole_id", "")).strip()
            node = str(row.get("node_id", "")).strip()
            if pid and node:
                source_pid_to_node[pid] = node

    seen: set[str] = set()
    for raw_pid in root_pole_ids:
        pid = str(raw_pid or "").strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        if pid in pole_idx_by_pid:
            candidates.append((int(pole_idx_by_pid[pid]), 0.0, f"STAGE10_ROOT:{pid}"))
            continue
        node_id = source_pid_to_node.get(pid, "")
        if node_id and node_id in pole_idx_by_node:
            candidates.append((int(pole_idx_by_node[node_id]), 0.0, f"STAGE10_ROOT_NODE:{pid}->{node_id}"))
            continue
        missing.append(pid)
    return candidates, missing


def nearest_root_poles(gu_points: gpd.GeoDataFrame, poles: gpd.GeoDataFrame) -> List[Tuple[int, float]]:
    pole_tree, pole_geoms = build_strtree(list(poles.geometry))
    if pole_tree is None:
        return []
    roots: List[Tuple[int, float]] = []
    for _, row in gu_points.iterrows():
        idx = tree_query_nearest_index(pole_tree, row.geometry)
        dist = row.geometry.distance(pole_geoms[idx])
        roots.append((idx, float(dist)))
    return roots


def select_component_roots(
    graph: nx.Graph,
    poles: gpd.GeoDataFrame,
    source_poles: gpd.GeoDataFrame,
    gu_points: gpd.GeoDataFrame,
    root_pole_ids: Optional[Sequence[str]],
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Tuple[int, float]], str]:
    stage_candidates, missing_stage_roots = resolve_root_candidates_by_id(root_pole_ids, source_poles, poles)
    nearest_candidates = nearest_root_poles(gu_points, poles)
    if missing_stage_roots and log is not None:
        log(f"PME root IDs not found in authoritative graph: {', '.join(missing_stage_roots)}")

    selected: List[Tuple[int, float]] = []
    selected_by_component: Dict[frozenset, Tuple[int, float]] = {}
    root_mode = "GU_NEAREST_FALLBACK"

    for comp in (set(component) for component in nx.connected_components(graph)):
        comp_key = frozenset(comp)
        stage_in_comp = [item for item in stage_candidates if item[0] in comp]
        if stage_in_comp:
            idx, dist, reason = stage_in_comp[0]
            selected_by_component[comp_key] = (idx, dist)
            root_mode = "STAGE10_ROOT"
            if log is not None:
                pole_id = str(poles.iloc[idx].get("pole_id", idx + 1))
                log(f"PME component root -> {pole_id} ({reason})")
            continue

        nearest_in_comp = [item for item in nearest_candidates if item[0] in comp]
        if nearest_in_comp:
            idx, dist = min(nearest_in_comp, key=lambda item: item[1])
            selected_by_component[comp_key] = (idx, dist)
            if log is not None:
                pole_id = str(poles.iloc[idx].get("pole_id", idx + 1))
                log(f"PME component root -> {pole_id} (GU_NEAREST, dist={dist:.3f} m)")
            continue

        idx = min(comp)
        selected_by_component[comp_key] = (idx, 0.0)
        if log is not None:
            pole_id = str(poles.iloc[idx].get("pole_id", idx + 1))
            log(f"PME component root -> {pole_id} (COMPONENT_MIN_FALLBACK)")

    for comp_key in selected_by_component:
        selected.append(selected_by_component[comp_key])
    return selected, root_mode


def assign_pme_flags(graph: nx.Graph, root_candidates: List[Tuple[int, float]], interval: int) -> Dict[int, str]:
    pme: Dict[int, str] = {node: "N" for node in graph.nodes}
    if not graph.nodes:
        return pme

    component_roots: Dict[frozenset, int] = {}
    components = [set(component) for component in nx.connected_components(graph)]
    for comp in components:
        candidates = [(node, dist) for node, dist in root_candidates if node in comp]
        if candidates:
            chosen = min(candidates, key=lambda item: item[1])[0]
        else:
            chosen = min(comp)
        component_roots[frozenset(comp)] = chosen

    def walk(tree: nx.DiGraph, node: int, count: int) -> None:
        if count % interval == 0:
            pme[node] = "Y"
        children = list(tree.successors(node))
        if not children:
            return
        if len(children) == 1:
            walk(tree, children[0], count + 1)
        else:
            for child in children:
                walk(tree, child, 1)

    for comp_key, root in component_roots.items():
        sub = graph.subgraph(set(comp_key)).copy()
        tree = nx.bfs_tree(sub, source=root)
        walk(tree, root, 1)
    return pme


def detect_field(columns: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    lookup = {str(col).lower(): col for col in columns}
    for cand in candidates:
        if cand.lower() in lookup:
            return lookup[cand.lower()]
    return None


def build_gu_rows(gu_points: gpd.GeoDataFrame) -> List[Dict[str, Any]]:
    non_geom = [col for col in gu_points.columns if col != gu_points.geometry.name]
    if not non_geom:
        return [{"Item": "GU_FEATURES", "Description": "GU features", "Unit": "No.", "Quantity": float(len(gu_points))}]

    group_field = detect_field(non_geom, GU_GROUP_CANDIDATES)
    qty_field = detect_field(non_geom, GU_QTY_CANDIDATES)
    if group_field:
        work = gu_points.copy()
        work[group_field] = work[group_field].fillna("GU")
        if qty_field and pd.api.types.is_numeric_dtype(work[qty_field]):
            grouped = work.groupby(group_field, dropna=False)[qty_field].sum().reset_index()
            return [
                {
                    "Item": f"GU_{str(row[group_field]).upper()}",
                    "Description": f"GU {row[group_field]}",
                    "Unit": "No.",
                    "Quantity": float(row[qty_field]),
                }
                for _, row in grouped.iterrows()
            ]
        grouped = work.groupby(group_field, dropna=False).size().reset_index(name="qty")
        return [
            {
                "Item": f"GU_{str(row[group_field]).upper()}",
                "Description": f"GU {row[group_field]}",
                "Unit": "No.",
                "Quantity": float(row["qty"]),
            }
            for _, row in grouped.iterrows()
        ]

    return [{"Item": "GU_FEATURES", "Description": "GU features", "Unit": "No.", "Quantity": float(len(gu_points))}]


def count_point_features(points: Optional[gpd.GeoDataFrame]) -> int:
    if points is None or points.empty:
        return 0

    def _count_geom(geom: Any) -> int:
        if geom is None or getattr(geom, "is_empty", True):
            return 0
        if isinstance(geom, Point):
            return 1
        if isinstance(geom, MultiPoint):
            return int(len(geom.geoms))
        if isinstance(geom, GeometryCollection):
            return int(sum(_count_geom(part) for part in geom.geoms))
        return 0

    try:
        return int(sum(_count_geom(geom) for geom in points.geometry))
    except Exception:
        return int(len(points))


def ready_support_layer(layer: Optional[gpd.GeoDataFrame]) -> Optional[gpd.GeoDataFrame]:
    if layer is None or layer.empty or "manual_req" not in layer.columns:
        return layer
    try:
        flags = pd.to_numeric(layer["manual_req"], errors="coerce").fillna(0).astype(int)
        return layer.loc[flags != 1].copy()
    except Exception:
        return layer


def build_boq(
    poles: gpd.GeoDataFrame,
    network: gpd.GeoDataFrame,
    gu_points: gpd.GeoDataFrame,
    service_cable: Optional[gpd.GeoDataFrame] = None,
    support_cable: Optional[gpd.GeoDataFrame] = None,
    customer_summary: Optional[Dict[str, float]] = None,
    support_points: Optional[gpd.GeoDataFrame] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    pole_type_series = poles["ptype_base"].astype(str) if "ptype_base" in poles.columns else poles["ptype"].astype(str)
    pole_type_final = poles["ptype_fin"].astype(str) if "ptype_fin" in poles.columns else poles["ptype"].astype(str)
    trunk_len = float(network.loc[network["is_trunk"] == 1].length.sum()) if network is not None and not network.empty else 0.0
    feeder_len = float(network.loc[network["is_trunk"] == 0].length.sum()) if network is not None and not network.empty else 0.0
    service_len = (
        float(explode_lines(service_cable.copy()).length.sum()) if service_cable is not None and not service_cable.empty else 0.0
    )
    support_cable_ready = ready_support_layer(support_cable)
    support_points_ready = ready_support_layer(support_points)
    support_len = (
        float(explode_lines(support_cable_ready.copy()).length.sum()) if support_cable_ready is not None and not support_cable_ready.empty else 0.0
    )
    support_point_count = float(count_point_features(support_points_ready))
    customer_summary = customer_summary or {"served": 0.0, "outlying": 0.0}

    rows.extend(
        [
            {"Item": "TRUNK_M", "Description": "Trunk line length", "Unit": "m", "Quantity": trunk_len},
            {"Item": "FEEDER_M", "Description": "Feeder line length", "Unit": "m", "Quantity": feeder_len},
            {"Item": "SERVICE_M", "Description": "Service cable length", "Unit": "m", "Quantity": service_len},
            {"Item": "SUPPORT_CABLE_M", "Description": "Support cable length", "Unit": "m", "Quantity": support_len},
            {"Item": "SUPPORT_POINTS", "Description": "Support points", "Unit": "No.", "Quantity": support_point_count},
            {"Item": "CUST_SERVED", "Description": "Customers served", "Unit": "No.", "Quantity": float(customer_summary.get("served", 0.0))},
            {
                "Item": "CUST_OUTLY",
                "Description": "Outlying (unserved) customers",
                "Unit": "No.",
                "Quantity": float(customer_summary.get("outlying", 0.0)),
            },
            {"Item": "POLES_TOTAL", "Description": "All poles", "Unit": "No.", "Quantity": float(len(poles))},
            {"Item": "POLE_INTER", "Description": "Intermediate poles", "Unit": "No.", "Quantity": float((pole_type_series == "inter").sum())},
            {"Item": "POLE_TOFF", "Description": "T off poles", "Unit": "No.", "Quantity": float((pole_type_series == "toff").sum())},
            {"Item": "POLE_SECT", "Description": "Section poles", "Unit": "No.", "Quantity": float((pole_type_series == "sect").sum())},
            {"Item": "POLE_FOUR", "Description": "4 way poles", "Unit": "No.", "Quantity": float((pole_type_series == "four").sum())},
            {"Item": "POLE_TERM", "Description": "Terminal poles", "Unit": "No.", "Quantity": float((pole_type_series == "term").sum())},
            {"Item": "POLE_TRI", "Description": "3 way poles", "Unit": "No.", "Quantity": float((pole_type_series == "tri").sum())},
            {
                "Item": "POLE_REVIEW",
                "Description": "Manual review poles",
                "Unit": "No.",
                "Quantity": float((pole_type_series == "review").sum()),
            },
            {"Item": "POLE_INTER_PME", "Description": "Intermediate PME poles", "Unit": "No.", "Quantity": float((pole_type_final == "inter_pme").sum())},
            {"Item": "POLE_TOFF_PME", "Description": "T off PME poles", "Unit": "No.", "Quantity": float((pole_type_final == "toff_pme").sum())},
            {"Item": "POLE_SECT_PME", "Description": "Section PME poles", "Unit": "No.", "Quantity": float((pole_type_final == "sect_pme").sum())},
            {"Item": "POLE_FOUR_PME", "Description": "4 way PME poles", "Unit": "No.", "Quantity": float((pole_type_final == "four_pme").sum())},
            {"Item": "POLE_TERM_PME", "Description": "Terminal PME poles", "Unit": "No.", "Quantity": float((pole_type_final == "term_pme").sum())},
            {"Item": "POLE_TRI_PME", "Description": "3 way PME poles", "Unit": "No.", "Quantity": float((pole_type_final == "tri_pme").sum())},
            {"Item": "POLE_REVIEW_PME", "Description": "Manual review PME poles", "Unit": "No.", "Quantity": float((pole_type_final == "review_pme").sum())},
            {
                "Item": "SUPPORT_REQ",
                "Description": "Supports required",
                "Unit": "No.",
                "Quantity": float((poles[EXACT_FIELDS["Support_Required"]] == "Y").sum()),
            },
            {
                "Item": "DRILL_REQ",
                "Description": "Drilling required",
                "Unit": "No.",
                "Quantity": float((poles[EXACT_FIELDS["Drilling_Required"]] == "Y").sum()),
            },
            {"Item": "PME_POLES", "Description": "PME poles", "Unit": "No.", "Quantity": float((poles[EXACT_FIELDS["Final_PME"]] == "Y").sum())},
        ]
    )

    rows.extend(build_gu_rows(gu_points))
    boq = pd.DataFrame(rows)
    boq["Quantity"] = boq["Quantity"].astype(float).round(3)
    return boq


def detect_long_spans(lines: gpd.GeoDataFrame, poles: gpd.GeoDataFrame, split_tol_m: float, max_span_m: float) -> gpd.GeoDataFrame:
    if lines.empty or poles.empty:
        return gpd.GeoDataFrame(
            columns=["issue", "span_m", "start_ref", "end_ref", "start_pid", "end_pid", "start_kind", "end_kind", "geometry"],
            geometry="geometry",
            crs=lines.crs,
        )

    active_pole_ids = [int(idx) for idx, row in poles.iterrows() if safe_int(row.get("on_net", 0), 0) == 1]
    active_pole_geoms = [poles.geometry.iloc[idx] for idx in active_pole_ids]
    pole_tree, pole_geoms = build_strtree(active_pole_geoms)
    effective_tol = max(float(split_tol_m), 0.05)
    records: List[Dict[str, Any]] = []

    for _, row in lines.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        parts = [geom] if isinstance(geom, LineString) else list(geom.geoms)
        for part in parts:
            if part.length <= effective_tol:
                continue
            candidate_idxs = tree_query_indices(pole_tree, part.buffer(split_tol_m)) if pole_tree else []
            markers: List[Dict[str, Any]] = []
            for local_idx in candidate_idxs:
                pole_pt = pole_geoms[local_idx]
                if part.distance(pole_pt) <= split_tol_m:
                    markers.append({"distance": float(part.project(pole_pt)), "pole_idx": active_pole_ids[local_idx], "point": pole_pt})
            markers = dedupe_pole_markers(markers, float(part.length), effective_tol)
            anchors: List[Dict[str, Any]] = [{"distance": 0.0, "pole_idx": None}]
            anchors.extend(markers)
            anchors.append({"distance": float(part.length), "pole_idx": None})

            for start_marker, end_marker in zip(anchors[:-1], anchors[1:]):
                start_dist = float(start_marker["distance"])
                end_dist = float(end_marker["distance"])
                if (end_dist - start_dist) <= max(max_span_m, effective_tol):
                    continue
                seg = substring(part, start_dist, end_dist)
                for piece in extract_line_parts(seg):
                    if piece.length <= max(max_span_m, effective_tol):
                        continue
                    start_idx = start_marker.get("pole_idx")
                    end_idx = end_marker.get("pole_idx")
                    records.append(
                        {
                            "geometry": piece,
                            "issue": "MISSING_INTERMEDIATE_POLE_CANDIDATE",
                            "span_m": float(piece.length),
                            "line_uid": row.get("line_uid", ""),
                            "source_lay": row.get("source_layer", ""),
                            "src_feat": row.get("source_feature_id", ""),
                            "is_trunk": safe_int(row.get("is_trunk", 0), 0),
                            "start_ref": poles.iloc[int(start_idx)]["node_id"] if start_idx is not None else "NETWORK_END",
                            "end_ref": poles.iloc[int(end_idx)]["node_id"] if end_idx is not None else "NETWORK_END",
                            "start_pid": poles.iloc[int(start_idx)]["pole_id"] if start_idx is not None and "pole_id" in poles.columns else "",
                            "end_pid": poles.iloc[int(end_idx)]["pole_id"] if end_idx is not None and "pole_id" in poles.columns else "",
                            "start_kind": "POLE" if start_idx is not None else "NETWORK_END",
                            "end_kind": "POLE" if end_idx is not None else "NETWORK_END",
                        }
                    )

    if not records:
        return gpd.GeoDataFrame(
            columns=["issue", "span_m", "start_ref", "end_ref", "start_pid", "end_pid", "start_kind", "end_kind", "geometry"],
            geometry="geometry",
            crs=lines.crs,
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs=lines.crs).reset_index(drop=True)


def build_qa_layers(
    source_poles: gpd.GeoDataFrame,
    authoritative_poles: gpd.GeoDataFrame,
    long_spans: gpd.GeoDataFrame,
) -> Dict[str, gpd.GeoDataFrame]:
    return {
        "source_poles": source_poles.copy(),
        "duplicate_poles": source_poles[source_poles["res_stat"] == "DUPLICATE_SUPPRESSED"].copy(),
        "off_network_poles": source_poles[source_poles["res_stat"] == "OFF_NETWORK"].copy(),
        "unresolved_poles": authoritative_poles[authoritative_poles["ptype"] == "review"].copy(),
        "long_spans": long_spans.copy(),
    }


def build_qa_summary(
    source_poles: gpd.GeoDataFrame,
    authoritative_poles: gpd.GeoDataFrame,
    long_spans: gpd.GeoDataFrame,
    *,
    physical_poles_total: int,
    service_designated_total: int,
) -> pd.DataFrame:
    pole_type_series = authoritative_poles["ptype_base"].astype(str) if "ptype_base" in authoritative_poles.columns else authoritative_poles["ptype"].astype(str)
    pole_type_final = authoritative_poles["ptype_fin"].astype(str) if "ptype_fin" in authoritative_poles.columns else authoritative_poles["ptype"].astype(str)
    rows = [
        {"Metric": "Physical poles", "Value": int(physical_poles_total)},
        {"Metric": "Classification input poles", "Value": int(len(source_poles))},
        {"Metric": "Authoritative poles", "Value": int(len(authoritative_poles))},
        {"Metric": "Service-designated poles", "Value": int(service_designated_total)},
        {"Metric": "Duplicate-suppressed poles", "Value": int((source_poles["res_stat"] == "DUPLICATE_SUPPRESSED").sum())},
        {"Metric": "Off-network poles", "Value": int((source_poles["res_stat"] == "OFF_NETWORK").sum())},
        {"Metric": "Long spans flagged", "Value": int(len(long_spans))},
        {"Metric": "Intermediate poles", "Value": int((pole_type_series == "inter").sum())},
        {"Metric": "Intermediate PME poles", "Value": int((pole_type_final == "inter_pme").sum())},
        {"Metric": "T off poles", "Value": int((pole_type_series == "toff").sum())},
        {"Metric": "T off PME poles", "Value": int((pole_type_final == "toff_pme").sum())},
        {"Metric": "Section poles", "Value": int((pole_type_series == "sect").sum())},
        {"Metric": "Section PME poles", "Value": int((pole_type_final == "sect_pme").sum())},
        {"Metric": "4 way poles", "Value": int((pole_type_series == "four").sum())},
        {"Metric": "4 way PME poles", "Value": int((pole_type_final == "four_pme").sum())},
        {"Metric": "Terminal poles", "Value": int((pole_type_series == "term").sum())},
        {"Metric": "Terminal PME poles", "Value": int((pole_type_final == "term_pme").sum())},
        {"Metric": "3 way poles", "Value": int((pole_type_series == "tri").sum())},
        {"Metric": "3 way PME poles", "Value": int((pole_type_final == "tri_pme").sum())},
        {"Metric": "Manual review poles", "Value": int((pole_type_series == "review").sum())},
        {"Metric": "Manual review PME poles", "Value": int((pole_type_final == "review_pme").sum())},
    ]
    return pd.DataFrame(rows)


def shapefile_safe_copy(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    for exact, alias in SHP_FIELDS.items():
        if exact in out.columns and alias in out.columns and alias != exact:
            out = out.drop(columns=[alias])
    rename_map = {exact: alias for exact, alias in SHP_FIELDS.items() if exact in out.columns}
    return out.rename(columns=rename_map)


def detect_service_poles(poles: gpd.GeoDataFrame) -> pd.Series:
    role = poles["pole_role"].astype(str).str.strip().str.upper() if "pole_role" in poles.columns else pd.Series([""] * len(poles), index=poles.index)
    ptype = poles["ptype"].astype(str).str.strip().str.lower() if "ptype" in poles.columns else pd.Series([""] * len(poles), index=poles.index)
    ptype_eng = (
        poles["ptype_eng"].astype(str).str.strip().str.lower() if "ptype_eng" in poles.columns else pd.Series([""] * len(poles), index=poles.index)
    )
    return (role == "SERVICE") | (ptype == "svc") | (ptype_eng == "svc")


def _prep_layer(gdf: Optional[gpd.GeoDataFrame], label: str) -> Optional[gpd.GeoDataFrame]:
    if gdf is None:
        return None
    if gdf.empty:
        return gdf.copy()
    ensure_has_crs(gdf, label)
    had_z = bool(gdf.geometry.has_z.any()) if hasattr(gdf.geometry, "has_z") else False
    return force_geometries_2d(gdf) if had_z else gdf.copy()


def _prepare_all_layers(
    trunk: gpd.GeoDataFrame,
    feeder: gpd.GeoDataFrame,
    poles: gpd.GeoDataFrame,
    gu: gpd.GeoDataFrame,
    service_cable: Optional[gpd.GeoDataFrame],
    customers: Optional[gpd.GeoDataFrame],
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, Optional[gpd.GeoDataFrame], Optional[gpd.GeoDataFrame]]:
    trunk2 = _prep_layer(trunk, "trunk layer")
    feeder2 = _prep_layer(feeder, "feeder layer")
    poles2 = _prep_layer(poles, "poles layer")
    gu2 = _prep_layer(gu, "GU layer")
    svc2 = _prep_layer(service_cable, "service cable layer") if service_cable is not None else None
    cust2 = _prep_layer(customers, "customer layer") if customers is not None else None

    assert trunk2 is not None and feeder2 is not None and poles2 is not None and gu2 is not None
    working = working_crs_from_layers([layer for layer in [trunk2, feeder2, poles2, gu2, svc2, cust2] if layer is not None])
    trunk2 = trunk2.to_crs(working)
    feeder2 = feeder2.to_crs(working)
    poles2 = poles2.to_crs(working)
    gu2 = gu2.to_crs(working)
    if svc2 is not None:
        svc2 = svc2.to_crs(working)
    if cust2 is not None:
        cust2 = cust2.to_crs(working)
    return trunk2, feeder2, poles2, gu2, svc2, cust2


def _apply_legacy_compatibility_fields(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = force_terminal_pme_flags(poles)
    out["ptype_base"] = [base_type_from_code(value) for value in out["ptype"]]
    out["pteng_base"] = [LEGACY_PTYPE_ENG.get(str(value), str(value)) for value in out["ptype_base"]]
    out["ptype_eng"] = [LEGACY_PTYPE_ENG.get(str(ptype), str(ptype)) for ptype in out["ptype"]]
    out["pme"] = [1 if str(flag).upper() == "Y" else 0 for flag in out[EXACT_FIELDS["Final_PME"]]]
    out["sup_req2"] = [1 if str(flag).upper() == "Y" else 0 for flag in out[EXACT_FIELDS["Support_Required"]]]
    out["anch_req"] = out["sup_req2"].astype(int)
    out["drill_req"] = [1 if str(flag).upper() == "Y" else 0 for flag in out[EXACT_FIELDS["Drilling_Required"]]]
    out["man_calc"] = [1 if str(ptype) == "review" else 0 for ptype in out["ptype"]]
    out["man_val"] = out["man_calc"].astype(int)
    if "sup_need" not in out.columns:
        out["sup_need"] = 0
    if "sup_req" not in out.columns:
        out["sup_req"] = 0
    if "ptype_auto" not in out.columns:
        out["ptype_auto"] = [base_type_from_code(value) for value in out["ptype"]]
    if "ptype_user" not in out.columns:
        out["ptype_user"] = out["ptype_auto"].astype(str)
    if "ptype_src" not in out.columns:
        out["ptype_src"] = ["AUTO"] * len(out)
    if "ptype_ovrd" not in out.columns:
        out["ptype_ovrd"] = 0
    if "pme_root" in out.columns:
        out["pme_root"] = ""
    if "pme_lvl" in out.columns:
        out["pme_lvl"] = -1
    return out


def annotate_pme_type_overlay(poles: gpd.GeoDataFrame, *, mutate_ptype: bool) -> gpd.GeoDataFrame:
    out = poles.copy()
    if "ptype" not in out.columns:
        return out
    out = force_terminal_pme_flags(out)

    out["ptype_base"] = [base_type_from_code(value) for value in out["ptype"]]

    out["pteng_base"] = [LEGACY_PTYPE_ENG.get(str(value), str(value)) for value in out["ptype_base"]]

    final_codes = [
        final_type_code(base, flag)
        for base, flag in zip(out["ptype_base"].astype(str).tolist(), out[EXACT_FIELDS["Final_PME"]].astype(str).tolist())
    ]
    out["ptype_fin"] = final_codes
    out["pteng_fin"] = [LEGACY_PTYPE_ENG.get(code, code) for code in final_codes]
    out[EXACT_FIELDS["Final_pole_type"]] = [final_type_label(code) for code in final_codes]
    out["pme"] = [1 if str(flag).upper() == "Y" else 0 for flag in out[EXACT_FIELDS["Final_PME"]]]

    if mutate_ptype:
        out["ptype"] = out["ptype_fin"]
        out["ptype_eng"] = out["pteng_fin"]
    return out


def _merge_results_into_full_poles(
    original_poles: gpd.GeoDataFrame,
    service_designation_mask: pd.Series,
    source_poles: gpd.GeoDataFrame,
    authoritative_poles: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    out = original_poles.copy()
    n_rows = len(out)

    default_blank = {
        EXACT_FIELDS["Final_pole_type"]: "",
        EXACT_FIELDS["Support_Required"]: "",
        EXACT_FIELDS["Drilling_Required"]: "",
        EXACT_FIELDS["Final_PME"]: "",
        "ptype_auto": "",
        "ptype_user": "",
        "ptype_src": "",
        "ptype_base": "",
        "ptype_fin": "",
        "pteng_base": "",
        "pteng_fin": "",
    }
    for col, value in default_blank.items():
        out[col] = value

    defaults: Dict[str, Any] = {
        "orig_x": np.nan,
        "orig_y": np.nan,
        "snap_x": np.nan,
        "snap_y": np.nan,
        "snap_m": np.nan,
        "on_net": 0,
        "node_id": "",
        "dup_grp": "",
        "keep_cls": 0,
        "res_stat": "",
        "res_reason": "",
        "qa_flag": "",
        "auth_pid": "",
        "auth_type": "",
        "auth_label": "",
        "auth_sup": "",
        "auth_drill": "",
        "auth_pme": "",
    }
    for col, value in defaults.items():
        out[col] = [value] * n_rows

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
    if "pme" not in out.columns:
        out["pme"] = 0
    if "sup_need" not in out.columns:
        out["sup_need"] = 0
    if "sup_req" not in out.columns:
        out["sup_req"] = 0

    integer_compat_cols = [
        "on_net",
        "keep_cls",
        "deg",
        "four_ok",
        "tri_bal",
        "size_ovrd",
        "size_eval",
        "sup_req2",
        "anch_req",
        "drill_req",
        "man_calc",
        "man_val",
        "pme",
        "sup_need",
        "sup_req",
        "ptype_ovrd",
    ]
    for col in integer_compat_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    float_compat_cols = [
        "orig_x",
        "orig_y",
        "snap_x",
        "snap_y",
        "snap_m",
        "ang_deg",
        "branch_deg",
    ]
    for col in float_compat_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    _ = service_designation_mask

    merge_cols = [
        "orig_x",
        "orig_y",
        "snap_x",
        "snap_y",
        "snap_m",
        "on_net",
        "node_id",
        "dup_grp",
        "keep_cls",
        "res_stat",
        "res_reason",
        "qa_flag",
        "auth_pid",
        "auth_type",
        "auth_label",
        "auth_sup",
        "auth_drill",
        "auth_pme",
    ]
    source_lookup: Dict[int, Dict[str, Any]] = {}
    for _, row in source_poles.iterrows():
        full_idx = int(row["_full_idx"])
        source_lookup[full_idx] = {col: row.get(col) for col in merge_cols if col in row}
    for full_idx, values in source_lookup.items():
        for col, value in values.items():
            out.at[full_idx, col] = value

    compat_cols = [
        "geometry",
        "pole_id",
        "ptype",
        "ptype_base",
        "ptype_fin",
        "ptype_eng",
        "ptype_auto",
        "ptype_user",
        "ptype_src",
        "ptype_ovrd",
        "pteng_base",
        "pteng_fin",
        "deg",
        "ang_deg",
        "branch_deg",
        "four_ok",
        "tri_bal",
        "size_ovrd",
        "size_eval",
        "qa_flag",
        "orig_x",
        "orig_y",
        "snap_x",
        "snap_y",
        "snap_m",
        "on_net",
        "geom_src",
        EXACT_FIELDS["Final_pole_type"],
        EXACT_FIELDS["Support_Required"],
        EXACT_FIELDS["Drilling_Required"],
        EXACT_FIELDS["Final_PME"],
        "pme",
        "sup_req2",
        "anch_req",
        "drill_req",
        "man_calc",
        "man_val",
    ]
    for _, row in authoritative_poles.iterrows():
        full_idx = int(row["_full_idx"])
        for col in compat_cols:
            if col == "geometry":
                out.at[full_idx, out.geometry.name] = row.geometry
            elif col in row.index:
                out.at[full_idx, col] = row[col]

    return out


def _drop_internal_cols(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    cols = [col for col in gdf.columns if col not in INTERNAL_DROP_COLS]
    return gdf[cols].copy()


def run_pole_truth_pipeline(
    trunk: gpd.GeoDataFrame,
    feeder: gpd.GeoDataFrame,
    poles_all: gpd.GeoDataFrame,
    gu: gpd.GeoDataFrame,
    service_cable: Optional[gpd.GeoDataFrame] = None,
    customers: Optional[gpd.GeoDataFrame] = None,
    root_pole_ids: Optional[Sequence[str]] = None,
    classification_overrides: Optional[Dict[str, Any]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> PoleTruthResult:
    log_lines: List[str] = []

    def _log(message: str) -> None:
        stamped = f"[{now_str()}] {message}"
        log_lines.append(stamped)
        if log is not None:
            log(stamped)

    trunk2, feeder2, poles2, gu2, svc2, cust2 = _prepare_all_layers(trunk, feeder, poles_all, gu, service_cable, customers)
    service_mask = detect_service_poles(poles2)
    eligible = poles2.copy()
    service_designated_total = int(service_mask.sum())
    _log(
        "Pole classification input prepared: "
        f"physical={len(poles2)}, "
        f"service_designated={service_designated_total}, "
        f"classification_input={len(eligible)}"
    )
    if eligible.empty:
        raise RuntimeError("No poles are available for exact pole classification.")

    eligible["_full_idx"] = [int(idx) for idx in eligible.index.tolist()]
    eligible["_source_order"] = list(range(len(eligible)))
    eligible = eligible.reset_index(drop=True)

    gu_points = normalize_gu_points(gu2)
    _log(f"GU source points prepared: {len(gu_points)}")

    network = build_noded_network(trunk2, feeder2)
    _log(f"Merged network pieces after line noding: {len(network)}")

    source_poles = resolve_source_poles(
        eligible,
        network,
        float(RULES["analysis_snap_tol_m"]),
        float(RULES["duplicate_snap_tol_m"]),
        _log,
    )
    duplicate_suppressed = int((source_poles["res_stat"] == "DUPLICATE_SUPPRESSED").sum())
    off_network = int((source_poles["res_stat"] == "OFF_NETWORK").sum())
    _log(
        "Pole resolution complete: "
        f"eligible_input={len(source_poles)}, "
        f"authoritative={int(((source_poles['on_net'] == 1) & (source_poles['keep_cls'] == 1)).sum())}, "
        f"duplicates_suppressed={duplicate_suppressed}, "
        f"off_network={off_network}"
    )

    retained_original_poles, analysis_poles = build_authoritative_pole_sets(source_poles)
    segments = split_lines_at_poles(network, analysis_poles, float(RULES["topology_geom_tol_m"]))
    _log(f"Network segments after splitting at poles: {len(segments)}")

    incidence, edge_records, qa_messages = build_pole_incidence(analysis_poles, segments)
    for msg in qa_messages:
        _log(f"QA: {msg}")

    authoritative = classify_poles(retained_original_poles, analysis_poles, incidence)
    authoritative["ptype_auto"] = [base_type_from_code(value) for value in authoritative["ptype"]]
    authoritative["ptype_user"] = authoritative["ptype_auto"].astype(str)
    authoritative["ptype_src"] = ["AUTO"] * len(authoritative)
    authoritative["ptype_ovrd"] = [0] * len(authoritative)
    authoritative = apply_classification_overrides(authoritative, classification_overrides)
    authoritative = add_support_and_drilling_flags(authoritative)
    graph = build_graph(len(authoritative), edge_records)
    roots, root_mode = select_component_roots(graph, analysis_poles, source_poles, gu_points, root_pole_ids, _log)
    _log(f"PME root selection mode: {root_mode}")
    pme_flags = assign_pme_flags(graph, roots, int(RULES["pme_interval"]))
    authoritative[EXACT_FIELDS["Final_PME"]] = [pme_flags.get(idx, "N") for idx in range(len(authoritative))]
    pre_terminal_pme = authoritative[EXACT_FIELDS["Final_PME"]].astype(str).str.upper() == "Y"
    terminal_mask = terminal_pole_mask(authoritative)
    authoritative = force_terminal_pme_flags(authoritative)
    forced_terminal_pme = int((terminal_mask & ~pre_terminal_pme).sum())
    if forced_terminal_pme:
        _log(f"Terminal poles forced PME = {forced_terminal_pme}")
    authoritative = _apply_legacy_compatibility_fields(authoritative)
    authoritative = annotate_pme_type_overlay(authoritative, mutate_ptype=False)

    customer_summary = {"served": 0.0, "outlying": 0.0}
    if cust2 is not None and not cust2.empty:
        customer_points = normalize_customer_points(cust2)
        _log(f"Customer points prepared: {len(customer_points)}")
        customer_summary = summarize_customer_service(customer_points, network, svc2, float(RULES["customer_snap_tol_m"]))
        _log(
            "Customer service analysis complete: "
            f"served={int(customer_summary['served'])}, "
            f"outlying={int(customer_summary['outlying'])}"
        )

    long_spans = detect_long_spans(network, authoritative, float(RULES["topology_geom_tol_m"]), float(RULES["max_allowed_pole_span_m"]))
    if not long_spans.empty:
        _log(f"QA: flagged {len(long_spans)} long span(s) with no intermediate authoritative pole.")

    source_enriched = enrich_source_poles_with_authoritative_results(source_poles, authoritative)
    full_poles = _merge_results_into_full_poles(poles2, service_mask, source_enriched, authoritative)
    full_poles = _drop_internal_cols(full_poles)
    authoritative = _drop_internal_cols(authoritative)
    source_enriched = _drop_internal_cols(source_enriched)

    qa_layers = build_qa_layers(source_enriched, authoritative, long_spans)
    qa_summary = build_qa_summary(
        source_enriched,
        authoritative,
        long_spans,
        physical_poles_total=len(poles2),
        service_designated_total=service_designated_total,
    )
    boq = build_boq(
        authoritative,
        network,
        gu_points,
        service_cable=svc2,
        customer_summary=customer_summary,
    )
    pme_poles = authoritative[authoritative[EXACT_FIELDS["Final_PME"]] == "Y"].copy()
    per_type_layers = {ptype: authoritative[authoritative["ptype_fin"] == ptype].copy() for ptype in POLE_FILE_NAMES}
    field_name_map = pd.DataFrame([{"Exact_Name": exact, "Shapefile_Field": alias} for exact, alias in SHP_FIELDS.items()])

    _log("Exact pole truth + BOQ complete.")
    return PoleTruthResult(
        full_poles=full_poles,
        authoritative_poles=authoritative,
        pme_poles=pme_poles,
        per_type_layers=per_type_layers,
        qa_layers=qa_layers,
        qa_summary=qa_summary,
        boq=boq,
        field_name_map=field_name_map,
        log_lines=log_lines,
    )
