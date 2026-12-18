from __future__ import annotations

import html
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import geopandas as gpd


def _coord_text(coords: Iterable[Tuple[float, float]]) -> str:
    out = []
    for coord in coords:
        x = float(coord[0])
        y = float(coord[1])
        out.append(f"{x:.8f},{y:.8f},0")
    return " ".join(out)


def _geom_to_kml(geom) -> str:
    if geom is None or getattr(geom, "is_empty", True):
        return ""
    gt = str(getattr(geom, "geom_type", "")).lower()
    if gt == "point":
        return f"<Point><coordinates>{geom.x:.8f},{geom.y:.8f},0</coordinates></Point>"
    if gt == "linestring":
        return f"<LineString><tessellate>1</tessellate><coordinates>{_coord_text(list(geom.coords))}</coordinates></LineString>"
    if gt == "polygon":
        outer = _coord_text(list(geom.exterior.coords))
        inners = []
        for ring in getattr(geom, "interiors", []):
            inners.append(f"<innerBoundaryIs><LinearRing><coordinates>{_coord_text(list(ring.coords))}</coordinates></LinearRing></innerBoundaryIs>")
        return (
            "<Polygon><outerBoundaryIs><LinearRing><coordinates>"
            f"{outer}</coordinates></LinearRing></outerBoundaryIs>{''.join(inners)}</Polygon>"
        )
    if gt.startswith("multi") or gt == "geometrycollection":
        parts = []
        for sub in getattr(geom, "geoms", []):
            part = _geom_to_kml(sub)
            if part:
                parts.append(part)
        if parts:
            return "<MultiGeometry>" + "".join(parts) + "</MultiGeometry>"
    return ""


def _row_description(row: Dict[str, Any], keep_fields: List[str]) -> str:
    lines = []
    for field in keep_fields:
        if field in row and row[field] not in (None, ""):
            lines.append(f"<b>{html.escape(field)}</b>: {html.escape(str(row[field]))}")
    return "<br/>".join(lines)


def export_layers_to_kml(
    *,
    output_path: str,
    layers: List[Dict[str, Any]],
    doc_name: str,
) -> str:
    folders: List[str] = []
    for layer in layers:
        path = str(layer.get("path") or "").strip()
        folder_name = str(layer.get("name") or os.path.basename(path))
        if not path or not os.path.exists(path):
            continue
        gdf = gpd.read_file(path)
        if gdf.empty:
            continue
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)
        keep_fields = [str(f) for f in (layer.get("fields") or [])]
        placemarks: List[str] = []
        for row in gdf.to_dict("records"):
            geom = row.get("geometry")
            geom_kml = _geom_to_kml(geom)
            if not geom_kml:
                continue
            name_val = ""
            for candidate in keep_fields:
                if row.get(candidate) not in (None, ""):
                    name_val = str(row.get(candidate))
                    break
            desc = _row_description(row, keep_fields)
            placemarks.append(
                "<Placemark>"
                f"<name>{html.escape(name_val or folder_name)}</name>"
                f"<description><![CDATA[{desc}]]></description>"
                f"{geom_kml}"
                "</Placemark>"
            )
        if placemarks:
            folders.append(f"<Folder><name>{html.escape(folder_name)}</name>{''.join(placemarks)}</Folder>")

    doc = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
        "<kml xmlns=\"http://www.opengis.net/kml/2.2\">"
        f"<Document><name>{html.escape(doc_name)}</name>{''.join(folders)}</Document></kml>"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return output_path
