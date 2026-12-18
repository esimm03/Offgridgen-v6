# ======================
# stage12_export_and_map.py
# ======================


"""
Stage 12 — final exports + PDF map + final run summary appended to info.txt.

Required final outputs (per spec) into 02_final_layers:
- cust_buf.shp
- net_lns.shp
- poles_all.shp
- pme_poles.shp
- stays_points.shp
- stays_lines.shp
- svc_cbl.shp
- exceptions.shp
- cust_out.shp

Into 03_maps:
- map.pdf (title “<ProjectName> — Electricity Network”, legend, scale bar)

FIXES (2026-01-22) + PATCHES (2026-01-28) + PATCH (2026-01-30):
1) Final Summary block appended to info.txt AND saved as final_summary.txt.
   - Uses Stage10 keys that your Stage10 actually writes:
       stage10_furthest_customer_id, stage10_furthest_pole_id, stage10_assigned_root_id,
       stage10_net_len_m, stage10_total_len_m, stage10_vdrop_pct_max, stage10_vdrop_pct_avg,
       stage10_root_poles, stage10_served_eval, stage10_no_path, stage10_components

2) Deliverables enforcement:
   - Copies cust_buf from intermediate (Stage 2) into final.
   - If net_lns.shp missing, builds fallback from:
       a) 01_intermediate_layers/net_lns_work.shp (Stage5 naming), else
       b) 01_intermediate_layers/net_work.shp     (legacy naming)
     and logs a WARNING. (Spec expects Stage 11 to write net_lns.)

3) Robust PDF export:
   - Tries matplotlib first; if it fails, falls back to ReportLab.
   - ReportLab renderer fixed: uses beginPath()/drawPath() (Canvas has no moveTo/lineTo).

PATCH (2026-01-30):
- Fallback net_lns builder now PRESERVES / DERIVES is_trunk correctly (from is_trunk, ln_kind, ln_type, or kind),
  so map + summary can split trunk vs feeder even when Stage11 output is missing.

ADDITIONAL ROBUSTNESS PATCH (NO SPEC CHANGE):
- Map rendering filters to line/polygon/point geometries safely.
- Summary uses best-effort counts even if some layers lack expected fields.

CLI:
  python stage12_export_and_map.py --run_settings "<path_to_run_settings.json>"
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import geopandas as gpd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

import stage01_setup_and_params as U
from gridplanner_core import customer_value as CV
from gridplanner_core import material_budget as MBUD
from gridplanner_core import spec_profile as SPEC
from gridplanner_core import kml_export as KML
from gridplanner_core import network_truth as NTRUTH
from gridplanner_core import output_naming as ON
from gridplanner_core import pole_truth_boq as PTB
from gridplanner_core import trunk_preview as TPVIEW


_PUBLIC_POLE_FIELDS = ("Pole ID", "X coord", "Y Coord", "Pole Type", "PME (Y/N)", "Customers")


# -----------------------------
# Filesystem helpers
# -----------------------------

def _remove_shp_set(path_shp: str) -> None:
    """
    Remove an existing shapefile dataset (shp + sidecars) if present.
    This avoids partial/locked stale outputs across re-runs.
    """
    base, _ = os.path.splitext(path_shp)
    for ext in [".shp", ".dbf", ".shx", ".prj", ".cpg", ".qpj", ".sbn", ".sbx"]:
        p = base + ext
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _packaged_path(ctx: Dict[str, Any], folder: str, stem: str, extension: str) -> str:
    return ON.suffixed_path(folder, stem, extension, ctx)


def _candidate_layer_paths(ctx: Dict[str, Any], folder: str, name: str, subfolders: Tuple[str, ...] = ()) -> List[str]:
    stem = Path(name).stem
    suffix = Path(name).suffix
    candidates: List[str] = []
    roots = [folder] + [os.path.join(folder, subfolder) for subfolder in subfolders]
    for root in roots:
        candidates.append(os.path.join(root, name))
        candidates.append(_packaged_path(ctx, root, stem, suffix))
    out: List[str] = []
    seen = set()
    for path in candidates:
        key = os.path.abspath(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _first_existing_layer_path(
    ctx: Dict[str, Any],
    folder: str,
    names: Tuple[str, ...],
    subfolders: Tuple[str, ...] = (),
) -> str:
    for name in names:
        for path in _candidate_layer_paths(ctx, folder, name, subfolders):
            if os.path.exists(path):
                return path
    return os.path.join(folder, names[0])


def _packaged_layer_subfolders(names: Tuple[str, ...]) -> Tuple[str, ...]:
    out: List[str] = []
    if any(name.lower().startswith(("stays_", "supports_")) for name in names):
        out.extend(["stays", "supports"])
    pole_layer_stems = {Path(name).stem for name in PTB.POLE_FILE_NAMES.values()}
    pole_layer_stems.update({"pme_poles", "service_poles"})
    if any(Path(name).stem in pole_layer_stems for name in names):
        out.extend(["poles by type", "pole types"])
    seen = set()
    deduped: List[str] = []
    for subfolder in out:
        if subfolder in seen:
            continue
        seen.add(subfolder)
        deduped.append(subfolder)
    return tuple(deduped)


def _ensure_final_copy(ctx: Dict[str, Any], src_path: str, dst_path: str, layer_name: str) -> None:
    """
    Copy a shapefile dataset by reading + writing via GeoPandas, to sanitize field names
    and ensure consistent driver output. Always overwrites dst to keep deterministic final outputs.
    """
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Missing required source for export: {src_path}")

    gdf = gpd.read_file(src_path)
    gdf = U._sanitize_fieldnames(gdf)

    _remove_shp_set(dst_path)
    U._write_shp(gdf, dst_path)
    U._log(ctx, f"Stage12: ensured final copy for {layer_name}: {os.path.basename(dst_path)}")


def _classify_trunk_series(net: gpd.GeoDataFrame):
    if net is None or net.empty:
        return None
    if "is_trunk" in net.columns:
        try:
            return net["is_trunk"].fillna(0).astype(int)
        except Exception:
            pass
    if "ln_kind" in net.columns:
        try:
            return net["ln_kind"].astype(str).str.strip().str.lower().map(lambda s: 1 if s == "trunk" else 0).astype(int)
        except Exception:
            pass
    if "kind" in net.columns:
        try:
            return net["kind"].astype(str).str.strip().str.lower().map(lambda s: 1 if s == "trunk" else 0).astype(int)
        except Exception:
            pass
    try:
        import pandas as pd  # local import to avoid changing module-level dependencies
        return pd.Series([0] * len(net), index=net.index, dtype="int64")
    except Exception:
        return None


def _split_trunk_feeder(net: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    if net is None:
        return gpd.GeoDataFrame(), gpd.GeoDataFrame()
    if net.empty:
        return net.iloc[0:0].copy(), net.iloc[0:0].copy()
    is_trunk = _classify_trunk_series(net)
    if is_trunk is None:
        return net.iloc[0:0].copy(), net.copy()
    trunk = net[is_trunk == 1].copy()
    feeder = net[is_trunk != 1].copy()
    return trunk, feeder


def _write_layer_copy(ctx: Dict[str, Any], src_path: str, dst_path: str, layer_name: str) -> None:
    gdf = gpd.read_file(src_path)
    _remove_shp_set(dst_path)
    if layer_name in {"poles_all", "pme_poles"} and all(field in gdf.columns for field in _PUBLIC_POLE_FIELDS):
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        U._sanitize_fieldvalues_for_shapefile(gdf).to_file(dst_path, driver="ESRI Shapefile")
    else:
        gdf = U._sanitize_fieldnames(gdf)
        U._write_shp(gdf, dst_path)
    U._log(ctx, f"Stage12: wrote {layer_name} -> {os.path.basename(dst_path)}")


def _write_gdf(ctx: Dict[str, Any], gdf: gpd.GeoDataFrame, dst_path: str, layer_name: str) -> None:
    gdf_out = U._sanitize_fieldnames(gdf.copy())
    _remove_shp_set(dst_path)
    U._write_shp(gdf_out, dst_path)
    U._log(ctx, f"Stage12: wrote {layer_name} -> {os.path.basename(dst_path)}")


def _safe_export_stem(text: str, default: str = "type") -> str:
    stem = "".join(ch if ch.isalnum() else "_" for ch in str(text or "").strip().lower())
    while "__" in stem:
        stem = stem.replace("__", "_")
    stem = stem.strip("_")
    return stem or default


def _customer_type_field_name(cust_out: Optional[gpd.GeoDataFrame]) -> str:
    if cust_out is None or cust_out.empty:
        return ""
    for name in (CV.FIELD_TYPE, CV.FIELD_RAW, "dw_type"):
        if name in cust_out.columns:
            return str(name)
    return ""


def _write_customer_type_exports(
    ctx: Dict[str, Any],
    cust_out: Optional[gpd.GeoDataFrame],
    shp_root: str,
    kml_root: str,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    shp_paths: Dict[str, str] = {}
    kml_paths: Dict[str, str] = {}
    if cust_out is None or cust_out.empty:
        return shp_paths, kml_paths
    type_field = _customer_type_field_name(cust_out)
    if not type_field or type_field not in cust_out.columns:
        return shp_paths, kml_paths

    _ensure_dir(shp_root)
    _ensure_dir(kml_root)
    groups: Dict[str, gpd.GeoDataFrame] = {}
    for raw_value, subset in cust_out.groupby(cust_out[type_field].fillna("").astype(str).str.strip()):
        clean_value = str(raw_value or "").strip()
        if not clean_value:
            continue
        groups[clean_value] = subset.copy()

    for type_name, subset in groups.items():
        stem = _safe_export_stem(type_name, "customer_type")
        shp_path = _packaged_path(ctx, shp_root, stem, ".shp")
        kml_path = _packaged_path(ctx, kml_root, stem, ".kml")
        _write_gdf(ctx, subset, shp_path, f"customer_type_{stem}")
        KML.export_layers_to_kml(
            output_path=kml_path,
            layers=[{
                "name": f"Customer type - {type_name}",
                "path": shp_path,
                "fields": ["cust_id", type_field, CV.FIELD_BAND_ALIAS, CV.FIELD_WEIGHT_ALIAS, "status", "pole_id", "served"],
            }],
            doc_name=f"{ctx.get('project_name', 'Project')} - Customer type - {type_name}",
        )
        shp_paths[type_name] = shp_path
        kml_paths[type_name] = kml_path
        U._log(ctx, f"Stage12: wrote customer type export for {type_name}")
    return shp_paths, kml_paths


def _copy_optional_file(ctx: Dict[str, Any], src_path: str, dst_path: str, label: str) -> bool:
    if not src_path or not os.path.exists(src_path):
        return False
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copyfile(src_path, dst_path)
    U._log(ctx, f"Stage12: copied {label} -> {os.path.basename(dst_path)}")
    return True


def _remove_path_strict(path: str) -> None:
    if not os.path.exists(path):
        return
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    except Exception as e:
        raise RuntimeError(
            f"Could not delete '{path}'. It may be locked by another program. Close GIS viewers and retry. ({e})"
        ) from e


def _ensure_run_settings_outside_run_dir(ctx: Dict[str, Any]) -> None:
    run_dir = os.path.abspath(str(ctx.get("run_dir") or "").strip())
    rs = os.path.abspath(str(ctx.get("run_settings_path") or "").strip())
    if not run_dir or not rs:
        return
    try:
        common = os.path.commonpath([run_dir, rs])
    except Exception:
        return
    if common != run_dir:
        return
    proj_dir = str(ctx.get("project_dir") or "").strip()
    if not proj_dir:
        proj_dir = os.path.dirname(run_dir)
    run_id = str(ctx.get("run_id") or "run").strip()
    new_rs = os.path.abspath(os.path.join(proj_dir, f"{run_id}_run_settings.json"))
    ctx["run_settings_path"] = new_rs


def _allow_material_overage_to_continue(ctx: Dict[str, Any], material_report: Dict[str, Any]) -> bool:
    overages = dict((material_report or {}).get("overages", {}) or {})
    if not overages:
        return True
    material_override = bool(int(ctx.get("material_overage_override", 0) or 0) == 1)
    best_effort_override = bool(int(ctx.get("stage10a_best_effort_proceeded", 0) or 0) == 1)
    if material_override:
        U._log(ctx, "Stage12: material overage remains, but user chose report-only override for this run.")
        return True
    if best_effort_override:
        U._log(
            ctx,
            "Stage12: material overage remains after best-effort trimming; continuing to final outputs because Stage10A determined the design cannot be pruned lower within the active trim rules.",
        )
        return True
    return False


# -----------------------------
# Geometry / stats helpers
# -----------------------------

def _safe_len(g: BaseGeometry | None) -> float:
    try:
        if g is None or g.is_empty:
            return 0.0
        return float(getattr(g, "length", 0.0) or 0.0)
    except Exception:
        return 0.0


def _read_layer_if_exists(ctx: Dict[str, Any], path: str, epsg: int, name: str) -> Optional[gpd.GeoDataFrame]:
    if not path or not os.path.exists(path):
        return None
    try:
        gdf = gpd.read_file(path)
        gdf = U._reproject_to_epsg(gdf, epsg, ctx, name)
        return gdf
    except Exception as e:
        U._log(ctx, f"Stage12: WARNING: failed reading {name} at {path}: {e}")
        return None


def _union_bounds(bounds_list: List[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float, float, float]]:
    if not bounds_list:
        return None
    minx = min(b[0] for b in bounds_list)
    miny = min(b[1] for b in bounds_list)
    maxx = max(b[2] for b in bounds_list)
    maxy = max(b[3] for b in bounds_list)
    if not (maxx > minx and maxy > miny):
        return None
    return (float(minx), float(miny), float(maxx), float(maxy))


def _nice_scale_length_m(width_m: float) -> float:
    nice = [25, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    target = max(1.0, width_m * 0.2)
    return float(min(nice, key=lambda v: abs(v - target)))


def _fmt_int(n: Any) -> str:
    try:
        return str(int(n))
    except Exception:
        return "0"


def _fmt_float(x: Any, nd: int = 2) -> str:
    try:
        v = float(x)
        if not (v == v):  # NaN
            return "nan"
        return f"{v:.{nd}f}"
    except Exception:
        return "nan"


def _count_by_any_field(gdf: gpd.GeoDataFrame, fields: List[str]) -> Dict[str, int]:
    for f in fields:
        if f in gdf.columns:
            s = gdf[f].astype(str).fillna("").str.strip()
            out = s.value_counts(dropna=False).to_dict()
            norm: Dict[str, int] = {}
            for k, v in out.items():
                kk = k if k else "(blank)"
                norm[str(kk)] = int(v)
            return dict(sorted(norm.items(), key=lambda kv: (-kv[1], kv[0])))
    return {}


def _sum_length_if_line(gdf: gpd.GeoDataFrame) -> float:
    if gdf is None or gdf.empty:
        return 0.0
    try:
        return float(gdf.length.sum())
    except Exception:
        return float(sum(_safe_len(g) for g in gdf.geometry.tolist()))


def _material_budget_report_from_layers(ctx: Dict[str, Any], epsg: int) -> Dict[str, Any]:
    final_dir = ctx["final_dir"]

    def _pick_final_path(*names: str) -> str:
        name_tuple = tuple(names)
        return _first_existing_layer_path(ctx, final_dir, name_tuple, subfolders=_packaged_layer_subfolders(name_tuple))

    poles = _read_layer_if_exists(ctx, _pick_final_path("poles_all.shp"), epsg, "poles_all")

    net = _read_layer_if_exists(ctx, _pick_final_path("net_lns.shp"), epsg, "net_lns")
    if net is None:
        import pandas as pd

        trunk = _read_layer_if_exists(ctx, _pick_final_path("trunk_line.shp"), epsg, "trunk_line")
        feeder = _read_layer_if_exists(ctx, _pick_final_path("feeder_lines.shp"), epsg, "feeder_lines")
        net_parts: List[gpd.GeoDataFrame] = []
        for layer, is_trunk_flag, kind_value in ((trunk, 1, "TRUNK"), (feeder, 0, "FEEDER")):
            if layer is None or layer.empty:
                continue
            layer2 = layer.copy()
            if "is_trunk" not in layer2.columns:
                layer2["is_trunk"] = int(is_trunk_flag)
            if "ln_kind" not in layer2.columns:
                layer2["ln_kind"] = str(kind_value)
            net_parts.append(layer2)
        if net_parts:
            try:
                net = gpd.GeoDataFrame(
                    pd.concat(net_parts, ignore_index=True),
                    geometry="geometry",
                    crs=net_parts[0].crs,
                )
            except Exception:
                net = net_parts[0].copy()
                for extra in net_parts[1:]:
                    net = gpd.GeoDataFrame(pd.concat([net, extra], ignore_index=True), geometry="geometry", crs=net.crs)
    svc = _read_layer_if_exists(ctx, _pick_final_path("svc_cbl.shp", "service_cables.shp"), epsg, "service_cables")
    sup_pts = _read_layer_if_exists(ctx, _pick_final_path("stays_points.shp", "supports_points.shp", "supports_pts.shp"), epsg, "stays_points")
    sup_lns = _read_layer_if_exists(ctx, _pick_final_path("stays_lines.shp", "supports_lines.shp", "supports_lns.shp"), epsg, "stays_lines")
    pme = _read_layer_if_exists(ctx, _pick_final_path("pme_poles.shp"), epsg, "pme_poles")
    cust_out = _read_layer_if_exists(ctx, _pick_final_path("cust_out.shp", "customer_points.shp"), epsg, "customer_points")

    usage = MBUD.usage_from_layers(
        poles=poles,
        net=net,
        svc=svc,
        supports_pts=sup_pts,
        supports_lns=sup_lns,
        pme_poles=pme,
        cust_out=cust_out,
    )
    return MBUD.evaluate(usage, ctx.get("parameters") if isinstance(ctx.get("parameters"), dict) else {})


def _ctx_pick(ctx: Dict[str, Any], *names: str, required: bool = False) -> Any:
    for name in names:
        if name in ctx and ctx.get(name) not in (None, ""):
            return ctx.get(name)
    if required:
        raise KeyError(f"Missing required context value. Tried: {', '.join(names)}")
    return None


# -----------------------------
# Map rendering (matplotlib)
# -----------------------------

def _plot_map_matplotlib(ctx: Dict[str, Any], epsg: int) -> str:
    """
    Render map using matplotlib if available.
    Lazy imports avoid backend issues in headless runs.
    """
    import matplotlib
    matplotlib.use("Agg")  # headless-safe
    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib.backends.backend_pdf import PdfPages  # type: ignore

    final_dir = ctx["final_dir"]
    maps_dir = ctx["maps_dir"]
    proj = str(ctx.get("project_name", "Project"))
    pdf_path = os.path.join(maps_dir, "map.pdf")
    _ensure_dir(maps_dir)

    layers: Dict[str, gpd.GeoDataFrame] = {}

    def load(name: str, fn: str) -> None:
        p = os.path.join(final_dir, fn)
        gdf = _read_layer_if_exists(ctx, p, epsg, name)
        if gdf is not None:
            layers[name] = gdf

    def load_any(name: str, *fns: str) -> None:
        for fn in fns:
            p = os.path.join(final_dir, fn)
            gdf = _read_layer_if_exists(ctx, p, epsg, name)
            if gdf is not None:
                layers[name] = gdf
                return

    load("cust_buf", "cust_buf.shp")
    load("net_lns", "net_lns.shp")
    load("poles_all", "poles_all.shp")
    load("pme_poles", "pme_poles.shp")
    load_any("supports_lns", "stays_lines.shp", "supports_lines.shp", "supports_lns.shp")
    load_any("supports_pts", "stays_points.shp", "supports_points.shp", "supports_pts.shp")
    load("svc_cbl", "svc_cbl.shp")
    load("cust_out", "cust_out.shp")
    load("exceptions", "exceptions.shp")

    if not layers:
        raise RuntimeError("No layers found to plot for map.pdf.")

    # Determine extent
    bbs: List[Tuple[float, float, float, float]] = []
    for gdf in layers.values():
        if gdf is None or gdf.empty:
            continue
        try:
            bb = tuple(float(x) for x in gdf.total_bounds.tolist())
            if bb[2] > bb[0] and bb[3] > bb[1]:
                bbs.append(bb)  # type: ignore[arg-type]
        except Exception:
            pass

    bounds = _union_bounds(bbs)
    if bounds is None:
        raise RuntimeError("Could not determine map extent (all layers empty or invalid).")

    xmin, ymin, xmax, ymax = bounds
    pad = 0.05
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    extent = (xmin - dx, ymin - dy, xmax + dx, ymax + dy)

    def _add_scale_bar(ax) -> None:
        xmin2, ymin2, xmax2, ymax2 = extent
        width = xmax2 - xmin2
        height = ymax2 - ymin2
        if width <= 0 or height <= 0:
            return
        length = _nice_scale_length_m(width)
        pad_x = width * 0.05
        pad_y = height * 0.05
        x0 = xmin2 + pad_x
        y0 = ymin2 + pad_y
        ax.plot([x0, x0 + length], [y0, y0], linewidth=3)
        ax.text(x0, y0 + pad_y * 0.3, "0 m", va="bottom")
        ax.text(x0 + length, y0 + pad_y * 0.3, f"{int(length)} m", ha="right", va="bottom")

    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.set_title(f"{proj} — Electricity Network")

        # Customers (served/unserved)
        if "cust_out" in layers and not layers["cust_out"].empty:
            co = layers["cust_out"]
            if "served" in co.columns:
                ok = co[co["served"].fillna(0).astype(int) == 1]
                bad = co[co["served"].fillna(0).astype(int) != 1]
            elif "status" in co.columns:
                s = co["status"].astype(str).str.upper()
                ok = co[s == "SERVED"]
                bad = co[s != "SERVED"]
            else:
                ok = co
                bad = co.iloc[0:0].copy()

            if not ok.empty:
                ok.plot(ax=ax, markersize=6, label="Customers (served)")
            if not bad.empty:
                bad.plot(ax=ax, markersize=12, label="Customers (unserved)")

        if "cust_buf" in layers and not layers["cust_buf"].empty:
            layers["cust_buf"].boundary.plot(ax=ax, linewidth=0.8, label="Customer buffers")

        if "svc_cbl" in layers and not layers["svc_cbl"].empty:
            layers["svc_cbl"].plot(ax=ax, linewidth=0.8, label="Service cables")

        if "supports_lns" in layers and not layers["supports_lns"].empty:
            layers["supports_lns"].plot(ax=ax, linewidth=1.0, label="Stays (lines)")
        if "supports_pts" in layers and not layers["supports_pts"].empty:
            layers["supports_pts"].plot(ax=ax, markersize=10, label="Stays (points)")

        if "poles_all" in layers and not layers["poles_all"].empty:
            layers["poles_all"].plot(ax=ax, markersize=8, label="Poles")
        if "pme_poles" in layers and not layers["pme_poles"].empty:
            layers["pme_poles"].plot(ax=ax, markersize=18, label="PME poles")

        if "net_lns" in layers and not layers["net_lns"].empty:
            nl = layers["net_lns"]
            if "is_trunk" in nl.columns and nl["is_trunk"].notna().any():
                trunk = nl[nl["is_trunk"] == 1]
                feed = nl[nl["is_trunk"] == 0]
                if not trunk.empty:
                    trunk.plot(ax=ax, linewidth=2.5, label="Trunk lines")
                if not feed.empty:
                    feed.plot(ax=ax, linewidth=1.5, label="Feeder lines")
            else:
                nl.plot(ax=ax, linewidth=2.0, label="Network lines")

        if "exceptions" in layers and not layers["exceptions"].empty:
            layers["exceptions"].plot(ax=ax, markersize=20, label="Exceptions")

        ax.set_xlim(extent[0], extent[2])
        ax.set_ylim(extent[1], extent[3])
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper right")
        _add_scale_bar(ax)
        ax.set_xlabel(f"X (EPSG:{epsg})")
        ax.set_ylabel(f"Y (EPSG:{epsg})")

        pdf.savefig(fig)
        plt.close(fig)

    return pdf_path


# -----------------------------
# Map rendering (ReportLab fallback)
# -----------------------------

def _plot_map_reportlab(ctx: Dict[str, Any], epsg: int) -> str:
    """
    Minimal, robust fallback PDF map renderer using ReportLab.
    Produces: title, drawn geometries (basic), legend, scale bar.

    IMPORTANT FIX: Canvas has no moveTo/lineTo; must use beginPath()/drawPath().
    """
    from reportlab.lib.pagesizes import landscape, letter  # type: ignore
    from reportlab.pdfgen.canvas import Canvas  # type: ignore

    final_dir = ctx["final_dir"]
    maps_dir = ctx["maps_dir"]
    proj = str(ctx.get("project_name", "Project"))
    pdf_path = os.path.join(maps_dir, "map.pdf")
    _ensure_dir(maps_dir)

    def load(fn: str, name: str) -> Optional[gpd.GeoDataFrame]:
        return _read_layer_if_exists(ctx, os.path.join(final_dir, fn), epsg, name)

    def load_any(name: str, *fns: str) -> Optional[gpd.GeoDataFrame]:
        for fn in fns:
            gdf = load(fn, name)
            if gdf is not None:
                return gdf
        return None

    cust_buf = load("cust_buf.shp", "cust_buf")
    net_lns = load("net_lns.shp", "net_lns")
    poles_all = load("poles_all.shp", "poles_all")
    pme_poles = load("pme_poles.shp", "pme_poles")
    supports_lns = load_any("supports_lns", "stays_lines.shp", "supports_lines.shp", "supports_lns.shp")
    supports_pts = load_any("supports_pts", "stays_points.shp", "supports_points.shp", "supports_pts.shp")
    svc_cbl = load("svc_cbl.shp", "svc_cbl")
    cust_out = load("cust_out.shp", "cust_out")
    exceptions = load("exceptions.shp", "exceptions")

    layers = [
        ("cust_buf", cust_buf),
        ("net_lns", net_lns),
        ("svc_cbl", svc_cbl),
        ("supports_lns", supports_lns),
        ("supports_pts", supports_pts),
        ("poles_all", poles_all),
        ("pme_poles", pme_poles),
        ("cust_out", cust_out),
        ("exceptions", exceptions),
    ]

    bbs: List[Tuple[float, float, float, float]] = []
    for _nm, gdf in layers:
        if gdf is None or gdf.empty:
            continue
        try:
            bb = tuple(float(x) for x in gdf.total_bounds.tolist())
            if bb[2] > bb[0] and bb[3] > bb[1]:
                bbs.append(bb)  # type: ignore[arg-type]
        except Exception:
            pass

    bounds = _union_bounds(bbs)
    if bounds is None:
        raise RuntimeError("ReportLab map: could not determine map extent (all layers empty/invalid).")

    xmin, ymin, xmax, ymax = bounds
    pad = 0.05
    dx = (xmax - xmin) * pad
    dy = (ymax - ymin) * pad
    xmin -= dx
    ymin -= dy
    xmax += dx
    ymax += dy

    pw, ph = landscape(letter)
    margin = 36
    title_h = 28
    legend_w = 210

    draw_w = pw - 2 * margin - legend_w
    draw_h = ph - 2 * margin - title_h
    if draw_w <= 10 or draw_h <= 10:
        raise RuntimeError("ReportLab map: invalid draw area.")

    w_m = max(1e-9, (xmax - xmin))
    h_m = max(1e-9, (ymax - ymin))

    sx = draw_w / w_m
    sy = draw_h / h_m
    s = min(sx, sy)

    used_w = w_m * s
    used_h = h_m * s
    ox = margin + (draw_w - used_w) / 2.0
    oy = margin + (draw_h - used_h) / 2.0

    def tx(x: float) -> float:
        return float(ox + (x - xmin) * s)

    def ty(y: float) -> float:
        return float(oy + (y - ymin) * s)

    def _iter_line_geoms(g: BaseGeometry):
        if g is None or g.is_empty:
            return []
        gt = getattr(g, "geom_type", "")
        if gt == "LineString":
            return [g]
        if gt == "MultiLineString":
            return list(getattr(g, "geoms", []))
        return []

    def _iter_poly_geoms(g: BaseGeometry):
        if g is None or g.is_empty:
            return []
        gt = getattr(g, "geom_type", "")
        if gt == "Polygon":
            return [g]
        if gt == "MultiPolygon":
            return list(getattr(g, "geoms", []))
        return []

    def draw_linestring(c, ls: LineString, lw: float = 1.0) -> None:
        try:
            coords = list(ls.coords)
            if len(coords) < 2:
                return
            c.setLineWidth(lw)
            path = c.beginPath()
            x0, y0 = coords[0]
            path.moveTo(tx(x0), ty(y0))
            for (x, y) in coords[1:]:
                path.lineTo(tx(x), ty(y))
            c.drawPath(path, stroke=1, fill=0)
        except Exception:
            pass

    def draw_point(c, p: Point, r: float = 2.0) -> None:
        try:
            c.circle(tx(p.x), ty(p.y), r, stroke=1, fill=0)
        except Exception:
            pass

    def draw_polygon_boundary(c, poly: Polygon, lw: float = 0.5) -> None:
        try:
            ext = list(poly.exterior.coords)
            if len(ext) < 2:
                return
            c.setLineWidth(lw)
            path = c.beginPath()
            x0, y0 = ext[0]
            path.moveTo(tx(x0), ty(y0))
            for (x, y) in ext[1:]:
                path.lineTo(tx(x), ty(y))
            c.drawPath(path, stroke=1, fill=0)
        except Exception:
            pass

    from reportlab.pdfgen.canvas import Canvas  # type: ignore
    c = Canvas(pdf_path, pagesize=landscape(letter))

    # Title
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin, ph - margin - 18, f"{proj} — Electricity Network")
    c.setFont("Helvetica", 9)
    c.drawString(margin, ph - margin - 32, f"EPSG:{epsg}")

    # Frame
    c.setLineWidth(0.5)
    c.rect(margin, margin, draw_w, draw_h, stroke=1, fill=0)

    # Draw order
    if cust_buf is not None and not cust_buf.empty:
        for geom in cust_buf.geometry.tolist():
            for poly in _iter_poly_geoms(geom):
                draw_polygon_boundary(c, poly, lw=0.5)

    if net_lns is not None and not net_lns.empty:
        has_trunk = ("is_trunk" in net_lns.columns) and net_lns["is_trunk"].notna().any()
        if has_trunk:
            trunk = net_lns[net_lns["is_trunk"] == 1]
            feed = net_lns[net_lns["is_trunk"] == 0]
            for geom in feed.geometry.tolist():
                for ls in _iter_line_geoms(geom):
                    draw_linestring(c, ls, lw=1.0)
            for geom in trunk.geometry.tolist():
                for ls in _iter_line_geoms(geom):
                    draw_linestring(c, ls, lw=2.0)
        else:
            for geom in net_lns.geometry.tolist():
                for ls in _iter_line_geoms(geom):
                    draw_linestring(c, ls, lw=1.5)

    if svc_cbl is not None and not svc_cbl.empty:
        for geom in svc_cbl.geometry.tolist():
            for ls in _iter_line_geoms(geom):
                draw_linestring(c, ls, lw=0.8)

    if supports_lns is not None and not supports_lns.empty:
        for geom in supports_lns.geometry.tolist():
            for ls in _iter_line_geoms(geom):
                draw_linestring(c, ls, lw=1.0)

    if supports_pts is not None and not supports_pts.empty:
        for geom in supports_pts.geometry.tolist():
            if isinstance(geom, Point):
                draw_point(c, geom, r=2.5)

    if poles_all is not None and not poles_all.empty:
        for geom in poles_all.geometry.tolist():
            if isinstance(geom, Point):
                draw_point(c, geom, r=2.0)

    if pme_poles is not None and not pme_poles.empty:
        for geom in pme_poles.geometry.tolist():
            if isinstance(geom, Point):
                draw_point(c, geom, r=3.5)

    if cust_out is not None and not cust_out.empty:
        for geom in cust_out.geometry.tolist():
            if isinstance(geom, Point):
                draw_point(c, geom, r=1.8)

    if exceptions is not None and not exceptions.empty:
        for geom in exceptions.geometry.tolist():
            if isinstance(geom, Point):
                draw_point(c, geom, r=4.0)

    # Scale bar
    width_m = (xmax - xmin)
    bar_m = _nice_scale_length_m(width_m)
    bar_px = bar_m * s
    sb_x = margin + 12
    sb_y = margin + 12
    c.setLineWidth(2.0)
    c.line(sb_x, sb_y, sb_x + bar_px, sb_y)
    c.setFont("Helvetica", 8)
    c.drawString(sb_x, sb_y + 6, "0 m")
    c.drawRightString(sb_x + bar_px, sb_y + 6, f"{int(bar_m)} m")

    # Legend
    lx = margin + draw_w + 12
    ly = margin + draw_h - 12
    c.setFont("Helvetica-Bold", 10)
    c.drawString(lx, ly, "Legend")
    c.setFont("Helvetica", 9)
    y = ly - 16

    def leg_line(label: str, lw: float) -> None:
        nonlocal y
        c.setLineWidth(lw)
        c.line(lx, y, lx + 30, y)
        c.setLineWidth(0.5)
        c.drawString(lx + 36, y - 3, label)
        y -= 14

    def leg_point(label: str, r: float) -> None:
        nonlocal y
        c.circle(lx + 15, y, r, stroke=1, fill=0)
        c.drawString(lx + 36, y - 3, label)
        y -= 14

    if net_lns is not None and not net_lns.empty and ("is_trunk" in net_lns.columns) and net_lns["is_trunk"].notna().any():
        leg_line("Trunk lines", 2.0)
        leg_line("Feeder lines", 1.0)
    else:
        leg_line("Network lines", 1.5)

    leg_line("Service cables", 0.8)
    leg_line("Stays (lines)", 1.0)
    leg_point("Stays (points)", 2.5)
    leg_point("Poles", 2.0)
    leg_point("PME poles", 3.5)
    leg_point("Customers", 1.8)
    leg_point("Exceptions", 4.0)

    c.showPage()
    c.save()
    return pdf_path


# -----------------------------
# Final summary
# -----------------------------

def _build_final_summary(ctx: Dict[str, Any], epsg: int) -> List[str]:
    """
    Compute deterministic summary lines from available outputs + ctx stage keys.
    """
    final_dir = ctx["final_dir"]
    inter_dir = ctx["inter_dir"]

    def _pick_final_path(*names: str) -> str:
        name_tuple = tuple(names)
        return _first_existing_layer_path(ctx, final_dir, name_tuple, subfolders=_packaged_layer_subfolders(name_tuple))

    poles = _read_layer_if_exists(ctx, _pick_final_path("poles_all.shp"), epsg, "poles_all")
    pme = _read_layer_if_exists(ctx, _pick_final_path("pme_poles.shp"), epsg, "pme_poles")
    net = _read_layer_if_exists(ctx, _pick_final_path("net_lns.shp"), epsg, "net_lns")
    svc = _read_layer_if_exists(ctx, _pick_final_path("svc_cbl.shp", "service_cables.shp"), epsg, "service_cables")
    cust_out = _read_layer_if_exists(ctx, _pick_final_path("cust_out.shp", "customer_points.shp"), epsg, "customer_points")
    exc = _read_layer_if_exists(ctx, _pick_final_path("exceptions.shp"), epsg, "exceptions")
    sup_lns = _read_layer_if_exists(ctx, _pick_final_path("stays_lines.shp", "supports_lines.shp", "supports_lns.shp"), epsg, "stays_lines")
    sup_pts = _read_layer_if_exists(ctx, _pick_final_path("stays_points.shp", "supports_points.shp", "supports_pts.shp"), epsg, "stays_points")
    route = _read_layer_if_exists(ctx, os.path.join(inter_dir, "main_route.shp"), epsg, "main_route")

    route_len_m = 0.0
    if route is not None and not route.empty:
        try:
            route_len_m = float(route.length.sum())
        except Exception:
            route_len_m = 0.0

    pole_total = int(len(poles)) if poles is not None else 0
    pole_by_type: Dict[str, int] = {}
    feeder_poles = 0
    sup_req = 0
    if poles is not None and not poles.empty:
        if "ptype" in poles.columns:
            pole_by_type = poles["ptype"].astype(str).fillna("").str.strip().value_counts().to_dict()
            pole_by_type = {str(k if k else "(blank)"): int(v) for k, v in pole_by_type.items()}
        elif "Pole Type" in poles.columns:
            pole_by_type = poles["Pole Type"].astype(str).fillna("").str.strip().value_counts().to_dict()
            pole_by_type = {str(k if k else "(blank)"): int(v) for k, v in pole_by_type.items()}
        if "is_feeder" in poles.columns:
            feeder_poles = int((poles["is_feeder"].fillna(0).astype(int) == 1).sum())
        if "sup_req" in poles.columns:
            sup_req = int((poles["sup_req"].fillna(0).astype(int) == 1).sum())

    pme_count = int(len(pme)) if pme is not None else 0
    pme_ids: List[str] = []
    if pme is not None and not pme.empty:
        pme_id_col = "pole_id" if "pole_id" in pme.columns else "Pole ID" if "Pole ID" in pme.columns else ""
        if pme_id_col:
            pme_ids = sorted([str(x) for x in pme[pme_id_col].astype(str).tolist()])

    sup_lns_n = int(len(sup_lns)) if sup_lns is not None else 0
    sup_pts_n = int(len(sup_pts)) if sup_pts is not None else 0

    svc_n = int(len(svc)) if svc is not None else 0
    svc_len_m = _sum_length_if_line(svc) if svc is not None else 0.0

    cust_n = int(len(cust_out)) if cust_out is not None else 0
    served_n = 0
    unserved_n = 0
    if cust_out is not None and not cust_out.empty:
        if "served" in cust_out.columns:
            served_n = int((cust_out["served"].fillna(0).astype(int) == 1).sum())
            unserved_n = int(cust_n - served_n)
        elif "status" in cust_out.columns:
            s = cust_out["status"].astype(str).str.upper()
            served_n = int((s == "SERVED").sum())
            unserved_n = int(cust_n - served_n)

    exc_n = int(len(exc)) if exc is not None else 0
    exc_break: Dict[str, int] = {}
    if exc is not None and not exc.empty:
        exc_break = _count_by_any_field(exc, ["status", "reason"])

    net_total_n = int(len(net)) if net is not None else 0
    net_total_len = _sum_length_if_line(net) if net is not None else 0.0

    trunk_n = feeder_n = 0
    trunk_len = feeder_len = 0.0
    if net is not None and (not net.empty):
        if "is_trunk" in net.columns and net["is_trunk"].notna().any():
            trunk = net[net["is_trunk"] == 1]
            feed = net[net["is_trunk"] == 0]
            trunk_n = int(len(trunk))
            feeder_n = int(len(feed))
            trunk_len = _sum_length_if_line(trunk)
            feeder_len = _sum_length_if_line(feed)
        elif "kind" in net.columns:
            trunk = net[net["kind"].astype(str).str.lower() == "trunk"]
            feed = net[net["kind"].astype(str).str.lower().isin(["feeder", "feed"])]
            trunk_n = int(len(trunk))
            feeder_n = int(len(feed))
            trunk_len = _sum_length_if_line(trunk)
            feeder_len = _sum_length_if_line(feed)

    missing = [k for k in SPEC.get_stage10_contract_keys() if ctx.get(k) in (None, "")]
    if missing:
        legacy_cover = {
            "stage10_root_pole_ids": _ctx_pick(ctx, "stage10_root_poles", "stage10_roots"),
            "stage10_furthest_cust_id": _ctx_pick(ctx, "stage10_furthest_customer_id"),
            "stage10_furthest_pole_id": _ctx_pick(ctx, "stage10_furthest_pole_id"),
            "stage10_furthest_net_m": _ctx_pick(ctx, "stage10_net_len_m"),
            "stage10_furthest_total_m": _ctx_pick(ctx, "stage10_total_len_m"),
            "stage10_vdrop_v": _ctx_pick(ctx, "stage10_vdrop_v"),
            "stage10_vdrop_avg_pct": _ctx_pick(ctx, "stage10_vdrop_pct_avg"),
            "stage10_vdrop_max_pct": _ctx_pick(ctx, "stage10_vdrop_pct_max"),
            "stage10_evaluated": _ctx_pick(ctx, "stage10_served_eval"),
            "stage10_no_path": _ctx_pick(ctx, "stage10_no_path"),
            "stage10_components": _ctx_pick(ctx, "stage10_graph_components", "stage10_components"),
            "stage10_furthest_path_poles": _ctx_pick(ctx, "stage10_furthest_path_poles"),
        }
        unresolved = [
            k
            for k in missing
            if k not in {"stage10_furthest_path_poles", "stage10_vdrop_v"} and legacy_cover.get(k) in (None, "")
        ]
        if unresolved:
            raise KeyError(f"Stage12 cannot build final summary because Stage10 contract is incomplete: {unresolved}")

    fur_cust = str(_ctx_pick(ctx, "stage10_furthest_cust_id", "stage10_furthest_customer_id") or "")
    fur_pole = str(_ctx_pick(ctx, "stage10_furthest_pole_id", required=True) or "")
    fur_root = str(_ctx_pick(ctx, "stage10_assigned_root_id", "stage10_root_pole_id") or "")
    net_m = _ctx_pick(ctx, "stage10_furthest_net_m", "stage10_net_len_m")
    total_m = _ctx_pick(ctx, "stage10_furthest_total_m", "stage10_total_len_m")
    vdp_max = _ctx_pick(ctx, "stage10_vdrop_max_pct", "stage10_vdrop_pct_max")
    vdp_avg = _ctx_pick(ctx, "stage10_vdrop_avg_pct", "stage10_vdrop_pct_avg")
    roots = _ctx_pick(ctx, "stage10_root_pole_ids", "stage10_root_poles", "stage10_roots")
    comps = _ctx_pick(ctx, "stage10_components", "stage10_graph_components")
    no_path = _ctx_pick(ctx, "stage10_no_path")
    served_eval = _ctx_pick(ctx, "stage10_evaluated", "stage10_served_eval")

    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    proj = str(ctx.get("project_name") or "")
    run_id = str(ctx.get("run_id") or "")

    lines: List[str] = []
    lines.append("=== FINAL SUMMARY (Stage 12) ===")
    lines.append(f"Timestamp: {now}")
    if proj:
        lines.append(f"Project: {proj}")
    if run_id:
        lines.append(f"RunID: {run_id}")
    lines.append(f"CRS: EPSG:{epsg}")

    if route_len_m > 0:
        lines.append(f"Route length (main_route): {route_len_m:.1f} m")
    else:
        lines.append("Route length (main_route): (not available)")

    lines.append(f"Poles: total={pole_total} feeder_poles={feeder_poles} sup_req={sup_req}")
    if pole_by_type:
        items = sorted(pole_by_type.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append("Poles by type (ptype): " + ", ".join([f"{k}={v}" for k, v in items]))
    else:
        lines.append("Poles by type (ptype): (not available)")

    lines.append(f"PME poles: count={pme_count}")
    if pme_ids:
        if len(pme_ids) <= 50:
            lines.append("PME pole_id list: " + ", ".join(pme_ids))
        else:
            lines.append("PME pole_id list (first 50): " + ", ".join(pme_ids[:50]) + " ...")

    lines.append(f"Supports: lines={sup_lns_n} points={sup_pts_n}")

    lines.append(f"Network lines (net_lns): count={net_total_n} total_length={net_total_len:.1f} m")
    if trunk_n or feeder_n:
        lines.append(f"Trunk: count={trunk_n} length={trunk_len:.1f} m")
        lines.append(f"Feeder: count={feeder_n} length={feeder_len:.1f} m")
    else:
        lines.append("Trunk/Feeder split: (not available)")

    lines.append(f"Service cables (svc_cbl): count={svc_n} total_length={svc_len_m:.1f} m")

    if cust_n > 0:
        pct = 100.0 * served_n / max(1, cust_n)
        lines.append(f"Customers (cust_out): total={cust_n} served={served_n} unserved={unserved_n} ({pct:.1f}% served)")
    else:
        lines.append("Customers (cust_out): (not available)")

    lines.append(f"Exceptions: count={exc_n}")
    if exc_break:
        top = list(exc_break.items())[:12]
        lines.append("Exceptions breakdown (top): " + ", ".join([f"{k}={v}" for k, v in top]))
    else:
        lines.append("Exceptions breakdown: (not available)")

    if fur_cust:
        lines.append(
            "Voltage drop (Stage10): "
            f"furthest_cust={fur_cust} furthest_pole={fur_pole} root={fur_root} "
            f"net_m={_fmt_float(net_m,1)} total_m={_fmt_float(total_m,1)} "
            f"vdrop_avg_pct={_fmt_float(vdp_avg,2)} vdrop_max_pct={_fmt_float(vdp_max,2)} "
            f"served_eval={_fmt_int(served_eval)} no_path={_fmt_int(no_path)} components={_fmt_int(comps)}"
        )
        if isinstance(roots, list) and roots:
            lines.append("Stage10 roots: " + ", ".join([str(r) for r in roots]))
    else:
        lines.append("Voltage drop (Stage10): (not available)")

    try:
        mat_report = _material_budget_report_from_layers(ctx, epsg)
        lines.append(
            "Material constraints: "
            f"mode={mat_report.get('mode', 'warn_only')} status={mat_report.get('status', 'OK')}"
        )
        overages = dict(mat_report.get("overages", {}) or {})
        if overages:
            top = sorted(overages.items(), key=lambda kv: str(kv[0]))[:8]
            lines.append("Material overages: " + ", ".join([f"{k}={float(v):.1f}" for k, v in top]))
        else:
            constrained = []
            for metric, row in sorted((mat_report.get("items") or {}).items()):
                if row.get("limit") is not None:
                    constrained.append(
                        f"{metric} used={float(row.get('used', 0.0) or 0.0):.1f} "
                        f"limit={float(row.get('limit', 0.0) or 0.0):.1f}"
                    )
            if constrained:
                lines.append("Material constrained items: " + "; ".join(constrained[:8]))
    except Exception as _mat_sum_e:
        lines.append(f"Material constraints: (not available: {_mat_sum_e})")

    lines.append("=== END FINAL SUMMARY ===")
    return lines


# -----------------------------
# Materials inventory CSV (BOM)
# -----------------------------

def _write_materials_inventory_csv(ctx: Dict[str, Any], epsg: int) -> str:
    """
    Legacy compatibility hook.

    Delivered outputs must contain only one CSV: bill_of_quantities.csv.
    Remove any stale materials_inventory.csv and return no path.
    """
    final_dir = str(ctx.get("final_dir") or "").strip()
    if final_dir:
        try:
            legacy_path = os.path.join(final_dir, "materials_inventory.csv")
            if os.path.exists(legacy_path):
                os.remove(legacy_path)
        except Exception:
            pass
    return ""


# -----------------------------
# Stage runner
# -----------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        params = ctx.get("parameters") or {}
        if bool(ctx.get("topology_mutated_after_stage10", False)):
            return U._fail(
                ctx,
                "Topology was modified after Stage10 metrics were computed. Re-run Stage10 and Stage11 before Stage12.",
            )
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; Stage 13 must provide EPSG.")

        if not ctx.get("final_dir") or not ctx.get("inter_dir") or not ctx.get("maps_dir") or not ctx.get("run_dir"):
            return U._fail(ctx, "Missing run directories in context; run Stage 1 first.")

        if not ctx.get("run_settings_path"):
            ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        _ensure_dir(ctx["final_dir"])
        _ensure_dir(ctx["maps_dir"])

        final_dir = ctx["final_dir"]
        inter_dir = ctx["inter_dir"]

        # --- Ensure cust_buf is copied into final ---
        src_cust_buf = os.path.join(inter_dir, "cust_buf.shp")
        dst_cust_buf = os.path.join(final_dir, "cust_buf.shp")
        _ensure_final_copy(ctx, src_cust_buf, dst_cust_buf, "cust_buf")

        # --- Ensure net_lns exists; fallback build if missing ---
        net_lns_path = os.path.join(final_dir, "net_lns.shp")
        if not os.path.exists(net_lns_path):
            cand_a = os.path.join(inter_dir, "net_lns_work.shp")  # Stage5 naming
            cand_b = os.path.join(inter_dir, "net_work.shp")      # legacy naming
            src_net = cand_a if os.path.exists(cand_a) else (cand_b if os.path.exists(cand_b) else "")
            if not src_net:
                return U._fail(ctx, "Missing net_lns.shp and no net_lns_work.shp / net_work.shp to build fallback. Run Stage 6/11 first.")

            U._log(ctx, f"Stage12 WARNING: net_lns.shp missing; creating fallback from {os.path.basename(src_net)}.")

            netw = gpd.read_file(src_net)
            netw = U._reproject_to_epsg(netw, epsg, ctx, "net_work_fallback")

            # ---------- PATCH START (derive/preserve trunk/feeder + user trunk priority + cable sizes) ----------
            # Determine/normalize kind + is_trunk using the best available signals.
            # Priority for filling blanks:
            #   explicit is_trunk -> ln_kind -> ln_type -> kind -> (USER_TRUNK when enabled) -> default trunk
            use_user_trunk = int(ctx.get("user_trunk_enabled") or 0) == 1

            if "ln_kind" in netw.columns:
                netw["ln_kind"] = netw["ln_kind"].astype(str).str.upper().fillna("")
            if "ln_type" in netw.columns:
                netw["ln_type"] = netw["ln_type"].astype(str).str.lower().fillna("")
            if "kind" in netw.columns:
                netw["kind"] = netw["kind"].astype(str).str.lower().fillna("")

            if "is_trunk" in netw.columns:
                try:
                    netw["is_trunk"] = netw["is_trunk"].where(netw["is_trunk"].notna(), None)
                except Exception:
                    pass
            else:
                netw["is_trunk"] = None

            missing_mask = netw["is_trunk"].isna()

            # Fill from ln_kind/ln_type/kind
            if missing_mask.any():
                derived = None
                if "ln_kind" in netw.columns:
                    derived = (netw.loc[missing_mask, "ln_kind"] == "TRUNK").astype(int)
                elif "ln_type" in netw.columns:
                    derived = (netw.loc[missing_mask, "ln_type"] == "trunk").astype(int)
                elif "kind" in netw.columns:
                    derived = (netw.loc[missing_mask, "kind"] == "trunk").astype(int)

                if derived is not None:
                    netw.loc[missing_mask, "is_trunk"] = derived

            # USER TRUNK PRIORITY (only where still missing)
            missing_mask2 = netw["is_trunk"].isna()
            if use_user_trunk and missing_mask2.any() and ("src_seg" in netw.columns):
                try:
                    is_user = netw.loc[missing_mask2, "src_seg"].astype(str).str.contains("USER_TRUNK", case=False, na=False)
                    netw.loc[missing_mask2, "is_trunk"] = is_user.astype(int)
                except Exception:
                    pass

            # Final default (spec legacy): default trunk when unknown
            missing_mask3 = netw["is_trunk"].isna()
            if missing_mask3.any():
                netw.loc[missing_mask3, "is_trunk"] = 1

            try:
                netw["is_trunk"] = netw["is_trunk"].fillna(1).astype(int)
            except Exception:
                pass

            # Normalize ln_kind like Stage11 output (lowercase strings trunk/feeder)
            netw["ln_kind"] = netw["is_trunk"].apply(lambda v: "trunk" if int(v or 0) == 1 else "feeder")

            # Also keep a simple kind alias (used by older code paths)
            if "kind" not in netw.columns:
                netw["kind"] = netw["ln_kind"]
            else:
                try:
                    netw["kind"] = netw["ln_kind"]
                except Exception:
                    pass

            # Cable sizing like Stage11
            trunk_mm2 = int(params.get("trunk_mm2", 50) or 50)
            feeder_mm2 = int(params.get("feeder_mm2", 25) or 25)
            netw["cbl_mm2"] = netw["is_trunk"].apply(lambda v: trunk_mm2 if int(v or 0) == 1 else feeder_mm2)

            if "ln_id" not in netw.columns:
                netw["ln_id"] = [f"L{i+1:06d}" for i in range(len(netw))]

            if "len_m" not in netw.columns:
                try:
                    netw["len_m"] = netw.geometry.length.astype(float)
                except Exception:
                    netw["len_m"] = 0.0

            # Preserve whichever endpoint id columns exist
            keep_cols = [
                "ln_id",
                "is_trunk",
                "cbl_mm2",
                "ln_kind",
                "kind",
                "backbone_id",
                "root_i",
                "a_pid",
                "b_pid",
                "from_id",
                "to_id",
                "a_id",
                "b_id",
                "len_m",
                "geometry",
            ]
            cols_present = [c for c in keep_cols if c in netw.columns]
            net_out = netw[cols_present].copy()
            net_out_preview_source = net_out.copy()
            preserve_fixed_geometry = str(ctx.get("edited_grid_preserve_network_geometry", "") or "").strip().lower() in {
                "1",
                "true",
                "yes",
                "y",
                "on",
            }
            try:
                net_cycle_probe, cyc_rep = NTRUTH.enforce_radial_no_cycles(net_out.copy(), strict_trunk_priority=True)
                if preserve_fixed_geometry:
                    ctx["stage12_cycle_edges_would_remove_fixed_geometry"] = int(cyc_rep.get("cycle_edges_removed", 0))
                    if int(cyc_rep.get("cycle_edges_removed", 0)) > 0:
                        U._log(
                            ctx,
                            "Stage12 fallback WARNING: fixed edited-grid net_lns contains cycle edge(s) that would normally be pruned "
                            f"(cycles_before={cyc_rep.get('cycle_count_before', 0)}, "
                            f"edges_would_remove={cyc_rep.get('cycle_edges_removed', 0)}). "
                            "Continuing without mutating supplied geometry.",
                        )
                else:
                    net_out = net_cycle_probe
                if (not preserve_fixed_geometry) and int(cyc_rep.get("cycle_edges_removed", 0)) > 0:
                    U._log(
                        ctx,
                        f"Stage12 fallback: removed cycle edges while creating net_lns.shp "
                        f"(cycles_before={cyc_rep.get('cycle_count_before', 0)}, edges_removed={cyc_rep.get('cycle_edges_removed', 0)}).",
                    )
                net_cross_probe, cross_rep = NTRUTH.enforce_no_unsnapped_crossings(net_out.copy(), strict_trunk_priority=True)
                if preserve_fixed_geometry:
                    ctx["stage12_crossing_edges_would_remove_fixed_geometry"] = int(cross_rep.get("crossing_edges_removed", 0))
                    if int(cross_rep.get("crossing_edges_removed", 0)) > 0:
                        U._log(
                            ctx,
                            "Stage12 fallback WARNING: fixed edited-grid net_lns contains unsnapped crossing edge(s) that would normally be pruned "
                            f"(pairs_detected={cross_rep.get('crossing_pairs_detected', 0)}, "
                            f"edges_would_remove={cross_rep.get('crossing_edges_removed', 0)}). "
                            "Continuing without mutating supplied geometry.",
                        )
                else:
                    net_out = net_cross_probe
                if (not preserve_fixed_geometry) and int(cross_rep.get("crossing_edges_removed", 0)) > 0:
                    U._log(
                        ctx,
                        f"Stage12 fallback: removed geometric crossing edges while creating net_lns.shp "
                        f"(pairs_detected={cross_rep.get('crossing_pairs_detected', 0)}, edges_removed={cross_rep.get('crossing_edges_removed', 0)}).",
                    )

                cyc_trunk_removed = [
                    r
                    for r in (cyc_rep.get("removed_edge_records") or [])
                    if (not preserve_fixed_geometry) and int((r or {}).get("is_trunk", 0) or 0) == 1
                ]
                cross_trunk_removed = [
                    r
                    for r in (cross_rep.get("removed_edge_records") or [])
                    if (not preserve_fixed_geometry) and int((r or {}).get("is_trunk", 0) or 0) == 1
                ]
                total_trunk_removed = int(len(cyc_trunk_removed) + len(cross_trunk_removed))
                if total_trunk_removed > 0:
                    def _lbl(rec: Dict[str, Any]) -> str:
                        a = str((rec or {}).get("a", "") or "").strip()
                        b = str((rec or {}).get("b", "") or "").strip()
                        reason = str((rec or {}).get("reason", "") or "").strip().lower()
                        return f"{reason}:{min(a, b)}<->{max(a, b)}"

                    remove_edges = []
                    for rec in (cyc_trunk_removed + cross_trunk_removed):
                        a = str((rec or {}).get("a", "") or "").strip()
                        b = str((rec or {}).get("b", "") or "").strip()
                        if a and b and a != b:
                            remove_edges.append(tuple(sorted([a, b])))

                    labels = sorted([_lbl(r) for r in cyc_trunk_removed + cross_trunk_removed])
                    req_raw = "STAGE12_TRUNK_REMOVAL|" + "|".join(labels)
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
                        "stage": "Stage 12",
                        "add_count": 0,
                        "remove_count": int(total_trunk_removed),
                        "add_edges_sample": [],
                        "remove_edges_sample": labels[:12],
                    }
                    try:
                        preview_payload = TPVIEW.write_trunk_mutation_preview(
                            ctx,
                            net_out_preview_source,
                            request_id=req_id,
                            stage_label="Stage 12",
                            remove_edges=remove_edges,
                        )
                        if isinstance(preview_payload, dict) and preview_payload:
                            payload.update(preview_payload)
                    except Exception as _pv_e:
                        U._log(ctx, f"Stage12 fallback: trunk mutation preview generation skipped: {_pv_e}")
                    ctx["stage12_trunk_mutation_pending"] = payload
                    if not approved:
                        return U._need_user_input(
                            ctx,
                            "TRUNK_MUTATION_APPROVAL",
                            "Stage12 fallback needs to remove trunk edge(s) while cleaning topology. Approval is required.",
                            payload,
                        )
                    U._log(
                        ctx,
                        f"Stage12 fallback: trunk mutation approval accepted (request_id={req_id}, remove={total_trunk_removed}).",
                    )
            except Exception as _cy_e:
                U._log(ctx, f"Stage12 fallback: cycle-prune skipped due to error: {_cy_e}")
            net_out = U._sanitize_fieldnames(net_out)

            _remove_shp_set(net_lns_path)
            U._write_shp(net_out, net_lns_path)
            # ---------- PATCH END ----------

        # --- Build strict deliverables package (run_dir must end with exactly /shp and /kml) ---
        required_final = [
            ("net_lns", os.path.join(final_dir, "net_lns.shp")),
            ("poles_all", os.path.join(final_dir, "poles_all.shp")),
            ("svc_cbl", os.path.join(final_dir, "svc_cbl.shp")),
            ("cust_out", os.path.join(final_dir, "cust_out.shp")),
        ]
        missing = [name for (name, path) in required_final if not os.path.exists(path)]
        if missing:
            return U._fail(ctx, f"Missing required final layer(s) before packaging: {missing}")

        src_gu = str(ctx.get("src_shp") or "").strip()
        if not src_gu or not os.path.exists(src_gu):
            src_gu = str(ctx.get("src_shp_original") or "").strip()
        if not src_gu or not os.path.exists(src_gu):
            return U._fail(ctx, "Missing GU/source layer (src_shp or src_shp_original).")

        run_dir = os.path.abspath(str(ctx["run_dir"]))
        shp_dir = os.path.join(run_dir, "shp")
        kml_dir = os.path.join(run_dir, "kml")
        _ensure_dir(shp_dir)
        _ensure_dir(kml_dir)
        shp_customer_types_dir = os.path.join(shp_dir, "customer types")
        kml_customer_types_dir = os.path.join(kml_dir, "customer types")
        shp_pole_types_dir = os.path.join(shp_dir, "poles by type")
        kml_pole_types_dir = os.path.join(kml_dir, "poles by type")
        shp_supports_dir = os.path.join(shp_dir, "stays")
        kml_supports_dir = os.path.join(kml_dir, "stays")
        _ensure_dir(shp_customer_types_dir)
        _ensure_dir(kml_customer_types_dir)
        _ensure_dir(shp_pole_types_dir)
        _ensure_dir(kml_pole_types_dir)
        _ensure_dir(shp_supports_dir)
        _ensure_dir(kml_supports_dir)

        # 1) trunk + feeder from latest net_lns
        net_latest = gpd.read_file(os.path.join(final_dir, "net_lns.shp"))
        net_latest = U._sanitize_fieldnames(net_latest)
        net_latest = U._reproject_to_epsg(net_latest, epsg, ctx, "net_lns_latest")
        trunk_gdf, feeder_gdf = _split_trunk_feeder(net_latest)

        shp_targets = {
            "trunk_line": _packaged_path(ctx, shp_dir, "trunk_line", ".shp"),
            "feeder_lines": _packaged_path(ctx, shp_dir, "feeder_lines", ".shp"),
            "service_cables": _packaged_path(ctx, shp_dir, "service_cables", ".shp"),
            "poles_all": _packaged_path(ctx, shp_dir, "poles_all", ".shp"),
            "customer_points": _packaged_path(ctx, shp_dir, "customer_points", ".shp"),
            "gu": _packaged_path(ctx, shp_dir, "gu", ".shp"),
        }
        optional_pole_layers = {
            Path(shp_name).stem: os.path.join(final_dir, shp_name)
            for shp_name in PTB.POLE_FILE_NAMES.values()
        }
        optional_pole_layers["pme_poles"] = os.path.join(final_dir, "pme_poles.shp")
        optional_pole_layers["service_poles"] = os.path.join(final_dir, PTB.SERVICE_LAYER_FILENAME)
        export_code_by_stem = {Path(shp_name).stem: code for code, shp_name in PTB.POLE_FILE_NAMES.items()}
        optional_support_layers = {
            "stays_lines": os.path.join(final_dir, "stays_lines.shp"),
            "stays_points": os.path.join(final_dir, "stays_points.shp"),
        }
        if not os.path.exists(optional_support_layers["stays_lines"]):
            fallback = os.path.join(final_dir, "supports_lines.shp")
            optional_support_layers["stays_lines"] = fallback if os.path.exists(fallback) else os.path.join(final_dir, "supports_lns.shp")
        if not os.path.exists(optional_support_layers["stays_points"]):
            fallback = os.path.join(final_dir, "supports_points.shp")
            optional_support_layers["stays_points"] = fallback if os.path.exists(fallback) else os.path.join(final_dir, "supports_pts.shp")

        _write_gdf(ctx, trunk_gdf, shp_targets["trunk_line"], "trunk_line")
        _write_gdf(ctx, feeder_gdf, shp_targets["feeder_lines"], "feeder_lines")
        _write_layer_copy(ctx, os.path.join(final_dir, "svc_cbl.shp"), shp_targets["service_cables"], "service_cables")
        _write_layer_copy(ctx, os.path.join(final_dir, "poles_all.shp"), shp_targets["poles_all"], "poles_all")
        _write_layer_copy(ctx, os.path.join(final_dir, "cust_out.shp"), shp_targets["customer_points"], "customer_points")
        _write_layer_copy(ctx, src_gu, shp_targets["gu"], "gu")
        for stem, src_path in optional_pole_layers.items():
            if not os.path.exists(src_path):
                continue
            dst_path = _packaged_path(ctx, shp_pole_types_dir, stem, ".shp")
            _write_layer_copy(ctx, src_path, dst_path, stem)
            shp_targets[stem] = dst_path
        for stem, src_path in optional_support_layers.items():
            if not os.path.exists(src_path):
                continue
            dst_path = _packaged_path(ctx, shp_supports_dir, stem, ".shp")
            _write_layer_copy(ctx, src_path, dst_path, stem)
            shp_targets[stem] = dst_path

        # 2) per-layer KML exports
        kml_specs = [
            ("trunk_line", "Trunk line", ["ln_id", "ln_kind", "len_m", "cbl_mm2"]),
            ("feeder_lines", "Feeder lines", ["ln_id", "ln_kind", "len_m", "cbl_mm2"]),
            ("service_cables", "Service cables", ["cust_id", "pole_id", "len_m"]),
            ("poles_all", "Poles (all)", list(_PUBLIC_POLE_FIELDS)),
            ("customer_points", "Customer points", ["cust_id", CV.FIELD_TYPE, CV.FIELD_BAND_ALIAS, CV.FIELD_WEIGHT_ALIAS, "status", "pole_id", "served"]),
            ("gu", "GU", ["src_id"]),
        ]
        for stem, src_path in optional_pole_layers.items():
            if stem not in shp_targets:
                continue
            if stem == "pme_poles":
                pretty = "PME poles"
                fields = list(_PUBLIC_POLE_FIELDS)
            elif stem == "service_poles":
                pretty = "Service poles"
                fields = ["pole_id", "ptype", "ptype_base", "ptype_fin", "ptype_eng", "pteng_base", "pteng_fin", "FinalType", "SupportReq", "DrillReq", "Final_PME", "qa_flag"]
            else:
                pretty = PTB.pretty_name_for_export_code(export_code_by_stem.get(stem, stem))
                fields = ["pole_id", "ptype", "ptype_base", "ptype_fin", "ptype_eng", "pteng_base", "pteng_fin", "FinalType", "SupportReq", "DrillReq", "Final_PME", "qa_flag"]
            kml_specs.append((stem, pretty, fields))
        for stem, pretty in (
            ("stays_lines", "Stays (lines)"),
            ("stays_points", "Stays (points)"),
        ):
            if stem in shp_targets:
                kml_specs.append((stem, pretty, ["pole_id", "sup_type", "support_type", "type", "kind", "ptype", "sup_req", "sup_need", "manual_req"]))
        kml_targets: Dict[str, str] = {}
        for stem, layer_name, fields in kml_specs:
            if stem in optional_pole_layers:
                out_kml = _packaged_path(ctx, kml_pole_types_dir, stem, ".kml")
            elif stem in optional_support_layers:
                out_kml = _packaged_path(ctx, kml_supports_dir, stem, ".kml")
            else:
                out_kml = _packaged_path(ctx, kml_dir, stem, ".kml")
            KML.export_layers_to_kml(
                output_path=out_kml,
                layers=[{"name": layer_name, "path": shp_targets[stem], "fields": fields}],
                doc_name=f"{ctx.get('project_name', 'Project')} - {layer_name}",
            )
            kml_targets[stem] = out_kml
            U._log(ctx, f"Stage12: wrote {os.path.basename(out_kml)}")

        customer_type_shp_paths, customer_type_kml_paths = _write_customer_type_exports(
            ctx,
            gpd.read_file(shp_targets["customer_points"]),
            shp_customer_types_dir,
            kml_customer_types_dir,
        )

        # 3) update ctx paths to new strict outputs
        ctx["deliverables_shp_dir"] = shp_dir
        ctx["deliverables_kml_dir"] = kml_dir
        ctx["final_dir"] = shp_dir
        ctx["maps_dir"] = kml_dir
        ctx["trunk_line_shp"] = shp_targets["trunk_line"]
        ctx["feeder_lines_shp"] = shp_targets["feeder_lines"]
        ctx["service_cables_shp"] = shp_targets["service_cables"]
        ctx["poles_all_shp"] = shp_targets["poles_all"]
        ctx["customer_points_shp"] = shp_targets["customer_points"]
        ctx["gu_shp"] = shp_targets["gu"]
        ctx["trunk_line_kml"] = kml_targets["trunk_line"]
        ctx["feeder_lines_kml"] = kml_targets["feeder_lines"]
        ctx["service_cables_kml"] = kml_targets["service_cables"]
        ctx["poles_all_kml"] = kml_targets["poles_all"]
        ctx["customer_points_kml"] = kml_targets["customer_points"]
        ctx["gu_kml"] = kml_targets["gu"]
        ctx["customer_types_shp_dir"] = shp_customer_types_dir
        ctx["customer_types_kml_dir"] = kml_customer_types_dir
        ctx["pole_types_shp_dir"] = shp_pole_types_dir
        ctx["pole_types_kml_dir"] = kml_pole_types_dir
        ctx["poles_by_type_shp_dir"] = shp_pole_types_dir
        ctx["poles_by_type_kml_dir"] = kml_pole_types_dir
        ctx["stays_shp_dir"] = shp_supports_dir
        ctx["stays_kml_dir"] = kml_supports_dir
        ctx["supports_shp_dir"] = shp_supports_dir
        ctx["supports_kml_dir"] = kml_supports_dir
        ctx["customer_type_exports_shp"] = customer_type_shp_paths
        ctx["customer_type_exports_kml"] = customer_type_kml_paths
        for stem in list(optional_pole_layers) + list(optional_support_layers):
            if stem in shp_targets:
                ctx[f"{stem}_shp"] = shp_targets[stem]
            if stem in kml_targets:
                ctx[f"{stem}_kml"] = kml_targets[stem]

        boq_src = os.path.join(final_dir, "bill_of_quantities.csv")
        log_src = os.path.join(final_dir, "process_log.txt")
        boq_dst = _packaged_path(ctx, shp_dir, "bill_of_quantities", ".csv")
        log_dst = _packaged_path(ctx, shp_dir, "process_log", ".txt")
        if _copy_optional_file(ctx, boq_src, boq_dst, "bill_of_quantities.csv"):
            ctx["bill_of_quantities_csv"] = boq_dst
            ctx["exact_bill_of_quantities_csv"] = boq_dst
        for legacy_csv in ("qa_summary.csv", "field_name_map.csv", "materials_inventory.csv", "materials_budget_report.csv"):
            for folder in (final_dir, shp_dir):
                try:
                    legacy_path = os.path.join(folder, legacy_csv)
                    if os.path.exists(legacy_path):
                        os.remove(legacy_path)
                except Exception:
                    pass
        for legacy_key in ("qa_summary_csv", "field_name_map_csv", "materials_budget_report_csv"):
            ctx.pop(legacy_key, None)
        if _copy_optional_file(ctx, log_src, log_dst, "process_log.txt"):
            ctx["pole_truth_process_log"] = log_dst

        # Ensure run_settings does not live inside run_dir before strict cleanup.
        _ensure_run_settings_outside_run_dir(ctx)

        # 4) strict cleanup: keep only /shp and /kml in run_dir
        keep_abs = {os.path.abspath(shp_dir), os.path.abspath(kml_dir)}
        for name in list(os.listdir(run_dir)):
            p = os.path.abspath(os.path.join(run_dir, name))
            if p in keep_abs:
                continue
            _remove_path_strict(p)

        # 5) hard gate: output folder must have exactly two folders and no files
        run_entries = sorted(os.listdir(run_dir))
        if run_entries != ["kml", "shp"]:
            return U._fail(
                ctx,
                f"Strict output packaging failed. run_dir contents must be ['kml','shp'] but got {run_entries}",
            )

        # Keep lightweight summary/material reports alive and compatible with strict outputs.
        try:
            lines = _build_final_summary(ctx, epsg)
            ctx["stage12_summary_line_count"] = int(len(lines))
        except Exception as e:
            U._log(ctx, f"Stage12: summary generation skipped due to error: {e}")
        ctx.pop("materials_inventory_csv", None)

        try:
            material_report = _material_budget_report_from_layers(ctx, epsg)
            json_path, csv_path = MBUD.write_reports(material_report, ctx["final_dir"])
            desired_json = _packaged_path(ctx, ctx["final_dir"], "materials_budget_report", ".json")
            if os.path.abspath(json_path) != os.path.abspath(desired_json):
                try:
                    if os.path.exists(desired_json):
                        os.remove(desired_json)
                    os.replace(json_path, desired_json)
                    json_path = desired_json
                except Exception:
                    pass
            ctx["materials_budget_report_json"] = json_path
            ctx.pop("materials_budget_report_csv", None)
            ctx["materials_budget_status"] = str(material_report.get("status", "OK"))
            ctx["materials_budget_mode"] = str(material_report.get("mode", "warn_only"))
            ctx["materials_budget_overages"] = dict(material_report.get("overages", {}) or {})
            if (
                str(material_report.get("mode", "")).lower() == "strict_cap"
                and material_report.get("overages")
                and not _allow_material_overage_to_continue(ctx, material_report)
            ):
                return U._fail(
                    ctx,
                    "Stage12 material budget hard gate failed: "
                    + ", ".join([f"{k} over by {float(v):.1f}" for k, v in sorted(material_report.get("overages", {}).items())]),
                )
        except Exception as e:
            U._log(ctx, f"Stage12: material budget report generation skipped due to error: {e}")

        U._write_json(ctx["run_settings_path"], ctx)
        return {**ctx, "status": "OK"}

    except Exception as e:
        return U._fail(ctx, f"Stage 12 error: {e}")


# -----------------------------
# Summary leaflet export
# -----------------------------

def _safe_to_wgs84(gdf: Optional[gpd.GeoDataFrame]) -> Optional[gpd.GeoDataFrame]:
    if gdf is None or gdf.empty:
        return gdf
    if gdf.crs is None:
        return gdf
    if gdf.crs.to_epsg() != 4326:
        return gdf.to_crs(epsg=4326)
    return gdf


def _read_if_exists(path: str) -> Optional[gpd.GeoDataFrame]:
    if not os.path.exists(path):
        return None
    try:
        return gpd.read_file(path)
    except Exception:
        return None


def _bounds_center(gdfs: List[Optional[gpd.GeoDataFrame]]) -> Tuple[float, float]:
    xs = []
    ys = []
    for gdf in gdfs:
        if gdf is None or gdf.empty:
            continue
        b = gdf.total_bounds  # minx, miny, maxx, maxy
        xs.extend([b[0], b[2]])
        ys.extend([b[1], b[3]])
    if not xs or not ys:
        return (0.0, 0.0)
    return ((min(ys) + max(ys)) / 2.0, (min(xs) + max(xs)) / 2.0)


def _pole_colour(ptype: Any) -> str:
    s = str(ptype or "").strip().lower()
    colour_map = {
        "term": "red",
        "terminal": "red",
        "inter": "blue",
        "intermediate": "blue",
        "sect": "orange",
        "section": "orange",
        "toff": "purple",
        "teeoff": "purple",
        "tri": "green",
        "threeway": "green",
        "four": "brown",
        "fourway": "brown",
    }
    return colour_map.get(s, "gray")

def generate_summary_leaflet(
    ctx: Dict[str, Any],
    final_dir: str,
    output_html: Optional[str] = None,
) -> Optional[str]:
    """
    Build an interactive Leaflet HTML summary map with toggles for:
    - customer points
    - trunk line
    - feeder line
    - poles (colour-coded by type)
    - service cables

    Uses final_dir:
    - cust_out.shp
    - net_lns.shp   (split into trunk/feeder using is_trunk)
    - poles_all.shp
    - svc_cbl.shp

    IMPORTANT:
    - folium is optional
    - if folium is not installed, this function logs a warning and returns None
    """

    try:
        import folium  # local import so Stage 12 can still run without folium
    except Exception as e:
        U._log(ctx, f"Stage12: WARNING: summary leaflet skipped because folium is not installed: {e}")
        return None

    customer_path = os.path.join(final_dir, "cust_out.shp")
    net_path = os.path.join(final_dir, "net_lns.shp")
    poles_path = os.path.join(final_dir, "poles_all.shp")
    service_path = os.path.join(final_dir, "svc_cbl.shp")

    customers = _safe_to_wgs84(_read_if_exists(customer_path))
    net = _safe_to_wgs84(_read_if_exists(net_path))
    poles = _safe_to_wgs84(_read_if_exists(poles_path))
    service = _safe_to_wgs84(_read_if_exists(service_path))

    trunk = None
    feeder = None

    if net is not None and not net.empty:
        if "is_trunk" in net.columns and net["is_trunk"].notna().any():
            try:
                trunk = net[net["is_trunk"].fillna(0).astype(int) == 1].copy()
                feeder = net[net["is_trunk"].fillna(0).astype(int) == 0].copy()
            except Exception:
                trunk = net.copy()
                feeder = net.iloc[0:0].copy()
        elif "kind" in net.columns:
            try:
                s = net["kind"].astype(str).str.lower().str.strip()
                trunk = net[s == "trunk"].copy()
                feeder = net[s.isin(["feeder", "feed"])].copy()
            except Exception:
                trunk = net.copy()
                feeder = net.iloc[0:0].copy()
        else:
            trunk = net.copy()
            feeder = net.iloc[0:0].copy()

    center_lat, center_lon = _bounds_center([customers, trunk, feeder, poles, service])

    m = folium.Map(location=[center_lat, center_lon], zoom_start=16, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Base Map").add_to(m)

    fg_customers = folium.FeatureGroup(name="Customer points", show=True)
    fg_trunk = folium.FeatureGroup(name="Trunk line", show=True)
    fg_feeder = folium.FeatureGroup(name="Feeder line", show=True)
    fg_poles = folium.FeatureGroup(name="Poles", show=True)
    fg_service = folium.FeatureGroup(name="Service cables", show=True)

    if customers is not None and not customers.empty:
        folium.GeoJson(
            customers.to_json(),
            name="Customer points",
            marker=folium.CircleMarker(radius=4, weight=1, fill=True),
            tooltip=folium.GeoJsonTooltip(fields=[c for c in customers.columns if c != "geometry"][:3]),
        ).add_to(fg_customers)

    if trunk is not None and not trunk.empty:
        folium.GeoJson(
            trunk.to_json(),
            name="Trunk line",
            style_function=lambda feature: {
                "color": "red",
                "weight": 5,
            },
            tooltip=folium.GeoJsonTooltip(fields=[c for c in trunk.columns if c != "geometry"][:3]),
        ).add_to(fg_trunk)

    if feeder is not None and not feeder.empty:
        folium.GeoJson(
            feeder.to_json(),
            name="Feeder line",
            style_function=lambda feature: {
                "color": "blue",
                "weight": 3,
            },
            tooltip=folium.GeoJsonTooltip(fields=[c for c in feeder.columns if c != "geometry"][:3]),
        ).add_to(fg_feeder)

    if service is not None and not service.empty:
        folium.GeoJson(
            service.to_json(),
            name="Service cables",
            style_function=lambda feature: {
                "color": "green",
                "weight": 2,
                "opacity": 0.8,
            },
            tooltip=folium.GeoJsonTooltip(fields=[c for c in service.columns if c != "geometry"][:3]),
        ).add_to(fg_service)

    if poles is not None and not poles.empty:
        for _, row in poles.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            if geom.geom_type != "Point":
                continue

            ptype = row.get("ptype", "")
            colour = _pole_colour(ptype)

            tooltip_lines = []
            for col in poles.columns:
                if col == "geometry":
                    continue
                tooltip_lines.append(f"{col}: {row.get(col)}")
            tooltip_text = "<br>".join(tooltip_lines[:5])

            folium.CircleMarker(
                location=[geom.y, geom.x],
                radius=5,
                color=colour,
                fill=True,
                fill_opacity=0.9,
                tooltip=tooltip_text,
            ).add_to(fg_poles)

    fg_customers.add_to(m)
    fg_trunk.add_to(m)
    fg_feeder.add_to(m)
    fg_poles.add_to(m)
    fg_service.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    if output_html is None:
        output_html = os.path.join(ctx["maps_dir"], "summary_leaflet.html")

    _ensure_dir(os.path.dirname(output_html))
    m.save(output_html)
    U._log(ctx, f"Summary leaflet written: {output_html}")
    return output_html


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", required=True, help="Path to run_settings.json")
    args = ap.parse_args()

    rs = os.path.abspath(args.run_settings)
    ctx = U._read_json(rs)
    out = run_stage(ctx)
    U._write_json(os.path.abspath(out.get("run_settings_path", rs)), out)

    if out.get("status") != "OK":
        print("Stage 12 failed:", out.get("error"))
        return 1

    print("Stage 12 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
