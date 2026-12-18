# =========================
# stage13_main_controller.py
# =========================

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Callable


from PySide6.QtCore import Qt, QObject, Signal, QUrl, QEvent
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QDialogButtonBox, QRadioButton, QTableWidget, QTableWidgetItem,
    QHeaderView, QComboBox, QCheckBox, QWidget
)

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

APP_NAME = "OffGridGen"
APP_MARKETING_VERSION = "Version 6.1"
APP_VERSION = "6.1.0"
APP_WINDOW_TITLE = f"{APP_NAME} ({APP_MARKETING_VERSION})"
CREDITS_MESSAGE = (
    "This program was desined and written by Ethan Simmonds "
    "(https://www.linkedin.com/in/ethan-simmonds/), and Chris Rollins, PE "
    "(https://www.linkedin.com/in/chrisrollins/) for Ignite Energy Access"
)
_POLE_REVIEW_NETWORK_CACHE: Dict[Tuple[Tuple[str, Optional[int], float], ...], gpd.GeoDataFrame] = {}

_SOURCE_DIR = os.path.abspath(os.path.dirname(__file__))
_BUNDLE_DIR = os.path.abspath(getattr(sys, "_MEIPASS", _SOURCE_DIR))
_IS_FROZEN = bool(getattr(sys, "frozen", False))

if _SOURCE_DIR not in sys.path:
    sys.path.insert(0, _SOURCE_DIR)


import stage01_setup_and_params as s01
import stage02_buffers as s02
import stage03_start_point as s03
import stage04_trunk_route as s04
import stage05_poles_and_types as s05
import stage06_qa_feeders_remote as s06
import stage07_pme as s07
import stage08_supports as s08
import stage09_service_cables as s09
import stage10_voltage_drop as s10
import stage10a_material_trim as s10a
import stage11_trunk_feeder_tag as s11
import stage11a_final_pole_truth_and_boq as s11a
import stage12_export_and_map as s12
from gridplanner_core import customer_value as CV
from gridplanner_core import output_naming as ON
from gridplanner_core import pole_truth_boq as PTB
from gridplanner_core import rules as core_rules
from gridplanner_core import spec_profile as core_spec

# -----------------------------
# Optional Qt imports
# -----------------------------
_QT_AVAILABLE = False
_QT_WEB_AVAILABLE = False
try:
    from PySide6.QtCore import Qt, QObject, Signal, Slot, QThread, QUrl, QEvent, QTimer
    from PySide6.QtGui import QAction, QGuiApplication, QPixmap, QColor
    from PySide6.QtWidgets import (
        QApplication,
        QMainWindow,
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QLineEdit,
        QComboBox,
        QDoubleSpinBox,
        QSpinBox,
        QCheckBox,
        QTextEdit,
        QTableWidget,
        QTableWidgetItem,
        QHeaderView,
        QMessageBox,
        QFileDialog,
        QGroupBox,
        QFormLayout,
        QRadioButton,
        QDialog,
        QDialogButtonBox,
        QTabWidget,
        QTabBar,
        QStackedWidget,
        QSplitter,
        QListWidget,
        QListWidgetItem,
        QScrollArea,
        QProgressBar,
        QFrame,
        QSizePolicy,
        QStyledItemDelegate,
        QAbstractItemView,
    )

    _QT_AVAILABLE = True
    try:
        from PySide6.QtWebEngineWidgets import QWebEngineView  # type: ignore
        _QT_WEB_AVAILABLE = True
    except Exception:
        _QT_WEB_AVAILABLE = False
    try:
        from PySide6.QtWebChannel import QWebChannel  # type: ignore
    except Exception:
        QWebChannel = None  # type: ignore
except Exception:
    _QT_AVAILABLE = False
    _QT_WEB_AVAILABLE = False
    QWebChannel = None  # type: ignore

if _QT_AVAILABLE:
    class ResponsiveBannerLabel(QLabel):
        def __init__(self, image_path: str, fallback_text: str, parent: Optional[QWidget] = None):
            super().__init__(parent)
            self._source_pixmap = QPixmap(image_path)
            self._fallback_text = fallback_text
            self.setObjectName("appBanner")
            self.setMinimumHeight(120)
            self.setMaximumHeight(190)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if self._source_pixmap.isNull():
                self.setText(fallback_text)
            else:
                self._refresh_pixmap()

        def resizeEvent(self, event) -> None:
            super().resizeEvent(event)
            self._refresh_pixmap()

        def _refresh_pixmap(self) -> None:
            if self._source_pixmap.isNull() or self.width() <= 0 or self.height() <= 0:
                return
            scaled = self._source_pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.setPixmap(scaled)


# -----------------------------
# JSON helpers
# -----------------------------

def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _modpath(m):
    try:
        return os.path.abspath(getattr(m, "__file__", "") or "")
    except Exception:
        return "(no __file__)"

def _write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    payload = dict(data) if isinstance(data, dict) else data
    if isinstance(payload, dict):
        payload.pop("_pole_review_network_cache", None)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _customer_value_response_payload_from_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
    mapping = ctx.get("customer_value_value_map")
    value_map = dict(mapping) if isinstance(mapping, dict) else {}
    field_name = str(ctx.get("customer_value_type_field") or "").strip()
    active = 1 if (field_name and value_map) else 0
    return {
        "enabled": int(active),
        "field_name": field_name,
        "value_map": value_map,
        "profile_name": str(ctx.get("customer_value_profile_name") or "").strip(),
        "active_for_run": int(ctx.get("customer_value_active_for_run", active) or active),
        "source": str(
            ctx.get("customer_value_source")
            or ("mapped_type_field" if active else "equal_priority")
        ).strip(),
    }


def _apply_customer_value_response_to_ctx(
    target_ctx: Dict[str, Any],
    payload: Optional[Dict[str, Any]],
) -> None:
    payload = payload if isinstance(payload, dict) else {}
    field_name = str(payload.get("field_name", "") or "").strip()
    mapping = payload.get("value_map")
    value_map = dict(mapping) if isinstance(mapping, dict) else {}
    enabled = int(payload.get("enabled", 0) or 0) == 1
    if not enabled and field_name and value_map:
        enabled = True

    target_ctx["customer_value_generation_prompt_handled"] = 1
    target_ctx["customer_value_requested"] = 1 if enabled else 0
    target_ctx["customer_value_trim_enabled"] = 1 if enabled else 0
    target_ctx["customer_value_type_field"] = field_name if enabled else ""
    target_ctx["customer_value_value_map"] = value_map if enabled else {}
    target_ctx["customer_value_profile_name"] = (
        str(payload.get("profile_name", "") or "").strip() if enabled else ""
    )
    target_ctx["customer_value_active_for_run"] = 1 if enabled else 0
    target_ctx["customer_value_source"] = (
        str(payload.get("source", "mapped_type_field") or "mapped_type_field").strip()
        if enabled
        else "equal_priority_user_skipped_generation_prompt"
    )


# -----------------------------
# Program root / project scaffolding
# -----------------------------

def _resource_path(*parts: str) -> str:
    return os.path.join(_BUNDLE_DIR, *parts)


def _default_program_root() -> str:
    if not _IS_FROZEN:
        return _SOURCE_DIR
    local_appdata = os.environ.get("LOCALAPPDATA")
    if not local_appdata:
        local_appdata = os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(os.path.abspath(local_appdata), APP_NAME)


def _ensure_runtime_defaults(program_root: str) -> None:
    os.makedirs(program_root, exist_ok=True)
    for dirname in ("projects", "inbox_inputs"):
        os.makedirs(os.path.join(program_root, dirname), exist_ok=True)
    for filename in ("parameters.txt", "customer_value_profiles.json"):
        src = _resource_path(filename)
        dst = os.path.join(program_root, filename)
        if not os.path.exists(src) or os.path.exists(dst):
            continue
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        shutil.copy2(src, dst)


def _ensure_program_root_context() -> Dict[str, Any]:
    root = _default_program_root()
    _ensure_runtime_defaults(root)
    projects_dir = os.path.join(root, "projects")
    os.makedirs(projects_dir, exist_ok=True)
    return {"program_root": root, "projects_dir": projects_dir, "status": "OK"}


def _plan_mode(ctx: Dict[str, Any]) -> str:
    params = ctx.get("parameters") if isinstance(ctx.get("parameters"), dict) else {}
    raw = ctx.get("plan_mode")
    if raw in (None, "") and isinstance(params, dict):
        raw = params.get("plan_mode")
    return s01._normalize_plan_mode(raw)


def _feeder_road_mode(ctx: Dict[str, Any]) -> str:
    params = ctx.get("parameters") if isinstance(ctx.get("parameters"), dict) else {}
    raw = ctx.get("feeder_road_mode")
    if raw in (None, "") and isinstance(params, dict):
        raw = params.get("feeder_road_mode")
    m = str(raw or "CROW_FLIES").strip().upper()
    if m not in ("CROW_FLIES", "ROAD_CONSTRAINED"):
        m = "CROW_FLIES"
    return m


def _roads_required(ctx: Dict[str, Any]) -> bool:
    return bool(_plan_mode(ctx) == "RESPECT_ROADS" or _feeder_road_mode(ctx) == "ROAD_CONSTRAINED")

def _build_bill_of_quantities(self) -> Tuple[list[dict], str]:
    """
    Build a Bill of Quantities from FINAL output files only.

    Truth rules:
    - Network cable comes from final net_lns.shp
    - Service cable comes from final svc_cbl.shp
    - Trunk/feeder split comes from ln_kind, or is_trunk if ln_kind is missing
    - Pole counts come from final poles_all.shp
    """
    import os
    import pandas as pd
    import geopandas as gpd

    ctx = getattr(self, "ctx", {}) or {}
    final_dir = str(ctx.get("final_dir") or "").strip()
    inter_dir = str(ctx.get("inter_dir") or "").strip()

    if not final_dir or not os.path.isdir(final_dir):
        return [], ""

    exact_csv_candidates = [
        str(ctx.get("exact_bill_of_quantities_csv") or "").strip(),
        str(ctx.get("bill_of_quantities_csv") or "").strip(),
        os.path.join(final_dir, "bill_of_quantities.csv"),
    ]
    seen_exact_csv = set()
    for csv_path in exact_csv_candidates:
        csv_path = str(csv_path or "").strip()
        if not csv_path or csv_path in seen_exact_csv or not os.path.exists(csv_path):
            continue
        seen_exact_csv.add(csv_path)
        try:
            df_exact = pd.read_csv(csv_path)
            needed = {"Item", "Description", "Unit", "Quantity"}
            if not needed.issubset(set(df_exact.columns)):
                continue
            rows_exact: list[dict] = []
            for _, row in df_exact.iterrows():
                item_code = str(row.get("Item", "") or "").strip()
                desc = str(row.get("Description", "") or "").strip()
                unit = str(row.get("Unit", "") or "").strip()
                qty = row.get("Quantity", "")
                item_text = item_code if not desc else f"{item_code}: {desc}"
                rows_exact.append({"category": unit or "BOQ", "item": item_text, "value": qty})
            return rows_exact, csv_path
        except Exception as e:
            try:
                self._log(f"WARNING: could not read exact BOQ CSV {csv_path}: {e}")
            except Exception:
                pass

    poles_path = os.path.join(final_dir, "poles_all.shp")
    svc_path = os.path.join(final_dir, "service_cables.shp")
    if not os.path.exists(svc_path):
        svc_path = os.path.join(final_dir, "svc_cbl.shp")
    cust_path = os.path.join(final_dir, "customer_points.shp")
    if not os.path.exists(cust_path):
        cust_path = os.path.join(final_dir, "cust_out.shp")
    exc_path = os.path.join(final_dir, "exceptions.shp")
    net_path = os.path.join(final_dir, "net_lns.shp")
    trunk_path = os.path.join(final_dir, "trunk_line.shp")
    feeder_path = os.path.join(final_dir, "feeder_lines.shp")

    if not os.path.exists(net_path):
        cand = os.path.join(inter_dir, "net_work.shp")
        if os.path.exists(cand):
            net_path = cand

    rows: list[dict] = []

    def add_row(category: str, item: str, value):
        rows.append({
            "category": str(category),
            "item": str(item),
            "value": value,
        })

    def _safe_read(path: str):
        try:
            if path and os.path.exists(path):
                return gpd.read_file(path)
        except Exception as e:
            try:
                self._log(f"WARNING: could not read BOQ input {path}: {e}")
            except Exception:
                pass
        return gpd.GeoDataFrame()

    def _pick_length_series(gdf: gpd.GeoDataFrame) -> pd.Series:
        if gdf is None or gdf.empty:
            return pd.Series(dtype="float64")

        for cand in ("len_m", "lenm", "length_m", "length"):
            if cand in gdf.columns:
                return pd.to_numeric(gdf[cand], errors="coerce").fillna(0.0)

        try:
            return gdf.geometry.length.fillna(0.0).astype(float)
        except Exception:
            return pd.Series([0.0] * len(gdf), index=gdf.index, dtype="float64")

    poles = _safe_read(poles_path)
    svc = _safe_read(svc_path)
    support_path = os.path.join(final_dir, "stays_lines.shp")
    if not os.path.exists(support_path):
        support_path = os.path.join(final_dir, "supports_lines.shp")
    if not os.path.exists(support_path):
        support_path = os.path.join(final_dir, "supports_lns.shp")
    support_lns = _safe_read(support_path)
    support_points_path = os.path.join(final_dir, "stays_points.shp")
    if not os.path.exists(support_points_path):
        support_points_path = os.path.join(final_dir, "supports_points.shp")
    if not os.path.exists(support_points_path):
        support_points_path = os.path.join(final_dir, "supports_pts.shp")
    support_pts = _safe_read(support_points_path)
    cust = _safe_read(cust_path)
    exc = _safe_read(exc_path)
    net = _safe_read(net_path)
    trunk_layer = _safe_read(trunk_path)
    feeder_layer = _safe_read(feeder_path)

    # -----------------------------
    # Houses summary
    # -----------------------------
    total_houses = int(len(cust)) if cust is not None else 0
    served_houses = 0
    unserved_houses = 0
    remote_excluded = 0
    floating_outliers = 0

    if cust is not None and not cust.empty:
        if "served" in cust.columns:
            try:
                served_houses = int(
                    pd.to_numeric(cust["served"], errors="coerce")
                    .fillna(0)
                    .astype(int)
                    .eq(1)
                    .sum()
                )
            except Exception:
                served_houses = 0

        unserved_houses = int(max(0, total_houses - served_houses))

        if "status" in cust.columns:
            st = cust["status"].astype(str).str.upper().str.strip()
            remote_excluded = int((st == "REMOTE_EX").sum())
            floating_outliers = int((st == "OUTLIER_FLOATING_POLE").sum())

    pct_served = 0.0
    if total_houses > 0:
        pct_served = 100.0 * float(served_houses) / float(total_houses)

    add_row("HOUSES", "Total houses", total_houses)
    add_row("HOUSES", "Houses served", served_houses)
    add_row("HOUSES", "Houses unserved", unserved_houses)
    add_row("HOUSES", "Percent houses served", round(pct_served, 2))
    add_row("HOUSES", "Remote excluded", remote_excluded)
    add_row("HOUSES", "Floating-pole outliers", floating_outliers)

    # -----------------------------
    # Pole summary
    # -----------------------------
    total_poles = int(len(poles)) if poles is not None else 0
    feeder_poles = 0
    trunk_poles = 0
    service_poles = 0

    if poles is not None and not poles.empty:
        role = poles["pole_role"].astype(str).str.upper().str.strip() if "pole_role" in poles.columns else pd.Series([""] * len(poles), index=poles.index)
        ptype = poles["ptype"].astype(str).str.lower().str.strip() if "ptype" in poles.columns else pd.Series([""] * len(poles), index=poles.index)
        ptype_eng = poles["ptype_eng"].astype(str).str.lower().str.strip() if "ptype_eng" in poles.columns else pd.Series([""] * len(poles), index=poles.index)
        is_feeder = pd.to_numeric(poles["is_feeder"], errors="coerce").fillna(0).astype(int) if "is_feeder" in poles.columns else pd.Series([0] * len(poles), index=poles.index)

        feeder_mask = (is_feeder == 1) | (role == "FEEDER")
        trunk_mask = (role == "TRUNK")
        service_mask = (role == "SERVICE") | (ptype == "svc") | (ptype_eng == "svc")

        feeder_poles = int(feeder_mask.sum())
        trunk_poles = int(trunk_mask.sum())
        service_poles = int(service_mask.sum())

    add_row("POLES", "Total poles", total_poles)
    add_row("POLES", "Feeder poles", feeder_poles)
    add_row("POLES", "Trunk poles", trunk_poles)
    add_row("POLES", "Service poles", service_poles)

    # Real pole type breakdown (this is the useful bit)
    if poles is not None and not poles.empty and "ptype" in poles.columns:
        vc = poles["ptype"].astype(str).str.strip().replace("", "UNKNOWN").value_counts()
        for pole_type, count in vc.items():
            add_row("POLES_BY_TYPE", f"ptype={pole_type}", int(count))

    if poles is not None and not poles.empty and "ptype_eng" in poles.columns:
        vc_eng = poles["ptype_eng"].astype(str).str.strip().replace("", "UNKNOWN").value_counts()
        for pole_type, count in vc_eng.items():
            add_row("POLES_BY_TYPE_ENG", f"ptype_eng={pole_type}", int(count))

    # -----------------------------
    # Network cable summary
    # -----------------------------
    trunk_len = 0.0
    feeder_len = 0.0
    other_net_len = 0.0

    if net is not None and not net.empty:
        net2 = net.copy()
        lens = _pick_length_series(net2)

        if "ln_kind" in net2.columns:
            kind = net2["ln_kind"].astype(str).str.upper().str.strip()
        elif "is_trunk" in net2.columns:
            is_trunk = pd.to_numeric(net2["is_trunk"], errors="coerce").fillna(0).astype(int)
            kind = pd.Series(
                ["TRUNK" if int(v) == 1 else "FEEDER" for v in is_trunk],
                index=net2.index
            )
        else:
            kind = pd.Series([""] * len(net2), index=net2.index)

        trunk_len = float(lens[kind == "TRUNK"].sum())
        feeder_len = float(lens[kind == "FEEDER"].sum())
        other_net_len = float(lens[~kind.isin(["TRUNK", "FEEDER", ""])].sum())
    else:
        if trunk_layer is not None and not trunk_layer.empty:
            trunk_len = float(_pick_length_series(trunk_layer).sum())
        if feeder_layer is not None and not feeder_layer.empty:
            feeder_len = float(_pick_length_series(feeder_layer).sum())

    svc_len = 0.0
    if svc is not None and not svc.empty:
        svc_len = float(_pick_length_series(svc).sum())
    support_len = 0.0
    if support_lns is not None and not support_lns.empty:
        support_len = float(_pick_length_series(support_lns).sum())
    support_point_count = int(PTB.count_point_features(support_pts))

    total_cable = trunk_len + feeder_len + other_net_len + svc_len + support_len

    try:
        self._log(
            f"BOQ cable summary: trunk={trunk_len:.2f} m, feeder={feeder_len:.2f} m, "
            f"other={other_net_len:.2f} m, service={svc_len:.2f} m, stay={support_len:.2f} m, total={total_cable:.2f} m"
        )
    except Exception:
        pass

    add_row("CABLE", "Trunk cable length (m)", round(trunk_len, 2))
    add_row("CABLE", "Feeder cable length (m)", round(feeder_len, 2))
    add_row("CABLE", "Service cable length (m)", round(svc_len, 2))
    add_row("CABLE", "Stay cable length (m)", round(support_len, 2))
    add_row("CABLE", "Other cable length (m)", round(other_net_len, 2))
    add_row("CABLE", "Total cable length (m)", round(total_cable, 2))
    add_row("STAYS", "Stay points", support_point_count)

    # -----------------------------
    # Exceptions summary
    # -----------------------------
    if exc is not None and not exc.empty and "status" in exc.columns:
        ex_status = exc["status"].astype(str).str.upper().str.strip().value_counts()
        for st_name, count in ex_status.items():
            add_row("EXCEPTIONS", f"status={st_name}", int(count))

    # -----------------------------
    # Context extras
    # -----------------------------
    add_row("RUN_STATS", "Cluster service poles added", int(ctx.get("stage9_cluster_poles_added", 0) or 0))
    add_row("RUN_STATS", "Floating poles connected", int(ctx.get("stage9_floating_poles_connected", 0) or 0))
    add_row("RUN_STATS", "Floating poles dropped", int(ctx.get("stage9_floating_poles_dropped", 0) or 0))
    add_row("RUN_STATS", "Duplicate service lines dropped", int(ctx.get("stage9_dupe_service_lines_dropped", 0) or 0))

    # -----------------------------
    # Write CSV
    # -----------------------------
    run_id = str(ctx.get("run_id") or "run").strip() or "run"
    csv_root = str(os.path.dirname(str(ctx.get("run_settings_path") or "")) or "").strip()
    if not csv_root:
        csv_root = str(ctx.get("project_dir") or "").strip() or final_dir
    os.makedirs(csv_root, exist_ok=True)
    csv_path = os.path.join(csv_root, f"{run_id}_bill_of_quantities.csv")
    try:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    except Exception as e:
        self._log(f"WARNING: could not write bill_of_quantities.csv: {e}")
        csv_path = ""

    return rows, csv_path

def _create_minimal_run_settings_for_stage1(base: Dict[str, Any], project_name: str) -> Dict[str, Any]:
    proj_dir = os.path.join(base["projects_dir"], f"{project_name}_Project")
    os.makedirs(proj_dir, exist_ok=True)
    rs_path = os.path.join(proj_dir, "run_settings.json")
    ctx = dict(base)
    ctx.update({"project_name": project_name, "project_dir": proj_dir, "run_settings_path": rs_path, "status": "OK"})
    _write_json(rs_path, ctx)
    return ctx


# -----------------------------
# Inbox input handling
# -----------------------------

def _ensure_inbox_structure(program_root: str) -> Dict[str, str]:
    inbox_root = os.path.join(program_root, "inbox_inputs")
    cust = os.path.join(inbox_root, "customer_points")
    src = os.path.join(inbox_root, "power_source")
    roads = os.path.join(inbox_root, "roads")
    hwys = os.path.join(inbox_root, "highways")
    trunk = os.path.join(inbox_root, "trunk_line")
    no_go = os.path.join(inbox_root, "no_go_zones")  # NEW

    os.makedirs(cust, exist_ok=True)
    os.makedirs(src, exist_ok=True)
    os.makedirs(roads, exist_ok=True)
    os.makedirs(hwys, exist_ok=True)
    os.makedirs(trunk, exist_ok=True)
    os.makedirs(no_go, exist_ok=True)  # NEW

    return {
        "inbox_root": inbox_root,
        "inbox_cust": cust,
        "inbox_src": src,
        "inbox_roads": roads,
        "inbox_highways": hwys,
        "inbox_trunk": trunk,
        "inbox_no_go": no_go,  # NEW
    }

def _list_shps(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".shp")])


def _find_single_shp(folder: str, purpose: str) -> str:
    shps = _list_shps(folder)
    if len(shps) == 0:
        try:
            present = sorted([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))])
        except Exception:
            present = []
        detail = ""
        if present:
            detail = "\nFiles present: " + ", ".join(present[:20])
        raise FileNotFoundError(
            f"Inbox missing required {purpose} shapefile: no .shp found in {folder}"
            f"{detail}\nFix: copy the complete shapefile family, including the .shp file, into this folder."
        )
    if len(shps) > 1:
        raise FileExistsError(f"Inbox {purpose} folder must contain exactly one .shp, found: {shps}")
    return shps[0]


def _find_zero_or_one_shp(folder: str, purpose: str) -> str:
    shps = _list_shps(folder)
    if len(shps) == 0:
        return ""
    if len(shps) > 1:
        raise FileExistsError(f"Inbox {purpose} folder must contain zero or one .shp, found: {shps}")
    return shps[0]


def _shapefile_family_paths(shp_path: str) -> List[str]:
    folder = os.path.dirname(shp_path)
    base = os.path.splitext(os.path.basename(shp_path))[0]
    fam = []
    for fn in os.listdir(folder):
        if os.path.splitext(fn)[0] == base:
            fam.append(os.path.join(folder, fn))
    fam.sort()
    return fam


def _clear_folder_contents(folder: str) -> None:
    if not os.path.isdir(folder):
        return
    for name in os.listdir(folder):
        p = os.path.join(folder, name)
        try:
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
        except Exception:
            pass



def _shapefile_copy_sources(shp_path: str) -> List[Tuple[str, str]]:
    """
    Return (source_path, destination_filename) pairs for a shapefile family.

    This is used both as a preflight check and by the copier itself, so the run
    does not clear project inputs before discovering that the inbox is incomplete.
    """
    if not os.path.exists(shp_path):
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    src_folder = os.path.dirname(shp_path)
    shp_name = os.path.basename(shp_path)
    base = os.path.splitext(shp_name)[0]

    def _list_ext(ext: str) -> List[str]:
        out = []
        for fn in os.listdir(src_folder):
            if fn.lower().endswith(ext.lower()):
                out.append(os.path.join(src_folder, fn))
        out.sort()
        return out

    def _pick_companion(ext: str, required: bool) -> str:
        same = os.path.join(src_folder, base + ext)
        if os.path.exists(same):
            return same

        matches = _list_ext(ext)
        if len(matches) == 1:
            return matches[0]

        if required:
            if len(matches) == 0:
                raise FileNotFoundError(
                    f"Missing required shapefile companion '{ext}' for '{shp_name}'.\n"
                    f"Folder: {src_folder}\n"
                    f"Fix: ensure {ext} exists (export as ESRI Shapefile with all sidecar files)."
                )
            raise FileExistsError(
                f"Ambiguous shapefile companions: found {len(matches)} files with '{ext}' in:\n{src_folder}\n"
                f"Fix: keep only one '{ext}' file in the folder for this input."
            )

        return ""

    copies: List[Tuple[str, str]] = [(shp_path, shp_name)]

    for ext in (".dbf", ".shx", ".prj"):
        copies.append((_pick_companion(ext, required=True), base + ext))

    for ext in (".cpg", ".qmd"):
        src = _pick_companion(ext, required=False)
        if src:
            copies.append((src, base + ext))

    for ext in (".sbn", ".sbx", ".qix", ".fix", ".xml"):
        src = os.path.join(src_folder, base + ext)
        if os.path.exists(src):
            copies.append((src, base + ext))

    return copies


def _copy_shapefile_family(shp_path: str, dest_folder: str) -> str:
    """
    Copy a shapefile input into dest_folder, but do NOT rely on source basenames.

    Rule:
    - The .shp filename can be anything.
    - Companion files (.dbf/.shx/.prj/.cpg/.qmd) can be any name too, as long as there is
      either (a) a matching basename companion, OR (b) exactly ONE file of that type
      in the same folder.

    On copy, companions are renamed to match the .shp basename in the destination,
    so GeoPandas reads it correctly.
    """
    os.makedirs(dest_folder, exist_ok=True)
    copies = _shapefile_copy_sources(shp_path)

    # Clear destination folder (so only one clean shapefile bundle exists there)
    _clear_folder_contents(dest_folder)

    for src, dst_name in copies:
        shutil.copy2(src, os.path.join(dest_folder, dst_name))

    return os.path.join(dest_folder, os.path.basename(shp_path))


def _ingest_inbox_into_project_inputs(ctx: Dict[str, Any]) -> None:
    program_root = ctx["program_root"]
    inbox = _ensure_inbox_structure(program_root)

    p = s01._project_paths(ctx)  # noqa: SLF001

    cust_shp = _find_single_shp(inbox["inbox_cust"], "customer_points")
    src_shp = _find_single_shp(inbox["inbox_src"], "power_source")
    copy_plan: List[Tuple[str, str]] = [
        (cust_shp, p["cust_in_dir"]),
        (src_shp, p["src_in_dir"]),
    ]

    roads_shp = ""
    if _roads_required(ctx):
        roads_shp = _find_single_shp(inbox["inbox_roads"], "roads")
        copy_plan.append((roads_shp, p["roads_in_dir"]))

    hw_shp = _find_zero_or_one_shp(inbox["inbox_highways"], "highways")
    if hw_shp:
        copy_plan.append((hw_shp, p["highways_in_dir"]))
        ctx["has_highways_input"] = 1
    else:
        ctx["has_highways_input"] = 0
        ctx.pop("highways_shp", None)

    no_go_shp = ""
    if int(ctx.get("use_no_go_zones") or 0) == 1:
        no_go_shp = _find_single_shp(inbox["inbox_no_go"], "no_go_zones")
        dest = p.get("no_go_in_dir") or os.path.join(p["inputs_dir"], "no_go_zones")
        copy_plan.append((no_go_shp, dest))
   
   
    trunk_shp = ""
    if int(ctx.get("user_trunk_enabled") or 0) == 1:
        trunk_shp = _find_single_shp(inbox["inbox_trunk"], "trunk_line")
        copy_plan.append((trunk_shp, p["trunk_in_dir"]))

    for shp_path, _dest_folder in copy_plan:
        _shapefile_copy_sources(shp_path)

    for key in ("cust_in_dir", "src_in_dir", "roads_in_dir", "highways_in_dir", "trunk_in_dir", "no_go_in_dir"):
        folder = str(p.get(key) or "").strip()
        if folder:
            _clear_folder_contents(folder)

    for shp_path, dest_folder in copy_plan:
        _copy_shapefile_family(shp_path, dest_folder)

    if trunk_shp:
        ctx["user_trunk_path"] = os.path.abspath(_find_single_shp(p["trunk_in_dir"], "project trunk_line"))

    ctx["input_mode"] = "INBOX"
    ctx["inbox_inputs_root"] = inbox["inbox_root"]


def _clear_inbox_after_success(ctx: Dict[str, Any]) -> None:
    inbox = _ensure_inbox_structure(ctx["program_root"])
    _clear_folder_contents(inbox["inbox_cust"])
    _clear_folder_contents(inbox["inbox_src"])
    _clear_folder_contents(inbox["inbox_roads"])
    _clear_folder_contents(inbox["inbox_highways"])
    _clear_folder_contents(inbox["inbox_trunk"])
    _clear_folder_contents(inbox["inbox_no_go"])

# -----------------------------
# Strict input validation
# -----------------------------

def _geom_types_lower(gdf: gpd.GeoDataFrame) -> List[str]:
    try:
        return sorted(set([str(t).lower() for t in gdf.geom_type.tolist() if t is not None]))
    except Exception:
        return []


def _drop_null_or_empty_geometry_rows(
    gdf: gpd.GeoDataFrame,
) -> Tuple[gpd.GeoDataFrame, int]:
    if gdf is None or gdf.empty:
        return gdf, 0
    work = gdf.copy()
    geom_name = work.geometry.name
    mask = work[geom_name].notna()
    try:
        mask &= ~work.geometry.is_empty
    except Exception:
        pass
    cleaned = work.loc[mask].copy()
    dropped = int(len(work) - len(cleaned))
    return gpd.GeoDataFrame(cleaned, geometry=geom_name, crs=gdf.crs), int(dropped)


def _prune_invalid_geometry_rows_in_place(path: str) -> int:
    gdf = gpd.read_file(path)
    if gdf.empty:
        return 0
    cleaned, dropped = _drop_null_or_empty_geometry_rows(gdf)
    if dropped <= 0:
        return 0
    if cleaned.empty:
        return int(dropped)
    cleaned.to_file(path)
    return int(dropped)


def _assert_geom_types(path: str, purpose: str, allowed: List[str]) -> None:
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError(f"{purpose} shapefile is empty: {path}")
    gdf_valid, dropped_invalid = _drop_null_or_empty_geometry_rows(gdf)
    if gdf_valid is None or gdf_valid.empty:
        raise ValueError(
            f"{purpose} shapefile has no valid geometries after dropping null/empty rows: {path}"
        )
    gtypes = _geom_types_lower(gdf_valid)
    allowed_l = sorted(set([a.lower() for a in allowed]))
    bad = [t for t in gtypes if t not in allowed_l]
    if bad:
        raise TypeError(
            f"{purpose} geometry type mismatch.\n"
            f"  File: {path}\n"
            f"  Found: {gtypes}\n"
            f"  Allowed: {allowed_l}"
        )
    if dropped_invalid > 0:
        return


def _invalid_customer_geometry_records(path: str) -> List[Dict[str, Any]]:
    allowed = {"point", "multipoint", "polygon", "multipolygon"}
    gdf = gpd.read_file(path)
    out: List[Dict[str, Any]] = []
    for pos, (idx, row) in enumerate(gdf.iterrows()):
        geom = row.geometry
        gtype = ""
        reason = ""
        try:
            if geom is None:
                gtype = "nan"
                reason = "Missing geometry"
            elif getattr(geom, "is_empty", False):
                gtype = str(getattr(geom, "geom_type", "") or "empty").lower()
                reason = "Empty geometry"
            else:
                gtype = str(getattr(geom, "geom_type", "") or "nan").lower()
                if gtype not in allowed:
                    reason = f"Unsupported geometry type: {gtype}"
        except Exception:
            gtype = "nan"
            reason = "Unreadable geometry"
        if not reason:
            continue

        attrs: Dict[str, Any] = {}
        for col in list(gdf.columns):
            if col == gdf.geometry.name:
                continue
            val = row.get(col, "")
            try:
                attrs[str(col)] = "" if val is None else str(val)
            except Exception:
                attrs[str(col)] = ""
        out.append(
            {
                "row_pos": int(pos),
                "row_index": str(idx),
                "geom_type": gtype,
                "reason": reason,
                "attrs": attrs,
            }
        )
    return out


def _infer_point_xy_from_attrs(attrs: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if not isinstance(attrs, dict) or not attrs:
        return None

    norm_to_value: Dict[str, Any] = {}
    for key, value in attrs.items():
        norm = re.sub(r"[^a-z0-9]+", "", str(key or "").strip().lower())
        if norm:
            norm_to_value[norm] = value

    pairs = [
        ("x", "y"),
        ("pointx", "pointy"),
        ("xcoord", "ycoord"),
        ("coordx", "coordy"),
        ("xcoordinate", "ycoordinate"),
        ("easting", "northing"),
        ("east", "north"),
        ("lon", "lat"),
        ("long", "lat"),
        ("lng", "lat"),
        ("longitude", "latitude"),
    ]
    for x_key, y_key in pairs:
        if x_key not in norm_to_value or y_key not in norm_to_value:
            continue
        try:
            x = float(norm_to_value[x_key])
            y = float(norm_to_value[y_key])
        except Exception:
            continue
        if math.isfinite(x) and math.isfinite(y):
            return float(x), float(y)
    return None


def _apply_customer_geometry_review(path: str, actions: Dict[int, Dict[str, Any]]) -> Dict[str, int]:
    gdf = gpd.read_file(path)
    drop_positions: set[int] = set()
    assigned = 0
    ignored = 0

    for row_pos_raw, action in (actions or {}).items():
        try:
            row_pos = int(row_pos_raw)
        except Exception:
            continue
        if row_pos < 0 or row_pos >= len(gdf):
            continue
        mode = str((action or {}).get("action", "") or "").strip().upper()
        if mode == "IGNORE":
            drop_positions.add(row_pos)
            ignored += 1
            continue
        if mode == "ASSIGN_POINT":
            try:
                x = float((action or {}).get("x"))
                y = float((action or {}).get("y"))
            except Exception as exc:
                raise ValueError(f"Invalid X/Y for customer row {row_pos + 1}.") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Invalid X/Y for customer row {row_pos + 1}.")
            gdf.at[gdf.index[row_pos], gdf.geometry.name] = Point(float(x), float(y))
            assigned += 1

    if drop_positions:
        keep_mask = [i not in drop_positions for i in range(len(gdf))]
        gdf = gdf.loc[keep_mask].copy()

    gdf.to_file(path)
    return {"ignored": int(ignored), "assigned": int(assigned)}


# -----------------------------
# Edited-grid recalculation import helpers
# -----------------------------

_EDITED_GRID_VECTOR_EXTS = (".shp", ".kml", ".kmz", ".kmx")


def _edited_grid_file_filter() -> str:
    return "Vector files (*.shp *.kml *.kmz *.kmx);;Shapefile (*.shp);;Google Earth (*.kml *.kmz *.kmx);;All files (*.*)"


def _edited_grid_supported_path(path: str) -> bool:
    return os.path.splitext(str(path or "").strip())[1].lower() in _EDITED_GRID_VECTOR_EXTS


def _normalise_line_kind(value: Any, default: str = "FEEDER") -> str:
    raw = str(value or "").strip().upper()
    if raw in {"TRUNK", "MAIN", "BACKBONE"}:
        return "TRUNK"
    if raw in {"FEEDER", "DIST", "DISTRIBUTION", "SECONDARY"}:
        return "FEEDER"
    fallback = str(default or "FEEDER").strip().upper()
    if fallback in {"TRUNK", "FEEDER"}:
        return fallback
    return "FEEDER"


def _materialize_kmx_alias(path: str) -> Tuple[str, Optional[tempfile.TemporaryDirectory]]:
    """
    Treat .kmx as a user-friendly alias for a KML/KMZ-style file.
    Some GIS tools export non-standard .kmx files; if GDAL can read the original
    directly it will, otherwise this gives plain/zip KMX files the best chance.
    """
    if os.path.splitext(path)[1].lower() != ".kmx":
        return path, None
    tmp = tempfile.TemporaryDirectory()
    suffix = ".kmz" if zipfile.is_zipfile(path) else ".kml"
    alias_path = os.path.join(tmp.name, "edited_grid_input" + suffix)
    shutil.copy2(path, alias_path)
    return alias_path, tmp


def _list_vector_layers(path: str) -> List[str]:
    layers: List[str] = []
    try:
        import pyogrio  # type: ignore

        raw_layers = pyogrio.list_layers(path)
        for item in raw_layers:
            if len(item) > 0 and str(item[0] or "").strip():
                layers.append(str(item[0]).strip())
    except Exception:
        try:
            import fiona  # type: ignore

            layers = [str(item) for item in fiona.listlayers(path)]
        except Exception:
            layers = []
    seen: set[str] = set()
    out: List[str] = []
    for layer in layers:
        if layer in seen:
            continue
        seen.add(layer)
        out.append(layer)
    return out


def _read_vector_any(path: str, epsg: int, label: str, ctx: Optional[Dict[str, Any]] = None) -> gpd.GeoDataFrame:
    path = os.path.abspath(str(path or "").strip())
    if not path:
        raise ValueError(f"{label}: no file selected.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label}: file not found: {path}")
    if not _edited_grid_supported_path(path):
        raise ValueError(f"{label}: unsupported file type. Use SHP, KML, KMZ, or KMX.")
    if int(epsg or 0) <= 0:
        raise ValueError(f"{label}: target EPSG is required.")

    read_path, temp_dir = _materialize_kmx_alias(path)
    try:
        layers = _list_vector_layers(read_path)
        frames: List[gpd.GeoDataFrame] = []
        if layers:
            for layer in layers:
                try:
                    layer_gdf = gpd.read_file(read_path, layer=layer)
                    if layer_gdf is None or layer_gdf.empty:
                        continue
                    layer_gdf = _sanitize_vector_attributes(layer_gdf)
                    layer_gdf["source_layer"] = str(layer)[:80]
                    frames.append(layer_gdf)
                except Exception:
                    continue
        if frames:
            crs = next((frame.crs for frame in frames if frame.crs is not None), None)
            gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry=frames[0].geometry.name, crs=crs)
        else:
            gdf = _sanitize_vector_attributes(gpd.read_file(read_path))

        if gdf is None or gdf.empty:
            raise ValueError(f"{label}: file contains no readable features.")

        gdf = gdf.copy()
        if gdf.crs is None:
            ext = os.path.splitext(path)[1].lower()
            assumed = 4326 if ext in {".kml", ".kmz", ".kmx"} else int(epsg)
            if ctx is not None:
                try:
                    s01._log(ctx, f"{label}: CRS missing; assuming EPSG:{assumed}.")  # noqa: SLF001
                except Exception:
                    pass
            gdf = gdf.set_crs(epsg=assumed, allow_override=True)
        gdf = s01._reproject_to_epsg(gdf, int(epsg), ctx or {}, label)  # noqa: SLF001
        return _sanitize_vector_attributes(gdf)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def _iter_line_parts(geom: Any):
    if geom is None or getattr(geom, "is_empty", False):
        return
    geom_type = str(getattr(geom, "geom_type", "") or "").lower()
    if geom_type == "linestring":
        if float(getattr(geom, "length", 0.0) or 0.0) > 0:
            yield geom
        return
    if geom_type in {"multilinestring", "geometrycollection"}:
        for part in getattr(geom, "geoms", []) or []:
            yield from _iter_line_parts(part)


def _edited_grid_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bytes, int, float, bool, BaseGeometry)):
        return value
    try:
        return s01._shapefile_safe_value(value)  # noqa: SLF001
    except Exception:
        pass
    if hasattr(value, "item"):
        try:
            return _edited_grid_safe_value(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _edited_grid_safe_value(value.tolist())
        except Exception:
            pass
    if isinstance(value, dict):
        return json.dumps({str(k): _edited_grid_safe_value(v) for k, v in value.items()}, ensure_ascii=False)
    if isinstance(value, (list, tuple, set)):
        items = [_edited_grid_safe_value(v) for v in value]
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        return json.dumps(items, ensure_ascii=False)
    return value


def _safe_int(value: Any, default: int = 0) -> int:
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


def _blank_text(value: Any) -> bool:
    try:
        if value is None or pd.isna(value):
            return True
    except Exception:
        if value is None:
            return True
    text = str(value).strip()
    return not text or text.upper() in {"NAN", "NONE", "NULL"}


def _normalise_attr_key(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name or "").strip().lower())


def _candidate_pole_id_columns(gdf: gpd.GeoDataFrame) -> List[str]:
    if gdf is None or gdf.empty:
        return []
    geom_name = gdf.geometry.name if hasattr(gdf, "geometry") else "geometry"
    columns = [str(col) for col in gdf.columns if str(col) != str(geom_name)]
    candidates: List[str] = []
    for preferred in ("pole_id", "Pole ID", "Pole_ID", "PoleID", "auth_pid", "Auth PID"):
        if preferred in columns and preferred not in candidates:
            candidates.append(preferred)
    for col in columns:
        if col in candidates:
            continue
        if _normalise_attr_key(col) in {"poleid", "authpid", "poleidentifier"}:
            candidates.append(col)
    return candidates


def _best_pole_id_column(gdf: gpd.GeoDataFrame) -> str:
    candidates = _candidate_pole_id_columns(gdf)
    if not candidates:
        return ""
    best_col = candidates[0]
    best_count = -1
    for col in candidates:
        try:
            count = sum(0 if _blank_text(_edited_grid_safe_value(value)) else 1 for value in gdf[col].tolist())
        except Exception:
            count = 0
        if count > best_count:
            best_col = col
            best_count = count
    return str(best_col)


def _public_pole_schema_state(gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
    public_fields = list(s11a.PUBLIC_POLE_FIELDS)
    if gdf is None:
        return {"exact": False, "missing_public_fields": public_fields, "extra_fields": [], "columns": []}
    geom_name = gdf.geometry.name if hasattr(gdf, "geometry") else "geometry"
    columns = [str(col) for col in gdf.columns if str(col) != str(geom_name)]
    return {
        "exact": columns == public_fields,
        "missing_public_fields": [field for field in public_fields if field not in columns],
        "extra_fields": [col for col in columns if col not in public_fields],
        "columns": columns,
    }


def _sanitize_vector_attributes(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gdf
    out = gdf.copy()
    geom_name = out.geometry.name if hasattr(out, "geometry") else "geometry"
    for col in out.columns:
        if col == geom_name:
            continue
        out[col] = [_edited_grid_safe_value(value) for value in out[col].tolist()]
    return gpd.GeoDataFrame(out, geometry=geom_name, crs=gdf.crs)


def _coerce_edited_grid_poles(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        raise ValueError("Pole layer is empty.")
    gdf = _sanitize_vector_attributes(gdf)
    work = gdf[gdf.geometry.notna()].copy()
    work = work[~work.geometry.is_empty].copy()
    if work.empty:
        raise ValueError("Pole layer has no valid geometries.")
    point_mask = work.geom_type.astype(str).str.lower().isin(["point", "multipoint"])
    if not bool(point_mask.any()):
        raise ValueError("Pole layer must contain point or multipoint geometries.")
    work = work[point_mask].copy().explode(index_parts=False, ignore_index=True)
    work = work[work.geom_type.astype(str).str.lower() == "point"].copy().reset_index(drop=True)
    if work.empty:
        raise ValueError("Pole layer has no point geometries after exploding multipoints.")

    id_col = _best_pole_id_column(work)
    if id_col:
        work["pole_id"] = work[id_col]
    else:
        work["pole_id"] = ""
    used: set[str] = set()
    pole_ids: List[str] = []
    for idx, raw in enumerate(work["pole_id"].tolist(), start=1):
        raw_safe = _edited_grid_safe_value(raw)
        base = "" if _blank_text(raw_safe) else str(raw_safe).strip()
        if not base:
            base = f"P{idx:06d}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        pole_ids.append(candidate)
    work["pole_id"] = pole_ids
    return gpd.GeoDataFrame(work, geometry=work.geometry.name, crs=gdf.crs)


def _repair_edited_network_endpoints_from_poles(
    network: gpd.GeoDataFrame,
    poles: Optional[gpd.GeoDataFrame],
    ctx: Optional[Dict[str, Any]] = None,
) -> Tuple[gpd.GeoDataFrame, Dict[str, int]]:
    stats = {
        "rows_seen": 0,
        "rows_repaired": 0,
        "rows_split": 0,
        "segments_emitted": 0,
    }
    if network is None or network.empty or poles is None or poles.empty or "pole_id" not in poles.columns:
        return network, stats

    params = (ctx or {}).get("parameters") if isinstance(ctx, dict) else {}
    if not isinstance(params, dict):
        params = {}
    try:
        snap_tol_m = float(params.get("edited_grid_endpoint_snap_tol_m", 2.0) or 2.0)
    except Exception:
        snap_tol_m = 2.0
    snap_tol_m = max(0.01, float(snap_tol_m))

    pole_points: List[Tuple[str, Point]] = []
    for _, row in poles.iterrows():
        pid_raw = row.get("pole_id", "")
        if _blank_text(pid_raw):
            continue
        pid = str(pid_raw).strip()
        geom = row.geometry
        if not isinstance(geom, Point) or geom.is_empty:
            continue
        try:
            pt = Point(float(geom.x), float(geom.y))
            if math.isfinite(float(pt.x)) and math.isfinite(float(pt.y)):
                pole_points.append((pid, pt))
        except Exception:
            continue
    if not pole_points:
        return network, stats

    def _clean_pid(value: Any) -> str:
        return "" if _blank_text(value) else str(value).strip()

    def _nearest_pole_id(xy: Tuple[float, float]) -> str:
        try:
            pt = Point(float(xy[0]), float(xy[1]))
        except Exception:
            return ""
        best: Optional[Tuple[float, str]] = None
        for pid, ppt in pole_points:
            try:
                dist = float(pt.distance(ppt))
            except Exception:
                continue
            if not math.isfinite(dist) or dist > snap_tol_m + 1e-9:
                continue
            cand = (dist, pid)
            if best is None or cand < best:
                best = cand
        return best[1] if best is not None else ""

    geom_name = network.geometry.name
    repaired_records: List[Dict[str, Any]] = []
    for row_idx, row in network.iterrows():
        stats["rows_seen"] += 1
        geom = row.geometry
        base_attrs = {
            col: _edited_grid_safe_value(row.get(col))
            for col in network.columns
            if col != geom_name
        }
        from_raw = _clean_pid(base_attrs.get("from_id", ""))
        to_raw = _clean_pid(base_attrs.get("to_id", ""))

        if not isinstance(geom, LineString) or geom.is_empty:
            rec = dict(base_attrs)
            rec["geometry"] = geom
            repaired_records.append(rec)
            continue

        coords = list(geom.coords)
        matched: List[Tuple[int, str]] = []
        for coord_idx, coord in enumerate(coords):
            pid = _nearest_pole_id(coord)
            if not pid:
                continue
            if matched and matched[-1][1] == pid:
                continue
            matched.append((coord_idx, pid))

        should_split = bool(
            len(matched) >= 2
            and (
                len(matched) > 2
                or not from_raw
                or not to_raw
                or from_raw != matched[0][1]
                or to_raw != matched[-1][1]
            )
        )
        if should_split:
            emitted = 0
            for part_idx, ((start_idx, start_pid), (end_idx, end_pid)) in enumerate(zip(matched, matched[1:]), start=1):
                if start_pid == end_pid or end_idx <= start_idx:
                    continue
                seg_coords = coords[start_idx : end_idx + 1]
                if len(seg_coords) < 2:
                    continue
                try:
                    seg = LineString(seg_coords)
                except Exception:
                    continue
                if seg.is_empty or float(seg.length or 0.0) <= 0.0:
                    continue
                rec = dict(base_attrs)
                rec["from_id"] = start_pid
                rec["to_id"] = end_pid
                rec["len_m"] = float(seg.length)
                if "seg_id" in rec:
                    base_seg = str(rec.get("seg_id") or f"S{int(row_idx) + 1:04d}").strip()
                    rec["seg_id"] = f"{base_seg}_{part_idx}"
                rec["geometry"] = seg
                repaired_records.append(rec)
                emitted += 1
            if emitted:
                stats["rows_repaired"] += 1
                stats["rows_split"] += 1 if emitted > 1 else 0
                stats["segments_emitted"] += int(emitted)
                continue

        rec = dict(base_attrs)
        if (not from_raw) and matched:
            rec["from_id"] = matched[0][1]
            from_raw = matched[0][1]
        else:
            rec["from_id"] = from_raw
        if (not to_raw) and matched:
            rec["to_id"] = matched[-1][1]
            to_raw = matched[-1][1]
        else:
            rec["to_id"] = to_raw
        if (rec.get("from_id") != base_attrs.get("from_id")) or (rec.get("to_id") != base_attrs.get("to_id")):
            stats["rows_repaired"] += 1
            stats["segments_emitted"] += 1
        rec["geometry"] = geom
        repaired_records.append(rec)

    if not repaired_records:
        return network, stats
    repaired = gpd.GeoDataFrame(repaired_records, geometry="geometry", crs=network.crs).reset_index(drop=True)
    return repaired, stats


def _seed_edited_recalc_source_roots_from_poles(
    ctx: Dict[str, Any],
    poles: Optional[gpd.GeoDataFrame],
    source: Optional[gpd.GeoDataFrame],
    network: Optional[gpd.GeoDataFrame] = None,
) -> None:
    existing_root_keys = (
        "stage3_root_pole_ids",
        "stage6_root_pole_ids",
        "stage7_root_pole_ids",
        "stage10_root_pole_ids",
        "stage10_roots",
    )
    for key in existing_root_keys:
        raw = ctx.get(key)
        if isinstance(raw, (list, tuple)) and any(str(item or "").strip() for item in raw):
            return
    if poles is None or poles.empty or source is None or source.empty or "pole_id" not in poles.columns:
        return

    source_points: List[Point] = []
    for geom in source.geometry.tolist():
        if geom is None or getattr(geom, "is_empty", True):
            continue
        try:
            pt = geom if isinstance(geom, Point) else geom.centroid
            if math.isfinite(float(pt.x)) and math.isfinite(float(pt.y)):
                source_points.append(Point(float(pt.x), float(pt.y)))
        except Exception:
            continue
    if not source_points:
        return

    network_pole_ids: set[str] = set()
    if network is not None and (not network.empty):
        for col in ("from_id", "to_id"):
            if col not in network.columns:
                continue
            for raw in network[col].tolist():
                if _blank_text(raw):
                    continue
                network_pole_ids.add(str(raw).strip())

    best: Optional[Tuple[float, str]] = None
    for _, row in poles.iterrows():
        pid_raw = row.get("pole_id", "")
        if _blank_text(pid_raw):
            continue
        pid = str(pid_raw).strip()
        if network_pole_ids and pid not in network_pole_ids:
            continue
        geom = row.geometry
        if not isinstance(geom, Point) or geom.is_empty:
            continue
        try:
            ppt = Point(float(geom.x), float(geom.y))
        except Exception:
            continue
        for src_pt in source_points:
            try:
                dist = float(ppt.distance(src_pt))
            except Exception:
                continue
            if not math.isfinite(dist):
                continue
            cand = (dist, pid)
            if best is None or cand < best:
                best = cand
    if best is None:
        return

    dist, pole_id = best
    roots = [pole_id]
    ctx["stage3_root_pole_ids"] = roots
    ctx["stage10_root_pole_ids"] = roots
    ctx["edited_grid_source_root_pole_id"] = pole_id
    ctx["edited_grid_source_root_dist_m"] = float(dist)


def _normalise_edited_grid_poles_for_supports(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()

    def _scalar(value: Any) -> Any:
        if value is None:
            return None
        if hasattr(value, "tolist"):
            try:
                value = value.tolist()
            except Exception:
                pass
        if isinstance(value, (list, tuple)):
            if not value:
                return ""
            return _scalar(value[0])
        return value

    def _ptype_value(value: Any) -> str:
        text = str(_scalar(value) or "").strip().lower()
        if text.endswith("_pme"):
            text = text[:-4]
        normalized = PTB.normalize_reviewable_pole_type(text)
        return normalized or "review"

    def _yn_flag(value: Any) -> str:
        raw = str(_scalar(value) or "").strip().upper()
        if raw in {"1", "TRUE", "YES", "Y"}:
            return "Y"
        return "N"

    if "ptype" not in out.columns:
        if "ptype_fin" in out.columns:
            out["ptype"] = [_ptype_value(value) for value in out["ptype_fin"].tolist()]
        elif "ptype_base" in out.columns:
            out["ptype"] = [_ptype_value(value) for value in out["ptype_base"].tolist()]
        else:
            out["ptype"] = ["review"] * len(out)
    else:
        out["ptype"] = [_ptype_value(value) for value in out["ptype"].tolist()]

    out = s11a._ensure_exact_field_from_alias(out, PTB.EXACT_FIELDS["Support_Required"], "N")  # noqa: SLF001
    out = s11a._ensure_exact_field_from_alias(out, PTB.EXACT_FIELDS["Drilling_Required"], "N")  # noqa: SLF001
    out = s11a._ensure_exact_field_from_alias(out, PTB.EXACT_FIELDS["Final_PME"], "N")  # noqa: SLF001

    support_flags = [_yn_flag(value) for value in out[PTB.EXACT_FIELDS["Support_Required"]].tolist()]
    drill_flags = [_yn_flag(value) for value in out[PTB.EXACT_FIELDS["Drilling_Required"]].tolist()]
    pme_flags = [_yn_flag(value) for value in out[PTB.EXACT_FIELDS["Final_PME"]].tolist()]
    out[PTB.EXACT_FIELDS["Support_Required"]] = support_flags
    out[PTB.EXACT_FIELDS["Drilling_Required"]] = drill_flags
    out[PTB.EXACT_FIELDS["Final_PME"]] = pme_flags

    out["ptype_eng"] = [PTB.LEGACY_PTYPE_ENG.get(str(ptype), str(ptype)) for ptype in out["ptype"].tolist()]
    out["pme"] = [1 if flag == "Y" else 0 for flag in pme_flags]
    out["sup_req2"] = [1 if flag == "Y" else 0 for flag in support_flags]
    out["anch_req"] = out["sup_req2"].astype(int)
    out["drill_req"] = [1 if flag == "Y" else 0 for flag in drill_flags]
    out["man_calc"] = [1 if str(ptype) == "review" else 0 for ptype in out["ptype"].tolist()]
    out["man_val"] = out["man_calc"].astype(int)

    if "sup_need" not in out.columns:
        out["sup_need"] = 0
    if "sup_req" not in out.columns:
        out["sup_req"] = 0
    out["sup_need"] = pd.Series(pd.to_numeric([_scalar(value) for value in out["sup_need"].tolist()], errors="coerce")).fillna(0).astype(int)
    out["sup_req"] = pd.Series(pd.to_numeric([_scalar(value) for value in out["sup_req"].tolist()], errors="coerce")).fillna(0).astype(int)
    if "ptype_auto" not in out.columns:
        out["ptype_auto"] = [PTB.base_type_from_code(value) for value in out["ptype"].tolist()]
    if "ptype_user" not in out.columns:
        out["ptype_user"] = out["ptype_auto"].astype(str)
    if "ptype_src" not in out.columns:
        out["ptype_src"] = ["AUTO"] * len(out)
    if "ptype_ovrd" not in out.columns:
        out["ptype_ovrd"] = 0
    return out


def _infer_edited_line_kind(row: pd.Series, fallback_kind: str) -> str:
    if "ln_kind" in row.index:
        raw = str(row.get("ln_kind") or "").strip().upper()
        if raw in {"TRUNK", "FEEDER"}:
            return raw
    if "is_trunk" in row.index:
        try:
            return "TRUNK" if _safe_int(row.get("is_trunk"), 0) == 1 else "FEEDER"
        except Exception:
            pass
    for col in ("line_type", "type", "kind", "layer", "name", "Name", "description", "desc", "source_layer"):
        if col not in row.index:
            continue
        text = str(row.get(col) or "").strip().lower()
        if not text:
            continue
        if "trunk" in text or "main" in text or "backbone" in text:
            return "TRUNK"
        if "feeder" in text or "distribution" in text or "secondary" in text:
            return "FEEDER"
    return _normalise_line_kind(fallback_kind, "FEEDER")


def _coerce_edited_grid_network(
    gdf: gpd.GeoDataFrame,
    *,
    fallback_kind: str = "FEEDER",
    forced_kind: str = "",
) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        raise ValueError("Network layer is empty.")
    gdf = _sanitize_vector_attributes(gdf)
    records: List[Dict[str, Any]] = []
    for _, row in gdf.iterrows():
        attrs = {k: _edited_grid_safe_value(v) for k, v in row.drop(labels=[gdf.geometry.name]).to_dict().items()}
        kind = _normalise_line_kind(forced_kind, "FEEDER") if forced_kind else _infer_edited_line_kind(row, fallback_kind)
        for line in _iter_line_parts(row.geometry):
            rec = dict(attrs)
            rec["ln_kind"] = kind
            rec["is_trunk"] = 1 if kind == "TRUNK" else 0
            rec["len_m"] = float(line.length)
            rec["root_i"] = max(1, _safe_int(rec.get("root_i"), 1))
            rec["infra_ok"] = _safe_int(rec.get("infra_ok"), 1)
            if _blank_text(rec.get("seg_id")):
                rec["seg_id"] = f"S{len(records) + 1:04d}"
            if _blank_text(rec.get("backbone_id")):
                rec["backbone_id"] = f"T{int(rec['root_i']):03d}"
            rec["geometry"] = line
            records.append(rec)
    if not records:
        raise ValueError("Network layer must contain line or multiline geometries.")
    return gpd.GeoDataFrame(records, geometry="geometry", crs=gdf.crs).reset_index(drop=True)


def _is_empty_recalc_network_error(exc: Exception) -> bool:
    text = str(exc or "").lower()
    return (
        "contains no readable features" in text
        or "network layer is empty" in text
        or "layer is empty" in text
    )


def _read_recalc_network_part(
    path: str,
    epsg: int,
    label: str,
    ctx: Dict[str, Any],
    *,
    fallback_kind: str = "FEEDER",
    forced_kind: str = "",
) -> Optional[gpd.GeoDataFrame]:
    try:
        return _coerce_edited_grid_network(
            _read_vector_any(path, epsg, label, ctx),
            fallback_kind=fallback_kind,
            forced_kind=forced_kind,
        )
    except ValueError as exc:
        if not _is_empty_recalc_network_error(exc):
            raise
        try:
            s01._log(ctx, f"Edited-grid recalc: {label} is empty; skipping this selected line layer.")  # noqa: SLF001
        except Exception:
            pass
        return None


def _coerce_edited_grid_optional_lines(gdf: gpd.GeoDataFrame, label: str) -> gpd.GeoDataFrame:
    records: List[Dict[str, Any]] = []
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=getattr(gdf, "crs", None))
    gdf = _sanitize_vector_attributes(gdf)
    for _, row in gdf.iterrows():
        attrs = {k: _edited_grid_safe_value(v) for k, v in row.drop(labels=[gdf.geometry.name]).to_dict().items()}
        for line in _iter_line_parts(row.geometry):
            rec = dict(attrs)
            rec["len_m"] = float(line.length)
            rec["geometry"] = line
            records.append(rec)
    if not records:
        raise ValueError(f"{label} must contain line or multiline geometries.")
    return gpd.GeoDataFrame(records, geometry="geometry", crs=gdf.crs).reset_index(drop=True)


def _coerce_edited_grid_source_or_customers(gdf: gpd.GeoDataFrame, label: str) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        raise ValueError(f"{label} layer is empty.")
    gdf = _sanitize_vector_attributes(gdf)
    work = gdf[gdf.geometry.notna()].copy()
    work = work[~work.geometry.is_empty].copy()
    if work.empty:
        raise ValueError(f"{label} layer has no valid geometries.")
    return gpd.GeoDataFrame(work, geometry=work.geometry.name, crs=gdf.crs).reset_index(drop=True)


def _remove_shapefile_family(path_shp: str) -> None:
    base, _ = os.path.splitext(path_shp)
    for ext in (".shp", ".dbf", ".shx", ".prj", ".cpg", ".qpj", ".sbn", ".sbx", ".fix", ".qix"):
        path = base + ext
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


def _write_recalc_shp(gdf: gpd.GeoDataFrame, path: str) -> None:
    _remove_shapefile_family(path)
    s01._write_shp(gdf, path)  # noqa: SLF001


def _write_recalc_public_pole_shp(gdf: gpd.GeoDataFrame, path: str) -> None:
    _remove_shapefile_family(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    s01._sanitize_fieldvalues_for_shapefile(gdf.copy()).to_file(path, driver="ESRI Shapefile")  # noqa: SLF001


def _write_line_kind_exports(net_gdf: gpd.GeoDataFrame, final_dir: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if net_gdf is None or net_gdf.empty or "ln_kind" not in net_gdf.columns:
        return out
    try:
        kinds = net_gdf["ln_kind"].astype(str).str.upper().str.strip()
    except Exception:
        return out
    for kind, stem in (("TRUNK", "trunk_line.shp"), ("FEEDER", "feeder_lines.shp")):
        subset = net_gdf.loc[kinds == kind].copy()
        if subset.empty:
            continue
        path = os.path.join(final_dir, stem)
        _write_recalc_shp(subset, path)
        out[kind.lower()] = path
    return out


def _copy_recalc_deliverable_layer(ctx: Dict[str, Any], src_path: str, dst_path: str, label: str) -> bool:
    if not src_path or not os.path.exists(src_path):
        return False
    try:
        gdf = gpd.read_file(src_path)
        if label in {"poles_all", "pme_poles"} and all(field in gdf.columns for field in s11a.PUBLIC_POLE_FIELDS):
            _write_recalc_public_pole_shp(gdf, dst_path)
        else:
            _write_recalc_shp(gdf, dst_path)
        try:
            s01._log(ctx, f"Edited-grid recalc: packaged {label} -> {os.path.basename(dst_path)}")  # noqa: SLF001
        except Exception:
            pass
        return True
    except Exception as exc:
        try:
            s01._log(ctx, f"Edited-grid recalc: WARNING could not package {label}: {exc}")  # noqa: SLF001
        except Exception:
            pass
        return False


def _copy_recalc_deliverable_file(ctx: Dict[str, Any], src_path: str, dst_path: str, label: str) -> bool:
    if not src_path or not os.path.exists(src_path):
        return False
    try:
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        if os.path.exists(dst_path):
            os.remove(dst_path)
        shutil.copyfile(src_path, dst_path)
        try:
            s01._log(ctx, f"Edited-grid recalc: packaged {label} -> {os.path.basename(dst_path)}")  # noqa: SLF001
        except Exception:
            pass
        return True
    except Exception as exc:
        try:
            s01._log(ctx, f"Edited-grid recalc: WARNING could not package {label}: {exc}")  # noqa: SLF001
        except Exception:
            pass
        return False


def _package_edited_grid_recalc_outputs(ctx: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(ctx or {})
    final_dir = str(out.get("final_dir") or "").strip()
    run_dir = str(out.get("run_dir") or "").strip()
    if not final_dir or not run_dir or not os.path.isdir(final_dir):
        return out

    shp_dir = os.path.join(run_dir, "shp")
    poles_by_type_dir = os.path.join(shp_dir, "poles by type")
    stays_dir = os.path.join(shp_dir, "stays")
    for folder in (shp_dir, poles_by_type_dir, stays_dir):
        os.makedirs(folder, exist_ok=True)

    packaged: Dict[str, str] = {}
    root_layers = [
        ("net_lns", "net_lns.shp", shp_dir),
        ("trunk_line", "trunk_line.shp", shp_dir),
        ("feeder_lines", "feeder_lines.shp", shp_dir),
        ("service_cables", "svc_cbl.shp", shp_dir),
        ("poles_all", "poles_all.shp", shp_dir),
        ("customer_points", "cust_out.shp", shp_dir),
        ("gu", "gu.shp", shp_dir),
        ("exceptions", "exceptions.shp", shp_dir),
    ]
    for target_stem, source_name, folder in root_layers:
        src_path = os.path.join(final_dir, source_name)
        dst_path = ON.suffixed_path(folder, target_stem, ".shp", out)
        if _copy_recalc_deliverable_layer(out, src_path, dst_path, target_stem):
            packaged[target_stem] = dst_path

    pole_layers = {Path(name).stem: os.path.join(final_dir, name) for name in PTB.POLE_FILE_NAMES.values()}
    pole_layers["pme_poles"] = os.path.join(final_dir, "pme_poles.shp")
    pole_layers["service_poles"] = os.path.join(final_dir, PTB.SERVICE_LAYER_FILENAME)
    for stem, src_path in pole_layers.items():
        dst_path = ON.suffixed_path(poles_by_type_dir, stem, ".shp", out)
        if _copy_recalc_deliverable_layer(out, src_path, dst_path, stem):
            packaged[stem] = dst_path

    support_layers = {
        "stays_lines": os.path.join(final_dir, "stays_lines.shp"),
        "stays_points": os.path.join(final_dir, "stays_points.shp"),
    }
    for stem, src_path in support_layers.items():
        if not os.path.exists(src_path):
            fallback_names = (
                ("supports_lines.shp", "supports_lns.shp")
                if stem == "stays_lines"
                else ("supports_points.shp", "supports_pts.shp")
            )
            src_path = next((os.path.join(final_dir, name) for name in fallback_names if os.path.exists(os.path.join(final_dir, name))), src_path)
        dst_path = ON.suffixed_path(stays_dir, stem, ".shp", out)
        if _copy_recalc_deliverable_layer(out, src_path, dst_path, stem):
            packaged[stem] = dst_path

    file_layers = [
        ("bill_of_quantities", str(out.get("exact_bill_of_quantities_csv") or os.path.join(final_dir, "bill_of_quantities.csv")), ".csv"),
        ("process_log", os.path.join(final_dir, "process_log.txt"), ".txt"),
    ]
    for stem, src_path, extension in file_layers:
        dst_path = ON.suffixed_path(shp_dir, stem, extension, out)
        if _copy_recalc_deliverable_file(out, src_path, dst_path, stem):
            packaged[stem] = dst_path

    out["edited_grid_deliverables_shp_dir"] = shp_dir
    out["edited_grid_poles_by_type_shp_dir"] = poles_by_type_dir
    out["edited_grid_stays_shp_dir"] = stays_dir
    out["edited_grid_packaged_outputs"] = packaged
    out["user_output_dir"] = shp_dir
    return out


def _generate_edited_grid_poles_from_network(ctx: Dict[str, Any], network: gpd.GeoDataFrame) -> Dict[str, Any]:
    if network is None or network.empty:
        raise ValueError("Cannot generate poles without a usable network layer.")
    src_path = str(ctx.get("src_shp") or "").strip()
    if not src_path or not os.path.exists(src_path):
        raise ValueError("Cannot generate poles without a GU/source layer.")

    route_path = os.path.join(str(ctx["inter_dir"]), "main_route.shp")
    try:
        s01._log(ctx, "Edited-grid recalc: no poles layer supplied; generating new poles from the edited network.")  # noqa: SLF001
    except Exception:
        pass
    _write_recalc_shp(network, route_path)
    ctx["stage4_main_route_shp"] = route_path
    ctx["stage5_generate_all_mainline_poles"] = 1
    ctx["edited_grid_generated_poles"] = 1

    stage3_out = s03.run_stage(ctx)
    if not isinstance(stage3_out, dict):
        raise RuntimeError("Start-point generation returned an invalid response.")
    if str(stage3_out.get("status", "")).upper() != "OK":
        raise RuntimeError(str(stage3_out.get("error") or "Start-point generation failed."))
    ctx.update(stage3_out)

    out = s05.run_stage(ctx)
    if not isinstance(out, dict):
        raise RuntimeError("Pole generation returned an invalid response.")
    if str(out.get("status", "")).upper() != "OK":
        raise RuntimeError(str(out.get("error") or "Pole generation failed."))
    ctx.update(out)

    poles_path = os.path.join(str(ctx["final_dir"]), "poles_all.shp")
    if not os.path.exists(poles_path):
        raise RuntimeError("Pole generation failed: poles_all.shp was not written.")

    split_net_path = str(
        ctx.get("stage5_net_work_shp")
        or os.path.join(str(ctx["inter_dir"]), "net_lns_work.shp")
    ).strip()
    if split_net_path and os.path.exists(split_net_path):
        split_net = gpd.read_file(split_net_path)
        _write_recalc_shp(split_net, os.path.join(str(ctx["final_dir"]), "net_lns.shp"))
        line_exports = _write_line_kind_exports(split_net, str(ctx["final_dir"]))
        if line_exports.get("trunk"):
            ctx["trunk_line_shp"] = line_exports["trunk"]
        if line_exports.get("feeder"):
            ctx["feeder_lines_shp"] = line_exports["feeder"]

    try:
        poles_gdf = gpd.read_file(poles_path)
        ctx["edited_grid_generated_pole_count"] = int(len(poles_gdf))
        try:
            s01._log(ctx, f"Edited-grid recalc: generated {len(poles_gdf)} pole(s) from the edited network.")  # noqa: SLF001
        except Exception:
            pass
    except Exception:
        pass
    return ctx


def _normalise_recalc_regen_options(inputs: Dict[str, Any]) -> Dict[str, bool]:
    raw = inputs.get("regen_options")
    if not isinstance(raw, dict):
        raw = {}

    def _as_bool(name: str, default: bool) -> bool:
        value = raw.get(name, inputs.get(name, default))
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        try:
            return bool(int(value))
        except Exception:
            return bool(value)

    def _as_bool_any(names: List[str], default: bool) -> bool:
        for name in names:
            if name in raw or name in inputs:
                return _as_bool(name, default)
        return bool(default)

    has_split_pole_options = any(
        key in raw or key in inputs
        for key in (
            "pole_layout",
            "poles_layout",
            "recalculate_poles",
            "regenerate_poles",
            "pole_classification",
            "poles_classification",
            "reclassify_poles",
            "classify_poles",
        )
    )
    legacy_poles = _as_bool("poles", True)
    pole_layout = _as_bool_any(
        ["pole_layout", "poles_layout", "recalculate_poles", "regenerate_poles"],
        False,
    )
    pole_classification = _as_bool_any(
        ["pole_classification", "poles_classification", "reclassify_poles", "classify_poles"],
        False if has_split_pole_options else legacy_poles,
    )

    options = {
        "service": _as_bool("service", False),
        "pole_layout": bool(pole_layout),
        "pole_classification": bool(pole_classification),
        # Backwards compatibility for older callers/tests: the old "poles"
        # option meant exact pole classification, with generation only if the
        # separate generate_poles_if_missing prompt was accepted.
        "poles": bool(pole_classification),
        "legacy_poles": bool(legacy_poles and not has_split_pole_options),
        "boq": _as_bool("boq", True),
        "supports": _as_bool("supports", True),
    }
    selected = [
        options["service"],
        options["pole_layout"],
        options["pole_classification"],
        options["boq"],
        options["supports"],
    ]
    if not any(selected):
        raise ValueError("Select at least one recalculation option: service cables, BOQ, pole layout, pole classification, or supports.")
    return options


def _truthy_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    try:
        return bool(int(value))
    except Exception:
        return bool(value)


def _seed_recalc_ctx_from_current(ctx: Dict[str, Any], current_ctx: Dict[str, Any]) -> None:
    if not isinstance(current_ctx, dict):
        return
    exact_keys = {
        "allow_interactive_prompts",
        "allow_default_cust_ids",
        "default_cust_id_prefix",
        "default_cust_id_start",
        "trunk_mutation_approvals",
        "enforce_rooted_service_validation",
        "start_pole_id",
        "start_pole_ids",
        "stage3_root_pole_ids",
        "stage6_root_pole_ids",
        "stage7_root_pole_ids",
        "stage10_root_pole_ids",
        "stage10_root_poles",
        "stage10_roots",
        "stage10_root_pole_id",
        "stage10_assigned_root_id",
    }
    for key, value in current_ctx.items():
        if key in exact_keys or key.startswith("customer_value_"):
            try:
                ctx[key] = copy.deepcopy(value)
            except Exception:
                ctx[key] = value


def _apply_pole_review_response(ctx: Dict[str, Any], payload: Dict[str, Any], resp: Dict[str, Any]) -> int:
    overrides = resp.get("overrides", {})
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("Pole classification review overrides were invalid.")

    overrides_norm = {
        str(k).strip(): PTB.normalize_reviewable_pole_type(v)
        for k, v in overrides.items()
        if str(k).strip() and PTB.normalize_reviewable_pole_type(v)
    }
    ctx["stage11a_pole_review_overrides"] = overrides_norm

    meta_in = payload.get("actions_meta")
    meta_out: Dict[str, Any] = {}
    if isinstance(meta_in, dict):
        meta_out = {
            "run_id": str(meta_in.get("run_id", ctx.get("run_id", "")) or "").strip(),
            "review_sig": str(meta_in.get("review_sig", "") or "").strip(),
            "pole_count": int(meta_in.get("pole_count", 0) or 0),
            "pole_keys": sorted([str(x).strip() for x in (meta_in.get("pole_keys") or []) if str(x).strip()]),
        }
    ctx["stage11a_pole_review_decision_meta"] = meta_out
    return int(len(overrides_norm))


def _safe_recalc_name(raw: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "").strip()).strip("_")
    return name[:80] or "EditedGridRecalc"


def _apply_recalc_need_response(
    ctx: Dict[str, Any],
    *,
    stage_label: str,
    need: Dict[str, Any],
    resp: Dict[str, Any],
) -> None:
    kind = str((need or {}).get("kind", "") or "").strip().upper()
    payload = _need_payload(need)

    if kind in ("NEED_UTM_ZONE", "NEED_EPSG"):
        raw = str(resp.get("raw") or "").strip()
        if not raw:
            raise RuntimeError(f"{stage_label} requires EPSG/UTM input, but none was provided.")
        epsg = _parse_any_epsg_input(raw)
        if int(epsg or 0) <= 0:
            raise RuntimeError(f"{stage_label} received an invalid EPSG/UTM input: {raw}")
        params = dict(ctx.get("parameters") or {})
        params["crs_epsg"] = int(epsg)
        ctx["parameters"] = params
        ctx["crs_epsg"] = int(epsg)
        return

    if kind == "NEED_RECLASSIFY_POLES":
        if not bool(resp.get("ok", True)):
            raise RuntimeError(f"{stage_label} cancelled because pole reclassification was declined.")
        ctx["edited_grid_user_accepted_pole_reclassification"] = 1
        return

    if kind == "NEED_ASSIGN_DEFAULT_CUST_IDS":
        if not bool(resp.get("ok", True)):
            raise RuntimeError(f"{stage_label} cancelled because default customer ID assignment was declined.")
        prefix = str(resp.get("prefix", "C")).strip() or "C"
        try:
            start = int(resp.get("start", 1) or 1)
        except Exception:
            start = 1
        ctx["allow_default_cust_ids"] = True
        ctx["default_cust_id_prefix"] = str(prefix)
        ctx["default_cust_id_start"] = int(start)
        _apply_customer_value_response_to_ctx(ctx, resp.get("customer_value"))
        return

    if kind == "TRUNK_MUTATION_APPROVAL":
        req_id = str((payload or {}).get("request_id", "") or "").strip()
        if not req_id:
            raise RuntimeError(f"{stage_label} trunk mutation approval request is missing a request_id.")
        if _truthy_flag(ctx.get("edited_grid_preserve_network_geometry")):
            declines = ctx.get("trunk_mutation_declines")
            if not isinstance(declines, dict):
                declines = {}
            declines[req_id] = {
                "declined": 1,
                "continued_without_mutation": 1,
                "stage": str(stage_label),
                "reason": "edited_grid_preserve_network_geometry",
            }
            ctx["trunk_mutation_declines"] = declines
            ctx["edited_grid_trunk_mutation_declined_continue"] = int(
                ctx.get("edited_grid_trunk_mutation_declined_continue", 0) or 0
            ) + 1
            try:
                s01._log(  # noqa: SLF001
                    ctx,
                    f"{stage_label}: declined trunk mutation request {req_id} and continued because edited-grid recalc uses fixed supplied trunk/feeder geometry.",
                )
            except Exception:
                pass
            return
        if not bool(resp.get("ok", False)):
            raise RuntimeError(f"{stage_label} cancelled because trunk mutation approval was declined.")
        approvals = ctx.get("trunk_mutation_approvals")
        if not isinstance(approvals, dict):
            approvals = {}
        approvals[req_id] = {"approved": 1, "stage": str(stage_label)}
        ctx["trunk_mutation_approvals"] = approvals
        return

    if kind == "DISCONNECTED_SPAN_RECONNECT":
        req_id = str((payload or {}).get("request_id", "") or "").strip()
        if not req_id:
            raise RuntimeError(f"{stage_label} disconnected-span reconnect request is missing a request_id.")
        approvals = ctx.get("disconnected_span_reconnect_approvals")
        if not isinstance(approvals, dict):
            approvals = {}
        repair = bool(resp.get("repair", False))
        approvals[req_id] = {
            "approved": 1 if repair else 0,
            "declined": 0 if repair else 1,
            "stage": str(stage_label),
        }
        ctx["disconnected_span_reconnect_approvals"] = approvals
        return

    if kind == "POLE_CLASSIFICATION_REVIEW":
        _apply_pole_review_response(ctx, payload, resp)
        return

    raise RuntimeError(f"Edited-grid recalculation requires unsupported user input: {kind or 'UNKNOWN'}.")


def _run_recalc_stage_with_user_input(
    runner,
    ctx: Dict[str, Any],
    *,
    stage_label: str,
    need_input_handler: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    while True:
        out = runner.run_stage(ctx)
        if not isinstance(out, dict):
            raise RuntimeError(f"{stage_label} returned an invalid response.")
        ctx.update(out)
        status = str(out.get("status", "")).upper()
        if status == "NEED_USER_INPUT":
            need = out.get("need", {}) or {}
            if need_input_handler is None:
                kind = str(need.get("kind", "") or "").strip().upper()
                raise RuntimeError(f"Edited-grid recalculation requires user input for {kind or 'UNKNOWN'}, but no handler is available.")
            resp = need_input_handler(ctx, dict(need))
            if not isinstance(resp, dict) or resp.get("__CANCEL__"):
                raise RuntimeError(f"Edited-grid recalculation cancelled during {stage_label} user input.")
            _apply_recalc_need_response(ctx, stage_label=stage_label, need=need, resp=resp)
            _write_json(ctx["run_settings_path"], ctx)
            continue
        if status != "OK":
            raise RuntimeError(str(out.get("error") or f"{stage_label} failed."))
        return out


def _verify_edited_grid_service_outputs(ctx: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(ctx or {})
    final_dir = str(out.get("final_dir") or "").strip()
    if not final_dir or not os.path.isdir(final_dir):
        raise RuntimeError("Edited-grid service recalculation verification failed: final_dir is missing.")

    svc_path = os.path.join(final_dir, "svc_cbl.shp")
    cust_path = os.path.join(final_dir, "cust_out.shp")
    ex_path = os.path.join(final_dir, "exceptions.shp")
    for path, label in ((svc_path, "svc_cbl.shp"), (cust_path, "cust_out.shp"), (ex_path, "exceptions.shp")):
        if not os.path.exists(path):
            raise RuntimeError(f"Edited-grid service recalculation verification failed: {label} was not written.")

    svc = gpd.read_file(svc_path)
    cust = gpd.read_file(cust_path)
    if "cust_id" not in cust.columns:
        raise RuntimeError("Edited-grid service recalculation verification failed: cust_out.shp is missing cust_id.")
    if not cust.empty and "served" not in cust.columns:
        raise RuntimeError("Edited-grid service recalculation verification failed: cust_out.shp is missing served.")
    if not svc.empty:
        geom_types = {str(value).lower() for value in svc.geom_type.dropna().tolist()}
        if not geom_types.issubset({"linestring"}):
            raise RuntimeError(
                "Edited-grid service recalculation verification failed: svc_cbl.shp contains non-line geometry types: "
                + ", ".join(sorted(geom_types))
            )
        if "cust_id" not in svc.columns:
            raise RuntimeError("Edited-grid service recalculation verification failed: svc_cbl.shp is missing cust_id.")
        dup_mask = svc["cust_id"].astype(str).duplicated(keep=False)
        if bool(dup_mask.any()):
            dup_ids = sorted(set(svc.loc[dup_mask, "cust_id"].astype(str).tolist()))
            raise RuntimeError(
                "Edited-grid service recalculation verification failed: duplicate service cables remain for customer(s): "
                + ", ".join(dup_ids[:10])
            )

    served_count = 0
    if not cust.empty and "served" in cust.columns:
        served_count = int(pd.to_numeric(cust["served"], errors="coerce").fillna(0).astype(int).eq(1).sum())
    if served_count != int(len(svc)):
        raise RuntimeError(
            "Edited-grid service recalculation verification failed: "
            f"served customer count ({served_count}) does not match svc_cbl.shp row count ({len(svc)})."
        )

    out["edited_grid_service_output_verified"] = 1
    out["edited_grid_service_lines"] = int(len(svc))
    out["edited_grid_customers_written"] = int(len(cust))
    return out


def _verify_edited_grid_support_outputs(ctx: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(ctx or {})
    final_dir = str(out.get("final_dir") or "").strip()
    if not final_dir or not os.path.isdir(final_dir):
        raise RuntimeError("Edited-grid support recalculation verification failed: final_dir is missing.")

    pts_path = os.path.join(final_dir, "stays_points.shp")
    lns_path = os.path.join(final_dir, "stays_lines.shp")
    old_support_paths = [
        ("supports_points.shp", os.path.join(final_dir, "supports_points.shp")),
        ("supports_lines.shp", os.path.join(final_dir, "supports_lines.shp")),
        ("supports_pts.shp", os.path.join(final_dir, "supports_pts.shp")),
        ("supports_lns.shp", os.path.join(final_dir, "supports_lns.shp")),
        ("stays_pts.shp", os.path.join(final_dir, "stays_pts.shp")),
        ("stays_lns.shp", os.path.join(final_dir, "stays_lns.shp")),
    ]

    if not os.path.exists(pts_path):
        raise RuntimeError("Edited-grid stay recalculation verification failed: stays_points.shp was not written.")
    if not os.path.exists(lns_path):
        raise RuntimeError("Edited-grid stay recalculation verification failed: stays_lines.shp was not written.")
    legacy_present = [name for name, path in old_support_paths if os.path.exists(path)]
    if legacy_present:
        raise RuntimeError(
            "Edited-grid stay recalculation verification failed: duplicate legacy support/stay shapefiles were written: "
            + ", ".join(legacy_present)
        )

    try:
        spts = gpd.read_file(pts_path)
        slns = gpd.read_file(lns_path)
    except Exception as exc:
        raise RuntimeError(f"Edited-grid stay recalculation verification failed: {exc}") from exc

    pts_types = {str(value).lower() for value in spts.geom_type.dropna().tolist()} if not spts.empty else set()
    lns_types = {str(value).lower() for value in slns.geom_type.dropna().tolist()} if not slns.empty else set()
    if pts_types and not pts_types.issubset({"point", "multipoint"}):
        raise RuntimeError(
            "Edited-grid stay recalculation verification failed: stay points contain non-point geometry types: "
            + ", ".join(sorted(pts_types))
        )
    if lns_types and not lns_types.issubset({"linestring", "multilinestring"}):
        raise RuntimeError(
            "Edited-grid stay recalculation verification failed: stay lines contain non-line geometry types: "
            + ", ".join(sorted(lns_types))
        )
    for label, layer in (("stay points", spts), ("stay lines", slns)):
        if layer is None or layer.empty or "sup_type" not in layer.columns:
            continue
        bad_types = sorted({
            str(value).strip().lower()
            for value in layer["sup_type"].dropna().tolist()
            if str(value).strip().lower() not in {"", "stay"}
        })
        if bad_types:
            raise RuntimeError(
                f"Edited-grid stay recalculation verification failed: {label} contain non-stay support types: "
                + ", ".join(bad_types)
            )

    out["edited_grid_support_points_written"] = int(len(spts))
    out["edited_grid_support_lines_written"] = int(len(slns))
    out["edited_grid_stay_points_written"] = int(len(spts))
    out["edited_grid_stay_lines_written"] = int(len(slns))
    return out


def _set_recalc_stage11a_flags(
    ctx: Dict[str, Any],
    *,
    regenerate_poles: bool,
    regenerate_boq: bool,
    refresh_supports: bool,
) -> None:
    ctx["stage11a_regen_poles"] = int(bool(regenerate_poles))
    ctx["stage11a_regen_boq"] = int(bool(regenerate_boq))
    ctx["stage11a_refresh_supports"] = int(bool(refresh_supports))
    try:
        _write_json(ctx["run_settings_path"], ctx)
    except Exception:
        pass


def _discover_edited_grid_paths(folder: str) -> Dict[str, str]:
    folder = os.path.abspath(str(folder or "").strip())
    search_dirs = [
        folder,
        os.path.join(folder, "shp"),
        os.path.join(folder, "shp", "poles by type"),
        os.path.join(folder, "shp", "pole types"),
        os.path.join(folder, "shp", "stays"),
        os.path.join(folder, "02_final_layers"),
        os.path.join(folder, "01_intermediate_layers"),
        os.path.join(folder, "kml"),
    ]

    def find(stems: List[str]) -> str:
        for search_dir in search_dirs:
            if not os.path.isdir(search_dir):
                continue
            names = {os.path.splitext(fn)[0].lower(): os.path.join(search_dir, fn) for fn in os.listdir(search_dir)}
            for stem in stems:
                stem_l = stem.lower()
                for ext in _EDITED_GRID_VECTOR_EXTS:
                    candidate = os.path.join(search_dir, stem + ext)
                    if os.path.exists(candidate):
                        return os.path.abspath(candidate)
                for base_l, path in names.items():
                    if (base_l == stem_l or base_l.startswith(stem_l + "_")) and _edited_grid_supported_path(path):
                        return os.path.abspath(path)
        return ""

    return {
        "poles": find(["poles_all", "poles", "pole_points"]),
        "network": find(["net_lns", "net_work", "network", "grid_lines", "grid"]),
        "trunk": find(["trunk_line", "main_route", "trunk"]),
        "feeder": find(["feeder_lines", "feeders", "feeder"]),
        "service": find(["svc_cbl", "service_cables", "service_lines"]),
        "customers": find(["cust_out", "customer_points", "customers"]),
        "source": find(["gu", "power_source", "source", "grid_source"]),
    }


def _recalc_path_exists(path: str) -> bool:
    path = str(path or "").strip()
    return bool(path and os.path.exists(path))


def _recalc_candidate_roots_from_path(path: str) -> List[str]:
    path = os.path.abspath(str(path or "").strip())
    if not path:
        return []
    roots: List[str] = []
    cur = os.path.dirname(path)
    for _ in range(6):
        if not cur or cur in roots:
            break
        roots.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return roots


def _repair_missing_recalc_network_inputs(
    network_path: str,
    trunk_path: str,
    feeder_path: str,
) -> Tuple[str, str, str]:
    """
    Recalc outputs can be reused as recalc inputs. If a stale intermediate
    network path such as 01_intermediate_layers/net_lns_work.shp is supplied,
    fall back to the final exported line layers from the same run folder.
    """
    network_path = str(network_path or "").strip()
    trunk_path = str(trunk_path or "").strip()
    feeder_path = str(feeder_path or "").strip()
    if (
        (not network_path or _recalc_path_exists(network_path))
        and (not trunk_path or _recalc_path_exists(trunk_path))
        and (not feeder_path or _recalc_path_exists(feeder_path))
    ):
        return network_path, trunk_path, feeder_path

    roots: List[str] = []
    for path in (network_path, trunk_path, feeder_path):
        if not path:
            continue
        for root in _recalc_candidate_roots_from_path(path):
            if root not in roots:
                roots.append(root)

    for root in roots:
        found = _discover_edited_grid_paths(root)
        if network_path and not _recalc_path_exists(network_path) and _recalc_path_exists(found.get("network", "")):
            network_path = found["network"]
        if trunk_path and not _recalc_path_exists(trunk_path) and _recalc_path_exists(found.get("trunk", "")):
            trunk_path = found["trunk"]
        if feeder_path and not _recalc_path_exists(feeder_path) and _recalc_path_exists(found.get("feeder", "")):
            feeder_path = found["feeder"]
        if not network_path and (not trunk_path or not feeder_path):
            if _recalc_path_exists(found.get("network", "")):
                network_path = found["network"]
            else:
                if not trunk_path and _recalc_path_exists(found.get("trunk", "")):
                    trunk_path = found["trunk"]
                if not feeder_path and _recalc_path_exists(found.get("feeder", "")):
                    feeder_path = found["feeder"]
        if (
            (not network_path or _recalc_path_exists(network_path))
            and (not trunk_path or _recalc_path_exists(trunk_path))
            and (not feeder_path or _recalc_path_exists(feeder_path))
        ):
            break

    return network_path, trunk_path, feeder_path


def _build_public_pole_reclassification_need(
    current_ctx: Dict[str, Any],
    inputs: Dict[str, Any],
    regen_options: Dict[str, bool],
) -> Optional[Dict[str, Any]]:
    if regen_options.get("pole_classification") or regen_options.get("pole_layout"):
        return None
    needs_poles_input = bool(
        regen_options.get("service")
        or regen_options.get("supports")
        or regen_options.get("boq")
        or regen_options.get("poles")
    )
    if not needs_poles_input:
        return None

    poles_path = str((inputs or {}).get("poles_path") or "").strip()
    if not poles_path:
        return None
    try:
        epsg = int((inputs or {}).get("epsg") or 0)
    except Exception:
        epsg = 0
    if epsg <= 0:
        return None
    if not os.path.exists(poles_path):
        return None

    probe_ctx = dict(current_ctx or {})
    try:
        poles = _read_vector_any(poles_path, epsg, "Edited poles", probe_ctx)
    except Exception:
        return None
    if poles is None or poles.empty:
        return None
    geom = poles.geometry
    point_mask = geom.notna() & (~geom.is_empty) & poles.geom_type.astype(str).str.lower().isin(["point", "multipoint"])
    if not bool(point_mask.any()):
        return None

    schema_state = _public_pole_schema_state(poles)
    if bool(schema_state.get("exact")):
        return None

    missing = [str(x) for x in schema_state.get("missing_public_fields", [])]
    extras = [str(x) for x in schema_state.get("extra_fields", [])]
    missing_text = ", ".join(missing) if missing else "none"
    extra_text = ", ".join(extras[:12]) if extras else "none"
    if len(extras) > 12:
        extra_text += ", ..."
    return {
        "kind": "NEED_RECLASSIFY_POLES",
        "message": (
            "The selected poles layer is not in the required public poles_all schema.\n\n"
            f"Missing public fields: {missing_text}\n"
            f"Other fields present: {extra_text}\n\n"
            "Run pole classification / PME overlay now so poles_all.shp and pme_poles.shp are rewritten with the public pole table?"
        ),
        "payload": {
            "poles_path": os.path.abspath(poles_path),
            "missing_public_fields": missing,
            "extra_fields": extras,
            "columns": [str(x) for x in schema_state.get("columns", [])],
            "required_public_fields": list(s11a.PUBLIC_POLE_FIELDS),
        },
    }


def _prompt_recalc_public_poles_reclassification_if_needed(
    base: Dict[str, Any],
    current_ctx: Dict[str, Any],
    inputs: Dict[str, Any],
    regen_options: Dict[str, bool],
    need_input_handler: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Optional[Dict[str, Any]]]],
) -> Tuple[Dict[str, Any], Dict[str, bool]]:
    need = _build_public_pole_reclassification_need(current_ctx, inputs, regen_options)
    if not need:
        return dict(inputs or {}), dict(regen_options or {})

    if need_input_handler is None:
        return dict(inputs or {}), dict(regen_options or {})

    prompt_ctx = dict(base or {})
    _seed_recalc_ctx_from_current(prompt_ctx, current_ctx or {})
    prompt_ctx.update(dict(current_ctx or {}))
    prompt_ctx["allow_interactive_prompts"] = True
    resp = need_input_handler(prompt_ctx, dict(need))
    if not isinstance(resp, dict) or resp.get("__CANCEL__") or not bool(resp.get("ok", True)):
        raise RuntimeError("Edited-grid recalculation cancelled because pole reclassification was declined.")

    updated_inputs = copy.deepcopy(dict(inputs or {}))
    raw_options = dict(updated_inputs.get("regen_options") or {})
    for key in ("service", "pole_layout", "boq", "supports"):
        if key not in raw_options and key in regen_options:
            raw_options[key] = bool(regen_options[key])
    raw_options["pole_classification"] = True
    raw_options["poles"] = True
    updated_inputs["regen_options"] = raw_options
    updated_inputs["reclassify_poles_if_needed"] = True
    updated_options = _normalise_recalc_regen_options(updated_inputs)
    return updated_inputs, updated_options


def _prepare_edited_grid_recalc_run(
    base: Dict[str, Any],
    current_ctx: Dict[str, Any],
    inputs: Dict[str, Any],
) -> Dict[str, Any]:
    regen_options = _normalise_recalc_regen_options(inputs)
    generate_poles_if_missing = _truthy_flag(inputs.get("generate_poles_if_missing"))
    epsg = int(inputs.get("epsg") or 0)
    if epsg <= 0:
        raise ValueError("Select a valid target EPSG before recalculating.")

    poles_path = str(inputs.get("poles_path") or "").strip()
    network_path = str(inputs.get("network_path") or "").strip()
    trunk_path = str(inputs.get("trunk_path") or "").strip()
    feeder_path = str(inputs.get("feeder_path") or "").strip()
    source_path = str(inputs.get("source_path") or "").strip()
    service_path = str(inputs.get("service_path") or "").strip()
    customers_path = str(inputs.get("customers_path") or "").strip()
    fallback_kind = _normalise_line_kind(inputs.get("fallback_kind") or "FEEDER", "FEEDER")
    output_root = str(inputs.get("output_root") or "").strip()

    if regen_options["boq"] and (not regen_options["service"]) and (not service_path):
        service_path = str(
            current_ctx.get("svc_cbl_shp")
            or current_ctx.get("stage9_svc_cbl_shp")
            or current_ctx.get("service_cables_shp")
            or ""
        ).strip()
    if regen_options["service"] and not customers_path:
        customers_path = str(
            current_ctx.get("cust_shp")
            or current_ctx.get("cust_shp_original")
            or current_ctx.get("cust_out_shp")
            or current_ctx.get("stage9_cust_out_shp")
            or ""
        ).strip()
    if not network_path:
        network_path = str(
            current_ctx.get("net_lns_shp")
            or current_ctx.get("net_lns_path")
            or ""
        ).strip()
    if not trunk_path:
        trunk_path = str(
            current_ctx.get("trunk_line_shp")
            or current_ctx.get("user_trunk_path")
            or ""
        ).strip()
    if not feeder_path:
        feeder_path = str(
            current_ctx.get("feeder_lines_shp")
            or current_ctx.get("stage6_feeder_lns_shp")
            or ""
        ).strip()
    network_path, trunk_path, feeder_path = _repair_missing_recalc_network_inputs(
        network_path,
        trunk_path,
        feeder_path,
    )

    pole_layout_selected = bool(regen_options.get("pole_layout", False))
    pole_classification_selected = bool(regen_options.get("pole_classification", regen_options.get("poles", False)))
    legacy_generate_poles = bool(regen_options.get("legacy_poles", False) and generate_poles_if_missing and not poles_path)
    should_generate_poles = bool(pole_layout_selected or legacy_generate_poles)
    needs_poles_input = bool(
        regen_options["service"]
        or regen_options["supports"]
        or regen_options["boq"]
        or pole_classification_selected
    )
    if not poles_path and not should_generate_poles and needs_poles_input:
        raise ValueError("Edited-grid recalculation requires a poles layer.")
    if regen_options["service"] and not customers_path:
        raise ValueError("Edited-grid recalculation requires customer points when service cables are selected for regeneration.")
    if regen_options["boq"] and (not regen_options["service"]) and not service_path:
        raise ValueError("Edited-grid recalculation requires a service cable layer unless service cables are being regenerated.")
    if (pole_layout_selected or pole_classification_selected or regen_options["boq"]) and not source_path:
        source_path = str(current_ctx.get("src_shp") or current_ctx.get("src_shp_original") or "").strip()
    if (pole_layout_selected or pole_classification_selected or regen_options["boq"]) and not source_path:
        raise ValueError("Edited-grid recalculation requires a GU/source layer for pole layout, pole classification/PME, and BOQ.")
    if not network_path and not trunk_path and not feeder_path:
        raise ValueError("Select a combined network layer, or separate trunk/feeder line layers.")

    run_label = _safe_recalc_name(str(inputs.get("output_name") or "EditedGridRecalc"))
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if output_root:
        project_dir = os.path.abspath(output_root)
    else:
        project_dir = os.path.join(base["projects_dir"], f"{run_label}_Project")
    run_dir = os.path.join(project_dir, f"{run_label}_edited_grid_recalc_{timestamp}")
    final_dir = os.path.join(run_dir, "02_final_layers")
    inter_dir = os.path.join(run_dir, "01_intermediate_layers")
    maps_dir = os.path.join(run_dir, "03_maps")
    for folder in (project_dir, run_dir, final_dir, inter_dir, maps_dir):
        os.makedirs(folder, exist_ok=True)

    params = dict(current_ctx.get("parameters") or {})
    params["crs_epsg"] = epsg
    ctx = dict(base)
    _seed_recalc_ctx_from_current(ctx, current_ctx)
    ctx.update(
        {
            "project_name": run_label,
            "project_dir": project_dir,
            "run_id": f"{run_label}_{timestamp}",
            "run_dir": run_dir,
            "final_dir": final_dir,
            "inter_dir": inter_dir,
            "maps_dir": maps_dir,
            "parameters": params,
            "crs_epsg": epsg,
            "edited_grid_recalc": 1,
            "edited_grid_regen_options": dict(regen_options),
            "edited_grid_generate_poles_if_missing": int(bool(generate_poles_if_missing)),
            "edited_grid_generating_new_poles": int(bool(should_generate_poles)),
            "edited_grid_regen_pole_layout": int(bool(pole_layout_selected)),
            "edited_grid_regen_pole_classification": int(bool(pole_classification_selected)),
            "edited_grid_preserve_network_geometry": 1,
            "stage9_regen_service": int(regen_options["service"]),
            "stage11a_regen_poles": int(bool(pole_classification_selected)),
            "stage11a_regen_boq": int(regen_options["boq"]),
            "stage11a_refresh_supports": int(regen_options["supports"]),
            "status": "OK",
            "run_settings_path": os.path.join(run_dir, "run_settings.json"),
        }
    )

    network_parts: List[gpd.GeoDataFrame] = []
    if network_path:
        part = _read_recalc_network_part(
            network_path,
            epsg,
            "Edited combined network",
            ctx,
            fallback_kind=fallback_kind,
        )
        if part is not None and not part.empty:
            network_parts.append(part)
    if trunk_path:
        part = _read_recalc_network_part(
            trunk_path,
            epsg,
            "Edited trunk lines",
            ctx,
            forced_kind="TRUNK",
        )
        if part is not None and not part.empty:
            network_parts.append(part)
    if feeder_path:
        part = _read_recalc_network_part(
            feeder_path,
            epsg,
            "Edited feeder lines",
            ctx,
            forced_kind="FEEDER",
        )
        if part is not None and not part.empty:
            network_parts.append(part)
    if not network_parts:
        raise ValueError("No usable network lines were found.")
    network = gpd.GeoDataFrame(pd.concat(network_parts, ignore_index=True), geometry="geometry", crs=network_parts[0].crs)

    generated_pole_count = 0
    prepared_poles = 0
    prepared_poles_gdf: Optional[gpd.GeoDataFrame] = None
    if not should_generate_poles:
        prepared_poles_gdf = _coerce_edited_grid_poles(_read_vector_any(poles_path, epsg, "Edited poles", ctx))
        if regen_options["supports"]:
            prepared_poles_gdf = _normalise_edited_grid_poles_for_supports(prepared_poles_gdf)
        prepared_poles = int(len(prepared_poles_gdf))
        if pole_classification_selected:
            preserved_ids = [
                str(value or "").strip()
                for value in prepared_poles_gdf["pole_id"].tolist()
                if str(value or "").strip()
            ]
            snapshot_path = os.path.join(inter_dir, "edited_grid_input_poles_snapshot.shp")
            _write_recalc_shp(prepared_poles_gdf, snapshot_path)
            ctx["edited_grid_preserve_pole_rows"] = 1
            ctx["edited_grid_input_pole_count"] = int(len(prepared_poles_gdf))
            ctx["edited_grid_input_pole_ids"] = preserved_ids
            ctx["edited_grid_input_poles_snapshot_shp"] = snapshot_path
        repair_fixed_network = _truthy_flag(
            inputs.get("repair_network_endpoints")
            or params.get("edited_grid_repair_network_endpoints")
            or current_ctx.get("edited_grid_repair_network_endpoints")
        )
        if repair_fixed_network:
            network, endpoint_stats = _repair_edited_network_endpoints_from_poles(network, prepared_poles_gdf, ctx)
        else:
            endpoint_stats = {
                "rows_seen": int(len(network)),
                "rows_repaired": 0,
                "rows_split": 0,
                "segments_emitted": int(len(network)),
            }
            ctx["edited_grid_endpoint_repair_skipped_fixed_network"] = 1
        ctx["edited_grid_endpoint_rows_repaired"] = int(endpoint_stats.get("rows_repaired", 0) or 0)
        ctx["edited_grid_endpoint_rows_split"] = int(endpoint_stats.get("rows_split", 0) or 0)
        ctx["edited_grid_endpoint_segments_emitted"] = int(endpoint_stats.get("segments_emitted", 0) or 0)
        if int(endpoint_stats.get("rows_repaired", 0) or 0) > 0:
            try:
                s01._log(
                    ctx,
                    "Edited-grid recalc: repaired blank/misaligned network endpoints from supplied pole geometry "
                    f"(rows={int(endpoint_stats.get('rows_repaired', 0) or 0)}, "
                    f"split_rows={int(endpoint_stats.get('rows_split', 0) or 0)}, "
                    f"segments={int(endpoint_stats.get('segments_emitted', 0) or 0)}).",
                )  # noqa: SLF001
            except Exception:
                pass

    net_lns_path = os.path.join(final_dir, "net_lns.shp")
    net_work_path = os.path.join(inter_dir, "net_lns_work.shp")
    _write_recalc_shp(network, net_lns_path)
    _write_recalc_shp(network, net_work_path)
    ctx["net_lns_shp"] = net_lns_path
    ctx["net_lns_path"] = net_lns_path
    ctx["stage5_net_work_shp"] = net_work_path
    line_exports = _write_line_kind_exports(network, final_dir)
    if line_exports.get("trunk"):
        ctx["trunk_line_shp"] = line_exports["trunk"]
    if line_exports.get("feeder"):
        ctx["feeder_lines_shp"] = line_exports["feeder"]

    source_for_root: Optional[gpd.GeoDataFrame] = None
    if source_path and (pole_layout_selected or pole_classification_selected or regen_options["boq"]):
        source = _coerce_edited_grid_source_or_customers(_read_vector_any(source_path, epsg, "GU/source", ctx), "GU/source")
        _write_recalc_shp(source, os.path.join(final_dir, "gu.shp"))
        ctx["src_shp"] = os.path.join(final_dir, "gu.shp")
        ctx["src_shp_original"] = os.path.abspath(source_path)
        source_for_root = source
        if prepared_poles_gdf is not None:
            _seed_edited_recalc_source_roots_from_poles(ctx, prepared_poles_gdf, source_for_root, network)

    if should_generate_poles:
        ctx["edited_grid_generation_mode"] = "network_pole_generation"
        ctx = _generate_edited_grid_poles_from_network(ctx, network)
        prepared_poles = int(ctx.get("edited_grid_generated_pole_count", 0) or 0)
        generated_pole_count = prepared_poles
    else:
        poles = prepared_poles_gdf
        if poles is None:
            poles = _coerce_edited_grid_poles(_read_vector_any(poles_path, epsg, "Edited poles", ctx))
            if regen_options["supports"]:
                poles = _normalise_edited_grid_poles_for_supports(poles)
        _write_recalc_shp(poles, os.path.join(final_dir, "poles_all.shp"))
        prepared_poles = int(len(poles))

    if service_path and regen_options["boq"] and (not regen_options["service"]):
        service = _coerce_edited_grid_optional_lines(_read_vector_any(service_path, epsg, "Service cables", ctx), "Service cables")
        _write_recalc_shp(service, os.path.join(final_dir, "svc_cbl.shp"))
        ctx["svc_cbl_shp"] = os.path.join(final_dir, "svc_cbl.shp")
    if customers_path and regen_options["service"]:
        customers = _coerce_edited_grid_source_or_customers(_read_vector_any(customers_path, epsg, "Customers", ctx), "Customers")
        _write_recalc_shp(customers, os.path.join(inter_dir, "customers_pts.shp"))
        _write_recalc_shp(customers, os.path.join(final_dir, "cust_out.shp"))
        ctx["cust_shp"] = os.path.join(inter_dir, "customers_pts.shp")
        ctx["cust_shp_original"] = os.path.abspath(customers_path)
        ctx["cust_out_shp"] = os.path.join(final_dir, "cust_out.shp")

    manifest = {
        "created": timestamp,
        "epsg": epsg,
        "poles_path": os.path.abspath(poles_path) if poles_path else "",
        "network_path": os.path.abspath(network_path) if network_path else "",
        "trunk_path": os.path.abspath(trunk_path) if trunk_path else "",
        "feeder_path": os.path.abspath(feeder_path) if feeder_path else "",
        "service_path": os.path.abspath(service_path) if service_path else "",
        "customers_path": os.path.abspath(customers_path) if customers_path else "",
        "source_path": os.path.abspath(source_path) if source_path else "",
        "output_root": os.path.abspath(output_root) if output_root else "",
        "fallback_kind": fallback_kind,
        "prepared_poles": int(prepared_poles),
        "prepared_network_lines": int(len(network)),
        "generated_poles": int(bool(should_generate_poles)),
        "generated_pole_count": int(generated_pole_count),
        "regen_pole_layout": int(bool(pole_layout_selected)),
        "regen_pole_classification": int(bool(pole_classification_selected)),
        "preserve_pole_rows": int(_truthy_flag(ctx.get("edited_grid_preserve_pole_rows"))),
        "input_pole_count": int(ctx.get("edited_grid_input_pole_count", 0) or 0),
        "preserve_network_geometry": 1,
        "repair_network_endpoints": int(bool(repair_fixed_network)) if "repair_fixed_network" in locals() else 0,
        "regen_options": dict(regen_options),
    }
    ctx["edited_grid_recalc_manifest"] = os.path.join(run_dir, "edited_grid_recalc_manifest.json")
    _write_json(ctx["edited_grid_recalc_manifest"], manifest)
    _write_json(ctx["run_settings_path"], ctx)
    return ctx


def _run_edited_grid_recalc(
    base: Dict[str, Any],
    current_ctx: Dict[str, Any],
    inputs: Dict[str, Any],
    *,
    need_input_handler: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    inputs = dict(inputs or {})
    regen_options = _normalise_recalc_regen_options(inputs)
    inputs, regen_options = _prompt_recalc_public_poles_reclassification_if_needed(
        base,
        current_ctx,
        inputs,
        regen_options,
        need_input_handler,
    )
    ctx = _prepare_edited_grid_recalc_run(base, current_ctx, inputs)
    out: Dict[str, Any] = dict(ctx)
    interactive_review = bool(need_input_handler) or _truthy_flag(current_ctx.get("allow_interactive_prompts")) or _truthy_flag(base.get("allow_interactive_prompts"))
    if interactive_review:
        ctx["allow_interactive_prompts"] = True
        out["allow_interactive_prompts"] = True

    pole_classification_selected = bool(regen_options.get("pole_classification", regen_options.get("poles", False)))

    if pole_classification_selected:
        _set_recalc_stage11a_flags(
            ctx,
            regenerate_poles=True,
            regenerate_boq=False,
            refresh_supports=False,
        )
        out = _run_recalc_stage_with_user_input(
            s11a,
            ctx,
            stage_label="Stage 11A",
            need_input_handler=need_input_handler,
        )
        ctx.update(out)

    if regen_options["service"]:
        out = _run_recalc_stage_with_user_input(
            s09,
            ctx,
            stage_label="Stage 9",
            need_input_handler=need_input_handler,
        )
        out = _verify_edited_grid_service_outputs(out)
        ctx.update(out)

    if regen_options["supports"]:
        out = s08.run_stage(ctx)
        if not isinstance(out, dict):
            raise RuntimeError("Support recalculation returned an invalid response.")
        if str(out.get("status", "")).upper() != "OK":
            raise RuntimeError(str(out.get("error") or "Support recalculation failed."))
        out = _verify_edited_grid_support_outputs(out)
        ctx.update(out)
        if pole_classification_selected:
            final_dir = str(ctx.get("final_dir") or "").strip()
            epsg = int((ctx.get("parameters") or {}).get("crs_epsg", ctx.get("crs_epsg", 0) or 0) or 0)
            poles_path = os.path.join(final_dir, "poles_all.shp")
            updated_poles = s11a._load_layer(poles_path, epsg, ctx, "poles_all_after_recalc_support_refresh")  # noqa: SLF001
            assert updated_poles is not None
            updated_poles, authoritative = s11a._sync_exact_output_layers(  # noqa: SLF001
                ctx,
                final_dir=final_dir,
                poles_all=updated_poles,
            )
            ctx["stage11a_total_poles_full"] = int(len(updated_poles))
            ctx["stage11a_authoritative_poles"] = int(len(authoritative))

    if regen_options["boq"]:
        _set_recalc_stage11a_flags(
            ctx,
            regenerate_poles=False,
            regenerate_boq=True,
            refresh_supports=False,
        )
        out = _run_recalc_stage_with_user_input(
            s11a,
            ctx,
            stage_label="Stage 11A",
            need_input_handler=need_input_handler,
        )
        ctx.update(out)

    if pole_classification_selected:
        out = _verify_edited_grid_exact_outputs(ctx, require_boq=regen_options["boq"])
        ctx.update(out)

    out["edited_grid_regen_options"] = dict(regen_options)
    out["status"] = "OK"
    out.pop("need", None)
    ctx.update(out)
    ctx["status"] = "OK"
    ctx.pop("need", None)
    ctx = _package_edited_grid_recalc_outputs(ctx)
    out.update(ctx)
    if ctx.get("run_settings_path"):
        _write_json(ctx["run_settings_path"], ctx)
    return out


def _verify_edited_grid_exact_outputs(ctx: Dict[str, Any], *, require_boq: bool = True) -> Dict[str, Any]:
    """
    Guardrail for edited-grid recalculation.

    The recalc workflow must remain equivalent to the normal generated-run Stage 11A
    postprocessor:
      - ptype_base remains the base pole category.
      - ptype_fin/ptype carry the PME overlay when Final_PME == Y.
      - per-type layers are emitted from the final PME-aware type codes.
      - BOQ comes from the exact Stage 11A bill_of_quantities.csv.
    """
    out = dict(ctx or {})
    final_dir = str(out.get("final_dir") or "").strip()
    if not final_dir or not os.path.isdir(final_dir):
        raise RuntimeError("Edited-grid recalculation verification failed: final_dir is missing.")

    poles_path = os.path.join(final_dir, "poles_all.shp")
    boq_path = str(out.get("exact_bill_of_quantities_csv") or os.path.join(final_dir, "bill_of_quantities.csv")).strip()
    if not os.path.exists(poles_path):
        raise RuntimeError("Edited-grid recalculation verification failed: poles_all.shp was not written.")
    if require_boq and (not boq_path or not os.path.exists(boq_path)):
        raise RuntimeError("Edited-grid recalculation verification failed: exact bill_of_quantities.csv was not written.")

    poles = gpd.read_file(poles_path)
    public_fields = list(s11a.PUBLIC_POLE_FIELDS)
    public_schema = all(field in poles.columns for field in public_fields)
    if public_schema:
        public_non_geom = [col for col in poles.columns if col != "geometry"]
        if public_non_geom != public_fields:
            raise RuntimeError(
                "Edited-grid recalculation verification failed: public poles_all.shp has unexpected columns: "
                + ", ".join(public_non_geom)
            )

    required_cols = {"ptype", "ptype_base", "ptype_fin", "Final_PME", "keep_cls"}
    if required_cols.issubset(set(poles.columns)):
        keep = pd.to_numeric(poles["keep_cls"], errors="coerce").fillna(0).astype(int) == 1
        authoritative = poles[keep].copy()
    elif public_schema:
        exact_parts: List[gpd.GeoDataFrame] = []
        for _ptype, shp_name in PTB.POLE_FILE_NAMES.items():
            shp_path = os.path.join(final_dir, shp_name)
            if os.path.exists(shp_path):
                try:
                    exact_parts.append(gpd.read_file(shp_path))
                except Exception as exc:
                    raise RuntimeError(f"Edited-grid recalculation verification failed: could not read {shp_name}: {exc}") from exc
        if not exact_parts:
            raise RuntimeError("Edited-grid recalculation verification failed: public poles_all.shp was written, but no exact per-type layers were found.")
        authoritative = gpd.GeoDataFrame(pd.concat(exact_parts, ignore_index=True), geometry="geometry", crs=exact_parts[0].crs)
        missing_cols = sorted({"ptype", "ptype_base", "ptype_fin", "Final_PME"} - set(authoritative.columns))
        if missing_cols:
            raise RuntimeError(
                "Edited-grid recalculation verification failed: exact per-type pole layers are missing fields: "
                + ", ".join(missing_cols)
            )
    else:
        missing_cols = sorted(required_cols - set(poles.columns))
        raise RuntimeError(
            "Edited-grid recalculation verification failed: poles_all.shp is missing exact classification fields or the public pole schema: "
            + ", ".join(missing_cols)
        )

    if _truthy_flag(out.get("edited_grid_preserve_pole_rows")):
        public_id_col = "pole_id" if "pole_id" in poles.columns else "Pole ID" if "Pole ID" in poles.columns else ""
        if not public_id_col:
            raise RuntimeError("Edited-grid recalculation verification failed: preserved pole row check requires a pole ID field.")
        expected_ids = [
            str(value or "").strip()
            for value in (out.get("edited_grid_input_pole_ids") or [])
            if str(value or "").strip()
        ]
        expected_set = set(expected_ids)
        actual_ids = poles[public_id_col].astype(str).str.strip()
        actual_set = set(pid for pid in actual_ids.tolist() if pid)
        missing_ids = [pid for pid in expected_ids if pid not in actual_set]
        expected_count = int(out.get("edited_grid_input_pole_count", 0) or 0)
        if expected_count and len(poles) < expected_count:
            raise RuntimeError(
                "Edited-grid recalculation verification failed: pole reclassification output has fewer rows "
                f"than the supplied input ({len(poles)} < {expected_count})."
            )
        if missing_ids:
            raise RuntimeError(
                "Edited-grid recalculation verification failed: pole reclassification dropped supplied pole IDs: "
                + ", ".join(missing_ids[:20])
            )
        auth_id_col = "pole_id" if "pole_id" in authoritative.columns else "Pole ID" if "Pole ID" in authoritative.columns else ""
        auth_ids = set(authoritative[auth_id_col].astype(str).str.strip().tolist()) if auth_id_col else set()
        dropped_ids = [pid for pid in expected_ids if pid not in auth_ids]
        if dropped_ids:
            raise RuntimeError(
                "Edited-grid recalculation verification failed: supplied pole IDs were marked non-authoritative: "
                + ", ".join(dropped_ids[:20])
            )
        preserved_mask = actual_ids.isin(expected_set)
        out["edited_grid_preserved_pole_count"] = int(preserved_mask.sum())
    valid_final_types = set(PTB.POLE_FILE_NAMES.keys())
    invalid_type_mask = ~authoritative["ptype"].astype(str).str.lower().str.strip().isin(valid_final_types)
    if invalid_type_mask.any():
        bad = authoritative.loc[invalid_type_mask, "ptype"].astype(str).str.strip().replace("", "BLANK").value_counts().to_dict()
        raise RuntimeError(
            "Edited-grid recalculation verification failed: authoritative poles contain invalid final ptype values: "
            + ", ".join(f"{key}={value}" for key, value in sorted(bad.items()))
        )
    valid_base_types = set(PTB.POLE_REVIEWABLE_TYPES)
    invalid_base_mask = ~authoritative["ptype_base"].astype(str).str.lower().str.strip().isin(valid_base_types)
    if invalid_base_mask.any():
        bad = authoritative.loc[invalid_base_mask, "ptype_base"].astype(str).str.strip().replace("", "BLANK").value_counts().to_dict()
        raise RuntimeError(
            "Edited-grid recalculation verification failed: authoritative poles contain invalid base ptype values: "
            + ", ".join(f"{key}={value}" for key, value in sorted(bad.items()))
        )
    if "auth_type" in authoritative.columns:
        auth_type = authoritative["auth_type"].astype(str).str.lower().str.strip()
        auth_type = auth_type.where(~auth_type.isin({"", "nan", "none", "null"}), authoritative["ptype_base"].astype(str).str.lower().str.strip())
        auth_mismatch = auth_type != authoritative["ptype_base"].astype(str).str.lower().str.strip()
        if auth_mismatch.any():
            samples = authoritative.loc[auth_mismatch, ["pole_id", "ptype_base", "auth_type"]].head(10).to_dict("records")
            raise RuntimeError(
                "Edited-grid recalculation verification failed: authoritative auth_type does not match ptype_base. "
                f"samples={samples}"
            )
    pme_mask = authoritative["Final_PME"].astype(str).str.upper().str.strip() == "Y"
    pme_count = int(pme_mask.sum())
    if pme_count:
        bad_overlay = authoritative[pme_mask & ~authoritative["ptype_fin"].astype(str).str.endswith("_pme")]
        if not bad_overlay.empty:
            raise RuntimeError("Edited-grid recalculation verification failed: PME poles are not represented as type + PME overlay.")
        mismatched_ptype = authoritative[pme_mask & (authoritative["ptype"].astype(str) != authoritative["ptype_fin"].astype(str))]
        if not mismatched_ptype.empty:
            raise RuntimeError("Edited-grid recalculation verification failed: final ptype does not match ptype_fin for PME poles.")
        pme_layer = os.path.join(final_dir, "pme_poles.shp")
        if not os.path.exists(pme_layer):
            raise RuntimeError("Edited-grid recalculation verification failed: pme_poles.shp was not written for PME poles.")
        try:
            pme_public = gpd.read_file(pme_layer)
        except Exception as exc:
            raise RuntimeError(f"Edited-grid recalculation verification failed: could not read pme_poles.shp: {exc}") from exc
        if len(pme_public) != pme_count:
            raise RuntimeError(
                f"Edited-grid recalculation verification failed: pme_poles.shp has {len(pme_public)} rows, expected {pme_count}."
            )
        if all(field in pme_public.columns for field in public_fields):
            pme_non_geom = [col for col in pme_public.columns if col != "geometry"]
            if pme_non_geom != public_fields:
                raise RuntimeError(
                    "Edited-grid recalculation verification failed: public pme_poles.shp has unexpected columns: "
                    + ", ".join(pme_non_geom)
                )

    per_type_written = 0
    per_type_counts: Dict[str, int] = {}
    for ptype, shp_name in PTB.POLE_FILE_NAMES.items():
        count = int((authoritative["ptype"].astype(str) == ptype).sum())
        per_type_counts[ptype] = count
        shp_path = os.path.join(final_dir, shp_name)
        if count <= 0:
            continue
        if not os.path.exists(shp_path):
            raise RuntimeError(
                f"Edited-grid recalculation verification failed: expected {shp_name} for final pole type {ptype}."
            )
        try:
            layer = gpd.read_file(shp_path)
            layer_count = int(len(layer))
        except Exception as exc:
            raise RuntimeError(f"Edited-grid recalculation verification failed: could not read {shp_name}: {exc}") from exc
        if layer_count != count:
            raise RuntimeError(
                f"Edited-grid recalculation verification failed: {shp_name} has {layer_count} rows, expected {count}."
            )
        layer_ptype = layer["ptype"].astype(str).str.lower().str.strip() if "ptype" in layer.columns else pd.Series([""] * len(layer), index=layer.index)
        if not layer.empty and (layer_ptype != ptype).any():
            bad = layer.loc[layer_ptype != ptype, ["pole_id", "ptype"]].head(10).to_dict("records") if "pole_id" in layer.columns else []
            raise RuntimeError(
                f"Edited-grid recalculation verification failed: {shp_name} contains rows whose ptype is not {ptype}. "
                f"samples={bad}"
            )
        if "auth_type" in layer.columns and "ptype_base" in layer.columns:
            layer_auth = layer["auth_type"].astype(str).str.lower().str.strip()
            layer_base = layer["ptype_base"].astype(str).str.lower().str.strip()
            auth_bad = layer_auth != layer_base
            if auth_bad.any():
                samples = layer.loc[auth_bad, ["pole_id", "ptype_base", "auth_type"]].head(10).to_dict("records") if "pole_id" in layer.columns else []
                raise RuntimeError(
                    f"Edited-grid recalculation verification failed: {shp_name} auth_type does not match ptype_base. "
                    f"samples={samples}"
                )
        per_type_written += 1

    if require_boq:
        try:
            boq = pd.read_csv(boq_path)
        except Exception as exc:
            raise RuntimeError(f"Edited-grid recalculation verification failed: could not read exact BOQ CSV: {exc}") from exc
        if "Item" not in boq.columns:
            raise RuntimeError("Edited-grid recalculation verification failed: exact BOQ CSV is missing Item column.")
        boq_items = set(boq["Item"].astype(str).tolist())
        base_items = {"POLE_INTER", "POLE_TOFF", "POLE_SECT", "POLE_FOUR", "POLE_TERM", "POLE_TRI", "POLE_REVIEW"}
        pme_items = {"POLE_INTER_PME", "POLE_TOFF_PME", "POLE_SECT_PME", "POLE_FOUR_PME", "POLE_TERM_PME", "POLE_TRI_PME", "POLE_REVIEW_PME", "PME_POLES"}
        support_items = {"SUPPORT_CABLE_M", "SUPPORT_POINTS", "SUPPORT_REQ"}
        missing_boq_items = sorted((base_items | pme_items | support_items) - boq_items)
        if missing_boq_items:
            raise RuntimeError(
                "Edited-grid recalculation verification failed: exact BOQ CSV is missing pole/PME/support rows: "
                + ", ".join(missing_boq_items)
            )

    out["edited_grid_exact_output_verified"] = 1
    out["edited_grid_per_type_layers_written"] = int(per_type_written)
    out["edited_grid_pme_poles"] = int(pme_count)
    out["edited_grid_per_type_counts"] = per_type_counts
    return out


def _resolve_project_input_shps(ctx: Dict[str, Any]) -> Dict[str, str]:
    p = s01._project_paths(ctx)  # noqa: SLF001

    cust_dir = p["cust_in_dir"]
    src_dir = p["src_in_dir"]
    roads_dir = p["roads_in_dir"]
    hw_dir = p["highways_in_dir"]
    trunk_dir = p["trunk_in_dir"]
    no_go_dir = p.get("no_go_in_dir") or os.path.join(p["inputs_dir"], "no_go_zones")
    cust_shp = _find_single_shp(cust_dir, "project customer_points")
    src_shp = _find_single_shp(src_dir, "project power_source")

    roads_shp = ""
    if _roads_required(ctx):
        roads_shp = _find_single_shp(roads_dir, "project roads")

    hw_shp = _find_zero_or_one_shp(hw_dir, "project highways")

    trunk_shp = ""
    if int(ctx.get("user_trunk_enabled") or 0) == 1:
        trunk_shp = _find_single_shp(trunk_dir, "project trunk_line")

    no_go_shp = ""
    if int(ctx.get("use_no_go_zones") or 0) == 1:
        no_go_shp = _find_single_shp(no_go_dir, "project no_go_zones")

    return {
        "cust_shp": os.path.abspath(cust_shp),
        "src_shp": os.path.abspath(src_shp),
        "roads_shp": os.path.abspath(roads_shp) if roads_shp else "",
        "highways_shp": os.path.abspath(hw_shp) if hw_shp else "",
        "trunk_shp": os.path.abspath(trunk_shp) if trunk_shp else "",
        "no_go_shp": os.path.abspath(no_go_shp) if no_go_shp else "",
    }


def _validate_project_inputs_strict(ctx: Dict[str, Any]) -> None:
    shp = _resolve_project_input_shps(ctx)

    _assert_geom_types(shp["cust_shp"], "customer_points", ["point", "multipoint", "polygon", "multipolygon"])
    _assert_geom_types(shp["src_shp"], "power_source", ["polygon", "multipolygon", "point", "multipoint"])

    if _roads_required(ctx):
        if not shp["roads_shp"]:
            raise FileNotFoundError("Selected routing mode requires roads shapefile in inputs/roads.")
        _assert_geom_types(shp["roads_shp"], "roads", ["linestring", "multilinestring"])

    if shp["highways_shp"]:
        _assert_geom_types(shp["highways_shp"], "highways", ["linestring", "multilinestring"])

    if int(ctx.get("user_trunk_enabled") or 0) == 1:
        if not shp["trunk_shp"]:
            raise FileNotFoundError("User trunk mode is enabled, but no trunk_line shapefile was found in inputs/trunk_line.")
        dropped_invalid = _prune_invalid_geometry_rows_in_place(shp["trunk_shp"])
        if dropped_invalid > 0:
            ctx["user_trunk_invalid_rows_dropped"] = int(dropped_invalid)
        _assert_geom_types(shp["trunk_shp"], "trunk_line", ["linestring", "multilinestring"])

    if int(ctx.get("use_no_go_zones") or 0) == 1:
        if not shp.get("no_go_shp"):
            raise FileNotFoundError("No-go zones enabled, but no shapefile was found in inputs/no_go_zones.")
        _assert_geom_types(shp["no_go_shp"], "no_go_zones", ["polygon", "multipolygon"])
        ctx["exclusion_shp"] = shp["no_go_shp"]
    else:
        ctx["exclusion_shp"] = ""


    ctx["cust_shp"] = shp["cust_shp"]
    ctx["src_shp"] = shp["src_shp"]
    if shp["roads_shp"]:
        ctx["roads_shp"] = shp["roads_shp"]
    if shp["highways_shp"]:
        ctx["highways_shp"] = shp["highways_shp"]
        ctx["has_highways_input"] = 1
    else:
        ctx["has_highways_input"] = int(ctx.get("has_highways_input") or 0)

    if shp["trunk_shp"]:
        ctx["user_trunk_path"] = shp["trunk_shp"]


# -----------------------------
# Stage 4 cluster requirement
# -----------------------------

def _ensure_trunk_cluster_k(ctx: Dict[str, Any], rs_path: str, default_k: int = 4) -> None:
    """
    Stage 4 requires trunk_cluster_k in {2,3,4,5} (AUTO trunk mode).
    """
    try:
        k = int(ctx.get("trunk_cluster_k"))
    except Exception:
        k = None

    if k not in (2, 3, 4, 5):
        ctx["trunk_cluster_k"] = int(default_k)
        _write_json(rs_path, ctx)


# -----------------------------
# Cluster preview (copied from non-GUI behavior)
# -----------------------------

def _kmeans(points: List[Tuple[float, float]], k: int, seed: int = 1337, iters: int = 40) -> Tuple[List[int], List[Tuple[float, float]]]:
    """
    Minimal deterministic k-means (kmeans++ init), avoids sklearn dependency.
    Returns:
      labels: len(points) ints in [0..k-1]
      centers: k (x,y)
    """
    import random

    n = len(points)
    if n == 0:
        return [], []
    if k <= 1:
        cx = sum(p[0] for p in points) / n
        cy = sum(p[1] for p in points) / n
        return [0] * n, [(cx, cy)]
    if k >= n:
        labels = list(range(n))
        centers = [points[i] for i in range(n)]
        return labels, centers

    rng = random.Random(seed)

    centers: List[Tuple[float, float]] = [points[rng.randrange(n)]]
    d2 = [0.0] * n
    for _ in range(1, k):
        total = 0.0
        for i, (x, y) in enumerate(points):
            best = None
            for (cx, cy) in centers:
                dx = x - cx
                dy = y - cy
                dd = dx * dx + dy * dy
                best = dd if best is None else min(best, dd)
            d2[i] = float(best or 0.0)
            total += d2[i]
        if total <= 0:
            centers.append(points[rng.randrange(n)])
            continue
        r = rng.random() * total
        acc = 0.0
        pick = 0
        for i in range(n):
            acc += d2[i]
            if acc >= r:
                pick = i
                break
        centers.append(points[pick])

    labels = [0] * n

    for _ in range(iters):
        changed = False

        for i, (x, y) in enumerate(points):
            best_j = 0
            best_d = None
            for j, (cx, cy) in enumerate(centers):
                dx = x - cx
                dy = y - cy
                dd = dx * dx + dy * dy
                if best_d is None or dd < best_d:
                    best_d = dd
                    best_j = j
            if labels[i] != best_j:
                labels[i] = best_j
                changed = True

        sums = [(0.0, 0.0, 0) for _ in range(k)]
        for (x, y), lab in zip(points, labels):
            sx, sy, c = sums[lab]
            sums[lab] = (sx + x, sy + y, c + 1)

        new_centers: List[Tuple[float, float]] = []
        for j in range(k):
            sx, sy, c = sums[j]
            if c == 0:
                new_centers.append(points[(j * 997) % n])
            else:
                new_centers.append((sx / c, sy / c))

        if not changed:
            centers = new_centers
            break
        centers = new_centers

    labels = [int(l) for l in labels]
    centers = [(float(cx), float(cy)) for (cx, cy) in centers]
    return labels, centers


def _to_wgs84(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        raise ValueError("Customer layer has no CRS; cannot create Leaflet preview (needs CRS).")
    try:
        return gdf.to_crs(epsg=4326)
    except Exception as e:
        raise ValueError(f"Failed to reproject customer points to EPSG:4326 for Leaflet preview: {e}") from e


def _leaflet_html(points_wgs: List[Tuple[float, float]], labels_by_k: Dict[int, List[int]], centers_by_k_wgs: Dict[int, List[Tuple[float, float]]]) -> str:
    palette = [
        "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
        "#ffff33", "#a65628", "#f781bf", "#999999",
        "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854",
    ]

    lons = [p[0] for p in points_wgs]
    lats = [p[1] for p in points_wgs]
    minlon, maxlon = min(lons), max(lons)
    minlat, maxlat = min(lats), max(lats)

    pts_js = json.dumps(points_wgs)
    labels_js = json.dumps({str(k): v for k, v in labels_by_k.items()})
    centers_js = json.dumps({str(k): v for k, v in centers_by_k_wgs.items()})
    palette_js = json.dumps(palette)

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Cluster Preview (K=2/3/4/5)</title>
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
  const points = {pts_js};
  const labelsByK = {labels_js};
  const centersByK = {centers_js};
  const palette = {palette_js};

  const map = L.map('map', {{ preferCanvas: true }});
  const bounds = L.latLngBounds(
    L.latLng({minlat}, {minlon}),
    L.latLng({maxlat}, {maxlon})
  );
  map.fitBounds(bounds.pad(0.1));

  L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
    maxZoom: 19,
    attribution: '&copy; OpenStreetMap contributors'
  }}).addTo(map);

  function layerForK(kStr) {{
    const labs = labelsByK[kStr];
    const cents = centersByK[kStr] || [];
    const grp = L.layerGroup();

    for (let i=0; i<points.length; i++) {{
      const lon = points[i][0], lat = points[i][1];
      const lab = labs[i] || 0;
      const col = palette[lab % palette.length];
      L.circleMarker([lat, lon], {{
        radius: 4,
        weight: 1,
        color: col,
        fillColor: col,
        fillOpacity: 0.85
      }}).addTo(grp);
    }}

    for (let j=0; j<cents.length; j++) {{
      const lon = cents[j][0], lat = cents[j][1];
      L.circleMarker([lat, lon], {{
        radius: 8,
        weight: 2,
        color: "#000000",
        fillColor: "#ffffff",
        fillOpacity: 0.9
      }}).bindPopup("Centroid " + (j+1) + " (K=" + kStr + ")").addTo(grp);
    }}

    return grp;
  }}

  const overlays = {{}};
  const kList = ["2","3","4","5"];
  let defaultLayer = null;

  for (const kStr of kList) {{
    const lyr = layerForK(kStr);
    overlays["Clusters K=" + kStr] = lyr;
    if (!defaultLayer) defaultLayer = lyr;
  }}

  defaultLayer.addTo(map);
  L.control.layers(null, overlays, {{ collapsed: false }}).addTo(map);

  const legend = L.control({{position: 'bottomleft'}});
  legend.onAdd = function() {{
    const div = L.DomUtil.create('div', 'legendbox');
    div.innerHTML = "<b>Cluster Preview</b><br/>" +
      "Toggle K layers (2/3/4/5) and choose the most sensible split.<br/>" +
      "Centroids are shown as larger black/white markers.";
    return div;
  }};
  legend.addTo(map);
</script>
</body>
</html>
"""


def _write_cluster_preview_html(ctx: Dict[str, Any]) -> str:
    """
    Creates maps_dir/cluster_preview.html (same content/logic as non-GUI Stage13).
    Returns absolute path to html file.
    """
    cust_path = str(ctx.get("cust_shp") or "").strip()
    if not cust_path or not os.path.exists(cust_path):
        raise FileNotFoundError("Cluster preview: ctx['cust_shp'] not found. Stage 2 should have set a standardized customer points path.")

    gdf = gpd.read_file(cust_path)
    if gdf.empty:
        raise ValueError("Cluster preview: customer layer is empty.")

    geom_types = _geom_types_lower(gdf)
    if any(gt in ("polygon", "multipolygon") for gt in geom_types):
        gdf = gdf.copy()
        gdf["geometry"] = gdf.geometry.representative_point()

    if not all(gt in ("point", "multipoint") for gt in _geom_types_lower(gdf)):
        raise TypeError("Cluster preview: customer layer must be points (or polygons convertible to points).")

    def _as_point_xy(geom):
        if geom is None:
            return None
        gt = str(geom.geom_type).lower()
        if gt == "point":
            return (float(geom.x), float(geom.y))
        if gt == "multipoint":
            try:
                p0 = list(geom.geoms)[0]
                return (float(p0.x), float(p0.y))
            except Exception:
                return None
        return None

    pts_xy = [_as_point_xy(g) for g in gdf.geometry.tolist()]
    pts_xy = [p for p in pts_xy if p is not None]
    if len(pts_xy) < 5:
        raise ValueError("Cluster preview: need at least 5 customer points to preview K=2..5.")

    labels_by_k: Dict[int, List[int]] = {}
    centers_by_k_xy: Dict[int, List[Tuple[float, float]]] = {}

    for k in (2, 3, 4, 5):
        labs, cents = _kmeans(pts_xy, k=k, seed=1337, iters=50)
        labels_by_k[k] = labs
        centers_by_k_xy[k] = cents

    pts_gdf = gpd.GeoDataFrame(
        {"i": list(range(len(pts_xy)))},
        geometry=gpd.points_from_xy([p[0] for p in pts_xy], [p[1] for p in pts_xy]),
        crs=gdf.crs,
    )
    pts_wgs = _to_wgs84(pts_gdf)
    points_wgs = [(float(p.x), float(p.y)) for p in pts_wgs.geometry]  # lon,lat

    centers_by_k_wgs: Dict[int, List[Tuple[float, float]]] = {}
    for k, cents_xy in centers_by_k_xy.items():
        c_gdf = gpd.GeoDataFrame(
            {"j": list(range(len(cents_xy)))},
            geometry=gpd.points_from_xy([c[0] for c in cents_xy], [c[1] for c in cents_xy]),
            crs=gdf.crs,
        )
        c_wgs = _to_wgs84(c_gdf)
        centers_by_k_wgs[k] = [(float(p.x), float(p.y)) for p in c_wgs.geometry]

    maps_dir = str(ctx.get("maps_dir") or "").strip()
    if not maps_dir:
        run_dir = str(ctx.get("run_dir") or "").strip()
        if not run_dir:
            raise RuntimeError("Cluster preview: run_dir/maps_dir not set yet (Stage 1 should have created run folder).")
        maps_dir = os.path.join(run_dir, "03_maps")

    os.makedirs(maps_dir, exist_ok=True)
    html_path = os.path.join(maps_dir, "cluster_preview.html")

    html = _leaflet_html(points_wgs, labels_by_k, centers_by_k_wgs)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    ctx["cluster_preview_html"] = html_path
    return os.path.abspath(html_path)


def _html_safe_json(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _html_escape(text: Any) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _prepare_pole_review_network_layer(
    network_gdf: Optional[gpd.GeoDataFrame],
    *,
    default_is_trunk: Optional[int] = None,
) -> Optional[gpd.GeoDataFrame]:
    if network_gdf is None or network_gdf.empty:
        return None
    work = network_gdf.copy()
    try:
        geom_types = work.geom_type.astype(str).str.lower()
        work = work[geom_types.str.startswith("line") | geom_types.str.startswith("multi")].copy()
    except Exception:
        pass
    if work.empty:
        return None

    if "is_trunk" in work.columns:
        work["is_trunk"] = pd.to_numeric(work["is_trunk"], errors="coerce").fillna(0).astype(int)
        return work

    for key in ("ln_kind", "kind", "ln_type"):
        if key in work.columns:
            values = work[key].astype(str).str.strip().str.upper()
            work["is_trunk"] = values.isin({"TRUNK", "MAIN", "BACKBONE"}).astype(int)
            return work

    work["is_trunk"] = int(default_is_trunk or 0)
    return work

def _load_pole_review_network(ctx: Dict[str, Any]) -> Optional[gpd.GeoDataFrame]:
    final_dir = str(ctx.get("final_dir") or "").strip()
    inter_dir = str(ctx.get("inter_dir") or "").strip()
    candidate_specs: List[Tuple[str, Optional[int]]] = []
    for root_dir in (final_dir, inter_dir):
        if not root_dir:
            continue
        candidate_specs.extend(
            [
                (os.path.join(root_dir, "net_lns.shp"), None),
                (os.path.join(root_dir, "net_work.shp"), None),
                (os.path.join(root_dir, "trunk_line.shp"), 1),
                (os.path.join(root_dir, "feeder_lines.shp"), 0),
                (os.path.join(root_dir, "feeder_lns.shp"), 0),
            ]
        )

    cache_key: List[Tuple[str, Optional[int], float]] = []
    for candidate, default_is_trunk in candidate_specs:
        abs_candidate = os.path.abspath(candidate) if candidate else ""
        if not abs_candidate or not os.path.exists(abs_candidate):
            continue
        try:
            mtime = float(os.path.getmtime(abs_candidate))
        except Exception:
            mtime = 0.0
        cache_key.append((abs_candidate, default_is_trunk, mtime))

    cache_token = tuple(cache_key)
    cached_gdf = _POLE_REVIEW_NETWORK_CACHE.get(cache_token)
    if isinstance(cached_gdf, gpd.GeoDataFrame):
        return cached_gdf.copy()

    loaded_layers: List[gpd.GeoDataFrame] = []
    seen_paths = set()
    for candidate, default_is_trunk in candidate_specs:
        abs_candidate = os.path.abspath(candidate) if candidate else ""
        if not abs_candidate or abs_candidate in seen_paths or not os.path.exists(abs_candidate):
            continue
        seen_paths.add(abs_candidate)
        try:
            raw = gpd.read_file(abs_candidate)
        except Exception:
            continue
        prepared = _prepare_pole_review_network_layer(raw, default_is_trunk=default_is_trunk)
        if prepared is not None and not prepared.empty:
            loaded_layers.append(prepared)

    if not loaded_layers:
        return None

    network_gdf = gpd.GeoDataFrame(
        pd.concat(loaded_layers, ignore_index=True, sort=False),
        geometry="geometry",
        crs=loaded_layers[0].crs,
    )
    if network_gdf.empty:
        return None

    try:
        network_gdf["_geom_key"] = [
            geom.wkb_hex if geom is not None and not getattr(geom, "is_empty", False) else ""
            for geom in network_gdf.geometry
        ]
        network_gdf = network_gdf.drop_duplicates(subset=["_geom_key", "is_trunk"], keep="first").copy()
        network_gdf = network_gdf.drop(columns=["_geom_key"], errors="ignore")
    except Exception:
        pass

    network_gdf = network_gdf.reset_index(drop=True)
    _POLE_REVIEW_NETWORK_CACHE[cache_token] = network_gdf.copy()
    return network_gdf


def _iter_review_map_paths(geom: Any):
    if geom is None or getattr(geom, "is_empty", False):
        return
    geom_type = str(getattr(geom, "geom_type", "") or "").lower()
    if geom_type == "linestring":
        coords = []
        try:
            for x, y in list(getattr(geom, "coords", []) or []):
                coords.append([round(float(y), 6), round(float(x), 6)])
        except Exception:
            coords = []
        if len(coords) >= 2:
            yield coords
        return
    if geom_type in {"multilinestring", "geometrycollection"}:
        for part in getattr(geom, "geoms", []) or []:
            yield from _iter_review_map_paths(part)


def _iter_review_map_paths_xy(geom: Any):
    if geom is None or getattr(geom, "is_empty", False):
        return
    geom_type = str(getattr(geom, "geom_type", "") or "").lower()
    if geom_type == "linestring":
        coords = []
        try:
            for x, y in list(getattr(geom, "coords", []) or []):
                coords.append([round(float(x), 6), round(float(y), 6)])
        except Exception:
            coords = []
        if len(coords) >= 2:
            yield coords
        return
    if geom_type in {"multilinestring", "geometrycollection"}:
        for part in getattr(geom, "geoms", []) or []:
            yield from _iter_review_map_paths_xy(part)


def _pole_review_svg_html(
    *,
    request_id: str,
    poles: List[Dict[str, Any]],
    lines: List[Dict[str, Any]],
    bounds: Dict[str, float],
    review_order: List[str],
    type_labels: Dict[str, str],
    type_colors: Dict[str, str],
) -> str:
    pole_json = _html_safe_json(poles)
    line_json = _html_safe_json(lines)
    bounds_json = _html_safe_json(bounds)
    order_json = _html_safe_json(review_order)
    labels_json = _html_safe_json(type_labels)
    colors_json = _html_safe_json(type_colors)
    req_text = _html_escape(str(request_id or "").strip() or "POLE REVIEW")

    html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Pole Classification Review</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <style>
    html, body {
      height: 100%;
      margin: 0;
      background: #f8fafc;
      font-family: Arial, Helvetica, sans-serif;
    }
    .shell {
      height: 100%;
      display: grid;
      grid-template-rows: 1fr auto;
      gap: 10px;
      padding: 10px;
      box-sizing: border-box;
    }
    .mapwrap {
      position: relative;
      min-height: 420px;
      background: #f1f5f9;
      border: 1px solid #d1d5db;
      border-radius: 10px;
      overflow: hidden;
      box-shadow: inset 0 0 0 1px rgba(255,255,255,0.35);
    }
    .zoom-controls {
      position: absolute;
      left: 10px;
      top: 10px;
      z-index: 12;
      display: flex;
      gap: 6px;
      align-items: center;
      background: rgba(255, 255, 255, 0.94);
      padding: 6px;
      border-radius: 999px;
      border: 1px solid #d1d5db;
      box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    }
    .zoom-controls button {
      border: 1px solid #cbd5e1;
      background: #fff;
      color: #0f172a;
      border-radius: 999px;
      padding: 4px 10px;
      font-size: 12px;
      line-height: 1.2;
      cursor: pointer;
    }
    .zoom-controls button:hover {
      background: #eff6ff;
    }
    svg {
      width: 100%;
      height: 100%;
      display: block;
      background:
        linear-gradient(rgba(148,163,184,0.12) 1px, transparent 1px) 0 0 / 44px 44px,
        linear-gradient(90deg, rgba(148,163,184,0.12) 1px, transparent 1px) 0 0 / 44px 44px,
        linear-gradient(180deg, #f8fafc, #eef2f7);
    }
    .banner {
      position: absolute;
      top: 10px;
      right: 10px;
      z-index: 10;
      background: rgba(17, 24, 39, 0.88);
      color: #fff;
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 12px;
      line-height: 1.3;
      pointer-events: none;
      box-shadow: 0 2px 8px rgba(0,0,0,0.25);
    }
    .legendbox {
      background: rgba(255, 255, 255, 0.96);
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid #d1d5db;
      box-shadow: 0 2px 8px rgba(0,0,0,0.15);
      font-size: 12px;
      line-height: 1.25;
      color: #111827;
    }
    .legend-title {
      font-weight: 700;
      margin-bottom: 6px;
    }
    .legend-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }
    .chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 8px;
      border-radius: 999px;
      background: #eef2f7;
      color: #111827;
      border: 1px solid #d1d5db;
      white-space: nowrap;
    }
    .swatch {
      width: 12px;
      height: 12px;
      border-radius: 999px;
      display: inline-block;
      box-sizing: border-box;
      flex: 0 0 auto;
    }
    .swatch.line {
      width: 18px;
      height: 4px;
      border-radius: 2px;
    }
    .swatch.pme {
      background: #ffffff;
      border: 2px solid #111111;
      border-radius: 999px;
    }
    .legend-note {
      margin-top: 8px;
      color: #374151;
    }
    .footer-note {
      font-size: 12px;
      color: #475569;
      padding: 0 2px 2px 2px;
    }
    .pole {
      cursor: pointer;
      transition: r 120ms ease, stroke-width 120ms ease, opacity 120ms ease;
    }
    .pole.selected {
      filter: drop-shadow(0 0 7px rgba(37,99,235,0.35));
    }
    .net-line {
      vector-effect: non-scaling-stroke;
      stroke-linecap: round;
      stroke-linejoin: round;
    }
  </style>
</head>
<body>
<div class="shell">
  <div class="mapwrap">
    <div class="zoom-controls" aria-label="Map zoom controls">
      <button type="button" id="zoomOutBtn" title="Zoom out">−</button>
      <button type="button" id="zoomResetBtn" title="Reset zoom">Reset</button>
      <button type="button" id="zoomInBtn" title="Zoom in">+</button>
    </div>
    <div class="banner">__REQ_TEXT__<br/>Click a pole on the map or table to sync.</div>
    <svg id="svgMap" viewBox="0 0 1200 900" preserveAspectRatio="xMidYMid meet" aria-label="Pole review map"></svg>
  </div>
  <div class="legendbox">
    <div class="legend-title">Pole review key</div>
    <div class="legend-row">
      <span class="chip"><span class="swatch line" style="background:#1f2937"></span>Trunk line</span>
      <span class="chip"><span class="swatch line" style="background:#94a3b8"></span>Feeder line</span>
    </div>
    <div class="legend-row" id="poleLegend"></div>
    <div class="legend-row">
      <span class="chip"><span class="swatch pme"></span>PME border</span>
    </div>
    <div class="legend-note">Click a pole marker or table row to inspect the same pole in both views. Use the mouse wheel or zoom buttons to zoom.</div>
  </div>
</div>
<script id="pole-data" type="application/json">__POLES_JSON__</script>
<script id="line-data" type="application/json">__LINES_JSON__</script>
<script id="bounds-data" type="application/json">__BOUNDS_JSON__</script>
<script id="order-data" type="application/json">__ORDER_JSON__</script>
<script id="labels-data" type="application/json">__LABELS_JSON__</script>
<script id="colors-data" type="application/json">__COLORS_JSON__</script>
<script src="qrc:///qtwebchannel/qwebchannel.js"></script>
<script>
  const poles = JSON.parse(document.getElementById('pole-data').textContent || '[]');
  const lines = JSON.parse(document.getElementById('line-data').textContent || '[]');
  const bounds = JSON.parse(document.getElementById('bounds-data').textContent || '{}');
  const reviewOrder = JSON.parse(document.getElementById('order-data').textContent || '[]');
  const typeLabels = JSON.parse(document.getElementById('labels-data').textContent || '{}');
  const typeColors = JSON.parse(document.getElementById('colors-data').textContent || '{}');
  const svg = document.getElementById('svgMap');
  const zoomInBtn = document.getElementById('zoomInBtn');
  const zoomOutBtn = document.getElementById('zoomOutBtn');
  const zoomResetBtn = document.getElementById('zoomResetBtn');
  const poleLegend = document.getElementById('poleLegend');
  const NS = 'http://www.w3.org/2000/svg';
  const poleNodes = {};
  const poleData = {};
  const poleCoordKeyById = {};
  const lineNodes = [];
  let selectedPoleId = '';
  let poleBridge = null;

  const svgW = 1200;
  const svgH = 900;
  const baseViewBox = { x: 0, y: 0, width: svgW, height: svgH };
  const zoomMin = 0.05;
  const zoomStep = 0.8;
  const zoomOutStep = 1 / zoomStep;
  let currentViewBox = { x: 0, y: 0, width: svgW, height: svgH };
  const pad = 84;
  const minX = Number.isFinite(bounds.minx) ? bounds.minx : 0;
  const minY = Number.isFinite(bounds.miny) ? bounds.miny : 0;
  const maxX = Number.isFinite(bounds.maxx) ? bounds.maxx : (minX + 1);
  const maxY = Number.isFinite(bounds.maxy) ? bounds.maxy : (minY + 1);
  const spanX = Math.max(1, maxX - minX);
  const spanY = Math.max(1, maxY - minY);
  const scale = Math.min((svgW - pad * 2) / spanX, (svgH - pad * 2) / spanY);
  const drawW = spanX * scale;
  const drawH = spanY * scale;
  const left = (svgW - drawW) / 2;
  const offsetTop = (svgH - drawH) / 2;

  function esc(text) {
    return String(text ?? '').replace(/[&<>"']/g, function(ch) {
      return ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;'
      })[ch];
    });
  }

  function make(tag, attrs) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const [key, value] of Object.entries(attrs)) {
        if (value === undefined || value === null || value === '') continue;
        node.setAttribute(key, String(value));
      }
    }
    return node;
  }

  function coordKey(x, y) {
    return Number(x).toFixed(6) + ',' + Number(y).toFixed(6);
  }

  function clamp(value, minValue, maxValue) {
    return Math.min(maxValue, Math.max(minValue, value));
  }

  function applyViewBox(nextBox) {
    const minWidth = baseViewBox.width * zoomMin;
    const minHeight = baseViewBox.height * zoomMin;
    const width = clamp(Number(nextBox.width), minWidth, baseViewBox.width);
    const height = clamp(Number(nextBox.height), minHeight, baseViewBox.height);
    const x = clamp(Number(nextBox.x), 0, Math.max(0, baseViewBox.width - width));
    const y = clamp(Number(nextBox.y), 0, Math.max(0, baseViewBox.height - height));
    currentViewBox = { x, y, width, height };
    svg.setAttribute('viewBox', `${x} ${y} ${width} ${height}`);
    refreshPoleStyles();
  }

  function zoomAt(factor, clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const scaleX = currentViewBox.width / rect.width;
    const scaleY = currentViewBox.height / rect.height;
    const focusX = currentViewBox.x + (clientX - rect.left) * scaleX;
    const focusY = currentViewBox.y + (clientY - rect.top) * scaleY;
    const nextWidth = currentViewBox.width * factor;
    const nextHeight = currentViewBox.height * factor;
    const nextX = focusX - ((focusX - currentViewBox.x) / currentViewBox.width) * nextWidth;
    const nextY = focusY - ((focusY - currentViewBox.y) / currentViewBox.height) * nextHeight;
    applyViewBox({ x: nextX, y: nextY, width: nextWidth, height: nextHeight });
  }

  function zoomByFactor(factor) {
    const rect = svg.getBoundingClientRect();
    zoomAt(factor, rect.left + rect.width / 2, rect.top + rect.height / 2);
  }

  function tx(x) {
    return left + (Number(x) - minX) * scale;
  }

  function ty(y) {
    return offsetTop + (maxY - Number(y)) * scale;
  }

  function defaultRadius(data) {
    return data.is_pme ? 5.6 : 4.6;
  }

  function currentZoomFactor() {
    return Math.max(1, baseViewBox.width / Math.max(1, currentViewBox.width));
  }

  function scaledRadius(radius) {
    return Math.max(0.7, radius / currentZoomFactor());
  }

  function defaultStroke(data) {
    return data.is_pme ? '#111111' : '#6b7280';
  }

  function selectedRadius(data) {
    return defaultRadius(data) + 2.2;
  }

  function selectedStrokeWidth(data) {
    return data.is_pme ? 3.4 : 3.0;
  }

  function baseStrokeWidth(data, selected) {
    return selected ? selectedStrokeWidth(data) : (data.is_pme ? 2.0 : 1.0);
  }

  function scaledStrokeWidth(width) {
    return Math.max(0.35, width / currentZoomFactor());
  }

  function setElementVisible(node, visible) {
    if (!node) return;
    node.style.display = visible ? '' : 'none';
  }

  function setPoleSelected(poleId, selected) {
    const node = poleNodes[poleId];
    const data = poleData[poleId];
    if (!node || !data) return;
    node.classList.toggle('selected', !!selected);
    node.setAttribute('r', String(scaledRadius(selected ? selectedRadius(data) : defaultRadius(data))));
    node.setAttribute('stroke', selected ? '#2563eb' : defaultStroke(data));
    node.setAttribute('stroke-width', String(scaledStrokeWidth(baseStrokeWidth(data, !!selected))));
    node.setAttribute('opacity', selected ? '1' : '0.97');
  }

  function refreshPoleStyles() {
    Object.keys(poleNodes).forEach(function(poleId) {
      setPoleSelected(poleId, poleId === selectedPoleId);
    });
  }

  function clearSelection() {
    if (selectedPoleId) {
      setPoleSelected(selectedPoleId, false);
    }
    selectedPoleId = '';
  }

  function selectPole(poleId, opts) {
    const nextId = String(poleId || '').trim();
    const data = poleData[nextId];
    if (!nextId || !data) {
      clearSelection();
      return;
    }
    if (selectedPoleId && selectedPoleId !== nextId) {
      setPoleSelected(selectedPoleId, false);
    }
    selectedPoleId = nextId;
    setPoleSelected(nextId, true);
    if (opts && opts.pan === true) {
      // No pan/zoom controls; all points are already fitted into view.
    }
  }

  function applyPoleVisibilityFilter(visiblePoleIds) {
    const useFilter = Array.isArray(visiblePoleIds);
    const visibleSet = useFilter ? new Set(visiblePoleIds.map(function(poleId) {
      return String(poleId || '').trim();
    }).filter(Boolean)) : null;
    const visibleCoordSet = useFilter ? new Set() : null;
    if (visibleSet && visibleCoordSet) {
      visibleSet.forEach(function(poleId) {
        const key = poleCoordKeyById[poleId];
        if (key) {
          visibleCoordSet.add(key);
        }
      });
    }

    Object.keys(poleNodes).forEach(function(poleId) {
      const node = poleNodes[poleId];
      const visible = !useFilter || visibleSet.has(poleId);
      setElementVisible(node, visible);
    });

    lineNodes.forEach(function(entry) {
      const visible = !useFilter || (visibleCoordSet.has(entry.startKey) || visibleCoordSet.has(entry.endKey));
      setElementVisible(entry.node, visible);
    });
  }

  window.setFilteredPoles = function(poleIds) {
    applyPoleVisibilityFilter(Array.isArray(poleIds) ? poleIds : []);
  };

  window.clearFilteredPoles = function() {
    applyPoleVisibilityFilter(null);
  };

  function notifyPoleSelection(poleId) {
    const cleanId = String(poleId || '').trim();
    if (!cleanId) return;
    if (poleBridge && typeof poleBridge.poleClicked === 'function') {
      try {
        poleBridge.poleClicked(cleanId);
      } catch (err) {}
    }
    document.title = 'POLE_SELECT|' + encodeURIComponent(cleanId) + '|' + String(Date.now());
  }

  function resetZoom() {
    applyViewBox(baseViewBox);
  }

  window.setSelectedPole = function(poleId) {
    selectPole(poleId, { pan: true });
  };

  window.clearSelectedPole = function() {
    clearSelection();
  };

  function drawBackground() {
    svg.appendChild(make('rect', {
      x: 0, y: 0, width: svgW, height: svgH,
      fill: 'transparent'
    }));

    const gridStepX = Math.max(1, Math.round((maxX - minX) / 6));
    const gridStepY = Math.max(1, Math.round((maxY - minY) / 6));

    for (let x = minX; x <= maxX + 0.0001; x += gridStepX) {
      const px = tx(x);
      svg.appendChild(make('line', {
        x1: px, y1: offsetTop, x2: px, y2: offsetTop + drawH,
        stroke: '#dbe4ee',
        'stroke-width': 1
      }));
    }

    for (let y = minY; y <= maxY + 0.0001; y += gridStepY) {
      const py = ty(y);
      svg.appendChild(make('line', {
        x1: left, y1: py, x2: left + drawW, y2: py,
        stroke: '#dbe4ee',
        'stroke-width': 1
      }));
    }
  }

  function drawNetwork() {
    const group = make('g', { 'aria-label': 'Generated network' });
    lines.forEach(function(line) {
      const coords = Array.isArray(line.coords) ? line.coords : [];
      if (coords.length < 2) return;
      const startKey = coordKey(coords[0][0], coords[0][1]);
      const endKey = coordKey(coords[coords.length - 1][0], coords[coords.length - 1][1]);
      const poly = make('polyline', {
        points: coords.map(function(pt) {
          return tx(pt[0]) + ',' + ty(pt[1]);
        }).join(' '),
        class: 'net-line',
        fill: 'none',
        stroke: line.is_trunk ? '#1f2937' : '#94a3b8',
        'stroke-width': line.is_trunk ? 4.4 : 3.6,
        opacity: line.is_trunk ? 0.98 : 1.0
      });
      lineNodes.push({ node: poly, startKey: startKey, endKey: endKey });
      group.appendChild(poly);
    });
    svg.appendChild(group);
  }

  function drawPoles() {
    const group = make('g', { 'aria-label': 'Pole markers' });
    poles.forEach(function(pole) {
      const poleId = String(pole.pole_id || '').trim();
      if (!poleId) return;
      const x = Number(pole.x);
      const y = Number(pole.y);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      const data = {
        pole_id: poleId,
        current_type: String(pole.current_type || ''),
        current_label: String(pole.current_label || pole.current_type || ''),
        color: String(pole.color || '#cbd5e1'),
        is_pme: !!pole.is_pme,
        needs_review: !!pole.needs_review,
        pole_role: String(pole.pole_role || ''),
        support_required: String(pole.support_required || ''),
        drilling_required: String(pole.drilling_required || ''),
        qa_flag: String(pole.qa_flag || '')
      };
      poleCoordKeyById[poleId] = coordKey(x, y);
      poleData[poleId] = data;
      const node = make('circle', {
        cx: tx(x),
        cy: ty(y),
        r: defaultRadius(data),
        fill: data.color,
        stroke: defaultStroke(data),
        'stroke-width': data.is_pme ? 2.0 : 1.0,
        class: 'pole',
        'data-pole-id': poleId
      });
      node.appendChild(document.createElementNS(NS, 'title')).textContent =
        poleId + ' — ' + data.current_label + (data.is_pme ? ' (PME)' : '') + (data.needs_review ? ' — needs review' : '');
      node.addEventListener('click', function() {
        selectPole(poleId, { pan: true });
        notifyPoleSelection(poleId);
      });
      poleNodes[poleId] = node;
      group.appendChild(node);
    });
    svg.appendChild(group);
  }

  function buildLegend() {
    poleLegend.innerHTML = reviewOrder.map(function(key) {
      const label = typeLabels[key] || key;
      const color = typeColors[key] || '#cbd5e1';
      return '<span class="chip"><span class="swatch" style="background:' + color + '"></span>' + esc(label) + '</span>';
    }).join('');
  }

  buildLegend();
  resetZoom();
  drawBackground();
  drawNetwork();
  drawPoles();

  svg.addEventListener('wheel', function(event) {
    event.preventDefault();
    const factor = event.deltaY < 0 ? zoomStep : zoomOutStep;
    zoomAt(factor, event.clientX, event.clientY);
  }, { passive: false });

  if (zoomInBtn) {
    zoomInBtn.addEventListener('click', function() {
      zoomByFactor(zoomStep);
    });
  }
  if (zoomOutBtn) {
    zoomOutBtn.addEventListener('click', function() {
      zoomByFactor(zoomOutStep);
    });
  }
  if (zoomResetBtn) {
    zoomResetBtn.addEventListener('click', function() {
      resetZoom();
    });
  }

  if (typeof QWebChannel !== 'undefined' && typeof qt !== 'undefined' && qt.webChannelTransport) {
    new QWebChannel(qt.webChannelTransport, function(channel) {
      poleBridge = channel.objects.poleBridge || null;
    });
  }
</script>
</body>
</html>
"""

    return (
        html
        .replace("__REQ_TEXT__", req_text)
        .replace("__POLES_JSON__", pole_json)
        .replace("__LINES_JSON__", line_json)
        .replace("__BOUNDS_JSON__", bounds_json)
        .replace("__ORDER_JSON__", order_json)
        .replace("__LABELS_JSON__", labels_json)
        .replace("__COLORS_JSON__", colors_json)
        .replace("{{", "{")
        .replace("}}", "}")
    )


def _pole_review_map_html(
    *,
    request_id: str,
    poles: List[Dict[str, Any]],
    lines: List[Dict[str, Any]],
    bounds: Dict[str, float],
    review_order: List[str],
    type_labels: Dict[str, str],
    type_colors: Dict[str, str],
) -> str:
    pole_json = _html_safe_json(poles)
    line_json = _html_safe_json(lines)
    bounds_json = _html_safe_json(bounds)
    order_json = _html_safe_json(review_order)
    labels_json = _html_safe_json(type_labels)
    colors_json = _html_safe_json(type_colors)
    req_text = str(request_id or "").strip() or "POLE REVIEW"

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Pole Classification Review</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <style>
    html, body {{
      height: 100%;
      margin: 0;
      background: #f8fafc;
      font-family: Arial, Helvetica, sans-serif;
    }}
    #map {{
      height: 100%;
      width: 100%;
    }}
    .legendbox {{
      background: rgba(255, 255, 255, 0.96);
      padding: 10px 12px;
      border-radius: 8px;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
      font-size: 12px;
      line-height: 1.25;
      color: #111827;
      max-width: 320px;
    }}
    .legend-title {{
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .legend-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }}
    .chip {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 8px;
      border-radius: 999px;
      background: #eef2f7;
      color: #111827;
      border: 1px solid #d1d5db;
      white-space: nowrap;
    }}
    .swatch {{
      width: 12px;
      height: 12px;
      border-radius: 999px;
      display: inline-block;
      box-sizing: border-box;
      flex: 0 0 auto;
    }}
    .swatch.line {{
      width: 18px;
      height: 4px;
      border-radius: 2px;
    }}
    .swatch.pme {{
      background: #ffffff;
      border: 2px solid #111111;
      border-radius: 999px;
    }}
    .legend-note {{
      margin-top: 8px;
      color: #374151;
    }}
    .info-banner {{
      position: absolute;
      top: 10px;
      right: 10px;
      z-index: 800;
      background: rgba(17, 24, 39, 0.88);
      color: #ffffff;
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 12px;
      pointer-events: none;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    }}
  </style>
</head>
<body>
<div id="map"></div>
<div class="info-banner">{req_text}<br/>Click a pole on the map or in the table to sync.</div>
<script id="pole-data" type="application/json">{pole_json}</script>
<script id="line-data" type="application/json">{line_json}</script>
<script id="bounds-data" type="application/json">{bounds_json}</script>
<script id="order-data" type="application/json">{order_json}</script>
<script id="labels-data" type="application/json">{labels_json}</script>
<script id="colors-data" type="application/json">{colors_json}</script>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="qrc:///qtwebchannel/qwebchannel.js"></script>
<script>
  const poles = JSON.parse(document.getElementById('pole-data').textContent || '[]');
  const lines = JSON.parse(document.getElementById('line-data').textContent || '[]');
  const bounds = JSON.parse(document.getElementById('bounds-data').textContent || '{{}}');
  const reviewOrder = JSON.parse(document.getElementById('order-data').textContent || '[]');
  const typeLabels = JSON.parse(document.getElementById('labels-data').textContent || '{{}}');
  const typeColors = JSON.parse(document.getElementById('colors-data').textContent || '{{}}');

  const map = L.map('map', {{ preferCanvas: true }});
  const markerById = {{}};
  const dataById = {{}};
  let selectedPoleId = '';
  let poleBridge = null;

  function escapeHtml(text) {{
    return String(text ?? '').replace(/[&<>"']/g, function(ch) {{
      return ({{
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;'
      }})[ch];
    }});
  }}

  function defaultStyle(data) {{
    const fill = data.color || '#cbd5e1';
    const border = data.is_pme ? '#111111' : '#64748b';
    return {{
      radius: data.is_pme ? 6.5 : 6.0,
      weight: data.is_pme ? 2.5 : 1.25,
      color: border,
      fillColor: fill,
      fillOpacity: 0.95
    }};
  }}

  function selectedStyle(data) {{
    return {{
      radius: data.is_pme ? 10.0 : 9.0,
      weight: 4.0,
      color: '#111111',
      fillColor: data.color || '#cbd5e1',
      fillOpacity: 1.0
    }};
  }}

  function popupHtml(data) {{
    const parts = [];
    parts.push('<b>' + escapeHtml(data.pole_id) + '</b>');
    parts.push('Type: ' + escapeHtml(data.current_label || data.current_type || ''));
    if (data.pole_role) parts.push('Role: ' + escapeHtml(data.pole_role));
    parts.push('PME: ' + (data.is_pme ? 'Yes' : 'No'));
    if (data.needs_review) parts.push('Needs review: Yes');
    if (data.qa_flag) parts.push('QA: ' + escapeHtml(data.qa_flag));
    if (data.support_required) parts.push('Support: ' + escapeHtml(data.support_required));
    if (data.drilling_required) parts.push('Drill: ' + escapeHtml(data.drilling_required));
    return parts.join('<br/>');
  }}

  function applyMarkerStyle(poleId, selected) {{
    const marker = markerById[poleId];
    const data = dataById[poleId];
    if (!marker || !data) return;
    marker.setStyle(selected ? selectedStyle(data) : defaultStyle(data));
    if (selected) {{
      try {{
        marker.bringToFront();
      }} catch (err) {{}}
    }}
  }}

  function clearSelection() {{
    if (selectedPoleId && markerById[selectedPoleId]) {{
      applyMarkerStyle(selectedPoleId, false);
      try {{ markerById[selectedPoleId].closePopup(); }} catch (err) {{}}
    }}
    selectedPoleId = '';
  }}

  function selectPole(poleId, opts) {{
    const nextId = String(poleId || '').trim();
    const data = dataById[nextId];
    if (!nextId || !data) {{
      clearSelection();
      return;
    }}
    if (selectedPoleId && selectedPoleId !== nextId) {{
      applyMarkerStyle(selectedPoleId, false);
      try {{ markerById[selectedPoleId].closePopup(); }} catch (err) {{}}
    }}
    selectedPoleId = nextId;
    applyMarkerStyle(nextId, true);
    const marker = markerById[nextId];
    if (marker) {{
      try {{
        marker.openPopup();
      }} catch (err) {{}}
      const pan = !(opts && opts.pan === false);
      if (pan) {{
        try {{
          map.panTo(marker.getLatLng(), {{ animate: true, duration: 0.25 }});
        }} catch (err) {{}}
      }}
    }}
  }}

  window.setSelectedPole = function(poleId) {{
    selectPole(poleId, {{ pan: true }});
  }};

  window.clearSelectedPole = function() {{
    clearSelection();
  }};

  function drawNetwork() {{
    const trunkLayer = L.layerGroup();
    const feederLayer = L.layerGroup();
    lines.forEach(function(line) {{
      const coords = Array.isArray(line.coords) ? line.coords : [];
      if (coords.length < 2) return;
      const isTrunk = !!line.is_trunk;
      const poly = L.polyline(coords, {{
        color: isTrunk ? '#1f2937' : '#94a3b8',
        weight: isTrunk ? 3.4 : 2.2,
        opacity: 0.95,
        lineCap: 'round',
        lineJoin: 'round'
      }});
      poly.addTo(isTrunk ? trunkLayer : feederLayer);
    }});
    trunkLayer.addTo(map);
    feederLayer.addTo(map);
  }}

  function drawPoles() {{
    poles.forEach(function(pole) {{
      const lat = Number(pole.lat);
      const lon = Number(pole.lon);
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
      const marker = L.circleMarker([lat, lon], defaultStyle(pole));
      marker.bindPopup(popupHtml(pole), {{ closeButton: true, autoPan: false }});
      marker.on('click', function() {{
        selectPole(pole.pole_id, {{ pan: true }});
        if (poleBridge && typeof poleBridge.poleClicked === 'function') {{
          try {{
            poleBridge.poleClicked(String(pole.pole_id || ''));
          }} catch (err) {{}}
        }}
      }});
      markerById[String(pole.pole_id || '')] = marker;
      dataById[String(pole.pole_id || '')] = pole;
      marker.addTo(map);
    }});
  }}

  function addLegend() {{
    const legend = L.control({{ position: 'bottomleft' }});
    legend.onAdd = function() {{
      const div = L.DomUtil.create('div', 'legendbox');
      const poleChips = reviewOrder.map(function(key) {{
        const label = typeLabels[key] || key;
        const color = typeColors[key] || '#cbd5e1';
        return '<span class="chip"><span class="swatch" style="background:' + color + '"></span>' + escapeHtml(label) + '</span>';
      }}).join('');
      div.innerHTML =
        '<div class="legend-title">Pole review key</div>' +
        '<div class="legend-row">' +
          '<span class="chip"><span class="swatch line" style="background:#1f2937"></span>Trunk line</span>' +
          '<span class="chip"><span class="swatch line" style="background:#94a3b8"></span>Feeder line</span>' +
        '</div>' +
        '<div class="legend-row">' + poleChips + '</div>' +
        '<div class="legend-row">' +
          '<span class="chip"><span class="swatch pme"></span>PME border</span>' +
        '</div>' +
        '<div class="legend-note">Click a pole marker or table row to inspect the same pole in both views. Use the mouse wheel or zoom buttons to zoom.</div>';
      return div;
    }};
    legend.addTo(map);
  }}

  function fitMap() {{
    if (Number.isFinite(bounds.minlat) && Number.isFinite(bounds.minlon) &&
        Number.isFinite(bounds.maxlat) && Number.isFinite(bounds.maxlon)) {{
      const latLngBounds = L.latLngBounds(
        L.latLng(bounds.minlat, bounds.minlon),
        L.latLng(bounds.maxlat, bounds.maxlon)
      );
      map.fitBounds(latLngBounds.pad(0.15));
    }} else {{
      map.setView([0, 0], 2);
    }}
  }}

  drawNetwork();
  drawPoles();
  addLegend();
  fitMap();

  if (typeof QWebChannel !== 'undefined' && typeof qt !== 'undefined' && qt.webChannelTransport) {{
    new QWebChannel(qt.webChannelTransport, function(channel) {{
      poleBridge = channel.objects.poleBridge || null;
    }});
  }}
</script>
</body>
</html>
"""


def _write_pole_review_map_html(
    ctx: Dict[str, Any],
    poles: List[Dict[str, Any]],
    *,
    request_id: str,
    type_labels: Optional[Dict[str, str]] = None,
    type_colors: Optional[Dict[str, str]] = None,
) -> str:
    poles = [dict(row) for row in (poles or []) if isinstance(row, dict)]
    if not poles:
        raise ValueError("Pole review map requires at least one pole row.")

    maps_dir = str(ctx.get("maps_dir") or "").strip()
    if not maps_dir:
        run_dir = str(ctx.get("run_dir") or "").strip()
        if not run_dir:
            raise RuntimeError("Pole review map: run_dir/maps_dir not set yet.")
        maps_dir = os.path.join(run_dir, "03_maps")
    os.makedirs(maps_dir, exist_ok=True)

    network_gdf = _load_pole_review_network(ctx)

    pole_records: List[Dict[str, Any]] = []
    x_vals: List[float] = []
    y_vals: List[float] = []
    for row in poles:
        pole_id = str(row.get("pole_id", "") or "").strip()
        if not pole_id:
            continue
        x = float(row.get("x", 0.0) or 0.0)
        y = float(row.get("y", 0.0) or 0.0)
        current_type = PTB.normalize_reviewable_pole_type(row.get("current_type", ""))
        if not current_type:
            current_type = "review"
        pole_records.append(
            {
                "pole_id": pole_id,
                "pole_role": str(row.get("pole_role", "") or "").strip(),
                "current_type": current_type,
                "current_label": str((type_labels or PTB.POLE_REVIEW_LABELS).get(current_type, current_type.title())),
                "color": str((type_colors or PTB.POLE_REVIEW_COLORS).get(current_type, "#cbd5e1")),
                "is_pme": bool(_safe_int(row.get("is_pme"), 0) == 1),
                "needs_review": bool(_safe_int(row.get("needs_review"), 0) == 1),
                "support_required": str(row.get("support_required", "") or "").strip(),
                "drilling_required": str(row.get("drilling_required", "") or "").strip(),
                "qa_flag": str(row.get("qa_flag", "") or "").strip(),
                "x": round(x, 6),
                "y": round(y, 6),
            }
        )
        x_vals.append(x)
        y_vals.append(y)

    line_records: List[Dict[str, Any]] = []
    if network_gdf is not None and not network_gdf.empty:
        net_work = network_gdf.copy()
        try:
            geom_types = net_work.geom_type.astype(str).str.lower()
            net_work = net_work[geom_types.str.startswith("line") | geom_types.str.startswith("multi")].copy()
        except Exception:
            pass
        if not net_work.empty:
            for _, row in net_work.iterrows():
                geom = row.geometry
                if geom is None or getattr(geom, "is_empty", False):
                    continue
                coords_parts = list(_iter_review_map_paths_xy(geom))
                if not coords_parts:
                    continue
                is_trunk = False
                raw_is_trunk = row.get("is_trunk", None)
                try:
                    if raw_is_trunk not in (None, ""):
                        is_trunk = int(float(raw_is_trunk)) == 1
                except Exception:
                    is_trunk = False
                if not is_trunk:
                    for key in ("ln_kind", "kind", "ln_type"):
                        val = str(row.get(key, "") or "").strip().upper()
                        if val:
                            is_trunk = val == "TRUNK"
                            if is_trunk:
                                break
                for coords in coords_parts:
                    if len(coords) < 2:
                        continue
                    line_records.append(
                        {
                            "is_trunk": bool(is_trunk),
                            "coords": coords,
                        }
                    )
                    for x, y in coords:
                        x_vals.append(float(x))
                        y_vals.append(float(y))

    if not pole_records and not line_records:
        raise ValueError("Pole review map: no map geometry could be prepared.")

    if x_vals and y_vals:
        bounds = {
            "minx": float(min(x_vals)),
            "miny": float(min(y_vals)),
            "maxx": float(max(x_vals)),
            "maxy": float(max(y_vals)),
        }
    else:
        bounds = {"minx": 0.0, "miny": 0.0, "maxx": 0.0, "maxy": 0.0}

    req = re.sub(r"[^A-Za-z0-9_-]+", "_", str(request_id or "").strip() or "POLEREVIEW")
    html_path = os.path.join(maps_dir, f"pole_review_map_{req}.html")
    html = _pole_review_svg_html(
        request_id=req,
        poles=pole_records,
        lines=line_records,
        bounds=bounds,
        review_order=list(PTB.POLE_REVIEWABLE_TYPES),
        type_labels=dict(type_labels or PTB.POLE_REVIEW_LABELS),
        type_colors=dict(type_colors or PTB.POLE_REVIEW_COLORS),
    )
    with open(html_path, "w", encoding="utf-8") as handle:
        handle.write(html)
    return os.path.abspath(html_path)


# -----------------------------
# NEED_USER_INPUT utilities
# -----------------------------

def _parse_utm_or_epsg(raw: str) -> int:
    s = (raw or "").strip().upper().replace(" ", "")
    if not s:
        raise ValueError("Blank input")

    m = re.fullmatch(r"(EPSG:)?(\d+)", s)
    if m and len(m.group(2)) >= 5:
        epsg = int(m.group(2))
        if not s01._is_utm_epsg(epsg):  # noqa: SLF001
            raise ValueError(f"EPSG:{epsg} is not a UTM EPSG (expected 32601-32660 or 32701-32760).")
        return epsg

    epsg = s01._utm_code_to_epsg(s)  # noqa: SLF001
    return int(epsg)


def _need_payload(need: Dict[str, Any]) -> Dict[str, Any]:
    payload = need.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    for k in ("suggested_prefix", "suggested_start", "detected", "remote_candidates", "html_path", "html_url"):
        if k in need and k not in payload:
            payload[k] = need.get(k)
    return payload


def _call_run_stage(runner, ctx: Dict[str, Any]) -> Dict[str, Any]:
    params = ctx.get("parameters")
    if not isinstance(params, dict):
        params = {}
    try:
        return runner.run_stage(ctx)
    except TypeError as e:
        msg = str(e)
        if "positional argument" in msg or "required positional argument" in msg:
            return runner.run_stage(ctx, params)
        raise


def _normalize_out(stage_out: Any, label: str) -> Dict[str, Any]:
    out_norm = stage_out
    if isinstance(out_norm, tuple):
        if len(out_norm) >= 1 and isinstance(out_norm[0], dict):
            out_norm = out_norm[0]
        else:
            raise TypeError(f"{label} returned tuple not starting with dict: {out_norm}")
    if not isinstance(out_norm, dict):
        raise TypeError(f"{label} returned non-dict output: {type(out_norm)}")
    return out_norm


def _verify_outputs_exist(ctx: Dict[str, Any], rel_paths: List[str]) -> None:
    run_dir = ctx.get("run_dir", "")
    missing = []
    for rp in rel_paths:
        p = os.path.join(run_dir, rp) if not os.path.isabs(rp) else rp
        if not os.path.exists(p):
            if _missing_output_is_allowed(ctx, rp):
                continue
            missing.append(rp)
    if missing:
        raise RuntimeError(f"Missing expected outputs: {missing}")


def _missing_output_is_allowed(ctx: Dict[str, Any], rel_path: str) -> bool:
    stem = os.path.splitext(os.path.basename(rel_path))[0].strip().lower()
    if stem != "pme_poles":
        return False

    for key in ("stage11a_pme_total", "stage7_pme_total"):
        raw = ctx.get(key, None)
        if raw in (None, ""):
            continue
        try:
            return int(float(raw)) == 0
        except Exception:
            continue
    return False


# -----------------------------
# Local HTTP server (kept; used for serving cluster preview if needed)
# -----------------------------

class _MapsHTTPServer:
    def __init__(self, directory: str, host: str = "127.0.0.1", port: int = 0) -> None:
        self.directory = os.path.abspath(directory)
        self.host = host
        self.port = port
        self._httpd = None
        self._thread = None

    def start(self) -> str:
        import http.server
        import socketserver

        handler_cls = http.server.SimpleHTTPRequestHandler

        def handler_factory(*args, **kwargs):
            return handler_cls(*args, directory=self.directory, **kwargs)

        class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self._httpd = ThreadingHTTPServer((self.host, self.port), handler_factory)
        self.port = int(self._httpd.server_address[1])

        def _serve():
            try:
                self._httpd.serve_forever(poll_interval=0.2)
            except Exception:
                pass

        self._thread = threading.Thread(target=_serve, daemon=True)
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        try:
            if self._httpd:
                self._httpd.shutdown()
        except Exception:
            pass
        try:
            if self._httpd:
                self._httpd.server_close()
        except Exception:
            pass

# -----------------------------
# GUI
# -----------------------------

if _QT_AVAILABLE:

    class _SimpleTextInputDialog(QDialog):
        def __init__(self, title: str, label: str, placeholder: str = "", parent=None):
            super().__init__(parent)
            self.setWindowTitle(title)
            self._value = ""

            lay = QVBoxLayout(self)
            lab = QLabel(label)
            lab.setWordWrap(True)
            lay.addWidget(lab)
            self.edit = QLineEdit()
            self.edit.setPlaceholderText(placeholder)
            lay.addWidget(self.edit)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def value(self) -> str:
            return self._value

        def accept(self) -> None:
            self._value = self.edit.text().strip()
            super().accept()

    class _InvalidCustomerGeometryDialog(QDialog):
        def __init__(self, *, path: str, records: List[Dict[str, Any]], valid_count: int, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Invalid Customer Geometry")
            self.resize(980, 440)
            self._records = list(records or [])
            self._actions: Dict[int, Dict[str, Any]] = {}

            lay = QVBoxLayout(self)
            lab = QLabel(
                "Some customer rows have missing or unsupported geometry. "
                "Choose whether to ignore each invalid row, or assign it a point coordinate in the layer CRS."
                f"\n\nFile: {path}\nValid customer geometries: {int(valid_count)}   Invalid rows: {len(self._records)}"
            )
            lab.setWordWrap(True)
            lay.addWidget(lab)

            bulk_row = QWidget()
            bulk_lay = QHBoxLayout(bulk_row)
            bulk_lay.setContentsMargins(0, 0, 0, 0)
            self.btn_assign_all_points = QPushButton("Assign all as point")
            self.btn_assign_all_points.clicked.connect(self._assign_all_as_point)
            bulk_lay.addWidget(self.btn_assign_all_points)
            bulk_lay.addStretch(1)
            lay.addWidget(bulk_row)

            attr_cols: List[str] = []
            for rec in self._records:
                attrs = rec.get("attrs") if isinstance(rec.get("attrs"), dict) else {}
                for key in attrs.keys():
                    if key not in attr_cols:
                        attr_cols.append(str(key))
                    if len(attr_cols) >= 4:
                        break
                if len(attr_cols) >= 4:
                    break

            headers = ["Row", "Reason", "Geometry", "Action", "X", "Y"] + attr_cols
            self.table = QTableWidget(len(self._records), len(headers))
            self.table.setHorizontalHeaderLabels(headers)
            self.table.setSelectionBehavior(QTableWidget.SelectRows)
            self.table.setSelectionMode(QTableWidget.SingleSelection)

            self._action_widgets: Dict[int, QComboBox] = {}
            self._x_items: Dict[int, QTableWidgetItem] = {}
            self._y_items: Dict[int, QTableWidgetItem] = {}

            for row_idx, rec in enumerate(self._records):
                row_pos = int(rec.get("row_pos", row_idx))
                values = [
                    str(row_pos + 1),
                    str(rec.get("reason", "")),
                    str(rec.get("geom_type", "")),
                ]
                for col_idx, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row_idx, col_idx, item)

                combo = QComboBox()
                combo.addItem("Ignore row", "IGNORE")
                combo.addItem("Assign as point", "ASSIGN_POINT")
                self.table.setCellWidget(row_idx, 3, combo)
                self._action_widgets[row_idx] = combo

                x_item = QTableWidgetItem("")
                y_item = QTableWidgetItem("")
                self.table.setItem(row_idx, 4, x_item)
                self.table.setItem(row_idx, 5, y_item)
                self._x_items[row_idx] = x_item
                self._y_items[row_idx] = y_item

                attrs = rec.get("attrs") if isinstance(rec.get("attrs"), dict) else {}
                for offset, attr_name in enumerate(attr_cols):
                    item = QTableWidgetItem(str(attrs.get(attr_name, "")))
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row_idx, 6 + offset, item)

            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            if len(headers) > 1:
                self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
            lay.addWidget(self.table)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.button(QDialogButtonBox.Ok).setText("Apply and continue")
            btns.button(QDialogButtonBox.Cancel).setText("Stop run")
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def actions(self) -> Dict[int, Dict[str, Any]]:
            return dict(self._actions)

        def _set_combo_action(self, row_idx: int, action: str) -> None:
            combo = self._action_widgets.get(row_idx)
            if combo is None:
                return
            idx = combo.findData(str(action).strip().upper())
            if idx >= 0:
                combo.setCurrentIndex(idx)

        def _assign_all_as_point(self) -> None:
            autofilled = 0
            missing = 0
            for row_idx, rec in enumerate(self._records):
                self._set_combo_action(row_idx, "ASSIGN_POINT")
                x_item = self._x_items.get(row_idx)
                y_item = self._y_items.get(row_idx)
                if x_item is None or y_item is None:
                    missing += 1
                    continue
                if x_item.text().strip() and y_item.text().strip():
                    continue
                inferred = _infer_point_xy_from_attrs(rec.get("attrs") if isinstance(rec.get("attrs"), dict) else {})
                if inferred is None:
                    missing += 1
                    continue
                x_item.setText(f"{float(inferred[0]):.6f}")
                y_item.setText(f"{float(inferred[1]):.6f}")
                autofilled += 1
            if missing > 0:
                QMessageBox.information(
                    self,
                    "Assign all as point",
                    f"All invalid rows are set to assign as point.\n\n"
                    f"Auto-filled coordinates for {autofilled} row(s). "
                    f"Enter X/Y manually for the remaining {missing} row(s).",
                )
            else:
                QMessageBox.information(
                    self,
                    "Assign all as point",
                    f"All invalid rows are set to assign as point. Auto-filled coordinates for {autofilled} row(s).",
                )

        def accept(self) -> None:
            actions: Dict[int, Dict[str, Any]] = {}
            for row_idx, rec in enumerate(self._records):
                row_pos = int(rec.get("row_pos", row_idx))
                combo = self._action_widgets.get(row_idx)
                action = str(combo.currentData() if combo is not None else "IGNORE").strip().upper()
                if action == "ASSIGN_POINT":
                    x_raw = self._x_items[row_idx].text().strip() if row_idx in self._x_items else ""
                    y_raw = self._y_items[row_idx].text().strip() if row_idx in self._y_items else ""
                    try:
                        x = float(x_raw)
                        y = float(y_raw)
                    except Exception:
                        QMessageBox.warning(self, "Invalid coordinate", f"Row {row_pos + 1}: enter numeric X and Y coordinates.")
                        return
                    if not (math.isfinite(x) and math.isfinite(y)):
                        QMessageBox.warning(self, "Invalid coordinate", f"Row {row_pos + 1}: enter finite X and Y coordinates.")
                        return
                    actions[row_pos] = {"action": "ASSIGN_POINT", "x": float(x), "y": float(y)}
                else:
                    actions[row_pos] = {"action": "IGNORE"}
            self._actions = actions
            super().accept()

    class _CustomerValueConfigDialog(QDialog):
        def __init__(
            self,
            *,
            customers: gpd.GeoDataFrame,
            profiles: List[Dict[str, Any]],
            current_config: Dict[str, Any],
            title: str = "Customer Prioritisation Configuration",
            intro_text: str = (
                "Choose the customer type field that should influence the run.\n"
                "The program will extract each unique value from that field, then let you assign a priority band.\n"
                "Higher-priority customers are protected first when the network must choose between alternatives."
            ),
            accept_text: str = "Use this setup",
            cancel_text: str = "Cancel",
            equal_priority_text: str = "",
            require_mapping_on_accept: bool = False,
            parent=None,
        ):
            super().__init__(parent)
            self.setWindowTitle(title)
            self.resize(1120, 820)
            self._customers = customers.copy() if customers is not None else gpd.GeoDataFrame()
            self._profiles = [p for p in (profiles or []) if isinstance(p, dict)]
            self._current_config = dict(current_config or {})
            self._result_payload: Dict[str, Any] = {}
            self._require_mapping_on_accept = bool(require_mapping_on_accept)

            lay = QVBoxLayout(self)
            intro = QLabel(intro_text)
            intro.setWordWrap(True)
            lay.addWidget(intro)

            control_box = QGroupBox("Classification source")
            control_form = QFormLayout(control_box)

            self.field_combo = QComboBox()
            self.field_combo.addItem("Treat all customers equally", "")
            for name in CV.available_customer_fields(self._customers):
                self.field_combo.addItem(str(name), str(name))
            control_form.addRow("Unit type field:", self.field_combo)

            self.profile_combo = QComboBox()
            self.profile_combo.addItem("No saved profile", "")
            for profile in self._profiles:
                pname = str(profile.get("profile_name", "") or "").strip()
                if pname:
                    self.profile_combo.addItem(pname, pname)
            self.btn_load_profile = QPushButton("Load profile")
            self.btn_load_profile.clicked.connect(self._load_selected_profile)
            prof_row = QWidget()
            prof_lay = QHBoxLayout(prof_row)
            prof_lay.setContentsMargins(0, 0, 0, 0)
            prof_lay.addWidget(self.profile_combo)
            prof_lay.addWidget(self.btn_load_profile)
            control_form.addRow("Saved profiles:", prof_row)

            self.summary_label = QLabel("")
            self.summary_label.setWordWrap(True)
            self.summary_label.setStyleSheet("color: #444;")
            control_form.addRow("", self.summary_label)
            lay.addWidget(control_box)

            preview_box = QGroupBox("Customer attribute preview")
            preview_lay = QVBoxLayout(preview_box)
            self.preview_table = QTableWidget()
            self.preview_table.setEditTriggers(QTableWidget.NoEditTriggers)
            self.preview_table.setSelectionBehavior(QTableWidget.SelectRows)
            self.preview_table.setSelectionMode(QTableWidget.SingleSelection)
            self._populate_preview()
            preview_lay.addWidget(self.preview_table)
            lay.addWidget(preview_box, stretch=1)

            rank_box = QGroupBox("Type-to-priority mapping")
            rank_lay = QVBoxLayout(rank_box)
            self.rank_table = QTableWidget()
            self.rank_table.setColumnCount(3)
            self.rank_table.setHorizontalHeaderLabels(["Customer Type", "Priority Band", "Weight"])
            self.rank_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
            self.rank_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
            self.rank_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
            rank_lay.addWidget(self.rank_table)

            self.save_profile_chk = QCheckBox("Save this ranking as a reusable profile")
            self.profile_name_edit = QLineEdit()
            self.profile_name_edit.setPlaceholderText("e.g. Rural Institutions Priority")
            self.profile_name_edit.setEnabled(False)
            self.save_profile_chk.toggled.connect(self.profile_name_edit.setEnabled)
            rank_lay.addWidget(self.save_profile_chk)
            rank_lay.addWidget(self.profile_name_edit)
            lay.addWidget(rank_box, stretch=1)

            btns = QDialogButtonBox()
            self.btn_accept = btns.addButton(accept_text, QDialogButtonBox.ButtonRole.AcceptRole)
            self.btn_cancel = btns.addButton(cancel_text, QDialogButtonBox.ButtonRole.RejectRole)
            self.btn_accept.clicked.connect(self.accept)
            self.btn_cancel.clicked.connect(self.reject)
            self.btn_equal_priority = None
            if str(equal_priority_text or "").strip():
                self.btn_equal_priority = btns.addButton(
                    equal_priority_text,
                    QDialogButtonBox.ButtonRole.ActionRole,
                )
                self.btn_equal_priority.clicked.connect(self._accept_equal_priority)
            lay.addWidget(btns)

            self.field_combo.currentIndexChanged.connect(self._rebuild_rankings)
            self._apply_current_config()
            self._rebuild_rankings()

        def _populate_preview(self) -> None:
            cols = CV.available_customer_fields(self._customers)[:8]
            sample = self._customers.head(12) if self._customers is not None else gpd.GeoDataFrame()
            self.preview_table.setColumnCount(len(cols))
            self.preview_table.setHorizontalHeaderLabels(cols)
            self.preview_table.setRowCount(len(sample))
            for r, (_, row) in enumerate(sample.iterrows()):
                for c, name in enumerate(cols):
                    self.preview_table.setItem(r, c, QTableWidgetItem(str(row.get(name, "") or "")))
            if len(cols) > 0:
                self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        def _apply_current_config(self) -> None:
            field_name = str(self._current_config.get("field_name", "") or "").strip()
            if field_name:
                idx = self.field_combo.findData(field_name)
                if idx >= 0:
                    self.field_combo.setCurrentIndex(idx)
            profile_name = str(self._current_config.get("profile_name", "") or "").strip()
            if profile_name:
                idx = self.profile_combo.findData(profile_name)
                if idx >= 0:
                    self.profile_combo.setCurrentIndex(idx)

        def _selected_field(self) -> str:
            return str(self.field_combo.currentData() or "").strip()

        def _load_selected_profile(self) -> None:
            profile_name = str(self.profile_combo.currentData() or "").strip()
            if not profile_name:
                return
            profile = next((p for p in self._profiles if str(p.get("profile_name", "") or "").strip() == profile_name), None)
            if not isinstance(profile, dict):
                return
            field_name = str(profile.get("field_name", "") or "").strip()
            if field_name:
                idx = self.field_combo.findData(field_name)
                if idx >= 0:
                    self.field_combo.setCurrentIndex(idx)
            self._current_config["value_map"] = dict((profile.get("mapping") or {}))
            self._current_config["profile_name"] = profile_name
            self._rebuild_rankings()

        def _rebuild_rankings(self) -> None:
            field_name = self._selected_field()
            unique_values = CV.field_unique_values(self._customers, field_name) if field_name else []
            existing_map = self._current_config.get("value_map")
            existing_map = existing_map if isinstance(existing_map, dict) else {}

            self.rank_table.setRowCount(len(unique_values))
            for row_idx, raw_value in enumerate(unique_values):
                norm_value = CV.normalize_key(raw_value)
                self.rank_table.setItem(row_idx, 0, QTableWidgetItem(raw_value))
                combo = QComboBox()
                for band in CV.PRIORITY_BANDS:
                    combo.addItem(band, band)
                mapped = existing_map.get(norm_value) if isinstance(existing_map, dict) else None
                band = CV.normalize_band((mapped or {}).get("band")) if isinstance(mapped, dict) else CV.DEFAULT_BAND
                combo.setCurrentText(band)
                combo.currentIndexChanged.connect(self._refresh_weight_column)
                self.rank_table.setCellWidget(row_idx, 1, combo)
                self.rank_table.setItem(row_idx, 2, QTableWidgetItem(f"{CV.band_weight(band):.2f}"))

            if not field_name:
                self.summary_label.setText("No type field selected. The run will continue with equal customer priority.")
            else:
                note = ""
                if len(unique_values) > 50:
                    note = " Warning: this field has many distinct values and may not be a true customer-type field."
                self.summary_label.setText(
                    f"Field `{field_name}` produced {len(unique_values)} unique customer types.{note}"
                )
            self._refresh_weight_column()

        def _refresh_weight_column(self) -> None:
            for row_idx in range(self.rank_table.rowCount()):
                widget = self.rank_table.cellWidget(row_idx, 1)
                if isinstance(widget, QComboBox):
                    band = CV.normalize_band(widget.currentData() or widget.currentText())
                    item = self.rank_table.item(row_idx, 2)
                    if item is None:
                        item = QTableWidgetItem("")
                        self.rank_table.setItem(row_idx, 2, item)
                    item.setText(f"{CV.band_weight(band):.2f}")

        def result_payload(self) -> Dict[str, Any]:
            return dict(self._result_payload)

        def _accept_equal_priority(self) -> None:
            self._result_payload = {
                "field_name": "",
                "value_map": {},
                "profile_name": "",
                "save_profile": False,
                "save_profile_name": "",
                "mode": "equal_priority",
                "skip_equal_priority": True,
            }
            super().accept()

        def accept(self) -> None:
            field_name = self._selected_field()
            value_map: Dict[str, Dict[str, Any]] = {}
            if field_name:
                for row_idx in range(self.rank_table.rowCount()):
                    raw_item = self.rank_table.item(row_idx, 0)
                    raw_value = str(raw_item.text() if raw_item is not None else "").strip()
                    if not raw_value:
                        continue
                    band_widget = self.rank_table.cellWidget(row_idx, 1)
                    band = CV.normalize_band(band_widget.currentData() if isinstance(band_widget, QComboBox) else CV.DEFAULT_BAND)
                    value_map[CV.normalize_key(raw_value)] = {
                        "raw": raw_value,
                        "band": band,
                        "weight": float(CV.band_weight(band)),
                    }
            if self._require_mapping_on_accept and (not field_name or not value_map):
                QMessageBox.warning(
                    self,
                    "Choose prioritisation or skip",
                    "Choose a customer type field and assign priorities, or use the equal-priority button to continue without prioritisation.",
                )
                return
            save_profile = bool(self.save_profile_chk.isChecked())
            profile_name = self.profile_name_edit.text().strip()
            if save_profile and not profile_name:
                QMessageBox.warning(self, "Profile name required", "Enter a profile name or untick profile saving.")
                return
            self._result_payload = {
                "field_name": field_name,
                "value_map": value_map,
                "profile_name": str(self.profile_combo.currentData() or self._current_config.get("profile_name", "") or "").strip(),
                "save_profile": save_profile,
                "save_profile_name": profile_name,
                "mode": "mapped_type" if field_name and value_map else "equal_priority",
            }
            super().accept()

    class _RemotePolicyDialog(QDialog):
        def __init__(self, remote_candidates: List[Dict[str, Any]], parent=None):
            super().__init__(parent)
            self.setWindowTitle("Remote customer policy")

            lay = QVBoxLayout(self)
            lab = QLabel(
                f"Remote customers detected: {len(remote_candidates)}\n\n"
                "Choose how to handle them:"
            )
            lab.setWordWrap(True)
            lay.addWidget(lab)

            grp = QGroupBox("Policy")
            gl = QVBoxLayout(grp)
            self.rb_ex = QRadioButton("Exclude all remotes (recommended default)")
            self.rb_in = QRadioButton("Include all remotes (extend feeders to all)")
            self.rb_custom = QRadioButton("Custom: choose which remotes to include")
            self.rb_ex.setChecked(True)
            gl.addWidget(self.rb_ex)
            gl.addWidget(self.rb_in)
            gl.addWidget(self.rb_custom)
            lay.addWidget(grp)

            lab2 = QLabel("If Custom, enter customer IDs to INCLUDE (comma/space separated):")
            lab2.setWordWrap(True)
            lay.addWidget(lab2)

            self.edit = QLineEdit()
            self.edit.setPlaceholderText("e.g. C00001,C00005,C00022")
            self.edit.setEnabled(False)
            lay.addWidget(self.edit)

            def _toggle():
                self.edit.setEnabled(self.rb_custom.isChecked())

            self.rb_ex.toggled.connect(_toggle)
            self.rb_in.toggled.connect(_toggle)
            self.rb_custom.toggled.connect(_toggle)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def result(self) -> Tuple[str, str]:
            if self.rb_in.isChecked():
                return ("INCLUDE_ALL", "")
            if self.rb_custom.isChecked():
                return ("CUSTOM", self.edit.text().strip())
            return ("EXCLUDE_ALL", "")

    class _ClusterChooseDialog(QDialog):
        """
        Popup with embedded Leaflet (cluster_preview.html) + required K selection.
        """
        def __init__(self, html_url: str, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Choose trunk clusters (AUTO trunk mode)")
            self.resize(980, 720)
            self._k = 4

            lay = QVBoxLayout(self)

            top = QLabel(
                "Review the cluster preview map below.\n"
                "Toggle K layers (2/3/4/5) and choose the number of trunk clusters you want.\n"
                "This choice is REQUIRED before Stage 4 can run."
            )
            top.setWordWrap(True)
            lay.addWidget(top)

            if _QT_WEB_AVAILABLE:
                self.web = QWebEngineView()
                self.web.load(QUrl(str(html_url)))
                lay.addWidget(self.web, stretch=1)
            else:
                self.web = None
                warn = QLabel(
                    "Embedded web view unavailable (QtWebEngine not installed).\n"
                    "Click “Open in browser”, then come back and choose K."
                )
                warn.setStyleSheet("color:#a33;")
                warn.setWordWrap(True)
                lay.addWidget(warn)

            row = QHBoxLayout()

            self.rb2 = QRadioButton("K = 2")
            self.rb3 = QRadioButton("K = 3")
            self.rb4 = QRadioButton("K = 4")
            self.rb5 = QRadioButton("K = 5")
            self.rb4.setChecked(True)

            row.addWidget(self.rb2)
            row.addWidget(self.rb3)
            row.addWidget(self.rb4)
            row.addWidget(self.rb5)
            row.addStretch(1)

            self.btn_browser = QPushButton("Open in browser")
            self.btn_browser.clicked.connect(lambda: self._open_browser(html_url))
            row.addWidget(self.btn_browser)

            lay.addLayout(row)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.button(QDialogButtonBox.Ok).setText("Use selected K")
            btns.button(QDialogButtonBox.Cancel).setText("Cancel run")
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def _open_browser(self, url: str) -> None:
            try:
                import webbrowser
                webbrowser.open(str(url))
            except Exception:
                pass

        def chosen_k(self) -> int:
            if self.rb2.isChecked():
                return 2
            if self.rb3.isChecked():
                return 3
            if self.rb5.isChecked():
                return 5
            return 4
  
    class _FloatingComponentsDialog(QDialog):
        """
        Popup with embedded Leaflet + a table to choose CONNECT/DELETE/LEAVE
        per floating component.

        NEW:
        - checkbox per row
        - Select All checkbox
        - batch action buttons
        - selected rows highlight together on the map
        - clicking a row still highlights that specific component
        """

        def __init__(self, html_url: str, components: List[Dict[str, Any]], parent=None):
            super().__init__(parent)
            self.setWindowTitle("Floating feeder components: decide what to do")
            self.resize(1220, 820)

            self._components = components if isinstance(components, list) else []
            self._updating_checks = False

            lay = QVBoxLayout(self)

            top = QLabel(
                "These feeder pole groups are NOT connected to the main network.\n\n"
                "How this works:\n"
                "• Tick checkboxes to select one or more groups\n"
                "• Selected groups will be highlighted together on the map\n"
                "• Click a table row to zoom/highlight that one group\n"
                "• Use the batch buttons to set CONNECT / DELETE / LEAVE for all selected rows\n\n"
                "Actions:\n"
                "• CONNECT = add poles/lines to connect it to the nearest main pole\n"
                "• DELETE = remove it from outputs\n"
                "• LEAVE = keep it floating (not connected)\n"
            )
            top.setWordWrap(True)
            lay.addWidget(top)

            if _QT_WEB_AVAILABLE and html_url:
                self.web = QWebEngineView()
                self.web.load(QUrl(str(html_url)))
                lay.addWidget(self.web, stretch=1)
            else:
                self.web = None
                warn = QLabel(
                    "Embedded web view unavailable (QtWebEngine not installed).\n"
                    "Click “Open in browser” to view the map."
                )
                warn.setStyleSheet("color:#a33;")
                warn.setWordWrap(True)
                lay.addWidget(warn)

            # -------------------------------------------------
            # top control row
            # -------------------------------------------------
            ctrl = QHBoxLayout()

            self.chk_select_all = QCheckBox("Select all")
            self.chk_select_all.toggled.connect(self._toggle_select_all)
            ctrl.addWidget(self.chk_select_all)

            self.btn_connect_sel = QPushButton("Set selected → CONNECT")
            self.btn_connect_sel.clicked.connect(lambda: self._apply_batch_action("CONNECT"))
            ctrl.addWidget(self.btn_connect_sel)

            self.btn_delete_sel = QPushButton("Set selected → DELETE")
            self.btn_delete_sel.clicked.connect(lambda: self._apply_batch_action("DELETE"))
            ctrl.addWidget(self.btn_delete_sel)

            self.btn_leave_sel = QPushButton("Set selected → LEAVE")
            self.btn_leave_sel.clicked.connect(lambda: self._apply_batch_action("LEAVE"))
            ctrl.addWidget(self.btn_leave_sel)

            ctrl.addStretch(1)

            self.btn_browser = QPushButton("Open in browser")
            self.btn_browser.clicked.connect(lambda: self._open_browser(html_url))
            ctrl.addWidget(self.btn_browser)

            lay.addLayout(ctrl)

            # -------------------------------------------------
            # table
            # -------------------------------------------------
            self.table = QTableWidget()
            self.table.setColumnCount(7)
            self.table.setHorizontalHeaderLabels([
                "Select",
                "ID",
                "Poles",
                "Houses Served",
                "Add Poles",
                "Pole IDs (preview)",
                "Action",
            ])
            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            self.table.setRowCount(len(self._components))
            self.table.setSelectionBehavior(QTableWidget.SelectRows)
            self.table.setSelectionMode(QTableWidget.SingleSelection)

            for r, c in enumerate(self._components):
                comp_id = str(c.get("comp_id", f"FC{r+1:02d}"))
                pole_ids = c.get("pole_ids") or []
                n_cust = int(c.get("n_cust", 0) or 0)
                add_poles = int(c.get("add_poles", 0) or 0)
                if not isinstance(pole_ids, list):
                    pole_ids = []
                n_poles = int(c.get("n_poles", 0) or len(pole_ids))

                pole_preview = ", ".join([str(x) for x in pole_ids[:6]])
                if len(pole_ids) > 6:
                    pole_preview += " …"

                # checkbox widget
                chk = QCheckBox()
                chk.toggled.connect(self._on_any_checkbox_toggled)

                chk_wrap = QWidget()
                chk_lay = QHBoxLayout(chk_wrap)
                chk_lay.setContentsMargins(0, 0, 0, 0)
                chk_lay.setAlignment(Qt.AlignCenter)
                chk_lay.addWidget(chk)

                self.table.setCellWidget(r, 0, chk_wrap)
                self.table.setItem(r, 1, QTableWidgetItem(comp_id))
                self.table.setItem(r, 2, QTableWidgetItem(str(n_poles)))
                self.table.setItem(r, 3, QTableWidgetItem(str(n_cust)))
                self.table.setItem(r, 4, QTableWidgetItem(str(add_poles)))
                self.table.setItem(r, 5, QTableWidgetItem(pole_preview))

                cb = QComboBox()
                cb.addItems(["LEAVE", "CONNECT", "DELETE"])
                cb.setCurrentText("CONNECT")
                self.table.setCellWidget(r, 6, cb)

            # Make select/action columns narrower
            try:
                self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
                self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeToContents)
            except Exception:
                pass

            lay.addWidget(self.table)

            # row-click highlight
            self.table.currentCellChanged.connect(self._on_row_changed)
            self.table.cellClicked.connect(self._on_cell_clicked)

            if self.web is not None:
                try:
                    self.web.loadFinished.connect(lambda ok: self._after_web_loaded(ok))
                except Exception:
                    pass

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.button(QDialogButtonBox.Ok).setText("Apply choices")
            btns.button(QDialogButtonBox.Cancel).setText("Cancel run")
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

            if self._components:
                self.table.setCurrentCell(0, 1)

        def _after_web_loaded(self, ok: bool) -> None:
            if not ok:
                return
            try:
                if self._components:
                    self._highlight_row(0)
                    self._highlight_selected_on_map()
            except Exception:
                pass

        def _open_browser(self, url: str) -> None:
            try:
                import webbrowser
                webbrowser.open(str(url))
            except Exception:
                pass

        def _comp_key_for_row(self, row: int) -> str:
            if row < 0 or row >= len(self._components):
                return ""
            return str(self._components[row].get("comp_key", "") or "").strip()

        def _row_checkbox(self, row: int) -> Optional[QCheckBox]:
            w = self.table.cellWidget(row, 0)
            if w is None:
                return None
            try:
                return w.findChild(QCheckBox)
            except Exception:
                return None

        def _selected_rows(self) -> List[int]:
            out = []
            for r in range(len(self._components)):
                chk = self._row_checkbox(r)
                if chk is not None and chk.isChecked():
                    out.append(r)
            return out

        def _selected_comp_keys(self) -> List[str]:
            out = []
            for r in self._selected_rows():
                ck = self._comp_key_for_row(r)
                if ck:
                    out.append(ck)
            return out

        def _highlight_row(self, row: int) -> None:
            if self.web is None:
                return
            comp_key = self._comp_key_for_row(row)
            if not comp_key:
                return
            try:
                js = f"window.__highlightComp && window.__highlightComp({json.dumps(comp_key)});"
                self.web.page().runJavaScript(js)
            except Exception:
                pass

        def _highlight_selected_on_map(self) -> None:
            if self.web is None:
                return
            comp_keys = self._selected_comp_keys()
            try:
                js = (
                    "window.__highlightMultipleComps && "
                    f"window.__highlightMultipleComps({json.dumps(comp_keys)});"
                )
                self.web.page().runJavaScript(js)
            except Exception:
                pass

        def _sync_select_all_state(self) -> None:
            if self._updating_checks:
                return
            self._updating_checks = True
            try:
                total = len(self._components)
                sel = len(self._selected_rows())
                self.chk_select_all.blockSignals(True)
                self.chk_select_all.setChecked(total > 0 and sel == total)
                self.chk_select_all.blockSignals(False)
            finally:
                self._updating_checks = False

        def _toggle_select_all(self, checked: bool) -> None:
            if self._updating_checks:
                return
            self._updating_checks = True
            try:
                for r in range(len(self._components)):
                    chk = self._row_checkbox(r)
                    if chk is not None:
                        chk.blockSignals(True)
                        chk.setChecked(bool(checked))
                        chk.blockSignals(False)
            finally:
                self._updating_checks = False

            self._highlight_selected_on_map()

        def _on_any_checkbox_toggled(self, _checked: bool) -> None:
            self._sync_select_all_state()
            self._highlight_selected_on_map()

        def _apply_batch_action(self, action: str) -> None:
            action = str(action or "").strip().upper()
            if action not in ("CONNECT", "DELETE", "LEAVE"):
                return

            rows = self._selected_rows()
            for r in rows:
                w = self.table.cellWidget(r, 6)
                try:
                    if isinstance(w, QComboBox):
                        w.setCurrentText(action)
                except Exception:
                    pass

        def _on_row_changed(self, currentRow: int, currentCol: int, prevRow: int, prevCol: int) -> None:
            self._highlight_row(currentRow)

        def _on_cell_clicked(self, row: int, col: int) -> None:
            self._highlight_row(row)

        def actions(self) -> Dict[str, str]:
            # Return {comp_key: CONNECT/DELETE/LEAVE}
            out: Dict[str, str] = {}
            for r, c in enumerate(self._components):
                comp_key = str(c.get("comp_key", "")).strip()
                if not comp_key:
                    continue

                w = self.table.cellWidget(r, 6)
                act = "LEAVE"
                try:
                    if isinstance(w, QComboBox):
                        act = str(w.currentText() or "LEAVE").strip().upper()
                except Exception:
                    act = "LEAVE"

                if act not in ("CONNECT", "DELETE", "LEAVE"):
                    act = "LEAVE"

                out[comp_key] = act
            return out

    class _TrunkMutationApprovalDialog(QDialog):
        def __init__(
            self,
            *,
            html_url: str,
            message: str,
            request_id: str,
            add_count: int,
            remove_count: int,
            add_sample: List[str],
            remove_sample: List[str],
            parent=None,
        ):
            super().__init__(parent)
            self.setWindowTitle("Approve Trunk Changes")
            self.resize(1120, 820)

            lay = QVBoxLayout(self)

            top = QLabel(
                "Review the proposed trunk changes below before approving.\n"
                "The preview highlights exactly which segments are being removed or added."
            )
            top.setWordWrap(True)
            lay.addWidget(top)

            if _QT_WEB_AVAILABLE and html_url:
                self.web = QWebEngineView()
                self.web.load(QUrl(str(html_url)))
                lay.addWidget(self.web, stretch=1)
            else:
                self.web = None
                warn = QLabel(
                    "Embedded preview is unavailable.\n"
                    "Use the button below to open the preview in your browser."
                )
                warn.setStyleSheet("color:#a33;")
                warn.setWordWrap(True)
                lay.addWidget(warn)

            meta_lines = [
                message or "Trunk mutation approval is required.",
                "",
                f"Request ID: {request_id or '(missing)'}",
                f"Add to trunk (gap closure): {int(add_count)}",
                f"Remove from trunk (loop/topology): {int(remove_count)}",
            ]
            if add_sample:
                meta_lines.append("")
                meta_lines.append("Add sample:")
                meta_lines.extend([f"  - {str(x)}" for x in add_sample[:10]])
            if remove_sample:
                meta_lines.append("")
                meta_lines.append("Remove sample:")
                meta_lines.extend([f"  - {str(x)}" for x in remove_sample[:10]])

            summary = QLabel("\n".join(meta_lines))
            summary.setWordWrap(True)
            lay.addWidget(summary)

            row = QHBoxLayout()
            row.addStretch(1)
            self.btn_browser = QPushButton("Open Preview In Browser")
            self.btn_browser.clicked.connect(lambda: self._open_browser(html_url))
            row.addWidget(self.btn_browser)
            lay.addLayout(row)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.button(QDialogButtonBox.Ok).setText("Approve changes")
            btns.button(QDialogButtonBox.Cancel).setText("Decline and stop run")
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def _open_browser(self, url: str) -> None:
            try:
                if not url:
                    return
                import webbrowser
                webbrowser.open(str(url))
            except Exception:
                pass

    class _TrunkMaterialReviewDialog(QDialog):
        def __init__(
            self,
            *,
            html_url: str,
            message: str,
            payload: Dict[str, Any],
            parent=None,
        ):
            super().__init__(parent)
            self.setWindowTitle("Trunk Material Limit Review")
            self.resize(1120, 820)

            lay = QVBoxLayout(self)

            top = QLabel(
                "The trunk by itself exceeds one or more material limits.\n"
                "This review happens before feeders are generated, so you can decide whether to trim the trunk, "
                "change limits, or continue as a report-only run."
            )
            top.setWordWrap(True)
            lay.addWidget(top)

            if _QT_WEB_AVAILABLE and html_url:
                self.web = QWebEngineView()
                self.web.load(QUrl(str(html_url)))
                lay.addWidget(self.web, stretch=1)
            else:
                self.web = None
                warn = QLabel(
                    "Embedded map preview is unavailable.\n"
                    "Use Open Preview In Browser to view green retained sections and red cut sections."
                )
                warn.setStyleSheet("color:#a33;")
                warn.setWordWrap(True)
                lay.addWidget(warn)

            items = payload.get("items") if isinstance(payload, dict) else {}
            if not isinstance(items, dict):
                items = {}
            lines = [message or "Trunk material review required.", ""]
            for metric, row in sorted(items.items()):
                if not isinstance(row, dict):
                    continue
                used = float(row.get("used", 0.0) or 0.0)
                limit = row.get("limit")
                over = float(row.get("over", 0.0) or 0.0)
                if over <= 0:
                    continue
                limit_s = "unlimited" if limit is None else f"{float(limit):.1f}"
                lines.append(f"{metric}: used {used:.1f}, limit {limit_s}, over by {over:.1f}")

            trim = payload.get("auto_trim_stats") if isinstance(payload, dict) else {}
            if isinstance(trim, dict) and trim:
                lines.extend([
                    "",
                    "Auto-trim preview:",
                    f"  poles: {trim.get('poles_before', '?')} -> {trim.get('poles_after', '?')}",
                    f"  trunk sections: {trim.get('edges_before', '?')} -> {trim.get('edges_after', '?')}",
                    f"  retained trunk cable: {float(trim.get('trunk_cable_after_m', 0.0) or 0.0):.1f} m",
                ])

            summary = QLabel("\n".join(lines))
            summary.setWordWrap(True)
            lay.addWidget(summary)

            choice_box = QGroupBox("Choose how to proceed")
            choice_lay = QVBoxLayout(choice_box)
            self.rb_trim = QRadioButton("Auto-trim trunk to fit available stock, then generate feeders from the retained trunk only")
            self.rb_report = QRadioButton("Continue as report-only for material limits in this run")
            self.rb_stop = QRadioButton("Stop now so I can adjust material limits or edit the trunk manually")
            self.rb_trim.setChecked(True)
            choice_lay.addWidget(self.rb_trim)
            choice_lay.addWidget(self.rb_report)
            choice_lay.addWidget(self.rb_stop)
            lay.addWidget(choice_box)

            row = QHBoxLayout()
            row.addStretch(1)
            self.btn_browser = QPushButton("Open Preview In Browser")
            self.btn_browser.clicked.connect(lambda: self._open_browser(html_url))
            row.addWidget(self.btn_browser)
            lay.addLayout(row)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.button(QDialogButtonBox.Ok).setText("Apply decision")
            btns.button(QDialogButtonBox.Cancel).setText("Stop run")
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def action(self) -> str:
            if self.rb_report.isChecked():
                return "CONTINUE_REPORT_ONLY"
            if self.rb_stop.isChecked():
                return "STOP_AND_ADJUST"
            return "AUTO_TRIM"

        def _open_browser(self, url: str) -> None:
            try:
                if not url:
                    return
                import webbrowser
                webbrowser.open(str(url))
            except Exception:
                pass

    class _TrunkDeadendDecisionDialog(QDialog):
        def __init__(
            self,
            *,
            html_url: str,
            message: str,
            candidates: List[Dict[str, Any]],
            parent=None,
        ):
            super().__init__(parent)
            self.setWindowTitle("Unused Trunk Dead-End Review")
            self.resize(1220, 860)
            self._candidates = candidates if isinstance(candidates, list) else []

            lay = QVBoxLayout(self)

            top = QLabel(
                "These are terminal trunk segments with no customers attached anywhere on the segment.\n"
                "For each one, choose whether to keep it, delete it and keep the current feeder, or try reusing the trunk first."
            )
            top.setWordWrap(True)
            lay.addWidget(top)

            if _QT_WEB_AVAILABLE and html_url:
                self.web = QWebEngineView()
                self.web.load(QUrl(str(html_url)))
                lay.addWidget(self.web, stretch=1)
            else:
                self.web = None
                warn = QLabel(
                    "Embedded preview is unavailable.\n"
                    "Use Open Preview In Browser to inspect the highlighted dead-end trunk segments."
                )
                warn.setStyleSheet("color:#a33;")
                warn.setWordWrap(True)
                lay.addWidget(warn)

            summary = QLabel(message or "Review the proposed trunk dead-end strategies below.")
            summary.setWordWrap(True)
            lay.addWidget(summary)

            self.table = QTableWidget(len(self._candidates), 10)
            self.table.setHorizontalHeaderLabels(
                [
                    "Candidate",
                    "Terminal Pole",
                    "Cut Node",
                    "Poles",
                    "Trunk Saved (m)",
                    "Feeder Saved (m)",
                    "Supports",
                    "PME",
                    "Customers Lost",
                    "Decision",
                ]
            )
            self.table.verticalHeader().setVisible(False)
            self.table.setSelectionBehavior(QTableWidget.SelectRows)
            self.table.setSelectionMode(QTableWidget.SingleSelection)
            self.table.setEditTriggers(QTableWidget.NoEditTriggers)
            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            self.table.horizontalHeader().setStretchLastSection(True)

            for row_i, row in enumerate(self._candidates):
                values = [
                    str(row.get("candidate_id", "") or "").strip(),
                    str(row.get("terminal_pole_id", "") or "").strip(),
                    str(row.get("cut_node_id", "") or "").strip(),
                    str(int(row.get("pole_count", 0) or 0)),
                    f"{float(row.get('trunk_cable_saved_m', 0.0) or 0.0):.1f}",
                    f"{float(row.get('feeder_cable_saved_m', 0.0) or 0.0):.1f}",
                    str(int(row.get("support_saved", 0) or 0)),
                    str(int(row.get("pme_saved", 0) or 0)),
                    str(int(row.get("served_customers_lost", 0) or 0)),
                ]
                for col_i, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row_i, col_i, item)
                combo = QComboBox()
                combo.addItem("Delete dead-end, keep feeder", "DELETE_AND_KEEP_FEEDER")
                combo.addItem("Try reuse trunk", "TRY_REDRAW_USING_TRUNK")
                combo.addItem("Keep current", "KEEP_CURRENT")
                combo.setCurrentIndex(0)
                self.table.setCellWidget(row_i, 9, combo)

            lay.addWidget(self.table)

            row = QHBoxLayout()
            row.addStretch(1)
            self.btn_browser = QPushButton("Open Preview In Browser")
            self.btn_browser.clicked.connect(lambda: self._open_browser(html_url))
            row.addWidget(self.btn_browser)
            lay.addLayout(row)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.button(QDialogButtonBox.Ok).setText("Apply decisions")
            btns.button(QDialogButtonBox.Cancel).setText("Cancel run")
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def actions(self) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for row_i, row in enumerate(self._candidates):
                candidate_id = str(row.get("candidate_id", "") or "").strip()
                if not candidate_id:
                    continue
                action = "KEEP_CURRENT"
                widget = self.table.cellWidget(row_i, 9)
                try:
                    if isinstance(widget, QComboBox):
                        action = str(widget.currentData() or "KEEP_CURRENT").strip().upper()
                except Exception:
                    action = "KEEP_CURRENT"
                if action not in {"KEEP_CURRENT", "DELETE_AND_KEEP_FEEDER", "TRY_REDRAW_USING_TRUNK"}:
                    action = "KEEP_CURRENT"
                out[candidate_id] = action
            return out

        def _open_browser(self, url: str) -> None:
            try:
                if not url:
                    return
                import webbrowser
                webbrowser.open(str(url))
            except Exception:
                pass

    class _TrunkDeadendRedrawReviewDialog(QDialog):
        def __init__(
            self,
            *,
            html_url: str,
            message: str,
            candidates: List[Dict[str, Any]],
            proposals: List[Dict[str, Any]],
            candidate_results: List[Dict[str, Any]],
            parent=None,
        ):
            super().__init__(parent)
            self.setWindowTitle("Trunk Reuse Redraw Review")
            self.resize(1260, 880)
            self._candidates = candidates if isinstance(candidates, list) else []
            self._proposal_by_candidate = {
                str(row.get("candidate_id", "") or "").strip(): dict(row)
                for row in (proposals or [])
                if isinstance(row, dict) and str(row.get("candidate_id", "") or "").strip()
            }
            self._result_by_candidate = {
                str(row.get("candidate_id", "") or "").strip(): dict(row)
                for row in (candidate_results or [])
                if isinstance(row, dict) and str(row.get("candidate_id", "") or "").strip()
            }

            lay = QVBoxLayout(self)

            top = QLabel(
                "These redraws keep the dead-end trunk in place and move the feeder takeoff so the trunk becomes useful.\n"
                "Review each proposed route before committing it."
            )
            top.setWordWrap(True)
            lay.addWidget(top)

            if _QT_WEB_AVAILABLE and html_url:
                self.web = QWebEngineView()
                self.web.load(QUrl(str(html_url)))
                lay.addWidget(self.web, stretch=1)
            else:
                self.web = None
                warn = QLabel(
                    "Embedded preview is unavailable.\n"
                    "Use Open Preview In Browser to inspect the proposed redraw routes."
                )
                warn.setStyleSheet("color:#a33;")
                warn.setWordWrap(True)
                lay.addWidget(warn)

            summary = QLabel(message or "Review the proposed trunk reuse redraws below.")
            summary.setWordWrap(True)
            lay.addWidget(summary)

            self.table = QTableWidget(len(self._candidates), 9)
            self.table.setHorizontalHeaderLabels(
                [
                    "Candidate",
                    "Status",
                    "Anchor Pole",
                    "Feeder Root",
                    "Served Customers",
                    "Trunk Used (m)",
                    "Feeder Δ (m)",
                    "New Poles",
                    "Decision",
                ]
            )
            self.table.verticalHeader().setVisible(False)
            self.table.setSelectionBehavior(QTableWidget.SelectRows)
            self.table.setSelectionMode(QTableWidget.SingleSelection)
            self.table.setEditTriggers(QTableWidget.NoEditTriggers)
            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            self.table.horizontalHeader().setStretchLastSection(True)

            for row_i, row in enumerate(self._candidates):
                candidate_id = str(row.get("candidate_id", "") or "").strip()
                proposal = self._proposal_by_candidate.get(candidate_id, {})
                result = self._result_by_candidate.get(candidate_id, {})
                status = str(result.get("status", "") or "").strip().upper()
                reason = str(result.get("reason", "") or "").strip().replace("_", " ")
                status_label = "Valid redraw proposal" if proposal else f"No feasible redraw ({reason or 'not available'})"
                values = [
                    candidate_id,
                    status_label,
                    str(proposal.get("anchor_pole_id", row.get("terminal_pole_id", "")) or "").strip(),
                    str(proposal.get("feeder_root_id", "") or "").strip(),
                    str(int(proposal.get("served_customer_count", 0) or 0)),
                    f"{float(proposal.get('trunk_used_m', 0.0) or 0.0):.1f}",
                    f"{float(proposal.get('feeder_delta_m', 0.0) or 0.0):.1f}",
                    str(int(proposal.get("new_poles_added", 0) or 0)),
                ]
                for col_i, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row_i, col_i, item)

                combo = QComboBox()
                if proposal:
                    combo.addItem("Apply redraw", "APPLY_REDRAW")
                    combo.addItem("Delete instead", "DELETE_INSTEAD")
                    combo.addItem("Revert to current", "REVERT_TO_CURRENT")
                    combo.setCurrentIndex(0)
                else:
                    combo.addItem("Revert to current", "REVERT_TO_CURRENT")
                    combo.addItem("Delete instead", "DELETE_INSTEAD")
                    combo.setCurrentIndex(0)
                self.table.setCellWidget(row_i, 8, combo)

            lay.addWidget(self.table)

            row = QHBoxLayout()
            row.addStretch(1)
            self.btn_browser = QPushButton("Open Preview In Browser")
            self.btn_browser.clicked.connect(lambda: self._open_browser(html_url))
            row.addWidget(self.btn_browser)
            lay.addLayout(row)

            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.button(QDialogButtonBox.Ok).setText("Apply review")
            btns.button(QDialogButtonBox.Cancel).setText("Cancel run")
            btns.accepted.connect(self.accept)
            btns.rejected.connect(self.reject)
            lay.addWidget(btns)

        def actions(self) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for row_i, row in enumerate(self._candidates):
                candidate_id = str(row.get("candidate_id", "") or "").strip()
                if not candidate_id:
                    continue
                action = "REVERT_TO_CURRENT"
                widget = self.table.cellWidget(row_i, 8)
                try:
                    if isinstance(widget, QComboBox):
                        action = str(widget.currentData() or "REVERT_TO_CURRENT").strip().upper()
                except Exception:
                    action = "REVERT_TO_CURRENT"
                if action not in {"APPLY_REDRAW", "DELETE_INSTEAD", "REVERT_TO_CURRENT"}:
                    action = "REVERT_TO_CURRENT"
                out[candidate_id] = action
            return out

        def _open_browser(self, url: str) -> None:
            try:
                if not url:
                    return
                import webbrowser
                webbrowser.open(str(url))
            except Exception:
                pass

    def _pole_type_chip_widget(
        ptype: str,
        *,
        pme: bool = False,
        suffix: str = "",
    ) -> QWidget:
        text = PTB.POLE_REVIEW_LABELS.get(str(ptype or "").strip(), str(ptype or "").strip().title())
        if suffix:
            text = f"{text}{suffix}"
        color = PTB.POLE_REVIEW_COLORS.get(str(ptype or "").strip(), "#d9d9d9")
        border = "#111111" if pme else "#6b7280"
        border_w = "2px" if pme else "1px"

        host = QWidget()
        lay = QHBoxLayout(host)
        lay.setContentsMargins(2, 1, 2, 1)
        lay.setSpacing(0)

        chip = QLabel(text)
        host._chip_label = chip  # type: ignore[attr-defined]
        host._chip_color = color  # type: ignore[attr-defined]
        host._chip_border = border  # type: ignore[attr-defined]
        host._chip_border_w = border_w  # type: ignore[attr-defined]
        chip.setStyleSheet(
            "QLabel{"
            f"background:{color};"
            f"border:{border_w} solid {border};"
            "border-radius:10px;"
            "padding:3px 10px;"
            "font-weight:600;"
            "color:#111827;"
            "}"
        )
        lay.addWidget(chip)
        lay.addStretch(1)
        return host

    def _style_pole_type_chip_widget(widget: Optional[QWidget], *, row_bg: Optional[QColor] = None, selected: bool = False) -> None:
        if not isinstance(widget, QWidget):
            return
        chip = getattr(widget, "_chip_label", None)
        color = str(getattr(widget, "_chip_color", "#d9d9d9") or "#d9d9d9")
        border = str(getattr(widget, "_chip_border", "#6b7280") or "#6b7280")
        border_w = str(getattr(widget, "_chip_border_w", "1px") or "1px")
        host_bg = row_bg.name() if isinstance(row_bg, QColor) else "transparent"
        host_border = "#93c5fd" if selected else "transparent"
        widget.setStyleSheet(
            "QWidget{"
            f"background:{host_bg};"
            f"border:1px solid {host_border};"
            "border-radius:7px;"
            "}"
        )
        if isinstance(chip, QLabel):
            chip.setStyleSheet(
                "QLabel{"
                f"background:{color};"
                f"border:{border_w} solid {border};"
                "border-radius:10px;"
                "padding:3px 10px;"
                f"font-weight:{'700' if selected else '600'};"
                "color:#111827;"
                "}"
            )

    _POLE_TYPE_ROLE = int(Qt.ItemDataRole.UserRole)

    def _make_pole_type_item(ptype: str, *, pme: bool = False, editable: bool = False) -> QTableWidgetItem:
        ptype_norm = PTB.normalize_reviewable_pole_type(ptype) or "review"
        label = PTB.POLE_REVIEW_LABELS.get(ptype_norm, ptype_norm.title())
        if pme:
            label = f"{label} (PME)"
        item = QTableWidgetItem(label)
        flags = item.flags() & ~Qt.ItemIsEditable
        if editable:
            flags |= Qt.ItemIsEditable
        item.setFlags(flags)
        item.setData(_POLE_TYPE_ROLE, ptype_norm)
        item.setForeground(QColor("#0f172a"))
        return item

    class _PoleTypeComboDelegate(QStyledItemDelegate):
        def createEditor(self, parent, option, index):
            combo = QComboBox(parent)
            for ptype in PTB.POLE_REVIEWABLE_TYPES:
                combo.addItem(PTB.POLE_REVIEW_LABELS.get(ptype, ptype.title()), ptype)
            combo.currentIndexChanged.connect(lambda _idx, editor=combo: self.commitData.emit(editor))
            return combo

        def setEditorData(self, editor, index) -> None:
            if not isinstance(editor, QComboBox):
                return
            current_type = PTB.normalize_reviewable_pole_type(index.data(_POLE_TYPE_ROLE)) or ""
            idx = max(0, editor.findData(current_type))
            editor.setCurrentIndex(idx)

        def setModelData(self, editor, model, index) -> None:
            if not isinstance(editor, QComboBox):
                return
            ptype = PTB.normalize_reviewable_pole_type(editor.currentData()) or "review"
            label = PTB.POLE_REVIEW_LABELS.get(ptype, ptype.title())
            model.setData(index, label, Qt.ItemDataRole.DisplayRole)
            model.setData(index, ptype, _POLE_TYPE_ROLE)

    class _PoleReviewBridge(QObject):
        pole_selected = Signal(str)

        @Slot(str, name="poleClicked")
        def pole_clicked(self, pole_id: str) -> None:
            self.pole_selected.emit(str(pole_id or "").strip())

    class _PoleClassificationReviewDialog(QDialog):
        def __init__(
            self,
            *,
            message: str,
            poles: List[Dict[str, Any]],
            summary: Dict[str, Any],
            html_path: str = "",
            html_url: str = "",
            parent=None,
        ):
            super().__init__(parent)
            self.setWindowTitle("Pole Classification Review")
            self.resize(1380, 900)
            self._poles = poles if isinstance(poles, list) else []
            self._summary = summary if isinstance(summary, dict) else {}
            self._html_path = str(html_path or "").strip()
            self._html_url = str(html_url or "").strip()
            self._current_types: Dict[int, str] = {}
            self._needs_review: Dict[int, bool] = {}
            self._row_by_pole_id: Dict[str, int] = {}
            self._type_widgets: Dict[int, QComboBox] = {}
            self._selection_syncing = False
            self._web_ready = False
            self._selected_pole_id = ""
            self._pending_pole_id = ""
            self._bridge = None
            self._channel = None

            lay = QVBoxLayout(self)

            intro = QLabel(
                (message or "Review pole classifications before BOQ generation.")
                + "\n\nRows highlighted in amber need manual review. You may reclassify any pole."
                + "\nPoles shown as Manual review are the program's unknown or ambiguous cases, so check the map context and choose the best-fitting class."
                + "\nUse the Reclassify To column on the right — each row has a drop-down menu with a visible selector."
                + "\nUse the map to inspect pole positions, then click a pole on the map or in the table to sync both views."
                + "\nTable filters only narrow the list; the map stays as a full network context view unless you enable the map filter toggle."
            )
            intro.setWordWrap(True)
            lay.addWidget(intro)

            legend = QHBoxLayout()
            legend.addWidget(QLabel("Key:"))
            for ptype in PTB.POLE_REVIEWABLE_TYPES:
                legend.addWidget(_pole_type_chip_widget(ptype))
            legend.addWidget(_pole_type_chip_widget("inter", pme=True, suffix=" (PME border)"))
            legend.addStretch(1)
            lay.addLayout(legend)

            filter_row = QHBoxLayout()
            self.chk_review_only = QCheckBox("Show needs-review only")
            self.chk_changed_only = QCheckBox("Show changed only")
            self.chk_map_filter = QCheckBox("Apply table filters to map")
            self.chk_review_only.toggled.connect(self._apply_filters)
            self.chk_changed_only.toggled.connect(self._apply_filters)
            self.chk_map_filter.toggled.connect(self._apply_filters)
            filter_row.addWidget(self.chk_review_only)
            filter_row.addWidget(self.chk_changed_only)
            filter_row.addWidget(self.chk_map_filter)
            filter_row.addStretch(1)
            lay.addLayout(filter_row)

            self.summary_label = QLabel("")
            self.summary_label.setWordWrap(True)
            lay.addWidget(self.summary_label)

            splitter = QSplitter(Qt.Orientation.Horizontal)
            splitter.setChildrenCollapsible(False)

            self.map_panel = QWidget()
            map_layout = QVBoxLayout(self.map_panel)
            map_layout.setContentsMargins(0, 0, 0, 0)

            if _QT_WEB_AVAILABLE and (self._html_path or self._html_url):
                self.web = QWebEngineView()
                if QWebChannel is not None:
                    try:
                        self._bridge = _PoleReviewBridge(self)
                        self._bridge.pole_selected.connect(self._on_map_pole_selected)
                        self._channel = QWebChannel(self.web.page())
                        self._channel.registerObject("poleBridge", self._bridge)
                        self.web.page().setWebChannel(self._channel)
                    except Exception:
                        self._bridge = None
                        self._channel = None
                if self._html_path and os.path.exists(self._html_path):
                    try:
                        self.web.load(QUrl.fromLocalFile(os.path.abspath(self._html_path)))
                    except Exception:
                        self.web.load(QUrl(self._html_url))
                else:
                    self.web.load(QUrl(self._html_url))
                try:
                    self.web.loadFinished.connect(self._on_web_loaded)
                except Exception:
                    pass
                try:
                    self.web.titleChanged.connect(self._on_web_title_changed)
                except Exception:
                    pass
                map_layout.addWidget(self.web, stretch=1)
            else:
                self.web = None
                warn = QLabel(
                    "Embedded map preview is unavailable in this environment.\n"
                    "Use Open Map in Browser if you want to inspect the generated network map externally."
                )
                warn.setWordWrap(True)
                warn.setStyleSheet("color:#a33;")
                map_layout.addWidget(warn)
                map_layout.addStretch(1)
            self.chk_map_filter.setEnabled(self.web is not None)

            self.table = QTableWidget(len(self._poles), 10)
            self.table.setHorizontalHeaderLabels(
                [
                    "Pole ID",
                    "Role",
                    "Current",
                    "Review",
                    "Support",
                    "Drill",
                    "PME",
                    "QA Flags",
                    "Coordinates",
                    "Reclassify To ▼",
                ]
            )
            self.table.verticalHeader().setVisible(False)
            self.table.setSelectionBehavior(QTableWidget.SelectRows)
            self.table.setSelectionMode(QTableWidget.SingleSelection)
            self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            self.table.setWordWrap(False)
            self.table.setStyleSheet(
                """
                QTableWidget::item:selected {
                    background: transparent;
                    color: #111827;
                }
                QTableWidget::item:selected:active {
                    background: transparent;
                    color: #111827;
                }
                QTableWidget::item:selected:!active {
                    background: transparent;
                    color: #111827;
                }
                QScrollBar:horizontal {
                    height: 18px;
                    background: #e2e8f0;
                    margin: 0px 18px 0px 18px;
                    border: 1px solid #cbd5e1;
                    border-radius: 9px;
                }
                QScrollBar::handle:horizontal {
                    background: #94a3b8;
                    min-width: 90px;
                    border-radius: 8px;
                }
                QScrollBar::handle:horizontal:hover {
                    background: #64748b;
                }
                QScrollBar::add-line:horizontal,
                QScrollBar::sub-line:horizontal {
                    width: 18px;
                    background: transparent;
                }
                QScrollBar::add-page:horizontal,
                QScrollBar::sub-page:horizontal {
                    background: transparent;
                }
                """
            )
            header = self.table.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.Interactive)
            self.table.setColumnWidth(0, 96)
            self.table.setColumnWidth(1, 86)
            self.table.setColumnWidth(2, 122)
            self.table.setColumnWidth(3, 92)
            self.table.setColumnWidth(4, 72)
            self.table.setColumnWidth(5, 64)
            self.table.setColumnWidth(6, 54)
            self.table.setColumnWidth(7, 240)
            self.table.setColumnWidth(8, 118)
            self.table.setColumnWidth(9, 150)
            self.table.currentCellChanged.connect(self._on_table_current_cell_changed)
            self.table.itemChanged.connect(self._on_table_item_changed)

            table_panel = QWidget()
            table_layout = QVBoxLayout(table_panel)
            table_layout.setContentsMargins(0, 0, 0, 0)
            table_layout.setSpacing(6)
            table_hint = QLabel("Scroll horizontally to the Reclassify To ▼ column, then use the visible drop-down menu in each row to assign a new type.")
            table_hint.setWordWrap(True)
            table_hint.setStyleSheet("color:#475569; font-size:11px;")
            table_layout.addWidget(table_hint)
            table_layout.addWidget(self.table, stretch=1)

            self.table.setUpdatesEnabled(False)
            self.table.blockSignals(True)
            try:
                for row_i, row in enumerate(self._poles):
                    pole_id = str(row.get("pole_id", "") or "").strip()
                    role = str(row.get("pole_role", "") or "").strip()
                    current_type = PTB.normalize_reviewable_pole_type(row.get("current_type", ""))
                    is_pme = _safe_int(row.get("is_pme"), 0) == 1
                    needs_review = _safe_int(row.get("needs_review"), 0) == 1
                    support_required = str(row.get("support_required", "") or "").strip()
                    drilling_required = str(row.get("drilling_required", "") or "").strip()
                    qa_flag = str(row.get("qa_flag", "") or "").strip()
                    coords = f"{float(row.get('x', 0.0) or 0.0):.1f}, {float(row.get('y', 0.0) or 0.0):.1f}"

                    self._current_types[row_i] = current_type
                    self._needs_review[row_i] = needs_review
                    if pole_id and pole_id not in self._row_by_pole_id:
                        self._row_by_pole_id[pole_id] = row_i

                    values = [
                        pole_id,
                        role,
                        None,
                        "Needs review" if needs_review else "",
                        support_required,
                        drilling_required,
                        "Yes" if is_pme else "",
                        qa_flag,
                        coords,
                        None,
                    ]
                    for col_i, value in enumerate(values):
                        if col_i == 2:
                            item = _make_pole_type_item(current_type, pme=is_pme, editable=False)
                        elif col_i == 9:
                            item = _make_pole_type_item(current_type, editable=False)
                        else:
                            item = QTableWidgetItem(value)
                            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                            item.setForeground(QColor("#0f172a"))
                        self.table.setItem(row_i, col_i, item)
                    combo = QComboBox(self.table)
                    combo.setObjectName("poleTypeCombo")
                    combo.setToolTip("Open this drop-down menu to change the pole type for this row.")
                    combo.setMinimumContentsLength(12)
                    for ptype in PTB.POLE_REVIEWABLE_TYPES:
                        combo.addItem(PTB.POLE_REVIEW_LABELS.get(ptype, ptype.title()), ptype)
                    combo_idx = max(0, combo.findData(current_type))
                    combo.setCurrentIndex(combo_idx)
                    combo.currentIndexChanged.connect(lambda _idx, row_idx=row_i: self._on_choice_changed(row_idx))
                    self.table.setCellWidget(row_i, 9, combo)
                    self._type_widgets[row_i] = combo
                    self._refresh_row_style(row_i)
            finally:
                self.table.blockSignals(False)
                self.table.setUpdatesEnabled(True)

            splitter.addWidget(self.map_panel)
            splitter.addWidget(table_panel)
            splitter.setStretchFactor(0, 2)
            splitter.setStretchFactor(1, 1)
            try:
                splitter.setSizes([860, 500])
            except Exception:
                pass
            lay.addWidget(splitter, stretch=1)

            row = QHBoxLayout()
            row.addStretch(1)
            self.btn_browser = QPushButton("Open map in browser")
            self.btn_browser.setEnabled(bool(self._html_url or self._html_path))
            self.btn_browser.clicked.connect(lambda: self._open_browser(self._html_url))
            row.addWidget(self.btn_browser)
            lay.addLayout(row)

            buttons = QHBoxLayout()
            buttons.addStretch(1)
            self.btn_reset = QPushButton("Leave As Is")
            self.btn_reset.clicked.connect(self._leave_as_is)
            self.btn_confirm = QPushButton("Confirm Changes")
            self.btn_confirm.clicked.connect(self.accept)
            self.btn_cancel = QPushButton("Cancel Run")
            self.btn_cancel.clicked.connect(self.reject)
            buttons.addWidget(self.btn_reset)
            buttons.addWidget(self.btn_confirm)
            buttons.addWidget(self.btn_cancel)
            lay.addLayout(buttons)

            self._update_summary()
            self._apply_filters()
            self._sync_initial_map_selection()

        def _selected_type(self, row_i: int) -> str:
            combo = self._type_widgets.get(row_i)
            if isinstance(combo, QComboBox):
                return PTB.normalize_reviewable_pole_type(combo.currentData()) or self._current_types.get(row_i, "")
            item = self.table.item(row_i, 9)
            if item is None:
                return self._current_types.get(row_i, "")
            return PTB.normalize_reviewable_pole_type(item.data(_POLE_TYPE_ROLE)) or self._current_types.get(row_i, "")

        def _row_changed(self, row_i: int) -> bool:
            return self._selected_type(row_i) != self._current_types.get(row_i, "")

        def _refresh_row_style(self, row_i: int) -> None:
            needs_review = bool(self._needs_review.get(row_i, False))
            changed = self._row_changed(row_i)
            selected = self.table.currentRow() == row_i and not self.table.isRowHidden(row_i)
            if selected:
                bg = QColor("#bfdbfe")
            else:
                bg = QColor("#e0f2fe") if changed else QColor("#fff7d6") if needs_review else QColor("#ffffff")
            for col_i in range(9):
                item = self.table.item(row_i, col_i)
                if item is not None:
                    item.setBackground(bg)
                    font = item.font()
                    font.setBold(bool(selected))
                    item.setFont(font)
                    item.setForeground(QColor("#0f172a"))
            item = self.table.item(row_i, 9)
            if item is not None:
                item.setBackground(bg)
                font = item.font()
                font.setBold(bool(selected))
                item.setFont(font)
                item.setForeground(QColor("#0f172a"))
            combo = self._type_widgets.get(row_i)
            if isinstance(combo, QComboBox):
                border = "#2563eb" if selected else "#38bdf8" if changed else "#f59e0b" if needs_review else "#94a3b8"
                drop_bg = "#93c5fd" if selected else "#dbeafe" if changed else "#fde68a" if needs_review else "#e2e8f0"
                combo.setStyleSheet(
                    f"""
                    QComboBox#poleTypeCombo {{
                        background: {bg.name()};
                        border: 2px solid {border};
                        border-radius: 6px;
                        padding: 3px 26px 3px 8px;
                        color: #0f172a;
                        font-weight: 600;
                    }}
                    QComboBox#poleTypeCombo::drop-down {{
                        subcontrol-origin: padding;
                        subcontrol-position: top right;
                        width: 24px;
                        border-left: 1px solid {border};
                        background: {drop_bg};
                        border-top-right-radius: 5px;
                        border-bottom-right-radius: 5px;
                    }}
                    """
                )

        def _refresh_all_row_styles(self) -> None:
            for row_i in range(len(self._poles)):
                self._refresh_row_style(row_i)

        def _on_choice_changed(self, row_i: int) -> None:
            combo = self._type_widgets.get(row_i)
            item = self.table.item(row_i, 9)
            selected = PTB.normalize_reviewable_pole_type(combo.currentData()) if isinstance(combo, QComboBox) else ""
            if item is not None and selected:
                item.setData(_POLE_TYPE_ROLE, selected)
                item.setText(PTB.POLE_REVIEW_LABELS.get(selected, selected.title()))
            self._refresh_row_style(row_i)
            self._apply_filters()
            self._update_summary()

        def _apply_filters(self) -> None:
            review_only = self.chk_review_only.isChecked()
            changed_only = self.chk_changed_only.isChecked()
            visible_ids: List[str] = []
            self._selection_syncing = True
            self.table.blockSignals(True)
            try:
                for row_i in range(len(self._poles)):
                    hide = False
                    if review_only and not bool(self._needs_review.get(row_i, False)):
                        hide = True
                    if changed_only and not self._row_changed(row_i):
                        hide = True
                    self.table.setRowHidden(row_i, hide)
                    if not hide:
                        item = self.table.item(row_i, 0)
                        pole_id = str(item.text() if item is not None else "").strip()
                        if pole_id:
                            visible_ids.append(pole_id)
            finally:
                self.table.blockSignals(False)
                self._selection_syncing = False
            self._sync_map_filter(visible_ids)

        def _sync_map_filter(self, visible_ids: Optional[List[str]] = None) -> None:
            if self.web is None or not self._web_ready:
                return
            if not self.chk_map_filter.isChecked():
                self._run_js("window.clearFilteredPoles && window.clearFilteredPoles();")
                return
            if visible_ids is None:
                visible_ids = []
                for row_i in range(len(self._poles)):
                    if self.table.isRowHidden(row_i):
                        continue
                    item = self.table.item(row_i, 0)
                    pole_id = str(item.text() if item is not None else "").strip()
                    if pole_id:
                        visible_ids.append(pole_id)
            self._run_js(f"window.setFilteredPoles && window.setFilteredPoles({json.dumps(visible_ids)});")

        def _sync_initial_map_selection(self) -> None:
            if not self._selected_pole_id and self._pending_pole_id:
                self._selected_pole_id = self._pending_pole_id
            if self._selected_pole_id:
                self._highlight_pole_on_map(self._selected_pole_id)

        def _update_summary(self) -> None:
            total = int(self._summary.get("total_poles", len(self._poles)) or len(self._poles))
            needs_review = int(self._summary.get("needs_review", sum(1 for value in self._needs_review.values() if value)) or 0)
            pme = int(self._summary.get("pme_poles", 0) or 0)
            changed = sum(1 for row_i in range(len(self._poles)) if self._row_changed(row_i))
            self.summary_label.setText(
                f"Total poles: {total}    Needs review: {needs_review}    PME poles: {pme}    Pending reclassifications: {changed}"
            )

        def _leave_as_is(self) -> None:
            self._selection_syncing = True
            self.table.blockSignals(True)
            self.table.setUpdatesEnabled(False)
            try:
                for row_i in range(len(self._poles)):
                    current = self._current_types.get(row_i, "") or "review"
                    combo = self._type_widgets.get(row_i)
                    if isinstance(combo, QComboBox):
                        combo.blockSignals(True)
                        combo_idx = max(0, combo.findData(current))
                        combo.setCurrentIndex(combo_idx)
                        combo.blockSignals(False)
                    item = self.table.item(row_i, 9)
                    if item is not None:
                        item.setData(_POLE_TYPE_ROLE, current)
                        item.setText(PTB.POLE_REVIEW_LABELS.get(current, current.title()))
                    self._refresh_row_style(row_i)
            finally:
                self.table.setUpdatesEnabled(True)
                self.table.blockSignals(False)
                self._selection_syncing = False
            self.accept()

        def _find_row_for_pole_id(self, pole_id: str) -> int:
            return int(self._row_by_pole_id.get(str(pole_id or "").strip(), -1) or -1)

        def _run_js(self, script: str) -> None:
            if self.web is None or not self._web_ready:
                return
            try:
                self.web.page().runJavaScript(script)
            except Exception:
                pass

        def _highlight_pole_on_map(self, pole_id: str) -> None:
            pole_id = str(pole_id or "").strip()
            self._pending_pole_id = pole_id
            if not pole_id:
                self._run_js("window.clearSelectedPole && window.clearSelectedPole();")
                return
            self._run_js(f"window.setSelectedPole && window.setSelectedPole({json.dumps(pole_id)});")

        def _sync_map_from_table(self) -> None:
            if self._selection_syncing:
                return
            row_i = int(self.table.currentRow())
            if row_i < 0 or row_i >= len(self._poles):
                if self.chk_review_only.isChecked() or self.chk_changed_only.isChecked():
                    return
                self._selected_pole_id = ""
                self._highlight_pole_on_map("")
                return
            if self.table.isRowHidden(row_i):
                return
            pole_id = str(self.table.item(row_i, 0).text() if self.table.item(row_i, 0) is not None else "").strip()
            if not pole_id:
                self._selected_pole_id = ""
                self._highlight_pole_on_map("")
                return
            self._selected_pole_id = pole_id
            self._highlight_pole_on_map(pole_id)

        def _on_table_current_cell_changed(self, currentRow: int, currentCol: int, previousRow: int, previousCol: int) -> None:
            if self._selection_syncing:
                return
            self._sync_map_from_table()
            if previousRow >= 0:
                self._refresh_row_style(previousRow)
            if currentRow >= 0 and currentRow != previousRow:
                self._refresh_row_style(currentRow)

        def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
            if self._selection_syncing or item is None or item.column() != 9:
                return
            self._on_choice_changed(int(item.row()))

        @Slot(bool)
        def _on_web_loaded(self, ok: bool) -> None:
            self._web_ready = bool(ok)
            if not ok:
                return
            self._sync_map_filter()
            if self._selected_pole_id:
                self._highlight_pole_on_map(self._selected_pole_id)
            elif self._pending_pole_id:
                self._highlight_pole_on_map(self._pending_pole_id)

        @Slot(str)
        def _on_web_title_changed(self, title: str) -> None:
            raw = str(title or "").strip()
            if not raw.startswith("POLE_SELECT|"):
                return
            parts = raw.split("|", 2)
            if len(parts) < 2:
                return
            try:
                pole_id = urllib.parse.unquote(parts[1]).strip()
            except Exception:
                pole_id = parts[1].strip()
            if pole_id:
                self._on_map_pole_selected(pole_id)

        @Slot(str)
        def _on_map_pole_selected(self, pole_id: str) -> None:
            self._select_pole_row_by_id(str(pole_id or "").strip(), source="map")

        def _select_pole_row_by_id(self, pole_id: str, *, source: str) -> None:
            pole_id = str(pole_id or "").strip()
            if not pole_id or self._selection_syncing:
                return
            row_i = self._find_row_for_pole_id(pole_id)
            if row_i < 0:
                return

            self._selection_syncing = True
            try:
                if source == "map" and self.table.isRowHidden(row_i):
                    for checkbox in (self.chk_review_only, self.chk_changed_only):
                        checkbox.blockSignals(True)
                        checkbox.setChecked(False)
                        checkbox.blockSignals(False)
                    self._apply_filters()
                self.table.selectRow(row_i)
                self.table.setCurrentCell(row_i, 0)
                item = self.table.item(row_i, 0)
                if item is not None:
                    self.table.scrollToItem(item)
                self._selected_pole_id = pole_id
                self._highlight_pole_on_map(pole_id)
            finally:
                self._selection_syncing = False
            self._refresh_row_style(row_i)

        def _open_browser(self, url: str) -> None:
            try:
                if not url and self._html_path:
                    url = "file:///" + os.path.abspath(self._html_path).replace("\\", "/")
                if not url:
                    return
                import webbrowser
                webbrowser.open(str(url))
            except Exception:
                pass

        def overrides(self) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for row_i, row in enumerate(self._poles):
                pole_id = str(row.get("pole_id", "") or "").strip()
                selected = self._selected_type(row_i)
                current = self._current_types.get(row_i, "")
                if pole_id and selected and selected != current:
                    out[pole_id] = selected
            return out

    class PipelineWorker(QObject):
        log = Signal(str)
        stage = Signal(str)
        progress = Signal(int)
        need_input = Signal(dict)
        map_ready = Signal(str)
        heartbeat = Signal(float)
        finished = Signal(dict)
        failed = Signal(str)

        def __init__(self, ctx: Dict[str, Any], is_new_run: bool, parent=None):
            super().__init__(parent)
            self.ctx = ctx
            self.is_new_run = is_new_run
            self._cancel = False
            self._maps_server: Optional[_MapsHTTPServer] = None
            self._maps_base_url: str = ""

        def cancel(self) -> None:
            self._cancel = True

        def _emit_log(self, s: str) -> None:
            self.log.emit(s)

        def _persist(self) -> None:
            rs_path = os.path.abspath(self.ctx.get("run_settings_path") or "")
            if rs_path:
                _write_json(rs_path, self.ctx)

        def _start_maps_server(self) -> None:
            run_dir = str(self.ctx.get("run_dir") or "").strip()
            maps_dir = str(self.ctx.get("maps_dir") or "").strip()
            if not maps_dir:
                maps_dir = os.path.join(run_dir, "03_maps")
            os.makedirs(maps_dir, exist_ok=True)

            self._maps_server = _MapsHTTPServer(directory=maps_dir, host="127.0.0.1", port=0)
            base = self._maps_server.start()
            self._maps_base_url = base
            self.map_ready.emit(base)

        @Slot(dict)
        def apply_user_input(self, resp: dict) -> None:
            self.ctx["__need_response__"] = resp

        @Slot()
        def heartbeat_ping(self) -> None:
            self.heartbeat.emit(time.time())

        def _wait_for_gui_response(self) -> Optional[dict]:
            for _ in range(6000):
                if self._cancel:
                    return {"__CANCEL__": True}
                resp = self.ctx.pop("__need_response__", None)
                if resp is None:
                    time.sleep(0.1)
                    continue
                return resp
            return None

        def _handle_need(self, stage_name: str, out: Dict[str, Any], ctx_pre: Dict[str, Any]) -> Dict[str, Any]:
            need = out.get("need", {}) or {}
            kind = str(need.get("kind", "") or "")
            kind = kind.strip().upper()
            msg = str(need.get("message", "") or "(no message)")
            payload = _need_payload(need)


            self.need_input.emit({"stage": stage_name, "kind": kind, "message": msg, "payload": payload})
            resp = self._wait_for_gui_response()
            if resp is None:
                return {"status": "FAIL", "error": f"Timeout waiting for GUI input ({kind})."}
            if resp.get("__CANCEL__"):
                return {"status": "FAIL", "error": "Cancelled by user."}

            try:
                if kind == "CHOOSE_TRUNK_CLUSTER_K":
                    chosen = int(resp.get("k") or 0)
                    if chosen not in (2, 3, 4, 5):
                        return {"status": "FAIL", "error": "Invalid cluster K selection."}
                    self.ctx["trunk_cluster_k"] = int(chosen)
                    self._persist()
                    return {"status": "OK"}

                if kind in ("NEED_UTM_ZONE", "NEED_EPSG"):
                    raw = str(resp.get("raw", "")).strip()
                    if not raw:
                        return {"status": "FAIL", "error": "EPSG/UTM required but not provided."}
                    utm_epsg = _parse_utm_or_epsg(raw)
                    self.ctx["utm_zone_code"] = raw.strip().upper().replace(" ", "")
                    self.ctx["crs_epsg"] = int(utm_epsg)
                    if isinstance(self.ctx.get("parameters"), dict):
                        self.ctx["parameters"]["crs_epsg"] = int(utm_epsg)
                    self._persist()

                    merged = dict(ctx_pre)
                    merged.update(self.ctx)
                    self._emit_log(f"Using UTM EPSG:{utm_epsg}. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), merged)
                    out2 = _normalize_out(out2, stage_name)
                    merged.update(out2)
                    self.ctx.clear()
                    self.ctx.update(merged)
                    self._persist()
                    return out2

                if kind == "REMOTE_DECISIONS":
                    policy = str(resp.get("policy", "EXCLUDE_ALL"))
                    include_raw = str(resp.get("include_raw", "")).strip()
                    remote_candidates = payload.get("remote_candidates") or self.ctx.get("remote_candidates") or []
                    all_ids = sorted(set([str(rc.get("cust_id", "")).strip() for rc in remote_candidates if str(rc.get("cust_id", "")).strip()]))

                    rd: Dict[str, Any] = {}
                    if policy == "INCLUDE_ALL":
                        rd["__ALL__"] = True
                        self.ctx["remote_decisions"] = rd
                        self.ctx["remote_policy"] = "INCLUDE_ALL"
                    elif policy == "CUSTOM":
                        rd["__ALL__"] = False
                        include_set = set()
                        if include_raw:
                            parts = [p.strip() for p in re.split(r"[,\s]+", include_raw) if p.strip()]
                            include_set = set(parts)
                        for cid in all_ids:
                            if cid in include_set:
                                rd[cid] = True
                        self.ctx["remote_decisions"] = rd
                        self.ctx["remote_policy"] = ""
                    else:
                        rd["__ALL__"] = False
                        self.ctx["remote_decisions"] = rd
                        self.ctx["remote_policy"] = "EXCLUDE_ALL"

                    self._persist()
                    self._emit_log(f"Remote decisions saved. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "NEED_RECLASSIFY_POLES":
                    ok = bool(resp.get("ok", True))
                    if not ok:
                        return {"status": "FAIL", "error": "User declined pole reclassification."}
                    self.ctx["stage11a_regen_poles"] = 1
                    self.ctx["edited_grid_regen_pole_classification"] = 1
                    if isinstance(self.ctx.get("edited_grid_regen_options"), dict):
                        self.ctx["edited_grid_regen_options"]["pole_classification"] = True
                        self.ctx["edited_grid_regen_options"]["poles"] = True
                    self._persist()

                    self._emit_log(f"Pole reclassification accepted. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "NEED_ASSIGN_DEFAULT_CUST_IDS":
                    ok = bool(resp.get("ok", True))
                    if not ok:
                        return {"status": "FAIL", "error": "User declined default cust_id assignment."}

                    prefix = str(resp.get("prefix", "C")).strip() or "C"
                    start = int(resp.get("start", 1) or 1)

                    self.ctx["allow_default_cust_ids"] = True
                    self.ctx["default_cust_id_prefix"] = str(prefix)
                    self.ctx["default_cust_id_start"] = int(start)
                    _apply_customer_value_response_to_ctx(self.ctx, resp.get("customer_value"))
                    self._persist()

                    self._emit_log(f"Assigning cust_id with prefix='{prefix}', start={start}. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "CONFIRM_TRG_SEL":
                    if not bool(resp.get("ok", False)):
                        return {"status": "FAIL", "error": "User declined trunk target selection."}
                    self.ctx["trg_confirmed"] = True
                    self._persist()
                    self._emit_log(f"Confirmed. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "USER_TRUNK_STITCH_DECISION":
                    stitch = bool(resp.get("stitch", False))
                    self.ctx["user_trunk_stitch_gaps"] = bool(stitch)
                    if isinstance(self.ctx.get("parameters"), dict):
                        self.ctx["parameters"]["user_trunk_stitch_gaps"] = bool(stitch)
                    self._persist()
                    self._emit_log(
                        f"User trunk gap handling saved: stitch={'YES' if stitch else 'NO'}. Re-running {stage_name}..."
                    )
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "TRUNK_MUTATION_APPROVAL":
                    req_id = str((payload or {}).get("request_id", "")).strip()
                    if not req_id:
                        return {"status": "FAIL", "error": "Missing trunk mutation request_id."}
                    if not bool(resp.get("ok", False)):
                        return {"status": "FAIL", "error": "User declined trunk mutation approval."}

                    approvals = self.ctx.get("trunk_mutation_approvals")
                    if not isinstance(approvals, dict):
                        approvals = {}
                    approvals[req_id] = {
                        "approved": 1,
                        "stage": str(stage_name),
                    }
                    self.ctx["trunk_mutation_approvals"] = approvals
                    self._persist()

                    self._emit_log(f"Trunk mutation approved (request_id={req_id}). Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "TRUNK_MATERIAL_REVIEW":
                    req_id = str((payload or {}).get("request_id", "") or "").strip()
                    action = str(resp.get("action", "") or "").strip().upper()
                    if not req_id:
                        return {"status": "FAIL", "error": "Missing trunk material review request_id."}
                    if action == "STOP_AND_ADJUST":
                        return {"status": "FAIL", "error": "User stopped run to adjust trunk material limits."}
                    if action not in ("AUTO_TRIM", "CONTINUE_REPORT_ONLY"):
                        return {"status": "FAIL", "error": "Invalid trunk material review decision."}

                    self.ctx["trunk_material_review_decision"] = {
                        "request_id": req_id,
                        "action": action,
                        "stage": str(stage_name),
                    }
                    if action == "CONTINUE_REPORT_ONLY":
                        self.ctx["material_overage_override"] = 1
                        if not isinstance(self.ctx.get("parameters"), dict):
                            self.ctx["parameters"] = {}
                        self.ctx["parameters"]["material_mode"] = "warn_only"
                        self.ctx["material_mode"] = "warn_only"
                    self._persist()

                    self._emit_log(f"Trunk material decision saved: {action}. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "TRUNK_DEADEND_DECISION":
                    actions = resp.get("actions", None)
                    if not isinstance(actions, dict) or not actions:
                        return {"status": "FAIL", "error": "No trunk dead-end primary decisions were returned."}
                    actions_norm = {str(k): str(v).upper() for k, v in actions.items()}
                    self.ctx["stage11_deadend_primary_actions"] = actions_norm

                    meta_in = payload.get("actions_meta")
                    meta_out: Dict[str, Any] = {}
                    if isinstance(meta_in, dict):
                        meta_out = {
                            "run_id": str(meta_in.get("run_id", self.ctx.get("run_id", "")) or "").strip(),
                            "candidate_sig": str(meta_in.get("candidate_sig", "") or "").strip(),
                            "candidate_count": int(meta_in.get("candidate_count", len(actions_norm)) or len(actions_norm)),
                            "candidate_keys": sorted([str(x).strip() for x in (meta_in.get("candidate_keys") or []) if str(x).strip()]),
                        }
                    self.ctx["stage11_deadend_primary_actions_meta"] = meta_out
                    self._persist()

                    self._emit_log(f"Trunk dead-end primary decisions saved. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "TRUNK_DEADEND_REDRAW_REVIEW":
                    actions = resp.get("actions", None)
                    if not isinstance(actions, dict) or not actions:
                        return {"status": "FAIL", "error": "No trunk dead-end redraw review decisions were returned."}
                    actions_norm = {str(k): str(v).upper() for k, v in actions.items()}
                    self.ctx["stage11_deadend_redraw_decisions"] = actions_norm

                    meta_in = payload.get("actions_meta")
                    meta_out: Dict[str, Any] = {}
                    if isinstance(meta_in, dict):
                        meta_out = {
                            "run_id": str(meta_in.get("run_id", self.ctx.get("run_id", "")) or "").strip(),
                            "candidate_sig": str(meta_in.get("candidate_sig", "") or "").strip(),
                            "candidate_keys": sorted([str(x).strip() for x in (meta_in.get("candidate_keys") or []) if str(x).strip()]),
                            "redraw_candidate_ids": sorted([str(x).strip() for x in (meta_in.get("redraw_candidate_ids") or []) if str(x).strip()]),
                            "proposal_sig": str(meta_in.get("proposal_sig", "") or "").strip(),
                            "proposal_keys": sorted([str(x).strip() for x in (meta_in.get("proposal_keys") or []) if str(x).strip()]),
                        }
                    self.ctx["stage11_deadend_redraw_decisions_meta"] = meta_out
                    self._persist()

                    self._emit_log(f"Trunk dead-end redraw review saved. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "POLE_CLASSIFICATION_REVIEW":
                    try:
                        review_count = _apply_pole_review_response(self.ctx, payload, resp)
                    except ValueError as exc:
                        return {"status": "FAIL", "error": str(exc)}
                    self._persist()

                    self._emit_log(
                        f"Pole classification review saved ({review_count} manual reclassification(s)). Re-running {stage_name}..."
                    )
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2

                if kind == "FLOATING_COMPONENT_DECISIONS":
                    actions = resp.get("actions", None)
                    if not isinstance(actions, dict) or not actions:
                        return {"status": "FAIL", "error": "No floating component actions were returned."}

                    # Save actions + matching metadata so Stage 9 can reject stale decisions
                    # while still accepting the choices from this popup.
                    actions_norm = {str(k): str(v).upper() for k, v in actions.items()}
                    self.ctx["floating_component_actions"] = actions_norm

                    meta_in = payload.get("actions_meta")
                    meta_out: Dict[str, Any] = {}
                    if isinstance(meta_in, dict):
                        run_id = str(meta_in.get("run_id", self.ctx.get("run_id", "")) or "").strip()
                        keys_in = meta_in.get("component_keys")
                        if isinstance(keys_in, list):
                            comp_keys = sorted([str(x).strip() for x in keys_in if str(x).strip()])
                        else:
                            comp_keys = sorted([str(k).strip() for k in actions_norm.keys() if str(k).strip()])
                        comp_sig = str(meta_in.get("component_sig", "") or "").strip()
                        if (not comp_sig) and hasattr(s09, "_floating_component_signature"):
                            try:
                                comp_sig = str(s09._floating_component_signature(run_id, comp_keys))  # noqa: SLF001
                            except Exception:
                                comp_sig = ""
                        meta_out = {
                            "run_id": run_id,
                            "component_sig": comp_sig,
                            "component_count": int(meta_in.get("component_count", len(comp_keys)) or len(comp_keys)),
                            "component_keys": comp_keys,
                        }
                    elif hasattr(s09, "_floating_component_signature"):
                        run_id = str(self.ctx.get("run_id", "") or "").strip()
                        comp_keys = sorted([str(k).strip() for k in actions_norm.keys() if str(k).strip()])
                        try:
                            comp_sig = str(s09._floating_component_signature(run_id, comp_keys))  # noqa: SLF001
                        except Exception:
                            comp_sig = ""
                        meta_out = {
                            "run_id": run_id,
                            "component_sig": comp_sig,
                            "component_count": int(len(comp_keys)),
                            "component_keys": comp_keys,
                        }
                    self.ctx["floating_component_actions_meta"] = meta_out
                    self._persist()

                    # IMPORTANT:
                    # If this popup was triggered AFTER Stage 11, we must apply the actions
                    # by re-running the Stage 9 helper function (NOT Stage 9 run_stage).
                    if stage_name == "POST_STAGE11_FLOATING":
                        self._emit_log("Applying floating component decisions to net_lns/poles_all (post-Stage11)...")
                        # Apply actions to the actual shapefiles
                        s09.apply_floating_component_actions(self.ctx)
                        self.ctx["topology_mutated_after_stage10"] = True
                        self._persist()

                        # IMPORTANT: Stage 10/11 metrics were computed BEFORE this edit.
                        # Re-run Stage 10 then Stage 11 so summaries and tagging are consistent.
                        try:
                            out10 = _call_run_stage(s10, self.ctx)
                            out10 = _normalize_out(out10, "Stage 10 (re-run after floating decisions)")
                            self.ctx.update(out10)
                            self._persist()

                            out11 = _call_run_stage(s11, self.ctx)
                            out11 = _normalize_out(out11, "Stage 11 (re-run after floating decisions)")
                            self.ctx.update(out11)
                            self.ctx["topology_mutated_after_stage10"] = False
                            self._persist()
                        except Exception as _e:
                            self._emit_log(f"WARNING: re-running Stage 10/11 after floating decisions failed: {_e}")

                        return {"status": "OK"}

                    # Otherwise (normal case): Stage 9 itself requested it, so re-run that stage.
                    self._emit_log(f"Floating component decisions saved. Re-running {stage_name}...")
                    out2 = _call_run_stage(self._runner_for(stage_name), self.ctx)
                    out2 = _normalize_out(out2, stage_name)
                    self.ctx.update(out2)
                    self._persist()
                    return out2


                return {"status": "FAIL", "error": f"Unhandled NEED_USER_INPUT kind: {kind}"}

            except Exception as e:
                return {"status": "FAIL", "error": f"Failed to handle user input ({kind}): {e}"}

        def _runner_for(self, stage_name: str):
            return {
                "Stage 1": s01,
                "Stage 2": s02,
                "Stage 3": s03,
                "Stage 4": s04,
                "Stage 5": s05,
                "Stage 6": s06,
                "Stage 7": s07,
                "Stage 8": s08,
                "Stage 9": s09,
                "Stage 10": s10,
                "Stage 10A": s10a,
                "Stage 11": s11,
                "Stage 11A": s11a,
                "Stage 12": s12,
            }.get(stage_name, s01)

        @Slot()
        def run(self) -> None:
            try:
                self.ctx["non_interactive"] = True
                self.ctx["allow_interactive_prompts"] = True
                rs_path = os.path.abspath(self.ctx.get("run_settings_path") or "")

                self._emit_log(f"DEBUG: stage06 loaded from: {_modpath(s06)}")

                if not rs_path:
                    raise RuntimeError("run_settings_path missing.")

                stage_list = [
                    ("Stage 1", s01),
                    ("Stage 2", s02),
                    ("Stage 3", s03),
                    ("Stage 4", s04),
                    ("Stage 5", s05),
                    ("Stage 6", s06),
                    ("Stage 7", s07),
                    ("Stage 8", s08),
                    ("Stage 9", s09),
                    ("Stage 10", s10),
                    ("Stage 10A", s10a),
                    ("Stage 11", s11),
                    ("Stage 11A", s11a),
                    ("Stage 12", s12),
                ]

                for idx, (label, runner) in enumerate(stage_list, 1):
                    if self._cancel:
                        raise RuntimeError("Cancelled by user.")


                    # ------------------------------------------------------------
                    # SAFETY: Always prompt for trunk_cluster_k BEFORE Stage 4 runs
                    # (Restores the cluster Leaflet popup if it stopped appearing)
                    # ------------------------------------------------------------
                    if label == "Stage 4" and int(self.ctx.get("user_trunk_enabled") or 0) == 0:
                        try:
                            k = int(self.ctx.get("trunk_cluster_k"))
                        except Exception:
                            k = None

                        if k not in (2, 3, 4, 5):
                            # Build/refresh the preview HTML
                            html_path = _write_cluster_preview_html(self.ctx)
                            self._persist()

                            # Prefer local maps server URL; fallback to file://
                            if self._maps_base_url:
                                html_url = self._maps_base_url.rstrip("/") + "/cluster_preview.html"
                            else:
                                html_url = "file://" + html_path.replace("\\", "/")

                            # Ask the GUI to show the popup and get user's K selection
                            need_out = {
                                "status": "NEED_USER_INPUT",
                                "need": {
                                    "kind": "CHOOSE_TRUNK_CLUSTER_K",
                                    "message": "Choose the number of trunk clusters (K) based on the preview map.",
                                    "payload": {"html_path": html_path, "html_url": html_url},
                                },
                            }

                            res = self._handle_need("Stage 3", need_out, dict(self.ctx))
                            if not isinstance(res, dict) or res.get("status") not in ("OK",):
                                raise RuntimeError(f"Cluster K selection failed: {res.get('error', '(no error)') if isinstance(res, dict) else res}")


                    self.stage.emit(label)
                    self._emit_log(f"Running {label}...")
                    ctx_pre = dict(self.ctx)

                    out = _call_run_stage(runner, self.ctx)
                    out = _normalize_out(out, label)
                    self.ctx.update(out)
                    self._persist()

                    if label == "Stage 1":
                        try:
                            self._start_maps_server()
                        except Exception as e:
                            self._emit_log(f"WARNING: could not start map server: {e}")

                    if label == "Stage 3" and int(self.ctx.get("user_trunk_enabled") or 0) == 0:
                        try:
                            k = int(self.ctx.get("trunk_cluster_k"))
                        except Exception:
                            k = None

                        if k not in (2, 3, 4, 5):
                            html_path = _write_cluster_preview_html(self.ctx)
                            self._persist()

                            html_url = ""
                            if self._maps_base_url:
                                html_url = self._maps_base_url.rstrip("/") + "/cluster_preview.html"
                            else:
                                html_url = "file://" + html_path.replace("\\", "/")

                            need = {
                                "status": "NEED_USER_INPUT",
                                "need": {
                                    "kind": "CHOOSE_TRUNK_CLUSTER_K",
                                    "message": "Choose the number of trunk clusters (K) based on the preview map.",
                                    "payload": {"html_path": html_path, "html_url": html_url},
                                },
                            }
                            self.ctx.update(need)
                            self._persist()

                    for _ in range(10):
                        if self.ctx.get("status") != "NEED_USER_INPUT":
                            break
                        out2 = self._handle_need(label, dict(self.ctx), ctx_pre)
                        out2 = _normalize_out(out2, label)
                        if out2.get("status") == "OK" and label == "Stage 3" and self.ctx.get("need", {}).get("kind") == "CHOOSE_TRUNK_CLUSTER_K":
                            self.ctx.pop("need", None)
                            self.ctx["status"] = "OK"
                            self._persist()
                            break

                        self.ctx.update(out2)
                        self._persist()

                    if self.ctx.get("status") == "NEED_USER_INPUT":
                        raise RuntimeError(f"{label} still requires user input after handling.")

                    if label == "Stage 4":
                        if int(self.ctx.get("user_trunk_enabled") or 0) == 1:
                            if self.ctx.get("user_trunk_path"):
                                self.ctx["trunk_line_shp"] = os.path.abspath(self.ctx["user_trunk_path"])
                        else:
                            _ensure_trunk_cluster_k(self.ctx, rs_path, default_k=4)
                        self._persist()

                    if self.ctx.get("status") != "OK":
                        raise RuntimeError(f"{label} failed: {self.ctx.get('error','(no error)')}")

                    if label == "Stage 2":
                        _verify_outputs_exist(self.ctx, ["01_intermediate_layers/cust_buf.shp"])
                        if _plan_mode(self.ctx) == "RESPECT_ROADS":
                            _verify_outputs_exist(self.ctx, ["01_intermediate_layers/roads_corr.shp"])
                    if label == "Stage 3":
                        _verify_outputs_exist(self.ctx, ["01_intermediate_layers/start_pt.shp"])
                        if _plan_mode(self.ctx) == "RESPECT_ROADS":
                            _verify_outputs_exist(self.ctx, ["01_intermediate_layers/start_anch.shp"])
                    if label == "Stage 4":
                        _verify_outputs_exist(self.ctx, ["01_intermediate_layers/main_route.shp"])
                        if int(self.ctx.get("user_trunk_enabled") or 0) == 0:
                            _verify_outputs_exist(self.ctx, ["01_intermediate_layers/svc_area.shp"])
                        else:
                            _verify_outputs_exist(self.ctx, ["01_intermediate_layers/customers_trunk_clustered.shp"])
                    if label == "Stage 5":
                        _verify_outputs_exist(self.ctx, ["02_final_layers/poles_all.shp"])
                    if label == "Stage 6":
                        _verify_outputs_exist(self.ctx, ["02_final_layers/exceptions.shp", "01_intermediate_layers/net_work.shp", "02_final_layers/poles_all.shp"])
                    if label == "Stage 7":
                        _verify_outputs_exist(self.ctx, ["02_final_layers/pme_poles.shp", "02_final_layers/poles_all.shp"])
                    if label == "Stage 8":
                        _verify_outputs_exist(self.ctx, ["02_final_layers/stays_points.shp", "02_final_layers/stays_lines.shp", "02_final_layers/poles_all.shp"])
                    if label == "Stage 9":
                        _verify_outputs_exist(self.ctx, ["02_final_layers/svc_cbl.shp", "02_final_layers/cust_out.shp", "02_final_layers/exceptions.shp"])
                    if label == "Stage 10A":
                        _verify_outputs_exist(self.ctx, ["02_final_layers/poles_all.shp", "01_intermediate_layers/net_work.shp"])
                    if label == "Stage 11":
                        self._emit_log(
                            "Post-Stage11 floating review skipped: Stage9 now auto-connects disconnected components before trimming."
                        )

                    if label == "Stage 11A":
                        _verify_outputs_exist(
                            self.ctx,
                            [
                                "02_final_layers/poles_all.shp",
                                "02_final_layers/pme_poles.shp",
                                "02_final_layers/bill_of_quantities.csv",
                            ],
                        )

                    if label == "Stage 12":
                        _verify_outputs_exist(
                            self.ctx,
                            [
                                "shp/trunk_line.shp",
                                "shp/feeder_lines.shp",
                                "shp/service_cables.shp",
                                "shp/poles_all.shp",
                                "shp/customer_points.shp",
                                "shp/gu.shp",
                                "shp/bill_of_quantities.csv",
                                "kml/trunk_line.kml",
                                "kml/feeder_lines.kml",
                                "kml/service_cables.kml",
                                "kml/poles_all.kml",
                                "kml/customer_points.kml",
                                "kml/gu.kml",
                            ],
                        )

                    pct = int((idx / len(stage_list)) * 100)
                    self.progress.emit(pct)

                self._emit_log("Run complete.")
                self.finished.emit(self.ctx)

            except Exception as e:
                self.failed.emit(str(e))

    def _fmt_status_label(label: QLabel, bg: str, fg: str = "#000") -> None:
        label.setStyleSheet(f"QLabel {{ background: {bg}; color: {fg}; padding: 5px 9px; border-radius: 9px; font-weight: 700; }}")

    def _count_shps(folder: str) -> int:
        try:
            return len([f for f in os.listdir(folder) if f.lower().endswith(".shp")])
        except Exception:
            return -1

    def _inbox_rule(required: bool, allow_zero: bool, shp_count: int, folder_exists: bool) -> Tuple[str, str]:
        if not folder_exists or shp_count < 0:
            return ("INACCESSIBLE", "#ffcccc") if required else ("INACCESSIBLE", "#eeeeee")

        if required:
            if shp_count == 1:
                return ("OK (1 found)", "#c8f7c5")
            if shp_count == 0:
                return ("MISSING (required)", "#ffcccc")
            return (f"INVALID ({shp_count} found)", "#ffe7b3")

        if allow_zero and shp_count == 0:
            return ("OK (optional: none)", "#eeeeee")
        if allow_zero and shp_count == 1:
            return ("OK (1 found)", "#c8f7c5")
        if not allow_zero:
            if shp_count == 1:
                return ("OK (1 found)", "#c8f7c5")
            if shp_count == 0:
                return ("MISSING (needed by setting)", "#ffcccc")
            return (f"INVALID ({shp_count} found)", "#ffe7b3")

        return (f"INVALID ({shp_count} found)", "#ffe7b3")

    class Stage13GUI(QMainWindow):
        worker_heartbeat_request = Signal()

        def __init__(self, args: argparse.Namespace):
            super().__init__()
            self.setWindowTitle(APP_WINDOW_TITLE)
            self.setMinimumSize(1100, 720)

            # Dynamic sizing: do not open larger than available screen
            try:
                screen = QGuiApplication.primaryScreen()
                if screen is not None:
                    ag = screen.availableGeometry()
                    w = int(min(1400, max(1100, ag.width() * 0.90)))
                    h = int(min(850, max(720, ag.height() * 0.90)))
                    self.resize(w, h)
                    fg = self.frameGeometry()
                    fg.moveCenter(ag.center())
                    self.move(fg.topLeft())
                else:
                    self.resize(1400, 850)
            except Exception:
                self.resize(1400, 850)

            self.args = args
            self.base = _ensure_program_root_context()
            self.inbox = _ensure_inbox_structure(self.base["program_root"])

            self.ctx: Dict[str, Any] = {}
            self.worker_thread: Optional[QThread] = None
            self.worker: Optional[PipelineWorker] = None
            self.maps_base_url: str = ""
            self._run_watchdog_timer = QTimer(self)
            self._run_watchdog_timer.setInterval(10000)
            self._run_watchdog_timer.timeout.connect(self._check_run_watchdog)
            self._run_last_activity_ts: float = 0.0
            self._run_watchdog_last_notice_ts: float = 0.0
            self._run_watchdog_ping_pending_ts: float = 0.0
            self._run_watchdog_last_pong_ts: float = 0.0
            self._run_watchdog_stage_label: str = ""
            self._run_started_ts: float = 0.0
            self._run_stage_started_ts: float = 0.0
            self._run_last_status_log_ts: float = 0.0
            self._run_waiting_for_user_input: bool = False

            self.param_schema = s01.get_parameter_schema()
            self.user_editable_params: List[str] = core_spec.get_user_editable_parameter_names(self.param_schema)
            self.user_editable_params_set: set[str] = set(self.user_editable_params)
            self.user_visible_params: List[str] = core_spec.get_user_visible_parameter_names(self.param_schema)
            self.user_visible_params_set: set[str] = set(self.user_visible_params)
            self.params_path = os.path.join(self.base["program_root"], "parameters.txt")
            self.params: Dict[str, Any] = {}
            self._load_global_params()

            self._install_gui_style()
            central = QWidget()
            central_lay = QVBoxLayout(central)
            central_lay.setContentsMargins(16, 14, 16, 16)
            central_lay.setSpacing(12)

            self._blocked_wheel_widgets: List[QWidget] = []
            self._material_dirty = False
            self._suppress_dirty = False
            self._tab_change_guard = False
            self._last_tab_index = 0

            banner_path = _resource_path("assets", "offgridgen_banner_cropped.png")
            if not os.path.exists(banner_path):
                banner_path = _resource_path("assets", "offgridgen_banner.png")
            self.app_banner = ResponsiveBannerLabel(banner_path, APP_WINDOW_TITLE)
            central_lay.addWidget(self.app_banner, stretch=0)

            tab_header = QWidget()
            tab_header_lay = QHBoxLayout(tab_header)
            tab_header_lay.setContentsMargins(0, 0, 0, 0)
            tab_header_lay.setSpacing(10)
            central_lay.addWidget(tab_header, stretch=0)

            self.tabs = QTabBar()
            self.tabs.setObjectName("preTabs")
            self.tabs.setShape(QTabBar.Shape.RoundedNorth)
            self.tabs.setExpanding(False)
            self.tabs.setDrawBase(False)
            self.tabs.setUsesScrollButtons(False)
            self.tabs.setElideMode(Qt.ElideNone)
            self.tabs.setProperty("activeGroup", True)
            self.tabs.setToolTip("Pre program set up")
            tab_header_lay.addWidget(self.tabs, stretch=1)
            tab_header_lay.addStretch(1)

            self.ops_tabs = QTabBar()
            self.ops_tabs.setObjectName("opsTabs")
            self.ops_tabs.setShape(QTabBar.Shape.RoundedNorth)
            self.ops_tabs.setExpanding(False)
            self.ops_tabs.setDrawBase(False)
            self.ops_tabs.setUsesScrollButtons(False)
            self.ops_tabs.setElideMode(Qt.ElideNone)
            self.ops_tabs.setProperty("activeGroup", False)
            self.ops_tabs.setToolTip("Mid program operation")
            tab_header_lay.addWidget(self.ops_tabs, stretch=0)

            self.page_stack = QStackedWidget()
            self.page_stack.setObjectName("mainPageStack")
            central_lay.addWidget(self.page_stack, stretch=1)
            self.setCentralWidget(central)

            self.setup_tab = QWidget()
            self.materials_tab = QWidget()
            self.vars_tab = QWidget()
            self.help_tab = QWidget()
            self.run_tab = QWidget()
            self.recalc_tab = QWidget()
            self.results_tab = QWidget()

            self._pre_tab_pages: List[QWidget] = []
            self._ops_tab_pages: List[QWidget] = []
            self._page_to_pre_index: Dict[QWidget, int] = {}
            self._page_to_ops_index: Dict[QWidget, int] = {}
            self._active_page: Optional[QWidget] = None

            for page, label in (
                (self.setup_tab, "Setup"),
                (self.materials_tab, "Material Limitations"),
                (self.vars_tab, "Advanced Settings"),
                (self.help_tab, "Help"),
            ):
                tab_index = self.tabs.addTab(label)
                self.page_stack.addWidget(page)
                self._pre_tab_pages.append(page)
                self._page_to_pre_index[page] = tab_index

            for page, label in (
                (self.run_tab, "Run"),
                (self.recalc_tab, "Recalc"),
                (self.results_tab, "Results"),
            ):
                tab_index = self.ops_tabs.addTab(label)
                self.page_stack.addWidget(page)
                self._ops_tab_pages.append(page)
                self._page_to_ops_index[page] = tab_index
            self.tabs.setMinimumWidth(self.tabs.sizeHint().width())
            self.ops_tabs.setMinimumWidth(self.ops_tabs.sizeHint().width())

            self._build_setup_tab()
            self._build_materials_tab()
            self._build_vars_tab()
            self._build_help_tab()
            self._build_run_tab()
            self._build_recalc_tab()
            self._build_results_tab()
            self._build_menu()
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self)
            self.tabs.tabBarClicked.connect(self._on_tab_changed)
            self.ops_tabs.tabBarClicked.connect(self._on_ops_tab_changed)
            self._show_page(self.setup_tab, confirm_material=False)

            if getattr(args, "run_settings", ""):
                try:
                    rs_path = os.path.abspath(args.run_settings)
                    ctx = _read_json(rs_path)
                    ctx["run_settings_path"] = rs_path
                    if "user_trunk_enabled" not in ctx:
                        ctx["user_trunk_enabled"] = 0
                    if "strict_user_trunk_materials" not in ctx:
                        ctx["strict_user_trunk_materials"] = 0
                    _write_json(rs_path, ctx)

                    self.ctx = ctx
                    self._log(f"Loaded run_settings.json for resume:\n  {rs_path}")
                    self._prefill_from_ctx(ctx)
                    self._refresh_inbox_status()
                    self._update_run_summary()
                    self._show_page(self.run_tab, confirm_material=False)
                except Exception as e:
                    self._error(f"Failed to load run_settings.json: {e}")

        def _install_gui_style(self) -> None:
            self.setStyleSheet(
                """
                QMainWindow { background: #e7f5f2; }
                QWidget { font-size: 10pt; color: #102d35; }
                QLabel#appBanner {
                    background: #003943;
                    border: 1px solid #2bbcb3;
                    border-radius: 14px;
                    color: #ffffff;
                    font-size: 24pt;
                    font-weight: 900;
                }
                QStackedWidget#mainPageStack {
                    border: 1px solid #b8deda;
                    border-radius: 12px;
                    background: #fbfffd;
                }
                QTabWidget::pane {
                    border: 1px solid #b8deda;
                    border-radius: 12px;
                    background: #fbfffd;
                    top: -1px;
                }
                QTabBar#preTabs::tab, QTabBar#opsTabs::tab {
                    padding: 10px 18px;
                    margin-right: 4px;
                    min-height: 28px;
                    background: #d8eee9;
                    color: #0e4550;
                    border: 1px solid #b8deda;
                    border-top-left-radius: 9px;
                    border-top-right-radius: 9px;
                }
                QTabBar#preTabs[activeGroup="true"]::tab:selected,
                QTabBar#opsTabs[activeGroup="true"]::tab:selected {
                    font-weight: 700;
                    background: #fbfffd;
                    color: #003943;
                    border-color: #00a6a6;
                    border-bottom-color: #fbfffd;
                }
                QTabBar::tab {
                    padding: 10px 18px;
                    margin-right: 4px;
                    border-top-left-radius: 9px;
                    border-top-right-radius: 9px;
                    background: #d8eee9;
                    color: #0e4550;
                }
                QTabBar::tab:selected {
                    font-weight: 700;
                    background: #fbfffd;
                    color: #003943;
                    border: 1px solid #00a6a6;
                    border-bottom: 1px solid #fbfffd;
                }
                QTabBar#preTabs[activeGroup="false"]::tab:selected,
                QTabBar#opsTabs[activeGroup="false"]::tab:selected {
                    font-weight: 400;
                    background: #d8eee9;
                    color: #0e4550;
                    border: 1px solid #b8deda;
                    border-bottom-color: #b8deda;
                }
                QGroupBox {
                    font-weight: 700;
                    border: 1px solid #c4e5dc;
                    border-radius: 12px;
                    margin-top: 14px;
                    padding: 14px;
                    background: #fbfffd;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 14px;
                    padding: 0 6px;
                    color: #003943;
                }
                QFrame[card="true"] {
                    background: #fbfffd;
                    border: 1px solid #c4e5dc;
                    border-radius: 12px;
                }
                QLabel[muted="true"] { color: #526f72; font-weight: 400; }
                QLabel[sectionTitle="true"] { color: #003943; font-size: 12pt; font-weight: 800; }
                QLabel[small="true"] { color: #5d7b7e; font-size: 8.5pt; }
                QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                    background: #ffffff;
                    border: 1px solid #b8deda;
                    border-radius: 6px;
                    padding: 5px 7px;
                    min-height: 24px;
                }
                QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                    border: 1px solid #00a6a6;
                    background: #f3fffc;
                }
                QTextEdit, QListWidget, QTableWidget {
                    background: #f7fffc;
                    border: 1px solid #c4e5dc;
                    border-radius: 8px;
                    selection-background-color: #c9f3ee;
                }
                QHeaderView::section {
                    background: #dff3ef;
                    color: #093d47;
                    padding: 7px;
                    border: none;
                    border-right: 1px solid #b8deda;
                    font-weight: 700;
                }
                QProgressBar {
                    border: 1px solid #b8deda;
                    border-radius: 8px;
                    background: #e1f2ef;
                    text-align: center;
                    min-height: 18px;
                }
                QProgressBar::chunk {
                    border-radius: 7px;
                    background: #00a884;
                }
                QPushButton {
                    background: #ffffff;
                    color: #0e4550;
                    border: 1px solid #b8deda;
                    border-radius: 7px;
                    padding: 7px 12px;
                }
                QPushButton:hover { background: #ecfbf8; border-color: #00a6a6; }
                QPushButton[primary="true"] {
                    background: #008f8a;
                    color: white;
                    border: 1px solid #008f8a;
                    border-radius: 8px;
                    padding: 8px 14px;
                    font-weight: 800;
                }
                QPushButton[primary="true"]:hover { background: #00717a; }
                QPushButton[danger="true"] {
                    background: #fff1f0;
                    color: #9f1d1d;
                    border: 1px solid #f1b0b0;
                    border-radius: 8px;
                    padding: 8px 14px;
                    font-weight: 700;
                }
                """
            )

        def _scrollable_tab_layout(self, tab: QWidget) -> Tuple[QVBoxLayout, QVBoxLayout]:
            outer = QVBoxLayout(tab)
            outer.setContentsMargins(12, 12, 12, 12)
            outer.setSpacing(10)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            inner = QWidget()
            inner_lay = QVBoxLayout(inner)
            inner_lay.setContentsMargins(0, 0, 0, 0)
            inner_lay.setSpacing(10)
            scroll.setWidget(inner)
            outer.addWidget(scroll, stretch=1)
            return outer, inner_lay

        def _add_tab_header(self, layout: QVBoxLayout, title: str, subtitle: str, next_action: str = "") -> QLabel:
            box = QFrame()
            box.setProperty("card", True)
            box_lay = QVBoxLayout(box)
            box_lay.setContentsMargins(16, 13, 16, 13)
            box_lay.setSpacing(6)
            title_lbl = QLabel(title)
            title_lbl.setProperty("sectionTitle", True)
            box_lay.addWidget(title_lbl)
            desc = QLabel(subtitle)
            desc.setWordWrap(True)
            desc.setProperty("muted", True)
            box_lay.addWidget(desc)
            prompt = QLabel(next_action)
            prompt.setWordWrap(True)
            prompt.setStyleSheet("color: #1f5fa8; font-weight: 700;")
            if next_action:
                box_lay.addWidget(prompt)
            layout.addWidget(box)
            return prompt

        def _combo_value(self, combo: QComboBox, default: str = "") -> str:
            try:
                data = combo.currentData()
                if data not in (None, ""):
                    return str(data)
            except Exception:
                pass
            return str(combo.currentText() or default).strip()

        def _set_combo_value(self, combo: QComboBox, value: str) -> None:
            value = str(value or "").strip()
            for i in range(combo.count()):
                data = combo.itemData(i)
                if str(data or "").strip().upper() == value.upper():
                    combo.setCurrentIndex(i)
                    return
                if combo.itemText(i).strip().upper() == value.upper():
                    combo.setCurrentIndex(i)
                    return

        def _disable_wheel_changes(self, widget: QWidget) -> None:
            try:
                widget.installEventFilter(self)
                widget.setFocusPolicy(Qt.StrongFocus)
                self._blocked_wheel_widgets.append(widget)
            except Exception:
                pass

        def eventFilter(self, obj: QObject, event: QEvent) -> bool:
            try:
                if event.type() == QEvent.Wheel:
                    if isinstance(obj, QComboBox) or obj in getattr(self, "_blocked_wheel_widgets", []):
                        event.ignore()
                        return True
            except Exception:
                pass
            return super().eventFilter(obj, event)

        def _material_behavior_text(self) -> str:
            if not hasattr(self, "respect_material_limits") or not self.respect_material_limits.isChecked():
                return "Report only"
            mode = "Strict cap"
            if hasattr(self, "material_enforce_mode") and self.material_enforce_mode.currentData() == "maximize_coverage":
                mode = "Maximize coverage"
            return f"Enforced: {mode}"

        def _route_display_text(self) -> str:
            mode = self._combo_value(self.feeder_route_mode, "CROW_FLIES") if hasattr(self, "feeder_route_mode") else "CROW_FLIES"
            return "Follow roads" if mode == "ROAD_CONSTRAINED" else "Direct routing"

        def _feeder_generation_display_text(self) -> str:
            mode = self._combo_value(self.feeder_generation_mode, "RPCST_C") if hasattr(self, "feeder_generation_mode") else "RPCST_C"
            return "Density spine" if mode == "DENSITY_SPINE" else "Current method"

        def _trunk_display_text(self) -> str:
            mode = self._combo_value(self.trunk_source, "AUTO") if hasattr(self, "trunk_source") else "AUTO"
            return "Use my trunk line" if mode == "USER_INPUT" else "Automatic trunk generation"

        def _refresh_workflow_summary(self) -> None:
            if not hasattr(self, "workflow_summary"):
                return
            prepared = bool(isinstance(self.ctx, dict) and self.ctx.get("run_settings_path"))
            inputs = "Ready" if prepared else "Needs setup"
            materials = self._material_behavior_text() if hasattr(self, "respect_material_limits") else "Report only"
            run_state = "Ready" if prepared else "Prepare first"
            results = "Available" if isinstance(self.ctx, dict) and self.ctx.get("final_dir") else "None yet"
            setup = (
                f"{self._feeder_generation_display_text()}, {self._route_display_text()}"
                if hasattr(self, "feeder_route_mode")
                else "Not configured"
            )

            def _pill(label: str, value: str, bg: str) -> str:
                return (
                    f'<span style="background:{bg}; color:#ffffff; border-radius:10px; '
                    f'padding:4px 9px; white-space:nowrap;">{label}: {value}</span>'
                )

            self.workflow_summary.setTextFormat(Qt.RichText)
            self.workflow_summary.setText(
                " ".join(
                    [
                        _pill("1 Inputs", inputs, "#2f7d4f" if prepared else "#8a6d22"),
                        _pill("2 Setup", setup, "#315b8d"),
                        _pill("3 Materials", materials, "#2f7d4f" if str(materials).startswith("Enforced") else "#8a6d22"),
                        _pill("4 Run", run_state, "#315b8d" if prepared else "#6d7685"),
                        _pill("5 Results", results, "#2f7d4f" if results == "Available" else "#6d7685"),
                    ]
                )
            )

        def _mark_material_dirty(self) -> None:
            if getattr(self, "_suppress_dirty", False):
                return
            self._material_dirty = True
            if hasattr(self, "material_msg"):
                self.material_msg.setText("Unsaved material changes. Click Save material limitations before running or leaving this tab.")

        def _material_control_changed(self) -> None:
            self._mark_material_dirty()
            self._update_material_summary()

        def _confirm_save_material_changes(self) -> bool:
            if not getattr(self, "_material_dirty", False):
                return True
            reply = QMessageBox.question(
                self,
                "Unsaved material changes",
                "You changed material limitations but have not saved them.\n\nSave these changes before leaving this tab?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Save,
            )
            if reply == QMessageBox.Save:
                self._save_material_params_clicked()
                return not getattr(self, "_material_dirty", False)
            if reply == QMessageBox.Discard:
                self._material_dirty = False
                self._refresh_material_widgets_from_params()
                return True
            return False

        def _set_active_tab_group(self, group_name: str) -> None:
            for bar, is_active in (
                (self.tabs, group_name == "pre"),
                (self.ops_tabs, group_name == "ops"),
            ):
                bar.setProperty("activeGroup", is_active)
                bar.style().unpolish(bar)
                bar.style().polish(bar)
                bar.update()

        def _show_page(self, page: QWidget, *, confirm_material: bool = True) -> bool:
            if getattr(self, "_tab_change_guard", False):
                return False
            active_page = getattr(self, "_active_page", None)
            if confirm_material and active_page is self.materials_tab and page is not self.materials_tab:
                if not self._confirm_save_material_changes():
                    self._tab_change_guard = True
                    try:
                        self.tabs.setCurrentIndex(self._page_to_pre_index[self.materials_tab])
                        self.ops_tabs.setCurrentIndex(-1)
                    finally:
                        self._tab_change_guard = False
                    return False

            self._tab_change_guard = True
            try:
                self.page_stack.setCurrentWidget(page)
                if page in self._page_to_pre_index:
                    self._set_active_tab_group("pre")
                    self.tabs.setCurrentIndex(self._page_to_pre_index[page])
                    self.ops_tabs.setCurrentIndex(-1)
                    self._last_tab_index = self._page_to_pre_index[page]
                elif page in self._page_to_ops_index:
                    self._set_active_tab_group("ops")
                    self.tabs.setCurrentIndex(-1)
                    self.ops_tabs.setCurrentIndex(self._page_to_ops_index[page])
            finally:
                self._tab_change_guard = False
            self._active_page = page
            return True

        def _on_tab_changed(self, index: int) -> None:
            if getattr(self, "_tab_change_guard", False) or index < 0:
                return
            if index < len(getattr(self, "_pre_tab_pages", [])):
                self._show_page(self._pre_tab_pages[index])

        def _on_ops_tab_changed(self, index: int) -> None:
            if getattr(self, "_tab_change_guard", False) or index < 0:
                return
            if index < len(getattr(self, "_ops_tab_pages", [])):
                self._show_page(self._ops_tab_pages[index])

        def _update_run_summary(self) -> None:
            prepared = bool(isinstance(self.ctx, dict) and self.ctx.get("run_settings_path"))
            if hasattr(self, "run_readiness"):
                if prepared:
                    self.run_readiness.setText(
                        "Run Readiness\n"
                        "✓ Project/run_settings.json is prepared or loaded.\n"
                        "✓ Review input status on Setup before starting.\n"
                        f"• Material limits: {self._material_behavior_text() if hasattr(self, 'respect_material_limits') else 'Report only'}."
                    )
                    self.run_readiness.setStyleSheet("background: #ecf8f0; color: #124d2d; padding: 12px 14px; border: 1px solid #b8dfc6; border-radius: 12px;")
                else:
                    self.run_readiness.setText(
                        "Run Readiness\n"
                        "Prepare a new run or load an existing run_settings.json before starting."
                    )
                    self.run_readiness.setStyleSheet("background: #fff8e5; color: #624300; padding: 12px 14px; border: 1px solid #ead08b; border-radius: 12px;")
            if hasattr(self, "run_summary"):
                project = str((self.ctx or {}).get("project_name") or (self.project_name.text().strip() if hasattr(self, "project_name") else "") or "(not prepared)")
                no_go = "Used" if hasattr(self, "use_no_go") and self.use_no_go.isChecked() else "Ignored"
                self.run_summary.setText(
                    "Run Summary\n"
                    f"Project: {project}\n"
                    f"Trunk source: {self._trunk_display_text() if hasattr(self, 'trunk_source') else 'Automatic trunk generation'}\n"
                    f"No-go zones: {no_go}\n"
                    f"Material behavior: {self._material_behavior_text() if hasattr(self, 'respect_material_limits') else 'Report only'}"
                )
            self._refresh_workflow_summary()

        def _build_menu(self) -> None:
            bar = self.menuBar()
            file_menu = bar.addMenu("File")

            act_open = QAction("Open run_settings.json (Resume)…", self)
            act_open.triggered.connect(self._action_open_run_settings)
            file_menu.addAction(act_open)

            act_quit = QAction("Quit", self)
            act_quit.triggered.connect(self.close)
            file_menu.addAction(act_quit)

            act_credits = QAction("Credits", self)
            act_credits.triggered.connect(self._action_show_credits)
            bar.addAction(act_credits)

        def _log(self, s: str, *, count_as_activity: bool = True) -> None:
            ts = time.strftime("%H:%M:%S")
            self.log.append(f"[{ts}] {s}")
            if count_as_activity:
                self._mark_run_activity("log")

        def _mark_run_activity(self, source: str = "") -> None:
            now = time.time()
            self._run_last_activity_ts = now
            if source != "watchdog-pong":
                self._run_watchdog_ping_pending_ts = 0.0

        def _format_elapsed(self, seconds: float) -> str:
            total = max(0, int(seconds))
            hours, rem = divmod(total, 3600)
            mins, secs = divmod(rem, 60)
            if hours > 0:
                return f"{hours:d}:{mins:02d}:{secs:02d}"
            return f"{mins:02d}:{secs:02d}"

        def _current_run_stage_label(self) -> str:
            return self._run_watchdog_stage_label or self.lbl_stage.text().replace("Stage: ", "").strip() or "current stage"

        def _emit_periodic_run_status(self, now: Optional[float] = None) -> None:
            if now is None:
                now = time.time()
            stage_label = self._current_run_stage_label()
            elapsed_s = max(0.0, now - float(self._run_started_ts or now))
            stage_elapsed_s = max(0.0, now - float(self._run_stage_started_ts or now))
            idle_s = max(0.0, now - float(self._run_last_activity_ts or now))
            worker_thread_alive = bool(self.worker_thread and self.worker_thread.isRunning())
            self._log(
                f"Run still active: elapsed {self._format_elapsed(elapsed_s)}; "
                f"stage {stage_label} for {self._format_elapsed(stage_elapsed_s)}; "
                f"last update {self._format_elapsed(idle_s)} ago; "
                f"worker thread {'running' if worker_thread_alive else 'stopped'}.",
                count_as_activity=False,
            )

        def _start_run_watchdog(self) -> None:
            now = time.time()
            self._run_started_ts = now
            self._run_stage_started_ts = now
            self._run_last_activity_ts = now
            self._run_watchdog_last_notice_ts = 0.0
            self._run_watchdog_ping_pending_ts = 0.0
            self._run_watchdog_last_pong_ts = 0.0
            self._run_last_status_log_ts = now
            self._run_watchdog_stage_label = ""
            self._run_waiting_for_user_input = False
            if not self._run_watchdog_timer.isActive():
                self._run_watchdog_timer.start()

        def _stop_run_watchdog(self) -> None:
            try:
                self._run_watchdog_timer.stop()
            except Exception:
                pass
            self._run_watchdog_ping_pending_ts = 0.0
            self._run_last_status_log_ts = 0.0
            self._run_waiting_for_user_input = False

        def _check_run_watchdog(self) -> None:
            if not self.worker or not self.worker_thread:
                return
            if not self.worker_thread.isRunning():
                return
            if self._run_waiting_for_user_input:
                return

            now = time.time()
            last_activity = float(self._run_last_activity_ts or 0.0)
            if last_activity <= 0:
                self._run_last_activity_ts = now
                return

            idle_s = max(0.0, now - last_activity)
            idle_threshold_s = 60.0
            ping_timeout_s = 10.0
            repeat_notice_s = 60.0
            periodic_status_s = 30.0
            stage_label = self._current_run_stage_label()

            if (now - float(self._run_last_status_log_ts or 0.0)) >= periodic_status_s:
                self._emit_periodic_run_status(now)
                self._run_last_status_log_ts = now

            if idle_s < idle_threshold_s:
                return

            ping_pending_ts = float(self._run_watchdog_ping_pending_ts or 0.0)
            worker_thread_alive = bool(self.worker_thread and self.worker_thread.isRunning())
            if ping_pending_ts <= 0.0:
                mins = idle_s / 60.0
                self._log(
                    f"No run updates for {mins:.1f} minutes. The worker thread is still running in {stage_label}. "
                    f"Checking whether the program is still responsive..."
                , count_as_activity=False)
                self._run_watchdog_ping_pending_ts = time.time()
                try:
                    self.worker_heartbeat_request.emit()
                except Exception as e:
                    self._log(f"WARNING: run responsiveness check could not be sent: {e}", count_as_activity=False)
                    self._run_watchdog_ping_pending_ts = 0.0
                return

            ping_age_s = max(0.0, now - ping_pending_ts)
            if ping_age_s < ping_timeout_s:
                return

            if (now - float(self._run_watchdog_last_notice_ts or 0.0)) < repeat_notice_s:
                return

            self._run_watchdog_last_notice_ts = now
            mins = idle_s / 60.0
            self._log(
                f"Still no run updates for {mins:.1f} minutes. "
                f"{'The worker thread is still running, ' if worker_thread_alive else ''}"
                f"but the current stage did not answer the responsiveness check. "
                f"It may still be busy in {stage_label}, or it may be stuck there."
            , count_as_activity=False)

        @Slot(float)
        def _on_worker_heartbeat(self, ts: float) -> None:
            self._run_watchdog_last_pong_ts = float(ts or time.time())
            stage_label = self._current_run_stage_label()
            self._mark_run_activity("watchdog-pong")
            self._log(f"Worker heartbeat received. The run is still active in {stage_label}.", count_as_activity=False)

        def _error(self, s: str) -> None:
            QMessageBox.critical(self, "Error", s)

        def _info(self, s: str) -> None:
            QMessageBox.information(self, "Info", s)

        def _action_show_credits(self) -> None:
            QMessageBox.information(self, "Credits", CREDITS_MESSAGE)

        def _load_global_params(self) -> None:
            tmp_ctx = {"program_root": self.base["program_root"]}
            params, _changed, _ = s01.enforce_parameters(tmp_ctx, allow_create=True)
            self.params = dict(params)

        def _save_global_params(self) -> None:
            s01.write_parameters_txt(self.params_path, self.params)

        def _open_folder(self, folder: str) -> None:
            folder = os.path.abspath(folder)
            if not os.path.isdir(folder):
                self._error(f"Folder not found:\n{folder}")
                return
            try:
                if sys.platform.startswith("win"):
                    os.startfile(folder)  # type: ignore[attr-defined]
                elif sys.platform == "darwin":
                    import subprocess
                    subprocess.run(["open", folder], check=False)
                else:
                    import subprocess
                    subprocess.run(["xdg-open", folder], check=False)
            except Exception as e:
                self._error(f"Could not open folder:\n{folder}\n\n{e}")

        # -----------------------------
        # Variable descriptions (plain English)
        # -----------------------------

        def _plain_english_param_desc(self, name: str, sch: Dict[str, Any]) -> str:
            """
            Display-only description improvements (does not change Stage 1 schema or validation).
            - Uses hand-written overrides where available
            - Otherwise uses schema description/help if present, plus small clarifications
            - Otherwise generates a readable description from the variable name and constraints
            """
            user_help = core_spec.get_user_parameter_plain_help(name, "")
            if user_help:
                base = user_help
                extra_bits: List[str] = []
                if isinstance(sch.get("type"), str):
                    t = sch["type"].strip().lower()
                    if t in ("int", "integer"):
                        extra_bits.append("Expected a whole number.")
                    elif t in ("float", "number"):
                        extra_bits.append("Expected a number.")
                    elif t in ("bool", "boolean"):
                        extra_bits.append("Expected true/false (on/off).")

                if "min" in sch or "max" in sch:
                    mn = sch.get("min", None)
                    mx = sch.get("max", None)
                    if mn is not None and mx is not None:
                        extra_bits.append(f"Allowed range: {mn} to {mx}.")
                    elif mn is not None:
                        extra_bits.append(f"Minimum allowed value: {mn}.")
                    elif mx is not None:
                        extra_bits.append(f"Maximum allowed value: {mx}.")

                if "choices" in sch and isinstance(sch.get("choices"), list) and sch["choices"]:
                    extra_bits.append(f"Allowed values: {', '.join([str(c) for c in sch['choices']])}.")
                return base.rstrip() + (" " + " ".join(extra_bits) if extra_bits else "")

            overrides: Dict[str, str] = {
                "crs_epsg": "The coordinate reference system to use for all calculations. This should be a UTM EPSG code (e.g. 32636).",
                "utm_zone_code": "Your UTM zone (e.g. 36N or 35S). Used to determine the correct projected CRS for distance calculations.",
                "road_corr_m": "How far (in metres) the trunk/feeder routing is allowed to deviate from the roads layer in road-aware mode.",
                "max_turn_deg": "Maximum turning angle allowed when simplifying or routing lines. Lower values force smoother routes with fewer sharp bends.",
                "min_angle_deg": "Minimum allowed bend angle when extending feeder chains. Higher values enforce straighter feeder routes and reduce zig-zag turns.",
                "max_highway_crossings": "Maximum number of times a route is allowed to cross highways (only applies if highway constraints are enabled).",
                "use_highways_constraint": "If enabled, the program uses the optional highways layer to limit route crossings.",
                "trunk_cluster_k": "How many customer clusters to split into for AUTO trunk planning (K = 2 to 5). This affects the trunk layout.",
                "trg_sel": "How the program chooses the trunk target direction/area: either weighted priority or pure density.",
                "user_trunk_enabled": "If enabled, you provide your own trunk line shapefile instead of AUTO trunk generation.",
                "trunk_tag_mode": "How trunk/feeder line tags are assigned. 'PROGRAM' means the program assigns them automatically.",
            }

            if name in overrides:
                return overrides[name]

            base = str(sch.get("description") or sch.get("help") or "").strip()
            if base:
                # Light “plain English” tweaks without changing meaning
                base = base.replace("EPSG", "EPSG code")
                base = base.replace("m)", "metres)")
                base = base.replace("m,", "metres,")
                base = base.replace(" m ", " metres ")
                base = base.replace("km", "kilometres")
                base = base.replace("deg", "degrees")
            else:
                pretty = name.replace("_", " ").strip()
                base = f"Controls '{pretty}'."

            # Add constraints if available (helps explain what the value is used like)
            extra_bits: List[str] = []
            if isinstance(sch.get("type"), str):
                t = sch["type"].strip().lower()
                if t in ("int", "integer"):
                    extra_bits.append("Expected a whole number.")
                elif t in ("float", "number"):
                    extra_bits.append("Expected a number.")
                elif t in ("bool", "boolean"):
                    extra_bits.append("Expected true/false (on/off).")

            if "min" in sch or "max" in sch:
                mn = sch.get("min", None)
                mx = sch.get("max", None)
                if mn is not None and mx is not None:
                    extra_bits.append(f"Allowed range: {mn} to {mx}.")
                elif mn is not None:
                    extra_bits.append(f"Minimum allowed value: {mn}.")
                elif mx is not None:
                    extra_bits.append(f"Maximum allowed value: {mx}.")

            if "choices" in sch and isinstance(sch.get("choices"), list) and sch["choices"]:
                extra_bits.append(f"Allowed values: {', '.join([str(c) for c in sch['choices']])}.")

            if extra_bits:
                return base.rstrip() + " " + " ".join(extra_bits)

            return base

        def _build_setup_tab(self) -> None:
            _outer, lay = self._scrollable_tab_layout(self.setup_tab)
            self._add_tab_header(
                lay,
                "Setup",
                "Configure the project, input files, routing behavior, and run mode.",
                "Next recommended action: confirm the input statuses, then prepare a new run.",
            )

            run_settings_explain = QLabel(
                "About run_settings.json:\n"
                "• NEW RUN: this GUI automatically creates run_settings.json inside projects/<Project>_Project/\n"
                "• RESUME: you can optionally load an existing run_settings.json (File → Open…)\n"
                "You generally do not need to touch run_settings.json manually."
            )
            run_settings_explain.setWordWrap(True)
            run_settings_explain.setStyleSheet("color: #333;")
            lay.addWidget(run_settings_explain)

            box = QGroupBox("New run configuration")
            form = QFormLayout(box)
            form.setVerticalSpacing(9)

            def _section(title: str, note: str = "") -> None:
                section = QLabel(title)
                section.setProperty("sectionTitle", True)
                form.addRow(section)
                if note:
                    note_label = QLabel(note)
                    note_label.setWordWrap(True)
                    note_label.setProperty("muted", True)
                    form.addRow("", note_label)

            _section("Project", "Name the project and create or resume its run settings.")
            self.project_name = QLineEdit()
            self.project_name.setPlaceholderText("ProjectName")
            self.project_name.setToolTip("Short project name used to create the project folder and run settings.")
            form.addRow("Project name:", self.project_name)

            _section("Feeder generation", "Choose how Stage 6 creates feeder lines. Current method preserves historical behavior. Density spine is usually better for messy dense settlements because it builds shared corridors through high-customer bands.")
            self.feeder_generation_mode = QComboBox()
            self.feeder_generation_mode.addItem("Current method - RPCST-C cost-scored feeder graph", "RPCST_C")
            self.feeder_generation_mode.addItem("Density spine - shared corridors through dense customer bands", "DENSITY_SPINE")
            self._set_combo_value(self.feeder_generation_mode, "RPCST_C")
            self.feeder_generation_mode.setToolTip("Use Current method for unchanged old behavior. Try Density spine when feeder coverage is weak in dense, messy customer layouts.")
            form.addRow("Feeder generation method:", self.feeder_generation_mode)

            self.feeder_generation_help = QLabel(
                "Best choice: Current method for continuity and road/cost-heavy designs; Density spine for Sitaka-style dense clusters where the old method misses too many customers."
            )
            self.feeder_generation_help.setWordWrap(True)
            self.feeder_generation_help.setStyleSheet("color: #444;")
            form.addRow("", self.feeder_generation_help)

            self.feeder_route_mode = QComboBox()
            self.feeder_route_mode.addItem("Direct routing — shortest practical routes", "CROW_FLIES")
            self.feeder_route_mode.addItem("Follow roads — keep feeders near road corridors", "ROAD_CONSTRAINED")
            self._set_combo_value(self.feeder_route_mode, "CROW_FLIES")
            form.addRow("Feeder route style:", self.feeder_route_mode)

            self.feeder_road_help = QLabel(
                "ROAD_CONSTRAINED: feeders are generated inside a road corridor.\n"
                "Primary corridor = preferred distance from roads.\n"
                "Buffer = additional tolerance band around the primary corridor."
            )
            self.feeder_road_help.setWordWrap(True)
            self.feeder_road_help.setStyleSheet("color: #444;")
            form.addRow("", self.feeder_road_help)

            self.feeder_primary_corr = QDoubleSpinBox()
            self._disable_wheel_changes(self.feeder_primary_corr)
            self.feeder_primary_corr.setRange(0.0, 500.0)
            self.feeder_primary_corr.setDecimals(2)
            self.feeder_primary_corr.setSingleStep(1.0)
            try:
                self.feeder_primary_corr.setValue(float((self.params.get("road_corr_m", 10.0) if isinstance(self.params, dict) else 10.0) or 10.0))
            except Exception:
                self.feeder_primary_corr.setValue(10.0)
            self.feeder_primary_corr.setToolTip("Preferred distance from roads when road-constrained routing is enabled.")
            form.addRow("Preferred road corridor (m):", self.feeder_primary_corr)

            self.feeder_corr_buffer = QDoubleSpinBox()
            self._disable_wheel_changes(self.feeder_corr_buffer)
            self.feeder_corr_buffer.setRange(0.0, 500.0)
            self.feeder_corr_buffer.setDecimals(2)
            self.feeder_corr_buffer.setSingleStep(1.0)
            try:
                self.feeder_corr_buffer.setValue(float((self.params.get("road_dev_m", 10.0) if isinstance(self.params, dict) else 10.0) or 10.0))
            except Exception:
                self.feeder_corr_buffer.setValue(10.0)
            self.feeder_corr_buffer.setToolTip("Additional tolerance around the primary road corridor. Larger values allow more routing flexibility.")
            form.addRow("Road corridor buffer (m):", self.feeder_corr_buffer)


            # -----------------------------
            # NO-GO ZONES (NEW)
            # -----------------------------
            _section("No-go zones", "Optional exclusion areas that can block poles, or block both poles and overhead crossings.")
            self.use_no_go = QCheckBox("Respect No-go zones (requires inbox_inputs/no_go_zones)")
            self.use_no_go.setToolTip("When enabled, the no-go zone input controls where poles and lines may be placed.")
            form.addRow("", self.use_no_go)

            self.no_go_mode = QComboBox()
            self.no_go_mode.addItem("Allow line crossings — no poles inside zones", "NO_POLES_ALLOW_CROSS")
            self.no_go_mode.addItem("Strict — no poles and no overhead line crossings", "NO_POLES_NO_CROSS")
            self.no_go_mode.setEnabled(False)
            form.addRow("No-go zone interaction:", self.no_go_mode)

            _section("Material behavior", "Choose whether stock limits are report-only or enforced by trimming.")
            self.respect_material_limits = QCheckBox("Respect material limitations")
            self.respect_material_limits.setToolTip("When off, shortages are reported only. When on, the finished network is trimmed to fit stock limits.")
            try:
                mat_mode0 = str((self.params or {}).get("material_mode", "warn_only") or "warn_only").strip().lower()
                self.respect_material_limits.setChecked(mat_mode0 in ("strict_cap", "maximize_coverage"))
            except Exception:
                self.respect_material_limits.setChecked(False)
            form.addRow("", self.respect_material_limits)

            self.material_limits_help = QLabel(
                "When enabled, the network is generated first and then peripheral branches are trimmed "
                "to fit the stock values entered in the Material Limitations tab. When disabled, limits are reported only."
            )
            self.material_limits_help.setWordWrap(True)
            self.material_limits_help.setStyleSheet("color: #444;")
            form.addRow("", self.material_limits_help)

            self.clear_inputs_after_success = QCheckBox("Clear inbox input files after a successful run")
            self.clear_inputs_after_success.setChecked(True)
            form.addRow("", self.clear_inputs_after_success)

            _section("Trunk source", "Use an automatic trunk or provide your own trunk line input.")
            self.trunk_source = QComboBox()
            self.trunk_source.addItem("Automatic trunk generation", "AUTO")
            self.trunk_source.addItem("Use my trunk line file", "USER_INPUT")
            form.addRow("Trunk source:", self.trunk_source)

            self.strict_user_trunk_materials = QCheckBox("Keep my user trunk strict during material trimming")
            self.strict_user_trunk_materials.setChecked(False)
            form.addRow("", self.strict_user_trunk_materials)

            self.strict_user_trunk_materials_help = QLabel(
                "Only applies when using a user trunk with material limits enabled. "
                "If checked, trimming will only cut feeder branches and will leave the user-supplied trunk untouched."
            )
            self.strict_user_trunk_materials_help.setWordWrap(True)
            self.strict_user_trunk_materials_help.setStyleSheet("color: #444;")
            form.addRow("", self.strict_user_trunk_materials_help)

            _section("Advanced geometry", "Controls that affect path cleanliness and branch acceptance.")
            self.feeder_min_bend_deg = QDoubleSpinBox()
            self._disable_wheel_changes(self.feeder_min_bend_deg)
            self.feeder_min_bend_deg.setRange(0.0, 180.0)
            self.feeder_min_bend_deg.setDecimals(1)
            self.feeder_min_bend_deg.setSingleStep(1.0)
            try:
                _bend0 = self.params.get("min_angle_deg", 150.0) if isinstance(self.params, dict) else 150.0
                self.feeder_min_bend_deg.setValue(float(_bend0 or 150.0))
            except Exception:
                self.feeder_min_bend_deg.setValue(150.0)
            self.feeder_min_bend_deg.setToolTip("Prevents sharp turns in feeder geometry. Higher values create cleaner paths but may reduce customer coverage.")
            form.addRow("Minimum feeder bend angle (deg):", self.feeder_min_bend_deg)

            bend_help = QLabel(
                "If a feeder would need a sharper bend than this angle, that branch stops there. "
                "The planner can start a new feeder branch instead."
            )
            bend_help.setWordWrap(True)
            bend_help.setStyleSheet("color: #444;")
            form.addRow("", bend_help)
            lay.addWidget(box)

            def _settings_changed():
                self.no_go_mode.setEnabled(self.use_no_go.isChecked())
                road_on = (self._combo_value(self.feeder_route_mode, "CROW_FLIES").strip().upper() == "ROAD_CONSTRAINED")
                self.feeder_primary_corr.setEnabled(road_on)
                self.feeder_corr_buffer.setEnabled(road_on)
                self._sync_strict_trunk_material_option()
                self._refresh_inbox_status()
                self._update_material_summary()
                self._update_run_summary()

            self.trunk_source.currentIndexChanged.connect(_settings_changed)
            self.feeder_generation_mode.currentIndexChanged.connect(_settings_changed)
            self.feeder_route_mode.currentIndexChanged.connect(_settings_changed)
            self.use_no_go.stateChanged.connect(_settings_changed)
            self.respect_material_limits.stateChanged.connect(_settings_changed)
           
            inbox_box = QGroupBox("Inbox status (place inputs here before running)")
            inbox_form = QFormLayout(inbox_box)

            self.inbox_rows: Dict[str, Dict[str, Any]] = {}

            for key, display_name in [
                ("inbox_cust", "Customer point file"),
                ("inbox_src", "Power source file"),
                ("inbox_roads", "Roads file"),
                ("inbox_highways", "Highways file"),
                ("inbox_trunk", "Trunk line file"),
                ("inbox_no_go", "No-go zones file"),
            ]:
                row = QWidget()
                hl = QHBoxLayout(row)
                hl.setContentsMargins(0, 0, 0, 0)

                status_lab = QLabel("—")
                status_lab.setAlignment(Qt.AlignCenter)
                status_lab.setMinimumWidth(200)
                _fmt_status_label(status_lab, "#f3f6fa", "#4e5d70")

                btn_open = QPushButton("Open folder")
                btn_open.clicked.connect(lambda _=None, k=key: self._open_folder(self.inbox[k]))

                hl.addWidget(status_lab)
                hl.addWidget(btn_open)

                inbox_form.addRow(display_name + ":", row)
                self.inbox_rows[key] = {"status": status_lab, "open": btn_open}

            btns = QHBoxLayout()
            self.btn_refresh_inbox = QPushButton("Refresh inbox status")
            self.btn_refresh_inbox.clicked.connect(self._refresh_inbox_status)
            btns.addWidget(self.btn_refresh_inbox)
            btns.addStretch(1)
            inbox_form.addRow("", btns)

            lay.addWidget(inbox_box)

            btn_row = QHBoxLayout()
            self.btn_load = QPushButton("Load run_settings.json (Resume)…")
            self.btn_load.clicked.connect(self._action_open_run_settings)
            btn_row.addWidget(self.btn_load)

            self.btn_prepare = QPushButton("Prepare new run (create project + run_settings.json)")
            self.btn_prepare.setProperty("primary", True)
            self.btn_prepare.clicked.connect(self._prepare_new_run)
            btn_row.addWidget(self.btn_prepare)
            btn_row.addStretch(1)
            lay.addLayout(btn_row)

            lay.addStretch(1)

            _settings_changed()
            self._refresh_inbox_status()

        def _material_param_names(self) -> List[str]:
            try:
                return core_spec.get_material_limitation_parameter_names(self.param_schema)
            except Exception:
                return [
                    "material_mode",
                    "max_trunk_cable_m",
                    "max_feeder_cable_m",
                    "max_service_cable_m",
                    "max_poles",
                    "max_trunk_poles",
                    "max_feeder_poles",
                    "max_service_poles",
                    "max_stay_assemblies",
                    "max_customer_meters",
                    "max_pme_kits",
                    "max_surge_arrestor_kits",
                    "cable_waste_pct",
                    "reserve_cable_m",
                    "reserve_poles",
                    "max_1ph_meters",
                    "max_3ph_meters",
                    "max_ready_boards_1ph_16a",
                    "max_ready_boards_1ph_32a",
                    "max_ready_boards_3ph_32a",
                    "max_struts",
                    "max_security_lights",
                ]

        def _param_value_with_alias(self, params: Optional[Dict[str, Any]], name: str, default: Any = 0) -> Any:
            params = params if isinstance(params, dict) else {}
            if name in params:
                return params.get(name)
            try:
                aliases = getattr(core_spec, "PARAMETER_ALIASES", {}) or {}
                for old_name, canonical_name in aliases.items():
                    if canonical_name == name and old_name in params:
                        return params.get(old_name)
            except Exception:
                pass
            return default

        def _build_materials_tab(self) -> None:
            _outer, lay = self._scrollable_tab_layout(self.materials_tab)
            self._add_tab_header(
                lay,
                "Material Limitations",
                "Define available stock and decide whether shortages are report-only or enforced by trimming.",
                "Next recommended action: enter stock limits or leave items marked Unlimited, then save material limitations.",
            )

            intro = QLabel(
                "Define the stock available for this project. Keep the main limits tight, then use the advanced items only when you want BOQ-aware trimming."
            )
            intro.setWordWrap(True)
            intro.setStyleSheet("color: #333;")
            lay.addWidget(intro)

            self.material_summary = QLabel("")
            self.material_summary.setWordWrap(True)
            self.material_summary.setStyleSheet("background: #f8fafc; color: #172033; padding: 12px 14px; border: 1px solid #dce3ec; border-radius: 12px;")
            lay.addWidget(self.material_summary)

            self.material_enforcement_status = QLabel("")
            self.material_enforcement_status.setWordWrap(True)
            self.material_enforcement_status.setStyleSheet("background: #fff8e5; color: #624300; padding: 12px 14px; border: 1px solid #ead08b; border-radius: 12px;")
            lay.addWidget(self.material_enforcement_status)

            policy_box = QGroupBox("Enforcement behaviour")
            policy_form = QFormLayout(policy_box)

            self.material_enforce_mode = QComboBox()
            self.material_enforce_mode.addItem("Strict cap — trim the finished network until stock fits", "strict_cap")
            self.material_enforce_mode.addItem("Maximize coverage — trim the lowest-value peripheral branches first", "maximize_coverage")
            current_mode = str((self.params or {}).get("material_mode", "warn_only") or "warn_only").strip().lower()
            if current_mode == "maximize_coverage":
                self.material_enforce_mode.setCurrentIndex(1)
            else:
                self.material_enforce_mode.setCurrentIndex(0)
            policy_form.addRow("When respected:", self.material_enforce_mode)

            policy_note = QLabel(
                "If “Respect material limitations” is off in Setup, the program writes material reports but does not constrain generation."
            )
            policy_note.setWordWrap(True)
            policy_note.setStyleSheet("color: #444;")
            policy_form.addRow("", policy_note)
            lay.addWidget(policy_box)

            value_box = QGroupBox("Customer prioritisation")
            value_form = QFormLayout(value_box)
            self.customer_value_trim = QCheckBox("Use customer prioritisation in grid generation and trimming")
            self.customer_value_trim.setChecked(int((self.ctx or {}).get("customer_value_trim_enabled", 0) or 0) == 1)
            value_form.addRow("", self.customer_value_trim)

            self.customer_value_summary = QLabel("")
            self.customer_value_summary.setWordWrap(True)
            self.customer_value_summary.setStyleSheet("color: #444;")
            value_form.addRow("", self.customer_value_summary)
            lay.addWidget(value_box)
            self.material_param_widgets: Dict[str, QWidget] = {}
            self.material_unlimited_widgets: Dict[str, QCheckBox] = {}

            for title, note, names in self._material_sections():
                box = QGroupBox(title)
                form = QFormLayout(box)
                if note:
                    note_lbl = QLabel(note)
                    note_lbl.setWordWrap(True)
                    note_lbl.setStyleSheet("color: #555;")
                    form.addRow("", note_lbl)
                for name in names:
                    self._add_material_param_row(form, name)
                lay.addWidget(box)

            btn_row = QHBoxLayout()
            self.btn_material_save = QPushButton("Save material limitations")
            self.btn_material_save.setProperty("primary", True)
            self.btn_material_reload = QPushButton("Reload from parameters.txt")
            btn_row.addWidget(self.btn_material_save)
            btn_row.addWidget(self.btn_material_reload)
            btn_row.addStretch(1)
            footer = QFrame()
            footer.setProperty("card", True)
            footer_lay = QHBoxLayout(footer)
            footer_lay.setContentsMargins(12, 10, 12, 10)
            footer_lay.addLayout(btn_row)
            _outer.addWidget(footer)

            self.material_msg = QLabel("")
            self.material_msg.setWordWrap(True)
            footer_lay.addWidget(self.material_msg, stretch=1)
            lay.addStretch(1)

            self.btn_material_save.clicked.connect(lambda *_: self._save_material_params_clicked())
            self.btn_material_reload.clicked.connect(lambda *_: self._reload_material_params_clicked())
            self.material_enforce_mode.currentIndexChanged.connect(lambda *_: self._material_control_changed())
            self._update_material_summary()

        def _material_sections(self) -> List[Tuple[str, str, List[str]]]:
            return [
                (
                    "Core build limits",
                    "These are the main limits most runs should use.",
                    [
                        "max_trunk_cable_m",
                        "max_feeder_cable_m",
                        "max_service_cable_m",
                        "max_poles",
                    ],
                ),
            ]

        def _add_material_param_row(self, form: QFormLayout, name: str) -> None:
            sch = self.param_schema.get(name, {}) or {}
            typ = str(sch.get("type", "float")).strip().lower()
            current_value = self._param_value_with_alias(self.params, name, sch.get("default", 0))
            if typ in ("int", "integer"):
                widget = QSpinBox()
                self._disable_wheel_changes(widget)
                widget.setRange(0, 2147483647)
                widget.setSingleStep(1)
                try:
                    widget.setValue(int(float(current_value or 0)))
                except Exception:
                    widget.setValue(0)
            else:
                widget = QDoubleSpinBox()
                self._disable_wheel_changes(widget)
                widget.setRange(0.0, 1_000_000_000.0)
                widget.setDecimals(2)
                widget.setSingleStep(10.0 if str(name).endswith("_m") else 1.0)
                try:
                    widget.setValue(float(current_value or 0.0))
                except Exception:
                    widget.setValue(0.0)

            desc_text = self._ui_param_desc(name, sch)
            widget.setToolTip(desc_text)
            self.material_param_widgets[name] = widget

            row = QWidget()
            row_lay = QHBoxLayout(row)
            row_lay.setContentsMargins(0, 0, 0, 0)
            row_lay.setSpacing(8)
            row_lay.addWidget(widget)

            unlimited = QCheckBox("Unlimited")
            try:
                unlimited.setChecked(float(current_value or 0) <= 0.0)
            except Exception:
                unlimited.setChecked(True)
            widget.setEnabled(not unlimited.isChecked())
            unlimited.setToolTip("Tick this when this item should not restrict generation.")
            unlimited.stateChanged.connect(
                lambda state, w=widget: self._set_material_widget_unlimited(w, state)
            )
            unlimited.stateChanged.connect(lambda *_: self._material_control_changed())
            self.material_unlimited_widgets[name] = unlimited
            row_lay.addWidget(unlimited)

            info_btn = QPushButton("?")
            info_btn.setFixedWidth(28)
            info_btn.setToolTip("Explain this limit")
            info_btn.clicked.connect(
                lambda _=None, n=name, d=desc_text: QMessageBox.information(
                    self,
                    self._display_param_name(n),
                    d,
                )
            )
            row_lay.addWidget(info_btn)
            row_lay.addStretch(1)

            if isinstance(widget, QSpinBox):
                widget.valueChanged.connect(lambda *_: self._material_control_changed())
            elif isinstance(widget, QDoubleSpinBox):
                widget.valueChanged.connect(lambda *_: self._material_control_changed())

            label_box = QWidget()
            label_lay = QVBoxLayout(label_box)
            label_lay.setContentsMargins(0, 0, 0, 0)
            label_lay.setSpacing(1)
            label = QLabel(self._display_param_name(name))
            label.setToolTip(desc_text)
            key_label = QLabel(name)
            key_label.setProperty("small", True)
            key_label.setToolTip("Technical parameter key saved to parameters.txt")
            label_lay.addWidget(label)
            label_lay.addWidget(key_label)
            form.addRow(label_box, row)

        def _update_material_summary(self) -> None:
            if not hasattr(self, "material_summary"):
                return
            total = 0
            limited = 0
            unlimited = 0
            for name in getattr(self, "material_param_widgets", {}).keys():
                total += 1
                chk = getattr(self, "material_unlimited_widgets", {}).get(name)
                if chk is not None and chk.isChecked():
                    unlimited += 1
                else:
                    limited += 1
            mode = "Report only"
            if hasattr(self, "respect_material_limits") and self.respect_material_limits.isChecked():
                mode = "Strict cap"
                if hasattr(self, "material_enforce_mode") and self.material_enforce_mode.currentData() == "maximize_coverage":
                    mode = "Maximize coverage"
            self.material_summary.setText(
                f"Mode: {mode}  •  Active limits: {limited}  •  Unlimited items: {unlimited}  •  Total stock controls: {total}"
            )
            if hasattr(self, "material_enforcement_status"):
                if not hasattr(self, "respect_material_limits") or not self.respect_material_limits.isChecked():
                    text = "Report only: stock limits will be written to the reports, but the generated network will not be trimmed to fit them."
                    style = "background: #fff8e5; color: #624300; padding: 12px 14px; border: 1px solid #ead08b; border-radius: 12px;"
                elif limited <= 0:
                    text = "Enforced mode is on, but every stock item is Unlimited. Add at least one limit if you want material trimming to affect the design."
                    style = "background: #fff8e5; color: #624300; padding: 12px 14px; border: 1px solid #ead08b; border-radius: 12px;"
                else:
                    text = f"Enforced: the finished network will be trimmed against {limited} active stock limit(s) using {mode.lower()} behavior."
                    style = "background: #ecf8f0; color: #124d2d; padding: 12px 14px; border: 1px solid #b8dfc6; border-radius: 12px;"
                self.material_enforcement_status.setText(text)
                self.material_enforcement_status.setStyleSheet(style)
            self._refresh_workflow_summary()

        def _customer_value_profiles_path(self) -> str:
            return CV.profiles_path(self.base["program_root"])

        def _load_customer_value_profiles(self) -> List[Dict[str, Any]]:
            return CV.load_profiles(self._customer_value_profiles_path())

        def _save_customer_value_profile(self, profile: Dict[str, Any]) -> None:
            pname = str((profile or {}).get("profile_name", "") or "").strip()
            if not pname:
                return
            profiles = self._load_customer_value_profiles()
            updated: List[Dict[str, Any]] = []
            replaced = False
            for existing in profiles:
                if str(existing.get("profile_name", "") or "").strip() == pname:
                    updated.append(dict(profile))
                    replaced = True
                else:
                    updated.append(existing)
            if not replaced:
                updated.append(dict(profile))
            CV.save_profiles(self._customer_value_profiles_path(), updated)

        def _current_customer_value_config(self, source_ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            ctx = source_ctx if isinstance(source_ctx, dict) else (self.ctx if isinstance(self.ctx, dict) else {})
            mapping = ctx.get("customer_value_value_map")
            return {
                "field_name": str(ctx.get("customer_value_type_field") or "").strip(),
                "value_map": dict(mapping) if isinstance(mapping, dict) else {},
                "profile_name": str(ctx.get("customer_value_profile_name") or "").strip(),
            }

        def _material_limits_active(self) -> bool:
            if not hasattr(self, "respect_material_limits") or not self.respect_material_limits.isChecked():
                return False
            for name, widget in getattr(self, "material_param_widgets", {}).items():
                if name == "material_mode":
                    continue
                unlimited = getattr(self, "material_unlimited_widgets", {}).get(name)
                if unlimited is not None and unlimited.isChecked():
                    continue
                try:
                    if float(widget.value() or 0.0) > 0.0:
                        return True
                except Exception:
                    continue
            return False

        def _update_customer_value_summary(self) -> None:
            if not hasattr(self, "customer_value_summary"):
                return
            enabled = bool(hasattr(self, "customer_value_trim") and self.customer_value_trim.isChecked())
            if hasattr(self, "btn_customer_value_config"):
                self.btn_customer_value_config.setEnabled(enabled)
            ctx = self.ctx if isinstance(self.ctx, dict) else {}
            if not enabled:
                self.customer_value_summary.setText("Disabled. Grid generation and trimming will treat all customers equally.")
                return
            field_name = str(ctx.get("customer_value_type_field") or "").strip()
            profile_name = str(ctx.get("customer_value_profile_name") or "").strip()
            active = int(ctx.get("customer_value_active_for_run", 0) or 0) == 1
            source = str(ctx.get("customer_value_source") or "equal_priority").strip()
            text = "Enabled."
            if field_name:
                text += f" Field: {field_name}."
            if profile_name:
                text += f" Profile: {profile_name}."
            if active:
                text += " Prioritisation is configured for this run."
            elif source:
                text += f" Current fallback/source: {source}."
            self.customer_value_summary.setText(text)

        def _apply_customer_value_settings_to_ctx(self, target_ctx: Dict[str, Any]) -> None:
            target_ctx["customer_value_trim_enabled"] = 1 if (hasattr(self, "customer_value_trim") and self.customer_value_trim.isChecked()) else 0
            target_ctx["customer_value_requested"] = target_ctx["customer_value_trim_enabled"]

        def _confirm_equal_priority_fallback(self, title: str, message: str, *, allow_cancel: bool) -> bool:
            buttons = QMessageBox.Yes | QMessageBox.No
            default = QMessageBox.Yes
            prompt = (
                message
                + "\n\nPress Yes to continue with equal customer priority."
                + ("\nPress No to stop and adjust the customer-value setup." if allow_cancel else "")
            )
            ok = QMessageBox.question(self, title, prompt, buttons, default) == QMessageBox.Yes
            return bool(ok or (not allow_cancel))

        def _configure_customer_value_from_ui(self) -> None:
            if not self.ctx or not self.ctx.get("run_settings_path"):
                self._error("Prepare or load a run first so the program can inspect the customer input layer.")
                return
            if not self._prompt_customer_value_mapping(self.ctx, allow_cancel=False):
                return
            try:
                _write_json(os.path.abspath(self.ctx["run_settings_path"]), self.ctx)
            except Exception:
                pass
            self._update_customer_value_summary()

        def _prompt_customer_value_mapping(
            self,
            ctx: Dict[str, Any],
            *,
            allow_cancel: bool = True,
            force_enable: bool = False,
            dialog_title: str = "Customer Prioritisation Configuration",
            intro_text: Optional[str] = None,
            accept_text: str = "Use this setup",
            cancel_text: str = "Cancel",
            equal_priority_text: str = "",
            require_mapping_on_accept: bool = False,
        ) -> bool:
            if force_enable:
                ctx["customer_value_trim_enabled"] = 1
                ctx["customer_value_requested"] = 1
            else:
                self._apply_customer_value_settings_to_ctx(ctx)
            if int(ctx.get("customer_value_trim_enabled", 0) or 0) != 1:
                ctx["customer_value_active_for_run"] = 0
                ctx["customer_value_source"] = "disabled"
                return True

            cust_path = str(ctx.get("cust_shp") or "").strip()
            if (not cust_path) or (not os.path.exists(cust_path)):
                if not self._confirm_equal_priority_fallback(
                    "Customer prioritisation",
                    "The customer input layer could not be found.",
                    allow_cancel=allow_cancel,
                ):
                    return False
                ctx["customer_value_active_for_run"] = 0
                ctx["customer_value_source"] = "missing_customer_layer"
                ctx["customer_value_type_field"] = ""
                ctx["customer_value_value_map"] = {}
                return True

            try:
                customers = gpd.read_file(cust_path)
            except Exception as exc:
                if not self._confirm_equal_priority_fallback(
                    "Customer prioritisation",
                    f"The customer input layer could not be read.\n\n{exc}",
                    allow_cancel=allow_cancel,
                ):
                    return False
                ctx["customer_value_active_for_run"] = 0
                ctx["customer_value_source"] = "customer_layer_read_failed"
                ctx["customer_value_type_field"] = ""
                ctx["customer_value_value_map"] = {}
                return True

            if not CV.available_customer_fields(customers):
                if not self._confirm_equal_priority_fallback(
                    "Customer prioritisation",
                    "No usable customer attributes were found.",
                    allow_cancel=allow_cancel,
                ):
                    return False
                ctx["customer_value_active_for_run"] = 0
                ctx["customer_value_source"] = "no_customer_attributes"
                ctx["customer_value_type_field"] = ""
                ctx["customer_value_value_map"] = {}
                return True

            dialog = _CustomerValueConfigDialog(
                customers=customers,
                profiles=self._load_customer_value_profiles(),
                current_config=self._current_customer_value_config(ctx),
                title=dialog_title,
                intro_text=intro_text
                or (
                    "Choose the customer type field that should influence the run.\n"
                    "The program will extract each unique value from that field, then let you assign a priority band.\n"
                    "Higher-priority customers are protected first when the network must choose between alternatives."
                ),
                accept_text=accept_text,
                cancel_text=cancel_text,
                equal_priority_text=equal_priority_text,
                require_mapping_on_accept=require_mapping_on_accept,
                parent=self,
            )
            if dialog.exec() != QDialog.Accepted:
                if not allow_cancel:
                    return True
                cont = QMessageBox.question(
                    self,
                    "Customer prioritisation",
                    "Customer value configuration was cancelled.\n\nContinue the run with equal customer priority?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                if not cont:
                    return False
                ctx["customer_value_active_for_run"] = 0
                ctx["customer_value_source"] = "cancelled_equal_priority"
                ctx["customer_value_type_field"] = ""
                ctx["customer_value_value_map"] = {}
                return True

            payload = dialog.result_payload()
            if bool(payload.get("skip_equal_priority")):
                ctx["customer_value_trim_enabled"] = 0
                ctx["customer_value_requested"] = 0
                ctx["customer_value_active_for_run"] = 0
                ctx["customer_value_source"] = "equal_priority_user_skipped_generation_prompt"
                ctx["customer_value_type_field"] = ""
                ctx["customer_value_value_map"] = {}
                ctx["customer_value_profile_name"] = ""
                self._update_customer_value_summary()
                return True
            field_name = str(payload.get("field_name", "") or "").strip()
            value_map = payload.get("value_map")
            value_map = dict(value_map) if isinstance(value_map, dict) else {}
            ctx["customer_value_type_field"] = field_name
            ctx["customer_value_value_map"] = value_map
            ctx["customer_value_profile_name"] = str(payload.get("profile_name", "") or "").strip()
            if payload.get("save_profile") and field_name and value_map:
                profile = CV.make_profile(
                    profile_name=str(payload.get("save_profile_name", "") or "").strip(),
                    field_name=field_name,
                    mapping=value_map,
                )
                self._save_customer_value_profile(profile)
                ctx["customer_value_profile_name"] = str(profile.get("profile_name", "") or "").strip()
            ctx["customer_value_active_for_run"] = 1 if field_name and value_map else 0
            ctx["customer_value_source"] = "mapped_type_field" if ctx["customer_value_active_for_run"] == 1 else "equal_priority"
            self._update_customer_value_summary()
            return True

        def _set_material_widget_unlimited(self, widget: QWidget, state: Any) -> None:
            try:
                checked = int(state) != 0
            except Exception:
                checked = bool(state)
            widget.setEnabled(not checked)
            if checked:
                try:
                    widget.setValue(0)
                except Exception:
                    pass

        def _refresh_material_widgets_from_params(self, source_params: Optional[Dict[str, Any]] = None) -> None:
            if not hasattr(self, "material_param_widgets"):
                return
            self._suppress_dirty = True
            params = source_params if isinstance(source_params, dict) else self.params
            try:
                mode = str((params or {}).get("material_mode", "warn_only") or "warn_only").strip().lower()
                if hasattr(self, "respect_material_limits"):
                    self.respect_material_limits.setChecked(mode in ("strict_cap", "maximize_coverage"))
                if hasattr(self, "material_enforce_mode"):
                    self.material_enforce_mode.setCurrentIndex(1 if mode == "maximize_coverage" else 0)
                for name, widget in self.material_param_widgets.items():
                    sch = self.param_schema.get(name, {}) or {}
                    value = self._param_value_with_alias(params, name, sch.get("default", 0))
                    try:
                        if isinstance(widget, QSpinBox):
                            widget.setValue(int(float(value or 0)))
                        elif isinstance(widget, QDoubleSpinBox):
                            widget.setValue(float(value or 0.0))
                    except Exception:
                        pass
                    unlimited = getattr(self, "material_unlimited_widgets", {}).get(name)
                    if unlimited is not None:
                        try:
                            is_unlimited = float(value or 0.0) <= 0.0
                        except Exception:
                            is_unlimited = True
                        unlimited.setChecked(is_unlimited)
                        widget.setEnabled(not is_unlimited)
            finally:
                self._suppress_dirty = False
            self._update_material_summary()
            self._update_customer_value_summary()

        def _apply_material_settings_to_params(self, target_ctx: Optional[Dict[str, Any]] = None, save: bool = False) -> None:
            if not isinstance(self.params, dict):
                self.params = {}
            respect = bool(getattr(self, "respect_material_limits", None) and self.respect_material_limits.isChecked())
            mode = "warn_only"
            if respect and hasattr(self, "material_enforce_mode"):
                mode = str(self.material_enforce_mode.currentData() or "strict_cap")
                if mode not in ("strict_cap", "maximize_coverage"):
                    mode = "strict_cap"
            self.params["material_mode"] = mode

            for name, widget in getattr(self, "material_param_widgets", {}).items():
                sch = self.param_schema.get(name, {}) or {}
                try:
                    unlimited = getattr(self, "material_unlimited_widgets", {}).get(name)
                    raw_val = 0 if unlimited is not None and unlimited.isChecked() else widget.value()
                    validated = s01._validate_value(name, raw_val, sch)  # noqa: SLF001
                    self.params[name] = validated
                except Exception:
                    self.params[name] = sch.get("default", 0)

            try:
                material_names = set(self._material_param_names())
                aliases = getattr(core_spec, "PARAMETER_ALIASES", {}) or {}
                for old_name, canonical_name in aliases.items():
                    if canonical_name in material_names:
                        self.params.pop(old_name, None)
            except Exception:
                pass

            if isinstance(target_ctx, dict):
                target_ctx.setdefault("parameters", {})
                if not isinstance(target_ctx["parameters"], dict):
                    target_ctx["parameters"] = {}
                target_ctx["parameters"].update({k: self.params.get(k) for k in self._material_param_names() if k in self.params})
                for key in self._material_param_names():
                    if key in self.params:
                        target_ctx[key] = self.params[key]
                try:
                    material_names = set(self._material_param_names())
                    aliases = getattr(core_spec, "PARAMETER_ALIASES", {}) or {}
                    for old_name, canonical_name in aliases.items():
                        if canonical_name in material_names:
                            target_ctx.pop(old_name, None)
                            target_ctx["parameters"].pop(old_name, None)
                except Exception:
                    pass

            if save:
                self._save_global_params()

        def _save_material_params_clicked(self) -> None:
            try:
                self._apply_material_settings_to_params(self.ctx if isinstance(self.ctx, dict) and self.ctx else None, save=True)
                if isinstance(self.ctx, dict) and self.ctx.get("run_settings_path"):
                    _write_json(os.path.abspath(self.ctx["run_settings_path"]), self.ctx)
                mode = self.params.get("material_mode", "warn_only")
                self._material_dirty = False
                if hasattr(self, "material_msg"):
                    self.material_msg.setText(f"Saved material limitations. Current mode: {mode}.")
                self._update_run_summary()
            except Exception as e:
                if hasattr(self, "material_msg"):
                    self.material_msg.setText(f"Save failed: {e}")

        def _reload_material_params_clicked(self) -> None:
            try:
                self._load_global_params()
                self._refresh_material_widgets_from_params()
                self._material_dirty = False
                if hasattr(self, "material_msg"):
                    self.material_msg.setText("Reloaded material limitations from parameters.txt.")
                self._update_run_summary()
            except Exception as e:
                if hasattr(self, "material_msg"):
                    self.material_msg.setText(f"Reload failed: {e}")

        def _build_vars_tab(self) -> None:
            lay = QVBoxLayout(self.vars_tab)
            lay.setContentsMargins(12, 12, 12, 12)
            lay.setSpacing(10)
            self._add_tab_header(
                lay,
                "Advanced Settings",
                "Expert controls from parameters.txt. All existing variables remain available here.",
                "Next recommended action: leave defaults unless you know what you want to tune.",
            )

            gp_box = QGroupBox("User-editable design settings (parameters.txt)")
            gp_lay = QVBoxLayout(gp_box)

            gp_top = QLabel(
                "Only user-editable variables are shown here.\n"
                "Each change is validated, saved to parameters.txt, and enforced by Stage 1 across the run."
            )
            gp_top.setWordWrap(True)
            gp_top.setStyleSheet("color: #333;")
            gp_lay.addWidget(gp_top)

            filter_row = QHBoxLayout()
            filter_row.addWidget(QLabel("Search:"))
            self.param_search = QLineEdit()
            self.param_search.setPlaceholderText("Search by name, key, section, or description")
            filter_row.addWidget(self.param_search, stretch=2)
            filter_row.addWidget(QLabel("Section filter:"))
            self.param_section_filter = QComboBox()
            self.param_section_filter.addItem("All")
            editable_sections: List[str] = []
            for p_name in self.user_visible_params:
                sec = str(self.param_schema.get(p_name, {}).get("section", "Other"))
                if sec not in editable_sections:
                    editable_sections.append(sec)
            for sec in editable_sections:
                self.param_section_filter.addItem(sec)
            filter_row.addWidget(self.param_section_filter)
            self.param_changed_only = QCheckBox("Changed only")
            self.param_changed_only.setToolTip("Show only settings whose current value differs from the default.")
            filter_row.addWidget(self.param_changed_only)
            filter_row.addStretch(1)
            gp_lay.addLayout(filter_row)

            param_split = QSplitter()
            param_split.setOrientation(Qt.Horizontal)
            gp_lay.addWidget(param_split, stretch=1)

            self.param_list = QListWidget()
            param_split.addWidget(self.param_list)

            edit_panel = QWidget()
            edit_form = QFormLayout(edit_panel)

            self.param_name = QLabel("—")
            self.param_name.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.param_key = QLabel("—")
            self.param_key.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.param_section = QLabel("—")
            self.param_section.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.param_desc = QLabel("—")
            self.param_desc.setWordWrap(True)
            self.param_default = QLabel("—")
            self.param_default.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.param_current = QLabel("—")
            self.param_current.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.param_choices = QLabel("—")
            self.param_choices.setWordWrap(True)
            self.param_example = QLabel("—")
            self.param_example.setWordWrap(True)

            self.param_new_value = QLineEdit()
            self.param_new_value.setPlaceholderText("Enter new value (as text), then click Set")
            self.param_choice_value = QComboBox()
            self.param_choice_value.setVisible(False)

            edit_form.addRow("Name:", self.param_name)
            edit_form.addRow("Internal key:", self.param_key)
            edit_form.addRow("Section:", self.param_section)
            edit_form.addRow("Description:", self.param_desc)
            edit_form.addRow("Default:", self.param_default)
            edit_form.addRow("Current:", self.param_current)
            edit_form.addRow("Allowed values:", self.param_choices)
            edit_form.addRow("Example:", self.param_example)
            edit_form.addRow("Quick choice:", self.param_choice_value)
            edit_form.addRow("New value:", self.param_new_value)

            btn_row2 = QHBoxLayout()
            self.btn_param_set = QPushButton("Set")
            self.btn_param_reset = QPushButton("Reset to default")
            self.btn_param_reload = QPushButton("Reload from file")
            self.btn_param_save = QPushButton("Save parameters.txt")

            btn_row2.addWidget(self.btn_param_set)
            btn_row2.addWidget(self.btn_param_reset)
            btn_row2.addStretch(1)
            btn_row2.addWidget(self.btn_param_reload)
            btn_row2.addWidget(self.btn_param_save)
            edit_form.addRow("", btn_row2)

            self.param_msg = QLabel("")
            self.param_msg.setWordWrap(True)
            edit_form.addRow("Message:", self.param_msg)

            param_split.addWidget(edit_panel)

            lay.addWidget(gp_box)

            def _select_param():
                item = self.param_list.currentItem()
                if not item:
                    return
                name = self._param_key_from_item(item)
                self._show_param(name)

            self.param_list.currentItemChanged.connect(lambda *_: _select_param())
            self.param_search.textChanged.connect(lambda *_: self._populate_param_list())
            self.param_section_filter.currentTextChanged.connect(lambda *_: self._populate_param_list())
            self.param_changed_only.stateChanged.connect(lambda *_: self._populate_param_list())

            self.btn_param_reload.clicked.connect(self._reload_params_clicked)
            self.btn_param_save.clicked.connect(self._save_params_clicked)
            self.btn_param_set.clicked.connect(self._set_param_clicked)
            self.btn_param_reset.clicked.connect(self._reset_param_clicked)

            self._populate_param_list()

        def _build_help_tab(self) -> None:
            _outer, lay = self._scrollable_tab_layout(self.help_tab)
            self._add_tab_header(
                lay,
                "Help",
                "Simple setup guide for OffGridGen (Version 5).",
                "Follow these steps from top to bottom before starting the run.",
            )

            guide = QGroupBox("Step-by-step guide")
            guide_lay = QVBoxLayout(guide)
            help_text = QLabel(
                "1. Put your input files into the inbox folders.\n"
                "   Required: customer points and power source. Optional files depend on your settings.\n\n"
                "2. Open the Setup tab.\n"
                "   Enter a project name, choose whether to use no-go zones, and choose whether the trunk is automatic or user supplied.\n\n"
                "3. Check the Inbox status section.\n"
                "   Green means ready. Red means a required file is missing. Yellow means something needs checking.\n\n"
                "4. Open Material Limitations if you want stock limits.\n"
                "   Tick Respect material limitations on Setup if limits should trim the design. Leave items as Unlimited if they should not restrict the run.\n\n"
                "5. Press Save material limitations after changing stock values.\n"
                "   If you forget, the program will warn you before you leave the tab or start the run.\n\n"
                "6. Use Advanced Settings only when needed.\n"
                "   Most users should leave these values as defaults. Use search if you know the setting you want.\n\n"
                "7. Press Prepare new run on Setup.\n"
                "   This creates the project folder and run_settings.json automatically.\n\n"
                "8. Press Start / Resume Run on the right side.\n"
                "   Watch the Run tab for progress and messages.\n\n"
                "9. Review Results when the run finishes.\n"
                "   Open the outputs folder, map PDF, and Bill of Quantities from the Results tab."
            )
            help_text.setWordWrap(True)
            help_text.setStyleSheet("font-size: 10.5pt; line-height: 145%; color: #172033;")
            guide_lay.addWidget(help_text)
            lay.addWidget(guide)

            tips = QGroupBox("Important reminders")
            tips_lay = QVBoxLayout(tips)
            tips_text = QLabel(
                "• Scrolling over number boxes will not change values. Type values manually or use the arrows deliberately.\n"
                "• Material changes must be saved before they affect a run.\n"
                "• The Run and Results tabs are on the right because they are used during and after generation.\n"
                "• The left side is for setup before the program runs."
            )
            tips_text.setWordWrap(True)
            tips_text.setProperty("muted", True)
            tips_lay.addWidget(tips_text)
            lay.addWidget(tips)
            lay.addStretch(1)

        def _param_key_from_item(self, item: QListWidgetItem | None) -> str:
            if item is None:
                return ""
            key = item.data(Qt.UserRole)
            if isinstance(key, str) and key.strip():
                return key.strip()
            return str(item.text()).strip()

        def _display_param_name(self, name: str) -> str:
            return core_spec.get_user_parameter_display_name(name)

        def _ui_param_desc(self, name: str, sch: Dict[str, Any]) -> str:
            return self._plain_english_param_desc(name, sch)

        def _param_is_changed(self, name: str) -> bool:
            sch = self.param_schema.get(name, {}) or {}
            if "default" not in sch:
                return False
            try:
                current = s01._validate_value(name, self.params.get(name), sch)  # noqa: SLF001
                default = s01._validate_value(name, sch.get("default"), sch)  # noqa: SLF001
                return current != default
            except Exception:
                return str(self.params.get(name, "")) != str(sch.get("default", ""))

        def _show_param(self, name: str) -> None:
            sch = self.param_schema.get(name, {}) or {}
            self.param_name.setText(self._display_param_name(name))
            self.param_key.setText(name)
            self.param_section.setText(str(sch.get("section", "Other")))
            self.param_desc.setText(self._ui_param_desc(name, sch))
            self.param_default.setText(core_rules.serialize_parameter_value(sch.get("default", "(none)"), sch.get("type", "str")))
            current_text = core_rules.serialize_parameter_value(self.params.get(name), sch.get("type", "str"))
            if self._param_is_changed(name):
                current_text += "  (changed from default)"
            self.param_current.setText(current_text)
            choices = sch.get("choices") or []
            self.param_choices.setText(", ".join([str(x) for x in choices]) if choices else "Any valid value")
            self.param_example.setText(str(sch.get("example", "—")))
            self.param_choice_value.clear()
            self.param_choice_value.setVisible(bool(choices))
            if choices:
                for choice in choices:
                    self.param_choice_value.addItem(str(choice))
                cur_val = core_rules.serialize_parameter_value(self.params.get(name), sch.get("type", "str"))
                idx = self.param_choice_value.findText(cur_val)
                if idx >= 0:
                    self.param_choice_value.setCurrentIndex(idx)
            self.param_new_value.setText("")
            self.param_msg.setText("")

        def _populate_param_list(self) -> None:
            current_name = self.param_key.text() if hasattr(self, "param_key") else ""
            section = self.param_section_filter.currentText() if hasattr(self, "param_section_filter") else "All"
            query = self.param_search.text().strip().lower() if hasattr(self, "param_search") else ""
            changed_only = bool(hasattr(self, "param_changed_only") and self.param_changed_only.isChecked())
            keys = list(self.user_visible_params)
            if section and section != "All":
                keys = [k for k in keys if str(self.param_schema.get(k, {}).get("section", "Other")) == section]
            if changed_only:
                keys = [k for k in keys if self._param_is_changed(k)]
            if query:
                filtered = []
                for k in keys:
                    sch = self.param_schema.get(k, {}) or {}
                    haystack = " ".join(
                        [
                            k,
                            self._display_param_name(k),
                            str(sch.get("section", "")),
                            self._ui_param_desc(k, sch),
                        ]
                    ).lower()
                    if query in haystack:
                        filtered.append(k)
                keys = filtered
            self.param_list.clear()
            for k in keys:
                marker = "● " if self._param_is_changed(k) else ""
                item = QListWidgetItem(marker + self._display_param_name(k))
                item.setData(Qt.UserRole, k)
                item.setToolTip(f"{k}\n{self._ui_param_desc(k, self.param_schema.get(k, {}) or {})}")
                self.param_list.addItem(item)
            if self.param_list.count() <= 0:
                return
            target_row = 0
            if current_name:
                for i in range(self.param_list.count()):
                    if self._param_key_from_item(self.param_list.item(i)) == current_name:
                        target_row = i
                        break
            self.param_list.setCurrentRow(target_row)

        def _reload_params_clicked(self) -> None:
            try:
                self._load_global_params()
                self._refresh_material_widgets_from_params()
                self._populate_param_list()
                self._info("Reloaded global parameters from parameters.txt (or defaults).")
            except Exception as e:
                self._error(f"Reload failed: {e}")

        def _save_params_clicked(self) -> None:
            try:
                self._save_global_params()
                self._info(f"Saved: {self.params_path}")
            except Exception as e:
                self._error(f"Save failed: {e}")

        def _set_param_clicked(self) -> None:
            item = self.param_list.currentItem()
            if not item:
                return
            name = self._param_key_from_item(item)
            raw = self.param_new_value.text().strip()
            if name not in self.param_schema:
                self.param_msg.setText("Unknown parameter in schema.")
                return
            if name not in self.user_editable_params_set:
                self.param_msg.setText("This parameter is system-managed and not editable in this tab.")
                return
            try:
                if raw == "" and self.param_choice_value.isVisible():
                    raw = self.param_choice_value.currentText().strip()
                if raw == "":
                    self.param_msg.setText("Enter a value first.")
                    return
                parsed = s01._parse_value(raw, self.param_schema[name])  # noqa: SLF001
                validated = s01._validate_value(name, parsed, self.param_schema[name])  # noqa: SLF001
                old = self.params.get(name)
                self.params[name] = validated
                self._save_global_params()
                self.param_current.setText(core_rules.serialize_parameter_value(validated, self.param_schema[name].get("type", "str")))
                self.param_msg.setText(
                    f"Set {name}: "
                    f"{core_rules.serialize_parameter_value(old, self.param_schema[name].get('type', 'str'))} -> "
                    f"{core_rules.serialize_parameter_value(validated, self.param_schema[name].get('type', 'str'))}. Saved to parameters.txt."
                )
                self._populate_param_list()
            except Exception as e:
                self.param_msg.setText(f"Invalid value: {e}")

        def _reset_param_clicked(self) -> None:
            item = self.param_list.currentItem()
            if not item:
                return
            name = self._param_key_from_item(item)
            if name not in self.user_editable_params_set:
                self.param_msg.setText("This parameter is system-managed and not editable in this tab.")
                return
            sch = self.param_schema.get(name, {})
            default = sch.get("default")
            if default is None:
                self.param_msg.setText("No default in schema; cannot reset.")
                return
            try:
                validated = s01._validate_value(name, default, sch)  # noqa: SLF001
                self.params[name] = validated
                self._save_global_params()
                self.param_current.setText(core_rules.serialize_parameter_value(validated, sch.get("type", "str")))
                self.param_msg.setText(f"Reset {name} to default: {core_rules.serialize_parameter_value(validated, sch.get('type', 'str'))}. Saved to parameters.txt.")
                self._populate_param_list()
            except Exception as e:
                self.param_msg.setText(f"Reset failed: {e}")

        def _build_run_tab(self) -> None:
            lay = QVBoxLayout(self.run_tab)
            lay.setContentsMargins(12, 12, 12, 12)
            lay.setSpacing(10)
            self._add_tab_header(
                lay,
                "Run",
                "Review the summary, then start or resume the grid generation run.",
                "Next recommended action: confirm readiness, then click Start / Resume Run.",
            )

            self.run_readiness = QLabel("Run Readiness\nPrepare or load a project before starting.")
            self.run_readiness.setWordWrap(True)
            self.run_readiness.setStyleSheet("background: #f8fafc; color: #172033; padding: 12px 14px; border: 1px solid #dce3ec; border-radius: 12px;")
            lay.addWidget(self.run_readiness)

            self.run_summary = QLabel("")
            self.run_summary.setWordWrap(True)
            self.run_summary.setStyleSheet("background: #ffffff; color: #172033; padding: 12px 14px; border: 1px solid #dce3ec; border-radius: 12px;")
            lay.addWidget(self.run_summary)

            top = QHBoxLayout()
            self.lbl_stage = QLabel("Stage: (not running)")
            self.lbl_stage.setStyleSheet("font-weight: 600;")
            top.addWidget(self.lbl_stage)

            self.lbl_prog = QLabel("0%")
            top.addWidget(self.lbl_prog)
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            top.addWidget(self.progress_bar, stretch=1)

            top.addStretch(1)

            self.btn_start = QPushButton("Start / Resume Run")
            self.btn_start.setProperty("primary", True)
            self.btn_start.clicked.connect(self._start_run)
            top.addWidget(self.btn_start)

            self.btn_cancel = QPushButton("Cancel")
            self.btn_cancel.setProperty("danger", True)
            self.btn_cancel.setEnabled(False)
            self.btn_cancel.clicked.connect(self._cancel_run)
            top.addWidget(self.btn_cancel)

            lay.addLayout(top)

            self.log = QTextEdit()
            self.log.setReadOnly(True)
            self.log.setPlaceholderText("Logs will appear here...")
            lay.addWidget(self.log, stretch=1)
            self._update_run_summary()


        def _build_recalc_tab(self) -> None:
            lay = QVBoxLayout(self.recalc_tab)
            lay.setContentsMargins(14, 14, 14, 14)
            lay.setSpacing(12)
            self._add_tab_header(
                lay,
                "Edited Grid Recalculation",
                "Load a manually edited generated grid and rerun only the output groups you choose.",
                "This creates a new recalculation output folder and does not overwrite the original generated grid.",
            )

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            content = QWidget()
            content_lay = QVBoxLayout(content)
            content_lay.setContentsMargins(2, 2, 10, 2)
            content_lay.setSpacing(14)

            note = QLabel(
                "Use this when a generated grid has been manually edited outside the program. "
                "Required for most options: poles and either combined network lines or separate trunk/feeder lines. "
                "Service-cable regeneration also needs customer points. "
                "Pole-layout regeneration creates new pole points from the edited network and GU/source. "
                "Pole classification preserves the supplied or regenerated pole point locations while updating types and PME outputs. "
                "BOQ refresh needs GU/source and an existing service-cable layer unless you regenerate service cables in the same run. "
                "The tool writes a new recalculation output folder and leaves the edited source files untouched."
            )
            note.setWordWrap(True)
            note.setStyleSheet("background: #f8fafc; color: #172033; padding: 12px 14px; border: 1px solid #dce3ec; border-radius: 12px;")
            content_lay.addWidget(note)

            output_box = QGroupBox("Output")
            output_form = QFormLayout(output_box)
            output_form.setVerticalSpacing(10)
            output_form.setHorizontalSpacing(16)
            try:
                output_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            except Exception:
                pass

            self.recalc_output_name = QLineEdit()
            self.recalc_output_name.setText("EditedGridRecalc")
            output_form.addRow("Output name", self.recalc_output_name)

            output_row = QHBoxLayout()
            output_row.setSpacing(8)
            self.recalc_output_root_edit = QLineEdit()
            self.recalc_output_root_edit.setPlaceholderText("Optional: choose where the recalculation folder should be created")
            self.recalc_output_root_edit.setMinimumWidth(360)
            output_row.addWidget(self.recalc_output_root_edit, stretch=1)
            btn_output_folder = QPushButton("Browse")
            btn_output_folder.setMinimumWidth(86)
            btn_output_folder.clicked.connect(self._browse_recalc_output_folder)
            output_row.addWidget(btn_output_folder)
            output_form.addRow("Output location", output_row)
            content_lay.addWidget(output_box)

            folder_row = QHBoxLayout()
            folder_row.setSpacing(8)
            self.recalc_folder_edit = QLineEdit()
            self.recalc_folder_edit.setPlaceholderText("Optional: select an existing run/grid folder to auto-fill layers")
            folder_row.addWidget(self.recalc_folder_edit, stretch=1)
            btn_folder = QPushButton("Browse grid folder")
            btn_folder.setMinimumWidth(130)
            btn_folder.clicked.connect(self._browse_recalc_folder)
            folder_row.addWidget(btn_folder)
            btn_autofill = QPushButton("Auto-detect")
            btn_autofill.setMinimumWidth(105)
            btn_autofill.clicked.connect(self._autofill_recalc_from_folder)
            folder_row.addWidget(btn_autofill)
            content_lay.addLayout(folder_row)

            required_box = QGroupBox("Input layers")
            required_form = QFormLayout(required_box)
            required_form.setVerticalSpacing(10)
            required_form.setHorizontalSpacing(16)

            for form in (required_form,):
                try:
                    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
                except Exception:
                    pass

            self.recalc_poles_edit = QLineEdit()
            self.recalc_network_edit = QLineEdit()
            self.recalc_trunk_edit = QLineEdit()
            self.recalc_feeder_edit = QLineEdit()
            self.recalc_service_edit = QLineEdit()
            self.recalc_customers_edit = QLineEdit()
            self.recalc_source_edit = QLineEdit()
            self._recalc_file_buttons = {}

            def add_file_row(form: QFormLayout, label: str, edit: QLineEdit, title: str) -> None:
                row = QHBoxLayout()
                row.setSpacing(8)
                edit.setPlaceholderText("SHP, KML, KMZ, or KMX")
                edit.setMinimumWidth(360)
                row.addWidget(edit, stretch=1)
                btn = QPushButton("Browse")
                btn.setMinimumWidth(86)
                btn.clicked.connect(lambda _checked=False, e=edit, t=title: self._browse_recalc_file(e, t))
                row.addWidget(btn)
                form.addRow(label, row)
                self._recalc_file_buttons[edit] = btn

            add_file_row(required_form, "Poles", self.recalc_poles_edit, "Select edited poles layer")
            add_file_row(required_form, "GU/source", self.recalc_source_edit, "Select GU/source layer")
            add_file_row(required_form, "Combined network", self.recalc_network_edit, "Select edited combined network line layer")
            add_file_row(required_form, "Trunk lines", self.recalc_trunk_edit, "Select edited trunk line layer")
            add_file_row(required_form, "Feeder lines", self.recalc_feeder_edit, "Select edited feeder line layer")
            add_file_row(required_form, "Existing service cables", self.recalc_service_edit, "Select edited service cable layer")
            add_file_row(required_form, "Customer points", self.recalc_customers_edit, "Select customer points layer")

            self.recalc_poles_edit.setPlaceholderText("Required unless regenerating pole layout from the edited network")
            self.recalc_poles_edit.setToolTip("Use an existing poles layer when preserving a manual layout. Select Pole layout to ignore this field and generate new pole points from the edited network.")

            self.recalc_requirements_hint = QLabel(
                "Use an existing poles layer when you want to reclassify edited poles without moving them. "
                "Select Pole layout only when you want the program to generate new physical pole points from the edited network. "
                "Use existing service cables when refreshing BOQ from already-drawn service lines. "
                "Use customer points when regenerating service cables/customers from the edited poles and network."
            )
            self.recalc_requirements_hint.setWordWrap(True)
            self.recalc_requirements_hint.setStyleSheet("color: #5f6b7a;")
            content_lay.addWidget(required_box)
            content_lay.addWidget(self.recalc_requirements_hint)

            options_box = QGroupBox("Recalculate")
            options_lay = QVBoxLayout(options_box)
            options_lay.setSpacing(6)
            self.recalc_regen_service_chk = QCheckBox("Service cables / customer statuses")
            self.recalc_regen_pole_layout_chk = QCheckBox("Pole layout / regenerate pole points")
            self.recalc_regen_pole_layout_chk.setToolTip("Recalculate the physical pole-point layout from the edited network and GU/source.")
            self.recalc_regen_poles_chk = QCheckBox("Pole classification / PME overlay")
            self.recalc_regen_poles_chk.setToolTip("Keep the existing pole coordinates and update pole types, PME flags, and exact pole output layers.")
            self.recalc_regen_boq_chk = QCheckBox("BOQ / bill_of_quantities.csv")
            self.recalc_regen_supports_chk = QCheckBox("Stays / stay lines and stay points")
            self.recalc_regen_service_chk.setChecked(False)
            self.recalc_regen_pole_layout_chk.setChecked(False)
            for chk in (
                self.recalc_regen_service_chk,
                self.recalc_regen_pole_layout_chk,
                self.recalc_regen_poles_chk,
                self.recalc_regen_boq_chk,
                self.recalc_regen_supports_chk,
            ):
                if chk not in (self.recalc_regen_service_chk, self.recalc_regen_pole_layout_chk):
                    chk.setChecked(True)
                options_lay.addWidget(chk)
            options_hint = QLabel(
                "Select one or more. Pole layout changes physical pole points; pole classification leaves the layout untouched. If you regenerate service cables, pole layout, pole classification, or supports without regenerating BOQ, the previous BOQ will no longer match the edited grid."
            )
            options_hint.setWordWrap(True)
            options_hint.setStyleSheet("color: #5f6b7a;")
            options_lay.addWidget(options_hint)
            content_lay.addWidget(options_box)
            self.recalc_regen_service_chk.toggled.connect(self._update_recalc_option_dependencies)
            self.recalc_regen_pole_layout_chk.toggled.connect(self._update_recalc_option_dependencies)
            self.recalc_regen_poles_chk.toggled.connect(self._update_recalc_option_dependencies)
            self.recalc_regen_boq_chk.toggled.connect(self._update_recalc_option_dependencies)
            self.recalc_regen_supports_chk.toggled.connect(self._update_recalc_option_dependencies)

            btns = QHBoxLayout()
            btns.setSpacing(8)
            self.btn_recalc_grid = QPushButton("Run Selected Recalculation")
            self.btn_recalc_grid.setProperty("primary", True)
            self.btn_recalc_grid.setMinimumHeight(34)
            self.btn_recalc_grid.clicked.connect(self._run_recalc_from_edited_grid)
            btns.addStretch(1)
            btns.addWidget(self.btn_recalc_grid)
            content_lay.addLayout(btns)
            content_lay.addSpacing(4)

            scroll.setWidget(content)
            lay.addWidget(scroll, stretch=3)

            self.recalc_log = QTextEdit()
            self.recalc_log.setReadOnly(True)
            self.recalc_log.setMinimumHeight(120)
            self.recalc_log.setPlaceholderText("Edited-grid recalculation messages will appear here...")
            lay.addWidget(self.recalc_log, stretch=1)
            self._update_recalc_option_dependencies()


        def _default_recalc_epsg(self) -> int:
            for source in (self.ctx, {"parameters": self.params}, self.params):
                try:
                    if isinstance(source, dict) and isinstance(source.get("parameters"), dict):
                        value = source["parameters"].get("crs_epsg")
                    elif isinstance(source, dict):
                        value = source.get("crs_epsg")
                    else:
                        value = None
                    epsg = int(value or 0)
                    if epsg > 0:
                        return epsg
                except Exception:
                    continue
            return 32735


        def _recalc_log(self, message: str) -> None:
            ts = time.strftime("%H:%M:%S")
            if hasattr(self, "recalc_log"):
                self.recalc_log.append(f"[{ts}] {message}")
            try:
                self._log(f"Edited-grid recalc: {message}")
            except Exception:
                pass


        def _update_recalc_option_dependencies(self) -> None:
            service_selected = bool(
                getattr(self, "recalc_regen_service_chk", None)
                and self.recalc_regen_service_chk.isChecked()
            )
            pole_layout_selected = bool(
                getattr(self, "recalc_regen_pole_layout_chk", None)
                and self.recalc_regen_pole_layout_chk.isChecked()
            )
            pole_classification_selected = bool(
                getattr(self, "recalc_regen_poles_chk", None)
                and self.recalc_regen_poles_chk.isChecked()
            )
            boq_selected = bool(
                getattr(self, "recalc_regen_boq_chk", None)
                and self.recalc_regen_boq_chk.isChecked()
            )
            supports_selected = bool(
                getattr(self, "recalc_regen_supports_chk", None)
                and self.recalc_regen_supports_chk.isChecked()
            )

            if hasattr(self, "recalc_poles_edit"):
                self.recalc_poles_edit.setEnabled(not pole_layout_selected)
                poles_needed = bool(pole_classification_selected or service_selected or boq_selected or supports_selected)
                if pole_layout_selected:
                    pole_placeholder = "Ignored - pole layout will be regenerated from edited network"
                    pole_tooltip = "Ignored because Pole layout is selected. New physical pole points will be generated from the edited network and GU/source."
                elif pole_classification_selected:
                    pole_placeholder = "Required to reclassify existing pole layout"
                    pole_tooltip = "Existing edited poles layer. Pole classification preserves these coordinates and updates type/PME outputs."
                elif poles_needed:
                    pole_placeholder = "Required for the selected recalculation"
                    pole_tooltip = "Existing edited poles layer used by the selected recalculation."
                else:
                    pole_placeholder = "SHP, KML, KMZ, or KMX"
                    pole_tooltip = "Existing edited poles layer."
                self.recalc_poles_edit.setPlaceholderText(
                    pole_placeholder
                )
                self.recalc_poles_edit.setToolTip(pole_tooltip)
            pole_btn = getattr(self, "_recalc_file_buttons", {}).get(getattr(self, "recalc_poles_edit", None))
            if pole_btn is not None:
                pole_btn.setEnabled(not pole_layout_selected)
                pole_btn.setToolTip("Ignored because Pole layout is selected." if pole_layout_selected else "")

            if hasattr(self, "recalc_service_edit"):
                self.recalc_service_edit.setEnabled(not service_selected)
                self.recalc_service_edit.setPlaceholderText(
                    "Not needed when regenerating service cables"
                    if service_selected
                    else "SHP, KML, KMZ, or KMX"
                )
                self.recalc_service_edit.setToolTip(
                    "Ignored when service-cable regeneration is selected."
                    if service_selected
                    else "Used for BOQ refresh when keeping existing service lines."
                )
            btn = getattr(self, "_recalc_file_buttons", {}).get(getattr(self, "recalc_service_edit", None))
            if btn is not None:
                btn.setEnabled(not service_selected)
                btn.setToolTip(
                    "Ignored when service-cable regeneration is selected."
                    if service_selected
                    else ""
                )

            if hasattr(self, "recalc_customers_edit"):
                self.recalc_customers_edit.setPlaceholderText(
                    "Required when regenerating service cables"
                    if service_selected
                    else "SHP, KML, KMZ, or KMX"
                )
                self.recalc_customers_edit.setToolTip(
                    "Required for service-cable/customer-status regeneration."
                    if service_selected
                    else "Optional unless service-cable regeneration is selected."
                )

            if hasattr(self, "recalc_requirements_hint"):
                if pole_layout_selected and pole_classification_selected:
                    pole_hint = "Pole layout regeneration will create new physical pole points, then pole classification will update types and PME outputs."
                elif pole_layout_selected:
                    pole_hint = "Pole layout regeneration will create new physical pole points from the edited network; classification is not selected."
                elif pole_classification_selected:
                    pole_hint = "Pole classification will preserve the supplied pole coordinates and update type/PME outputs."
                else:
                    pole_hint = "Use an existing poles layer when any selected recalculation needs current pole positions."
                service_hint = (
                    "Service-cable regeneration uses customer points and ignores any existing service-cable layer."
                    if service_selected
                    else "Use existing service cables when refreshing BOQ from already-drawn service lines."
                )
                self.recalc_requirements_hint.setText(
                    pole_hint
                    + " "
                    + service_hint
                    + " Use customer points when regenerating service cables/customers from the edited poles and network."
                )


        def _browse_recalc_file(self, edit: QLineEdit, title: str) -> None:
            start_dir = self.recalc_folder_edit.text().strip() if hasattr(self, "recalc_folder_edit") else ""
            if not start_dir or not os.path.isdir(start_dir):
                start_dir = self.base["program_root"]
            path, _ = QFileDialog.getOpenFileName(self, title, start_dir, _edited_grid_file_filter())
            if path:
                edit.setText(os.path.abspath(path))


        def _browse_recalc_folder(self) -> None:
            folder = QFileDialog.getExistingDirectory(self, "Select generated/edited grid folder", self.base["program_root"])
            if folder:
                self.recalc_folder_edit.setText(os.path.abspath(folder))
                self._autofill_recalc_from_folder()


        def _browse_recalc_output_folder(self) -> None:
            folder = QFileDialog.getExistingDirectory(self, "Select recalculation output location", self.base["program_root"])
            if folder:
                self.recalc_output_root_edit.setText(os.path.abspath(folder))


        def _autofill_recalc_from_folder(self) -> None:
            folder = self.recalc_folder_edit.text().strip()
            if not folder:
                self._info("Select a grid folder first.")
                return
            if not os.path.isdir(folder):
                self._error(f"Folder not found:\n{folder}")
                return
            found = _discover_edited_grid_paths(folder)
            mapping = {
                "poles": self.recalc_poles_edit,
                "network": self.recalc_network_edit,
                "trunk": self.recalc_trunk_edit,
                "feeder": self.recalc_feeder_edit,
                "service": self.recalc_service_edit,
                "customers": self.recalc_customers_edit,
                "source": self.recalc_source_edit,
            }
            for key, edit in mapping.items():
                path = found.get(key, "")
                if path:
                    edit.setText(path)
            summary_keys = ["poles", "network", "trunk", "feeder", "service", "customers", "source"]
            summary = ", ".join([f"{key}={'yes' if found.get(key) else 'no'}" for key in summary_keys])
            self._recalc_log(f"Auto-detected from folder: {summary}")


        def _run_recalc_from_edited_grid(self) -> None:
            service_selected = bool(getattr(self, "recalc_regen_service_chk", None) and self.recalc_regen_service_chk.isChecked())
            pole_layout_selected = bool(getattr(self, "recalc_regen_pole_layout_chk", None) and self.recalc_regen_pole_layout_chk.isChecked())
            pole_classification_selected = bool(getattr(self, "recalc_regen_poles_chk", None) and self.recalc_regen_poles_chk.isChecked())
            boq_selected = bool(getattr(self, "recalc_regen_boq_chk", None) and self.recalc_regen_boq_chk.isChecked())
            supports_selected = bool(getattr(self, "recalc_regen_supports_chk", None) and self.recalc_regen_supports_chk.isChecked())
            regen_options = {
                "service": service_selected,
                "pole_layout": pole_layout_selected,
                "pole_classification": pole_classification_selected,
                "boq": boq_selected,
                "supports": supports_selected,
            }
            if not any(regen_options.values()):
                self._error("Select at least one recalculation option: service cables, BOQ, pole layout, pole classification, or supports.")
                return
            if not regen_options["boq"] and (
                regen_options["service"]
                or regen_options["pole_layout"]
                or regen_options["pole_classification"]
                or regen_options["supports"]
            ):
                ok = QMessageBox.warning(
                    self,
                    "BOQ will be stale",
                    "You are recalculating service cables, pole layout, pole classification, and/or supports without recalculating BOQ.\n\n"
                    "The existing BOQ will be inaccurate for this edited grid. Continue anyway?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                ) == QMessageBox.Yes
                if not ok:
                    return

            poles_path = "" if pole_layout_selected else self.recalc_poles_edit.text().strip()
            generate_poles_if_missing = bool(pole_layout_selected)
            if pole_layout_selected:
                self._recalc_log("Pole layout selected. The program will generate new pole points from the edited network and ignore any supplied poles layer.")
            if pole_classification_selected and not poles_path and not generate_poles_if_missing:
                reply = QMessageBox.question(
                    self,
                    "Generate pole layout?",
                    "No pole file detected.\n\nEnable Pole layout regeneration from the edited network, then classify the generated poles?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if reply != QMessageBox.Yes:
                    self._recalc_log("Pole classification cancelled because no poles layer was supplied and pole layout generation was declined.")
                    return
                regen_options["pole_layout"] = True
                generate_poles_if_missing = True
                poles_path = ""
                self._recalc_log("No poles layer supplied. The program will generate pole points from the edited network before pole classification.")

            inputs = {
                "poles_path": poles_path,
                "network_path": self.recalc_network_edit.text().strip(),
                "trunk_path": self.recalc_trunk_edit.text().strip(),
                "feeder_path": self.recalc_feeder_edit.text().strip(),
                "service_path": "" if regen_options["service"] else self.recalc_service_edit.text().strip(),
                "customers_path": self.recalc_customers_edit.text().strip(),
                "source_path": self.recalc_source_edit.text().strip(),
                "fallback_kind": "FEEDER",
                "epsg": self._default_recalc_epsg(),
                "output_name": self.recalc_output_name.text().strip() or "EditedGridRecalc",
                "output_root": self.recalc_output_root_edit.text().strip(),
                "generate_poles_if_missing": generate_poles_if_missing,
                "regen_options": regen_options,
            }

            self.btn_recalc_grid.setEnabled(False)
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self._recalc_log("Preparing edited-grid recalculation inputs.")
                out = _run_edited_grid_recalc(
                    self.base,
                    self.ctx or {"parameters": self.params},
                    inputs,
                    need_input_handler=lambda review_ctx, need: self._handle_recalc_need(review_ctx, need),
                )
                self.ctx = dict(out)
                display_output_dir = self.ctx.get("edited_grid_deliverables_shp_dir") or self.ctx.get("final_dir")
                self._recalc_log(f"Recalculation complete. Outputs: {display_output_dir}")

                if regen_options["boq"]:
                    try:
                        boq_rows, boq_csv_path = _build_bill_of_quantities(self)
                        self.ctx["bill_of_quantities_csv"] = boq_csv_path
                        self._populate_boq_results(boq_rows)
                        if boq_csv_path and hasattr(self, "lbl_results_boq_path"):
                            self.lbl_results_boq_path.setText(f"Bill of Quantities CSV: {boq_csv_path}")
                    except Exception as e:
                        self._recalc_log(f"WARNING: BOQ results refresh failed: {e}")
                else:
                    self._recalc_log("BOQ was not selected; no BOQ refresh was written.")

                try:
                    self.results_label.setText(
                        "Edited-grid recalculation complete.\n\n"
                        f"Outputs folder:\n  {display_output_dir}\n\n"
                        "Generated outputs reflect the selected recalculation options.\n"
                        "No map PDF is generated by this recalculation-only workflow."
                    )
                    self._show_page(self.results_tab, confirm_material=False)
                except Exception:
                    pass
                self._update_run_summary()
                self._refresh_workflow_summary()
                self._info("Edited-grid recalculation complete.")
            except Exception as e:
                self._recalc_log(f"FAILED: {e}")
                self._error(f"Edited-grid recalculation failed:\n\n{e}")
            finally:
                QApplication.restoreOverrideCursor()
                self.btn_recalc_grid.setEnabled(True)


        def _handle_recalc_need(self, review_ctx: Dict[str, Any], need: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            kind = str((need or {}).get("kind", "") or "").strip().upper()
            msg = str((need or {}).get("message", "") or "")
            payload = _need_payload(need)

            if kind == "POLE_CLASSIFICATION_REVIEW":
                return self._prompt_pole_classification_review(
                    review_ctx,
                    message=msg,
                    payload=payload,
                )

            if kind == "TRUNK_MUTATION_APPROVAL":
                if _truthy_flag((review_ctx or {}).get("edited_grid_preserve_network_geometry")):
                    req_id = str((payload or {}).get("request_id", "") or "").strip()
                    self._recalc_log(
                        "Trunk mutation was requested, but edited-grid recalc preserves supplied trunk/feeder geometry; "
                        f"continuing unchanged{f' (request_id={req_id})' if req_id else ''}."
                    )
                    return {"ok": False, "continue_without_mutation": True}
                add_count = int((payload or {}).get("add_count", 0) or 0)
                remove_count = int((payload or {}).get("remove_count", 0) or 0)
                req_id = str((payload or {}).get("request_id", "") or "").strip()
                add_sample = (payload or {}).get("add_edges_sample") or []
                rem_sample = (payload or {}).get("remove_edges_sample") or []
                if not isinstance(add_sample, list):
                    add_sample = []
                if not isinstance(rem_sample, list):
                    rem_sample = []

                html_path = str(payload.get("html_path") or payload.get("preview_html_path") or "").strip()
                html_url = str(payload.get("html_url") or "").strip()
                png_path = str(payload.get("preview_png_path") or payload.get("image_path") or "").strip()
                if (not html_url) and html_path:
                    if self.maps_base_url:
                        html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                    else:
                        html_url = "file://" + html_path.replace("\\", "/")
                if (not html_url) and png_path:
                    html_url = "file://" + png_path.replace("\\", "/")

                d = _TrunkMutationApprovalDialog(
                    html_url=html_url,
                    message=(msg or "Trunk mutation approval is required."),
                    request_id=req_id,
                    add_count=add_count,
                    remove_count=remove_count,
                    add_sample=[str(x) for x in add_sample],
                    remove_sample=[str(x) for x in rem_sample],
                    parent=self,
                )
                if d.exec() == QDialog.Accepted:
                    return {"ok": True}
                return {"__CANCEL__": True}

            if kind == "DISCONNECTED_SPAN_RECONNECT":
                comp_count = int((payload or {}).get("component_count", 0) or 0)
                rebuilt = int((payload or {}).get("reconstructed_endpoint_poles", 0) or 0)
                extra = []
                if comp_count > 0:
                    extra.append(f"Disconnected span groups: {comp_count}")
                if rebuilt > 0:
                    extra.append(f"Endpoint poles to rebuild: {rebuilt}")
                suffix = ("\n\n" + "\n".join(extra)) if extra else ""
                repair = QMessageBox.question(
                    self,
                    "Reconnect Disconnected Spans",
                    (msg or "Disconnected edited-grid spans were detected.")
                    + suffix
                    + "\n\nPress Yes to reconnect them automatically at the nearest valid network point.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                return {"repair": repair}

            if kind == "NEED_RECLASSIFY_POLES":
                ok = QMessageBox.question(
                    self,
                    "Reclassify poles",
                    msg
                    + "\n\nThis preserves the pole coordinates, updates pole type/PME outputs, and rewrites the public poles_all and PME pole tables.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                return {"ok": ok, "pole_classification": ok}

            if kind == "NEED_ASSIGN_DEFAULT_CUST_IDS":
                ok = QMessageBox.question(
                    self,
                    "Assign default customer IDs",
                    msg + "\n\nAllow the program to assign default customer IDs now?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                if not ok:
                    return {"ok": False}

                d1 = _SimpleTextInputDialog("Customer ID prefix", "Enter ID prefix:", placeholder="C", parent=self)
                if d1.exec() != QDialog.Accepted:
                    return {"ok": False}
                prefix = d1.value().strip() or "C"

                d2 = _SimpleTextInputDialog("Customer ID start", "Enter starting number:", placeholder="1", parent=self)
                if d2.exec() != QDialog.Accepted:
                    return {"ok": False}
                try:
                    start = int(d2.value().strip() or "1")
                except Exception:
                    start = 1

                prompt_ctx = dict(review_ctx or {})
                rs_path = str(prompt_ctx.get("run_settings_path") or "").strip()
                if rs_path and os.path.exists(rs_path):
                    try:
                        prompt_ctx = _read_json(os.path.abspath(rs_path))
                    except Exception:
                        prompt_ctx = dict(review_ctx or {})
                prompt_ctx["allow_default_cust_ids"] = True
                prompt_ctx["default_cust_id_prefix"] = str(prefix)
                prompt_ctx["default_cust_id_start"] = int(start)

                intro_text = (
                    "Now that customer IDs are sorted out, choose whether some customer types should matter more during grid generation.\n"
                    "This uses the same prioritisation setup as the existing customer-value tool.\n"
                    "Higher-priority customers are kept first when the program must choose between alternatives or overloaded poles."
                )
                if not self._prompt_customer_value_mapping(
                    prompt_ctx,
                    allow_cancel=True,
                    force_enable=True,
                    dialog_title="Customer Prioritisation for Grid Generation",
                    intro_text=intro_text,
                    accept_text="Set prioritisation and influence grid generation",
                    cancel_text="Cancel run",
                    equal_priority_text="Skip and generate with all customers being valued equally",
                    require_mapping_on_accept=True,
                ):
                    return {"ok": False}

                cv_payload = _customer_value_response_payload_from_ctx(prompt_ctx)
                if isinstance(review_ctx, dict):
                    review_ctx.update(prompt_ctx)
                if hasattr(self, "customer_value_trim"):
                    self.customer_value_trim.setChecked(bool(cv_payload.get("enabled", 0)))
                self._update_customer_value_summary()
                return {
                    "ok": True,
                    "prefix": prefix,
                    "start": start,
                    "customer_value": cv_payload,
                }

            self._error(f"Unhandled edited-grid recalculation input request:\n\n{kind}\n\n{msg}")
            return {"__CANCEL__": True}


        def _build_results_tab(self) -> None:
            lay = QVBoxLayout(self.results_tab)
            lay.setContentsMargins(12, 12, 12, 12)
            lay.setSpacing(10)
            self._add_tab_header(
                lay,
                "Results",
                "Review generated outputs, maps, reports, and the Bill of Quantities after a successful run.",
                "No completed run yet. Results will appear here after generation finishes.",
            )

            self.results_label = QLabel(
                "No run completed yet.\n\n"
                "After a successful run, this tab will show the outputs folder, map PDF, material reports, customer output, and BOQ summary."
            )
            self.results_label.setWordWrap(True)
            self.results_label.setStyleSheet("background: #f8fafc; color: #172033; padding: 12px 14px; border: 1px solid #dce3ec; border-radius: 12px;")
            lay.addWidget(self.results_label)

            btns = QHBoxLayout()
            self.btn_open_outputs = QPushButton("Open outputs folder")
            self.btn_open_outputs.clicked.connect(self._open_outputs_folder)
            btns.addWidget(self.btn_open_outputs)

            self.btn_open_pdf = QPushButton("Open map.pdf")
            self.btn_open_pdf.setProperty("primary", True)
            self.btn_open_pdf.clicked.connect(self._open_map_pdf)
            btns.addWidget(self.btn_open_pdf)

            btns.addStretch(1)
            lay.addLayout(btns)

            # -----------------------------
            # Bill of Quantities widgets
            # -----------------------------
            self.lbl_results_boq_path = QLabel("Bill of Quantities CSV: (not created yet)")
            self.lbl_results_boq_path.setWordWrap(True)
            lay.addWidget(self.lbl_results_boq_path)

            self.tbl_results_boq = QTableWidget()
            self.tbl_results_boq.setColumnCount(3)
            self.tbl_results_boq.setHorizontalHeaderLabels(["Category", "Item", "Value"])
            self.tbl_results_boq.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            lay.addWidget(self.tbl_results_boq, stretch=1)


        def _populate_boq_results(self, rows: list[dict]) -> None:
            """
            Fill the Results-tab BOQ table from rows returned by _build_bill_of_quantities().
            """
            if not hasattr(self, "tbl_results_boq"):
                return

            rows = rows or []
            self.tbl_results_boq.setRowCount(len(rows))

            for r, row in enumerate(rows):
                cat = str(row.get("category", "") or "")
                item = str(row.get("item", "") or "")
                val = row.get("value", "")

                self.tbl_results_boq.setItem(r, 0, QTableWidgetItem(cat))
                self.tbl_results_boq.setItem(r, 1, QTableWidgetItem(item))
                self.tbl_results_boq.setItem(r, 2, QTableWidgetItem(str(val)))

            try:
                self.tbl_results_boq.resizeColumnsToContents()
            except Exception:
                pass




        def _open_outputs_folder(self) -> None:
            out_dir = str(self.ctx.get("final_dir") or "").strip()
            if not out_dir or not os.path.isdir(out_dir):
                self._info("Outputs folder not available yet.")
                return
            try:
                if sys.platform.startswith("win"):
                    os.startfile(out_dir)  # type: ignore[attr-defined]
                elif sys.platform == "darwin":
                    import subprocess
                    subprocess.run(["open", out_dir], check=False)
                else:
                    import subprocess
                    subprocess.run(["xdg-open", out_dir], check=False)
            except Exception as e:
                self._error(f"Could not open outputs folder: {e}")


        def _open_map_pdf(self) -> None:
            pdf = os.path.join(str(self.ctx.get("maps_dir") or ""), "map.pdf")
            if not os.path.exists(pdf):
                self._info("map.pdf not found yet.")
                return
            try:
                if sys.platform.startswith("win"):
                    os.startfile(pdf)  # type: ignore[attr-defined]
                elif sys.platform == "darwin":
                    import subprocess
                    subprocess.run(["open", pdf], check=False)
                else:
                    import subprocess
                    subprocess.run(["xdg-open", pdf], check=False)
            except Exception as e:
                self._error(f"Could not open map.pdf: {e}")


        def _prefill_from_ctx(self, ctx: Dict[str, Any]) -> None:
            try:
                self.project_name.setText(str(ctx.get("project_name") or ""))
                self._set_combo_value(self.trunk_source, "USER_INPUT" if int(ctx.get("user_trunk_enabled") or 0) == 1 else "AUTO")
                self.strict_user_trunk_materials.setChecked(int(ctx.get("strict_user_trunk_materials", 0) or 0) == 1)
                params = ctx.get("parameters") if isinstance(ctx.get("parameters"), dict) else {}
                generation_mode = ctx.get("feeder_generation_mode", params.get("feeder_generation_mode", "RPCST_C"))
                self._set_combo_value(self.feeder_generation_mode, str(generation_mode or "RPCST_C"))
                route_mode = ctx.get("feeder_road_mode", params.get("feeder_road_mode", "CROW_FLIES"))
                self._set_combo_value(self.feeder_route_mode, str(route_mode or "CROW_FLIES"))
                rc = ctx.get("road_corr_m", params.get("road_corr_m", 10.0))
                rd = ctx.get("road_dev_m", params.get("road_dev_m", 10.0))
                try:
                    self.feeder_primary_corr.setValue(float(rc or 10.0))
                except Exception:
                    self.feeder_primary_corr.setValue(10.0)
                try:
                    self.feeder_corr_buffer.setValue(float(rd or 10.0))
                except Exception:
                    self.feeder_corr_buffer.setValue(10.0)
                try:
                    bend_v = ctx.get("min_angle_deg", params.get("min_angle_deg", 150.0))
                    self.feeder_min_bend_deg.setValue(float(bend_v or 150.0))
                except Exception:
                    self.feeder_min_bend_deg.setValue(150.0)

                self.use_no_go.setChecked(int(ctx.get("use_no_go_zones") or 0) == 1)
                material_params = dict(self.params or {})
                material_params.update(params)
                for key in self._material_param_names():
                    if key in ctx:
                        material_params[key] = ctx.get(key)
                self._refresh_material_widgets_from_params(material_params)

                rule = str(ctx.get("exclusion_rule") or "").strip().upper()
                if rule == "NO_POLES_NO_CROSS":
                    self._set_combo_value(self.no_go_mode, "NO_POLES_NO_CROSS")
                else:
                    self._set_combo_value(self.no_go_mode, "NO_POLES_ALLOW_CROSS")

                if hasattr(self, "customer_value_trim"):
                    self.customer_value_trim.setChecked(int(ctx.get("customer_value_trim_enabled", 0) or 0) == 1)
                self._update_customer_value_summary()

                self.no_go_mode.setEnabled(self.use_no_go.isChecked())
                self.clear_inputs_after_success.setChecked(int(ctx.get("clear_inbox_after_success", 1) or 0) == 1)
                road_on = (self._combo_value(self.feeder_route_mode, "CROW_FLIES").strip().upper() == "ROAD_CONSTRAINED")
                self.feeder_primary_corr.setEnabled(road_on)
                self.feeder_corr_buffer.setEnabled(road_on)
                self._sync_strict_trunk_material_option()
                self._update_run_summary()
            except Exception:
                pass

        def _sync_strict_trunk_material_option(self) -> None:
            if not hasattr(self, "strict_user_trunk_materials"):
                return
            show = (
                hasattr(self, "respect_material_limits")
                and self.respect_material_limits.isChecked()
                and hasattr(self, "trunk_source")
                and self._combo_value(self.trunk_source, "AUTO").strip().upper() == "USER_INPUT"
            )
            self.strict_user_trunk_materials.setVisible(show)
            self.strict_user_trunk_materials.setEnabled(show)
            if hasattr(self, "strict_user_trunk_materials_help"):
                self.strict_user_trunk_materials_help.setVisible(show)

        def _apply_setup_feeder_route_settings(self, target_ctx: Dict[str, Any]) -> None:
            generation_mode = self._combo_value(self.feeder_generation_mode, "RPCST_C").strip().upper() if hasattr(self, "feeder_generation_mode") else "RPCST_C"
            if generation_mode not in ("RPCST_C", "DENSITY_SPINE"):
                generation_mode = "RPCST_C"
            mode = self._combo_value(self.feeder_route_mode, "CROW_FLIES").strip().upper()
            if mode not in ("CROW_FLIES", "ROAD_CONSTRAINED"):
                mode = "CROW_FLIES"
            primary = float(self.feeder_primary_corr.value())
            buffer = float(self.feeder_corr_buffer.value())
            primary = max(0.0, primary)
            buffer = max(0.0, buffer)

            target_ctx["feeder_generation_mode"] = generation_mode
            target_ctx["feeder_road_mode"] = mode
            target_ctx["road_corr_m"] = primary
            target_ctx["road_dev_m"] = buffer
            try:
                bend_min = float(self.feeder_min_bend_deg.value())
            except Exception:
                bend_min = 150.0
            bend_min = max(0.0, min(180.0, bend_min))
            target_ctx["min_angle_deg"] = bend_min

            if not isinstance(self.params, dict):
                self.params = {}
            self.params["feeder_generation_mode"] = generation_mode
            self.params["feeder_road_mode"] = mode
            self.params["road_corr_m"] = primary
            self.params["road_dev_m"] = buffer
            self.params["min_angle_deg"] = bend_min
            if isinstance(target_ctx, dict):
                target_ctx.setdefault("parameters", {})
                if not isinstance(target_ctx["parameters"], dict):
                    target_ctx["parameters"] = {}
                target_ctx["parameters"]["feeder_generation_mode"] = generation_mode
                target_ctx["parameters"]["feeder_road_mode"] = mode
                target_ctx["parameters"]["road_corr_m"] = primary
                target_ctx["parameters"]["road_dev_m"] = buffer
                target_ctx["parameters"]["min_angle_deg"] = bend_min

        def _action_open_run_settings(self) -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Open run_settings.json", self.base["program_root"], "JSON (*.json)")
            if not path:
                return
            try:
                rs_path = os.path.abspath(path)
                ctx = _read_json(rs_path)
                ctx["run_settings_path"] = rs_path
                if "user_trunk_enabled" not in ctx:
                    ctx["user_trunk_enabled"] = 0
                if "strict_user_trunk_materials" not in ctx:
                    ctx["strict_user_trunk_materials"] = 0
                _write_json(rs_path, ctx)

                self.ctx = ctx
                self._prefill_from_ctx(ctx)
                self._refresh_inbox_status()
                self._update_run_summary()
                self._log(f"Loaded run_settings.json:\n  {rs_path}")
                self._show_page(self.run_tab, confirm_material=False)
            except Exception as e:
                self._error(f"Failed to open run_settings.json: {e}")

        def _refresh_inbox_status(self) -> None:
            pm = _plan_mode(self.ctx) if isinstance(self.ctx, dict) and self.ctx else "CROW_FLIES"
            fr = self._combo_value(self.feeder_route_mode, "CROW_FLIES").strip().upper() if hasattr(self, "feeder_route_mode") else (_feeder_road_mode(self.ctx) if isinstance(self.ctx, dict) and self.ctx else "CROW_FLIES")
            trunk_mode = self._combo_value(self.trunk_source, "AUTO").strip().upper() if hasattr(self, "trunk_source") else "AUTO"
            use_no_go = self.use_no_go.isChecked() if hasattr(self, "use_no_go") else False
            roads_needed = (pm == "RESPECT_ROADS") or (fr == "ROAD_CONSTRAINED")

            rules = {
                "inbox_cust": {"required": True, "allow_zero": False},
                "inbox_src": {"required": True, "allow_zero": False},
                "inbox_roads": {"required": roads_needed, "allow_zero": (not roads_needed)},
                "inbox_highways": {"required": False, "allow_zero": True},
                "inbox_trunk": {"required": (trunk_mode == "USER_INPUT"), "allow_zero": True},
                "inbox_no_go": {"required": use_no_go, "allow_zero": (not use_no_go)},
            }

            for key, rule in rules.items():
                folder = self.inbox[key]
                exists = os.path.isdir(folder)
                shp_count = _count_shps(folder) if exists else -1

                required = bool(rule["required"])
                allow_zero = bool(rule["allow_zero"])
                status_text, color = _inbox_rule(required=required, allow_zero=allow_zero, shp_count=shp_count, folder_exists=exists)

                req_label = "Required" if required else ("Optional" if allow_zero else "Required by setting")
                if color == "#c8f7c5":
                    state_label = "Ready"
                elif color == "#ffcccc":
                    state_label = "Missing"
                elif color == "#ffe7b3":
                    state_label = "Check"
                else:
                    state_label = "Not used"
                full = f"{req_label}  •  {state_label} — {status_text}"

                lab = self.inbox_rows[key]["status"]
                lab.setText(full)

                if color == "#c8f7c5":
                    _fmt_status_label(lab, "#ecf8f0", "#124d2d")
                elif color == "#ffcccc":
                    _fmt_status_label(lab, "#fff0f0", "#8b1a1a")
                elif color == "#ffe7b3":
                    _fmt_status_label(lab, "#fff8e5", "#624300")
                else:
                    _fmt_status_label(lab, "#f3f6fa", "#4e5d70")
            self._update_run_summary()

        def _prepare_new_run(self) -> None:
            name = self.project_name.text().strip()
            if not name:
                self._error("Project name is required.")
                return

            ctx = _create_minimal_run_settings_for_stage1(self.base, name)

            ctx["user_trunk_enabled"] = 1 if self._combo_value(self.trunk_source, "AUTO") == "USER_INPUT" else 0
            ctx["strict_user_trunk_materials"] = 1 if (ctx["user_trunk_enabled"] == 1 and self.respect_material_limits.isChecked() and self.strict_user_trunk_materials.isChecked()) else 0
            ctx["trg_sel"] = 2
            ctx["max_turn_deg"] = 30.0
            ctx["max_highway_crossings"] = 1
            ctx["use_highways_constraint"] = 1
            ctx["trunk_tag_mode"] = "PROGRAM"
            ctx["use_no_go_zones"] = 1 if self.use_no_go.isChecked() else 0
            ctx["clear_inbox_after_success"] = 1 if self.clear_inputs_after_success.isChecked() else 0
            self._apply_setup_feeder_route_settings(ctx)
            self._apply_material_settings_to_params(ctx, save=True)
            self._apply_customer_value_settings_to_ctx(ctx)

            if ctx["use_no_go_zones"] == 1:
                # 0 = ALLOW (lines may cross), 1 = STRICT (lines cannot cross)
                ctx["exclusion_rule"] = self._combo_value(self.no_go_mode, "NO_POLES_ALLOW_CROSS")
            else:
                ctx["exclusion_rule"] = ""
                ctx["exclusion_shp"] = ""

            # New project run must not inherit floating-component decisions.
            ctx.pop("floating_component_actions", None)
            ctx.pop("floating_component_actions_meta", None)
            ctx.pop("floating_component_actions_auto", None)

            _write_json(ctx["run_settings_path"], ctx)
            self.ctx = ctx
            self._refresh_inbox_status()

            self._log("Prepared new project (run_settings.json created automatically).")
            self._log(f"  Project dir: {ctx.get('project_dir')}")
            self._log(f"  Run settings: {ctx.get('run_settings_path')}")
            self._update_run_summary()
            self._info(
                "New run prepared.\n\n"
                "Next:\n"
                "1) Place input shapefiles into inbox_inputs/*\n"
                "2) Use the Inbox status panel and Refresh button to confirm.\n"
                "3) Click “Start / Resume Run”."
            )
            self._show_page(self.run_tab, confirm_material=False)

        def _review_invalid_customer_geometries(self) -> bool:
            try:
                shp = _resolve_project_input_shps(self.ctx)
                cust_path = str(shp.get("cust_shp") or "").strip()
                if not cust_path:
                    return True
                invalid = _invalid_customer_geometry_records(cust_path)
                if not invalid:
                    return True
                try:
                    gdf = gpd.read_file(cust_path)
                    valid_count = max(0, int(len(gdf)) - int(len(invalid)))
                except Exception:
                    valid_count = 0

                d = _InvalidCustomerGeometryDialog(
                    path=cust_path,
                    records=invalid,
                    valid_count=valid_count,
                    parent=self,
                )
                if d.exec() != QDialog.Accepted:
                    return False

                stats = _apply_customer_geometry_review(cust_path, d.actions())
                self._log(
                    "Customer geometry review applied: "
                    f"ignored={int(stats.get('ignored', 0))}, "
                    f"assigned_points={int(stats.get('assigned', 0))}."
                )
                return True
            except Exception as e:
                self._error(f"Customer geometry review failed:\n{e}")
                return False

        def _start_run(self) -> None:
            if not self.ctx or not self.ctx.get("run_settings_path"):
                self._error("No project prepared/loaded.\n\nUse Setup → Prepare new run, or File → Open run_settings.json (Resume).")
                return

            if not self._confirm_save_material_changes():
                return

            try:
                self.ctx["user_trunk_enabled"] = 1 if self._combo_value(self.trunk_source, "AUTO") == "USER_INPUT" else 0
                self.ctx["strict_user_trunk_materials"] = 1 if (self.ctx["user_trunk_enabled"] == 1 and self.respect_material_limits.isChecked() and self.strict_user_trunk_materials.isChecked()) else 0
                self.ctx["trg_sel"] = 2
                self.ctx["max_turn_deg"] = 30.0
                self.ctx["max_highway_crossings"] = 1
                self.ctx["use_highways_constraint"] = 1
                self.ctx["trunk_tag_mode"] = "PROGRAM"
                self.ctx["clear_inbox_after_success"] = 1 if self.clear_inputs_after_success.isChecked() else 0
                self._apply_setup_feeder_route_settings(self.ctx)
                self._apply_material_settings_to_params(self.ctx, save=False)
                self._apply_customer_value_settings_to_ctx(self.ctx)

                # Persist latest Variables-tab values before Stage 1 reads parameters.txt.
                self._save_global_params()

                self.ctx["use_no_go_zones"] = 1 if self.use_no_go.isChecked() else 0

                if self.ctx["use_no_go_zones"] == 1:
                    self.ctx["exclusion_rule"] = self._combo_value(self.no_go_mode, "NO_POLES_ALLOW_CROSS")
                else:
                    self.ctx["exclusion_rule"] = ""
                    self.ctx["exclusion_shp"] = ""

                _write_json(os.path.abspath(self.ctx["run_settings_path"]), self.ctx)
            except Exception:
                pass

            is_new_run = not bool(self.ctx.get("run_dir"))
            if is_new_run:
                # Prevent stale floating-component decisions from older projects/runs.
                self.ctx.pop("floating_component_actions", None)
                self.ctx.pop("floating_component_actions_meta", None)
                self.ctx.pop("floating_component_actions_auto", None)
            self._refresh_inbox_status()

            rs_path = os.path.abspath(self.ctx["run_settings_path"])
            if is_new_run:
                try:
                    _ingest_inbox_into_project_inputs(self.ctx)
                    _write_json(rs_path, self.ctx)
                except Exception as e:
                    self._error(str(e))
                    return

            try:
                if not self._review_invalid_customer_geometries():
                    return
                _validate_project_inputs_strict(self.ctx)
                if int(self.ctx.get("customer_value_trim_enabled", 0) or 0) == 1:
                    if not self._prompt_customer_value_mapping(self.ctx, allow_cancel=True):
                        return
                _write_json(rs_path, self.ctx)
            except Exception as e:
                self._error(f"INPUT VALIDATION ERROR:\n{e}")
                return

            hw = str(self.ctx.get("highways_shp") or "").strip()
            if hw and (not os.path.exists(hw)):
                self._error(
                    "HIGHWAYS INPUT ERROR:\n"
                    "A highways shapefile path was set, but the file was not found."
                )
                return

            self.btn_start.setEnabled(False)
            self.btn_cancel.setEnabled(True)
            self.lbl_stage.setText("Stage: starting...")
            self.lbl_prog.setText("0%")
            if hasattr(self, "progress_bar"):
                self.progress_bar.setValue(0)

            self.worker_thread = QThread()
            self.worker = PipelineWorker(ctx=dict(self.ctx), is_new_run=is_new_run)
            self.worker.moveToThread(self.worker_thread)

            self.worker_thread.started.connect(self.worker.run)

            self.worker.log.connect(self._log)
            self.worker.stage.connect(self._on_stage)
            self.worker.progress.connect(self._on_progress)
            self.worker.need_input.connect(self._on_need_input)
            self.worker.map_ready.connect(self._on_map_ready)
            self.worker.heartbeat.connect(self._on_worker_heartbeat)
            self.worker.finished.connect(self._on_finished)
            self.worker.failed.connect(self._on_failed)
            self.worker_heartbeat_request.connect(self.worker.heartbeat_ping)

            self._start_run_watchdog()
            self.worker_thread.start()
            self._log(
                "Run monitor active: the GUI will report current stage and elapsed time every 30 seconds while the run is active.",
                count_as_activity=False,
            )
            self._show_page(self.run_tab, confirm_material=False)
            self._refresh_workflow_summary()

        def _cancel_run(self) -> None:
            if self.worker:
                self.worker.cancel()
                self._log("Cancel requested...")
            self.btn_cancel.setEnabled(False)

        @Slot(str)
        def _on_stage(self, s: str) -> None:
            now = time.time()
            prev_stage = self._run_watchdog_stage_label
            prev_stage_started_ts = float(self._run_stage_started_ts or 0.0)
            new_stage = str(s or "").strip()
            if prev_stage and prev_stage != new_stage and prev_stage_started_ts > 0.0:
                self._log(
                    f"Stage checkpoint: {prev_stage} ran for {self._format_elapsed(now - prev_stage_started_ts)}.",
                    count_as_activity=False,
                )
            self.lbl_stage.setText(f"Stage: {s}")
            self._run_watchdog_stage_label = new_stage
            self._run_stage_started_ts = now
            if new_stage:
                self._log(
                    f"Stage checkpoint: entered {new_stage} at run elapsed {self._format_elapsed(now - float(self._run_started_ts or now))}.",
                    count_as_activity=False,
                )
            self._mark_run_activity("stage")

        @Slot(int)
        def _on_progress(self, p: int) -> None:
            self.lbl_prog.setText(f"{p}%")
            if hasattr(self, "progress_bar"):
                self.progress_bar.setValue(max(0, min(100, int(p))))
            self._mark_run_activity("progress")

        @Slot(str)
        def _on_map_ready(self, base_url: str) -> None:
            self.maps_base_url = base_url
            self._mark_run_activity("map")
            self._log(f"Map server ready: {base_url}")


        def _prompt_pole_classification_review(self, review_ctx: Dict[str, Any], *, message: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            poles = payload.get("poles") or []
            if not isinstance(poles, list):
                poles = []
            summary = payload.get("summary") or {}
            if not isinstance(summary, dict):
                summary = {}

            html_path = str(payload.get("html_path") or payload.get("preview_html_path") or "").strip()
            html_url = str(payload.get("html_url") or "").strip()
            if not html_url:
                try:
                    if not html_path:
                        request_id = str(
                            payload.get("request_id")
                            or (payload.get("actions_meta") or {}).get("review_sig", "")
                            or "POLEREVIEW"
                        ).strip()
                        html_path = _write_pole_review_map_html(
                            review_ctx,
                            poles,
                            request_id=request_id,
                            type_labels=payload.get("type_labels") if isinstance(payload.get("type_labels"), dict) else None,
                            type_colors=payload.get("type_colors") if isinstance(payload.get("type_colors"), dict) else None,
                        )
                    if html_path:
                        if self.maps_base_url:
                            html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                        else:
                            html_url = "file://" + html_path.replace("\\", "/")
                except Exception as e:
                    self._log(f"WARNING: could not build pole review map preview: {e}")
                    html_path = ""
                    html_url = ""

            d = _PoleClassificationReviewDialog(
                message=(message or "Review pole classifications before BOQ generation."),
                poles=poles,
                summary=summary,
                html_path=html_path,
                html_url=html_url,
                parent=self,
            )
            if d.exec() != QDialog.Accepted:
                return None
            self._log("Pole classification review confirmed.")
            return {"overrides": d.overrides()}


        @Slot(dict)
        def _on_need_input(self, need: dict) -> None:
            if not self.worker:
                return
            self._run_waiting_for_user_input = True
            self._mark_run_activity("need_input")

            kind = str(need.get("kind") or "").strip().upper()
            msg = str(need.get("message") or "")
            payload = need.get("payload") or {}
            if not isinstance(payload, dict):
                payload = {}

            # --------------------------
            # 1) Trunk cluster K chooser
            # --------------------------
            if kind == "CHOOSE_TRUNK_CLUSTER_K":
                html_url = str(payload.get("html_url") or "").strip()



                html_path = str(payload.get("html_path") or "").strip()
                html_url = str(payload.get("html_url") or "").strip()

                if not html_url:
                    if html_path:
                        if self.maps_base_url:
                            html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                        else:
                            html_url = "file://" + html_path.replace("\\", "/")

                if not html_url:
                    self._error("Cluster preview HTML URL missing.")
                    self.worker.apply_user_input({"__CANCEL__": True})
                    self._run_waiting_for_user_input = False
                    return

                d = _ClusterChooseDialog(html_url=html_url, parent=self)
                if d.exec() == QDialog.Accepted:
                    self.worker.apply_user_input({"k": d.chosen_k()})
                    self._log(f"Selected trunk_cluster_k = {d.chosen_k()}")
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 2) Floating components chooser (Stage 9)
            # --------------------------
            if kind == "FLOATING_COMPONENT_DECISIONS":
                comps = payload.get("components") or []
                if not isinstance(comps, list):
                    comps = []


                html_path = str(payload.get("html_path") or "").strip()
                html_url = str(payload.get("html_url") or "").strip()
                if (not html_url) and html_path:
                    if self.maps_base_url:
                        html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                    else:
                        html_url = "file://" + html_path.replace("\\", "/")

                if not html_url:
                    self._log("WARNING: Floating components HTML missing; showing table-only dialog.")
                    html_url = ""  # table-only dialog


                if not html_url:
                    # No map available (usually CRS missing). Still show the table so the user can decide.
                    try:
                        self._log("WARNING: Floating components HTML missing; showing table-only dialog.")
                    except Exception:
                        pass
                    html_url = ""

                d = _FloatingComponentsDialog(html_url=html_url, components=comps, parent=self)
                if d.exec() == QDialog.Accepted:
                    self.worker.apply_user_input({"actions": d.actions()})
                    self._log("Applied floating component decisions.")
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 3) Confirm trunk target selection
            # --------------------------
            if kind == "CONFIRM_TRG_SEL":
                ok = QMessageBox.question(
                    self,
                    "Confirm trunk target selection",
                    msg + "\n\nProceed?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                self.worker.apply_user_input({"ok": ok})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 4) User trunk gap stitching decision
            # --------------------------
            if kind == "USER_TRUNK_STITCH_DECISION":
                info = ""
                try:
                    ncomp = int((payload or {}).get("input_components_n", 0) or 0)
                    nparts = int((payload or {}).get("line_parts_n", 0) or 0)
                    if ncomp > 0 or nparts > 0:
                        info = f"\n\nDetected components: {ncomp}\nLine parts: {nparts}"
                except Exception:
                    info = ""
                stitch = QMessageBox.question(
                    self,
                    "Disconnected Trunk Detected",
                    msg + info + "\n\nPress Yes to stitch trunk gaps automatically.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                self.worker.apply_user_input({"stitch": stitch})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 5) Trunk mutation approval
            # --------------------------
            if kind == "TRUNK_MUTATION_APPROVAL":
                add_count = int((payload or {}).get("add_count", 0) or 0)
                remove_count = int((payload or {}).get("remove_count", 0) or 0)
                req_id = str((payload or {}).get("request_id", "") or "").strip()
                add_sample = (payload or {}).get("add_edges_sample") or []
                rem_sample = (payload or {}).get("remove_edges_sample") or []
                if not isinstance(add_sample, list):
                    add_sample = []
                if not isinstance(rem_sample, list):
                    rem_sample = []

                html_path = str(payload.get("html_path") or payload.get("preview_html_path") or "").strip()
                html_url = str(payload.get("html_url") or "").strip()
                png_path = str(payload.get("preview_png_path") or payload.get("image_path") or "").strip()
                if (not html_url) and html_path:
                    if self.maps_base_url:
                        html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                    else:
                        html_url = "file://" + html_path.replace("\\", "/")
                if (not html_url) and png_path:
                    html_url = "file://" + png_path.replace("\\", "/")

                d = _TrunkMutationApprovalDialog(
                    html_url=html_url,
                    message=(msg or "Trunk mutation approval is required."),
                    request_id=req_id,
                    add_count=add_count,
                    remove_count=remove_count,
                    add_sample=[str(x) for x in add_sample],
                    remove_sample=[str(x) for x in rem_sample],
                    parent=self,
                )
                if d.exec() == QDialog.Accepted:
                    self.worker.apply_user_input({"ok": True})
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 6) Trunk material limit review
            # --------------------------
            if kind == "TRUNK_MATERIAL_REVIEW":
                html_path = str(payload.get("html_path") or payload.get("preview_html_path") or "").strip()
                html_url = str(payload.get("html_url") or "").strip()
                if (not html_url) and html_path:
                    if self.maps_base_url:
                        html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                    else:
                        html_url = "file://" + html_path.replace("\\", "/")

                d = _TrunkMaterialReviewDialog(
                    html_url=html_url,
                    message=(msg or "Trunk material review is required."),
                    payload=payload,
                    parent=self,
                )
                if d.exec() == QDialog.Accepted:
                    action = d.action()
                    if action == "STOP_AND_ADJUST":
                        self.worker.apply_user_input({"action": "STOP_AND_ADJUST"})
                    else:
                        self.worker.apply_user_input({"action": action})
                        self._log(f"Applied trunk material decision: {action}")
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            if kind == "TRUNK_DEADEND_DECISION":
                html_path = str(payload.get("html_path") or payload.get("preview_html_path") or "").strip()
                html_url = str(payload.get("html_url") or "").strip()
                if (not html_url) and html_path:
                    if self.maps_base_url:
                        html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                    else:
                        html_url = "file://" + html_path.replace("\\", "/")

                candidates = payload.get("candidates") or []
                if not isinstance(candidates, list):
                    candidates = []

                d = _TrunkDeadendDecisionDialog(
                    html_url=html_url,
                    message=(msg or "Unused trunk dead-end review is required."),
                    candidates=candidates,
                    parent=self,
                )
                if d.exec() == QDialog.Accepted:
                    self.worker.apply_user_input({"actions": d.actions()})
                    self._log("Applied trunk dead-end primary decisions.")
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            if kind == "TRUNK_DEADEND_REDRAW_REVIEW":
                html_path = str(payload.get("html_path") or payload.get("preview_html_path") or "").strip()
                html_url = str(payload.get("html_url") or "").strip()
                if (not html_url) and html_path:
                    if self.maps_base_url:
                        html_url = self.maps_base_url.rstrip("/") + "/" + os.path.basename(html_path)
                    else:
                        html_url = "file://" + html_path.replace("\\", "/")

                candidates = payload.get("candidates") or []
                if not isinstance(candidates, list):
                    candidates = []
                proposals = payload.get("proposals") or []
                if not isinstance(proposals, list):
                    proposals = []
                candidate_results = payload.get("candidate_results") or []
                if not isinstance(candidate_results, list):
                    candidate_results = []

                d = _TrunkDeadendRedrawReviewDialog(
                    html_url=html_url,
                    message=(msg or "Trunk reuse redraw review is required."),
                    candidates=candidates,
                    proposals=proposals,
                    candidate_results=candidate_results,
                    parent=self,
                )
                if d.exec() == QDialog.Accepted:
                    self.worker.apply_user_input({"actions": d.actions()})
                    self._log("Applied trunk dead-end redraw review decisions.")
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            if kind == "POLE_CLASSIFICATION_REVIEW":
                resp = self._prompt_pole_classification_review(self.worker.ctx, message=msg, payload=payload)
                if resp is None:
                    self.worker.apply_user_input({"__CANCEL__": True})
                else:
                    self.worker.apply_user_input(resp)
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 7) EPSG / UTM prompt
            # --------------------------
            if kind in ("NEED_UTM_ZONE", "NEED_EPSG"):
                d = _SimpleTextInputDialog(
                    title="UTM / EPSG required",
                    label=(
                        msg + "\n\n"
                        "Enter UTM zone code like 35N/35S, or a UTM EPSG like 32635.\n"
                        "Valid UTM EPSG: 32601-32660 (north), 32701-32760 (south)."
                    ),
                    placeholder="e.g. 36N or 32636",
                    parent=self,
                )
                if d.exec() == QDialog.Accepted:
                    self.worker.apply_user_input({"raw": d.value()})
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 8) Remote decisions
            # --------------------------
            if kind == "REMOTE_DECISIONS":
                rc = payload.get("remote_candidates") or []
                if not isinstance(rc, list):
                    rc = []
                d = _RemotePolicyDialog(rc, parent=self)
                if d.exec() == QDialog.Accepted:
                    policy, include_raw = d.result()
                    self.worker.apply_user_input({"policy": policy, "include_raw": include_raw})
                else:
                    self.worker.apply_user_input({"__CANCEL__": True})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 9) Reclassify poles for public pole output
            # --------------------------
            if kind == "NEED_RECLASSIFY_POLES":
                ok = QMessageBox.question(
                    self,
                    "Reclassify poles",
                    msg
                    + "\n\nThis preserves the pole coordinates, updates pole type/PME outputs, and rewrites the public poles_all and PME pole tables.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                self.worker.apply_user_input({"ok": ok, "pole_classification": ok})
                self._run_waiting_for_user_input = False
                return

            # --------------------------
            # 10) Assign default customer IDs
            # --------------------------
            if kind == "NEED_ASSIGN_DEFAULT_CUST_IDS":
                ok = QMessageBox.question(
                    self,
                    "Assign default customer IDs",
                    msg + "\n\nAllow the program to assign default customer IDs now?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                ) == QMessageBox.Yes
                if not ok:
                    self.worker.apply_user_input({"ok": False})
                    self._run_waiting_for_user_input = False
                    return

                d1 = _SimpleTextInputDialog("Customer ID prefix", "Enter ID prefix:", placeholder="C", parent=self)
                if d1.exec() != QDialog.Accepted:
                    self.worker.apply_user_input({"ok": False})
                    self._run_waiting_for_user_input = False
                    return
                prefix = d1.value().strip() or "C"

                d2 = _SimpleTextInputDialog("Customer ID start", "Enter starting number:", placeholder="1", parent=self)
                if d2.exec() != QDialog.Accepted:
                    self.worker.apply_user_input({"ok": False})
                    self._run_waiting_for_user_input = False
                    return
                try:
                    start = int(d2.value().strip() or "1")
                except Exception:
                    start = 1

                prompt_ctx = dict(self.ctx or {})
                rs_path = str(prompt_ctx.get("run_settings_path") or "").strip()
                if rs_path and os.path.exists(rs_path):
                    try:
                        prompt_ctx = _read_json(os.path.abspath(rs_path))
                    except Exception:
                        prompt_ctx = dict(self.ctx or {})
                prompt_ctx["allow_default_cust_ids"] = True
                prompt_ctx["default_cust_id_prefix"] = str(prefix)
                prompt_ctx["default_cust_id_start"] = int(start)

                intro_text = (
                    "Now that customer IDs are sorted out, choose whether some customer types should matter more during grid generation.\n"
                    "This uses the same prioritisation setup as the existing customer-value tool.\n"
                    "Higher-priority customers are kept first when the program must choose between alternatives or overloaded poles."
                )
                if not self._prompt_customer_value_mapping(
                    prompt_ctx,
                    allow_cancel=True,
                    force_enable=True,
                    dialog_title="Customer Prioritisation for Grid Generation",
                    intro_text=intro_text,
                    accept_text="Set prioritisation and influence grid generation",
                    cancel_text="Cancel run",
                    equal_priority_text="Skip and generate with all customers being valued equally",
                    require_mapping_on_accept=True,
                ):
                    self.worker.apply_user_input({"ok": False})
                    self._run_waiting_for_user_input = False
                    return

                cv_payload = _customer_value_response_payload_from_ctx(prompt_ctx)
                if isinstance(self.ctx, dict):
                    self.ctx.update(prompt_ctx)
                if hasattr(self, "customer_value_trim"):
                    self.customer_value_trim.setChecked(bool(cv_payload.get("enabled", 0)))
                self._update_customer_value_summary()
                self.worker.apply_user_input(
                    {
                        "ok": True,
                        "prefix": prefix,
                        "start": start,
                        "customer_value": cv_payload,
                    }
                )
                self._run_waiting_for_user_input = False
                return

            QMessageBox.critical(self, "Unhandled input request", f"Unhandled NEED_USER_INPUT kind:\n{kind}\n\n{msg}")
            self.worker.apply_user_input({"__CANCEL__": True})
            self._run_waiting_for_user_input = False


        @Slot(dict)
        def _on_finished(self, ctx: dict) -> None:
            now = time.time()
            self._mark_run_activity("finished")
            stage_label = self._current_run_stage_label()
            total_elapsed = self._format_elapsed(now - float(self._run_started_ts or now))
            stage_elapsed = self._format_elapsed(now - float(self._run_stage_started_ts or now))
            self._log(
                f"Run finished after {total_elapsed}. Final stage {stage_label} lasted {stage_elapsed}.",
                count_as_activity=False,
            )
            # Save final ctx from worker
            self.ctx = dict(ctx or {})

            # UI state
            self.btn_start.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            self.lbl_stage.setText("Stage: complete")
            self.lbl_prog.setText("100%")
            if hasattr(self, "progress_bar"):
                self.progress_bar.setValue(100)

            # Results text
            out_dir = str(self.ctx.get("final_dir") or self.ctx.get("run_dir") or "(unknown)")
            pdf = os.path.join(str(self.ctx.get("maps_dir") or ""), "map.pdf")

            try:
                best_effort_notice = str(self.ctx.get("stage10a_best_effort_notice") or "").strip()
                extra = f"\n\nWarning:\n  {best_effort_notice}\n" if best_effort_notice else ""
                self.results_label.setText(
                    "Run complete.\n\n"
                    f"Outputs folder:\n  {out_dir}\n\n"
                    f"Map PDF:\n  {pdf}\n"
                    f"{extra}"
                )
            except Exception:
                pass

            try:
                best_effort_notice = str(self.ctx.get("stage10a_best_effort_notice") or "").strip()
                if best_effort_notice:
                    QMessageBox.warning(
                        self,
                        "Best Effort Trim",
                        "The run completed, but material trimming could not fully bring the design within stock limits.\n\n"
                        + best_effort_notice,
                    )
            except Exception:
                pass

            # Auto-clear inbox after success (optional)
            try:
                should_clear_inputs = int(self.ctx.get("clear_inbox_after_success", 1) or 0) == 1
                if str(self.ctx.get("input_mode") or "") == "INBOX" and should_clear_inputs:
                    _clear_inbox_after_success(self.ctx)
                    self._log("Cleared inbox_inputs after success.")
                    self._refresh_inbox_status()
                elif str(self.ctx.get("input_mode") or "") == "INBOX":
                    self._log("Kept inbox_inputs files (clear after success is disabled).")
            except Exception:
                pass

            # Switch tab + cleanup thread
            try:
                boq_rows, boq_csv_path = _build_bill_of_quantities(self)
                self.ctx["bill_of_quantities_csv"] = boq_csv_path
                self._populate_boq_results(boq_rows)

                csv_path = str(self.ctx.get("bill_of_quantities_csv", "") or "").strip()
                if csv_path and hasattr(self, "lbl_results_boq_path"):
                    self.lbl_results_boq_path.setText(f"Bill of Quantities CSV: {csv_path}")

                if boq_csv_path:
                    self._log(f"Bill of quantities written: {boq_csv_path}")
            except Exception as e:
                self._log(f"WARNING: could not write bill_of_quantities.csv: {e}")
                csv_path = ""
            # Switch tab + cleanup thread
            try:
                self._show_page(self.results_tab, confirm_material=False)
            except Exception:
                pass
            self._update_run_summary()
            self._refresh_workflow_summary()

            self._cleanup_worker()


        @Slot(str)
        def _on_failed(self, err: str) -> None:
            now = time.time()
            self._mark_run_activity("failed")
            stage_label = self._current_run_stage_label()
            total_elapsed = self._format_elapsed(now - float(self._run_started_ts or now))
            stage_elapsed = self._format_elapsed(now - float(self._run_stage_started_ts or now))
            self._log(
                f"Run failed after {total_elapsed}. Last stage {stage_label} had been active for {stage_elapsed}.",
                count_as_activity=False,
            )
            self.btn_start.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            if hasattr(self, "progress_bar"):
                self.progress_bar.setValue(0)
            self._cleanup_worker()
            self._update_run_summary()
            self._error(f"Run failed:\n\n{err}\n\nSee log for details.")


        def _cleanup_worker(self) -> None:
            self._stop_run_watchdog()
            try:
                if self.worker_thread:
                    self.worker_thread.quit()
                    self.worker_thread.wait(2000)
            except Exception:
                pass
            self.worker_thread = None
            self.worker = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", default="", help="Optional: path to existing run_settings.json to resume")
    args = ap.parse_args()

    if not _QT_AVAILABLE:
        print("ERROR: This Stage 13 requires PySide6 for the desktop GUI.")
        print("Install with:")
        print("  pip install PySide6 PySide6-Addons")
        return 2

    app = QApplication(sys.argv)
    win = Stage13GUI(args)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
