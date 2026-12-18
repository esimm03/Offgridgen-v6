# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules


ROOT = Path.cwd()
APP_NAME = "OffGridGen"
ICON = ROOT.parent / "Misc" / "OffGridGen logo.ico"


def _safe_collect(package: str, collector, *args, **kwargs):
    try:
        return collector(package, *args, **kwargs)
    except Exception:
        return []


datas = [
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "parameters.txt"), "."),
    (str(ROOT / "customer_value_profiles.json"), "."),
]
binaries = []
hiddenimports = [
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineWidgets",
]

for package in ("geopandas", "pyogrio", "pyproj", "shapely", "folium"):
    datas += _safe_collect(package, collect_data_files)
    binaries += _safe_collect(package, collect_dynamic_libs)
    hiddenimports += _safe_collect(package, collect_submodules)


a = Analysis(
    [str(ROOT / "stage13_main_controller.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(ICON) if ICON.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=APP_NAME,
)
