from __future__ import annotations

import csv
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon


CRS = "EPSG:32735"
PROJECT_NAME = "Customer_Weighting_Service_Validation_Project"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _wipe_shapefile(path: Path) -> None:
    for sidecar in path.parent.glob(f"{path.stem}.*"):
        sidecar.unlink(missing_ok=True)


def _write_shapefile(gdf: gpd.GeoDataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _wipe_shapefile(path)
    gdf.to_file(path, driver="ESRI Shapefile", engine="pyogrio")


def _project_dirs(root: Path) -> dict[str, Path]:
    project_dir = root / "projects" / PROJECT_NAME
    inputs_dir = project_dir / "inputs"
    paths = {
        "project": project_dir,
        "inputs": inputs_dir,
        "customers": inputs_dir / "customer_points",
        "source": inputs_dir / "power_source",
        "roads": inputs_dir / "roads",
        "highways": inputs_dir / "highways",
        "trunk": inputs_dir / "trunk_line",
        "exclusion": inputs_dir / "exclusion_zones",
        "nogo": inputs_dir / "no_go_zones",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _build_customer_points() -> gpd.GeoDataFrame:
    road_y = 8_500_000.0
    data = [
        {"label": "House A", "unit_type": "House", "rank_hint": 1, "svc_m_exp": 10.0, "exp_w_on": "DROP", "exp_w_off": "KEEP", "geometry": Point(500_040.0, road_y + 10.0)},
        {"label": "House B", "unit_type": "House", "rank_hint": 1, "svc_m_exp": 12.0, "exp_w_on": "DROP", "exp_w_off": "KEEP", "geometry": Point(500_080.0, road_y + 12.0)},
        {"label": "Shop", "unit_type": "Shop", "rank_hint": 2, "svc_m_exp": 16.0, "exp_w_on": "DROP", "exp_w_off": "KEEP", "geometry": Point(500_120.0, road_y + 16.0)},
        {"label": "School", "unit_type": "School", "rank_hint": 3, "svc_m_exp": 18.0, "exp_w_on": "KEEP", "exp_w_off": "DROP", "geometry": Point(500_160.0, road_y + 18.0)},
        {"label": "Clinic", "unit_type": "Clinic", "rank_hint": 4, "svc_m_exp": 20.0, "exp_w_on": "KEEP", "exp_w_off": "DROP", "geometry": Point(500_200.0, road_y + 20.0)},
    ]
    return gpd.GeoDataFrame(data, crs=CRS)


def _build_source() -> gpd.GeoDataFrame:
    road_y = 8_500_000.0
    source_poly = Polygon(
        [
            (499_995.0, road_y - 5.0),
            (500_005.0, road_y - 5.0),
            (500_005.0, road_y + 5.0),
            (499_995.0, road_y + 5.0),
            (499_995.0, road_y - 5.0),
        ]
    )
    return gpd.GeoDataFrame(
        [{"src_name": "TX-01", "test_id": "CWV1", "geometry": source_poly}],
        crs=CRS,
    )


def _build_roads() -> gpd.GeoDataFrame:
    road = LineString([(500_000.0, 8_500_000.0), (500_200.0, 8_500_000.0)])
    return gpd.GeoDataFrame(
        [{"road_name": "Main Rd", "road_id": "R1", "geometry": road}],
        crs=CRS,
    )


def _build_user_trunk() -> gpd.GeoDataFrame:
    trunk = LineString([(500_005.0, 8_500_000.0), (500_200.0, 8_500_000.0)])
    return gpd.GeoDataFrame(
        [{"trunk_id": "T1", "trunk_nm": "Validation Trunk", "geometry": trunk}],
        crs=CRS,
    )


def _write_reference_files(project_dir: Path, customers: gpd.GeoDataFrame) -> None:
    readme = project_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Customer Weighting Service Validation",
                "",
                "This project is a tiny QGIS-ready test pack for validating customer weighting during service-material trimming.",
                "",
                "## What is included",
                "",
                "- `inputs/customer_points/User_Points.shp`",
                "- `inputs/power_source/Power Source_1.shp`",
                "- `inputs/roads/Roads_1.shp`",
                "- `inputs/trunk_line/User_Trunk_1.shp`",
                "",
                "## Geometry intent",
                "",
                "- One straight road from the source to the final customer area.",
                "- Five customer points placed near likely pole positions.",
                "- One optional straight user trunk aligned to the road.",
                "- Expected service lengths are encoded in `svc_m_exp`.",
                "",
                "## Recommended validation run",
                "",
                "- Plan mode: `RESPECT_ROADS`",
                "- `max_svc_m = 30`",
                "- `max_service_cable_m = 40`",
                "- Enable material limits",
                "- Enable customer-value-influenced trimming",
                "- Optional: set trunk source to `USER_INPUT` and use `inputs/trunk_line/User_Trunk_1.shp`",
                "- In the customer value popup, select `unit_type`",
                "- Rank: `Clinic > School > Shop > House`",
                "",
                "## Expected result",
                "",
                "- With weighting ON: `Clinic` and `School` remain served.",
                "- With weighting OFF: `House A`, `House B`, and `Shop` are more likely to remain served because they use the shortest total service length.",
                "",
                "## Why this works",
                "",
                "- Total service demand is `76 m`.",
                "- The quota is `40 m`.",
                "- Weighted order keeps the high-value but longer services first (`20 + 18 = 38 m`).",
                "- Unweighted order keeps the shortest services first (`10 + 12 + 16 = 38 m`).",
                "",
                "## Customer fields",
                "",
                "- `unit_type`: field to select in the popup",
                "- `rank_hint`: intended business priority for the test",
                "- `svc_m_exp`: expected approximate service length in metres",
                "- `exp_w_on`: expected keep/drop result when weighting is ON",
                "- `exp_w_off`: expected keep/drop result when weighting is OFF",
                "",
            ]
        ),
        encoding="utf-8",
    )

    csv_path = project_dir / "expected_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label", "unit_type", "svc_m_exp", "expected_weighting_on", "expected_weighting_off"])
        for row in customers.itertuples(index=False):
            writer.writerow([row.label, row.unit_type, row.svc_m_exp, row.exp_w_on, row.exp_w_off])


def main() -> None:
    root = _repo_root()
    paths = _project_dirs(root)
    customers = _build_customer_points()
    source = _build_source()
    roads = _build_roads()
    trunk = _build_user_trunk()

    _write_shapefile(customers, paths["customers"] / "User_Points.shp")
    _write_shapefile(source, paths["source"] / "Power Source_1.shp")
    _write_shapefile(roads, paths["roads"] / "Roads_1.shp")
    _write_shapefile(trunk, paths["trunk"] / "User_Trunk_1.shp")
    _write_reference_files(paths["project"], customers)

    print(paths["project"])


if __name__ == "__main__":
    main()
