from __future__ import annotations

import csv
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon


CRS = "EPSG:32735"
PROJECT_NAME = "Customer_Weighting_Branch_Validation_Project"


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
    trunk_y = 8_500_000.0
    data = [
        {
            "label": "Clinic",
            "unit_type": "Clinic",
            "branch_id": "HIGH_VALUE_BRANCH",
            "rank_hint": 4,
            "exp_w_on": "KEEP",
            "exp_w_off": "DROP",
            "geometry": Point(500_085.0, trunk_y + 55.0),
        },
        {
            "label": "School",
            "unit_type": "School",
            "branch_id": "HIGH_VALUE_BRANCH",
            "rank_hint": 3,
            "exp_w_on": "KEEP",
            "exp_w_off": "DROP",
            "geometry": Point(500_095.0, trunk_y + 60.0),
        },
        {
            "label": "House A",
            "unit_type": "House",
            "branch_id": "LOW_VALUE_BRANCH",
            "rank_hint": 1,
            "exp_w_on": "KEEP",
            "exp_w_off": "KEEP",
            "geometry": Point(500_155.0, trunk_y - 38.0),
        },
        {
            "label": "House B",
            "unit_type": "House",
            "branch_id": "LOW_VALUE_BRANCH",
            "rank_hint": 1,
            "exp_w_on": "KEEP",
            "exp_w_off": "KEEP",
            "geometry": Point(500_165.0, trunk_y - 45.0),
        },
        {
            "label": "House C",
            "unit_type": "House",
            "branch_id": "LOW_VALUE_BRANCH",
            "rank_hint": 1,
            "exp_w_on": "KEEP",
            "exp_w_off": "KEEP",
            "geometry": Point(500_175.0, trunk_y - 40.0),
        },
    ]
    gdf = gpd.GeoDataFrame(data, crs=CRS)
    gdf["notes"] = [
        "High-value branch customer 1",
        "High-value branch customer 2",
        "Low-value branch customer 1",
        "Low-value branch customer 2",
        "Low-value branch customer 3",
    ]
    return gdf


def _build_source() -> gpd.GeoDataFrame:
    trunk_y = 8_500_000.0
    source_poly = Polygon(
        [
            (499_995.0, trunk_y - 5.0),
            (500_005.0, trunk_y - 5.0),
            (500_005.0, trunk_y + 5.0),
            (499_995.0, trunk_y + 5.0),
            (499_995.0, trunk_y - 5.0),
        ]
    )
    return gpd.GeoDataFrame(
        [{"src_name": "TX-Branch-01", "test_id": "CWB1", "geometry": source_poly}],
        crs=CRS,
    )


def _build_roads() -> gpd.GeoDataFrame:
    trunk_y = 8_500_000.0
    roads = [
        {"road_name": "Trunk Road", "road_id": "R1", "geometry": LineString([(500_000.0, trunk_y), (500_220.0, trunk_y)])},
        {"road_name": "North Spur", "road_id": "R2", "geometry": LineString([(500_085.0, trunk_y), (500_085.0, trunk_y + 60.0)])},
        {"road_name": "South Spur", "road_id": "R3", "geometry": LineString([(500_165.0, trunk_y), (500_165.0, trunk_y - 45.0)])},
    ]
    return gpd.GeoDataFrame(roads, crs=CRS)


def _build_user_trunk() -> gpd.GeoDataFrame:
    trunk = LineString([(500_005.0, 8_500_000.0), (500_220.0, 8_500_000.0)])
    return gpd.GeoDataFrame(
        [{"trunk_id": "T1", "trunk_nm": "Branch Validation Trunk", "geometry": trunk}],
        crs=CRS,
    )


def _write_reference_files(project_dir: Path, customers: gpd.GeoDataFrame) -> None:
    readme = project_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Customer Weighting Branch Validation",
                "",
                "This project is a branch-based test pack for validating customer weighting during trimming.",
                "",
                "## Use this project",
                "",
                "- Project folder: `projects/Customer_Weighting_Branch_Validation_Project`",
                "- Customer layer: `inputs/customer_points/User_Points.shp`",
                "- Source layer: `inputs/power_source/Power Source_1.shp`",
                "- User trunk: `inputs/trunk_line/User_Trunk_1.shp`",
                "- Optional roads: `inputs/roads/Roads_1.shp`",
                "",
                "## Geometry design",
                "",
                "- One straight trunk from the source.",
                "- One high-value branch with 2 customers: `Clinic`, `School`.",
                "- One low-value branch with 3 customers: `House A`, `House B`, `House C`.",
                "- The geometry is designed so both branches are plausible feeder candidates.",
                "",
                "## Why this is a better weighting test",
                "",
                "- Unweighted trimming prefers to cut the branch that loses fewer customers.",
                "- Weighted trimming prefers to cut the branch that loses less total customer value.",
                "- That means:",
                "  - Weighting OFF should tend to drop the 2-customer high-value branch.",
                "  - Weighting ON should tend to keep the high-value branch and drop the 3-customer low-value branch.",
                "",
                "## Recommended run settings",
                "",
                "- Trunk source: `USER_INPUT`",
                "- Plan mode: `CROW_FLIES`",
                "- Respect material limitations: ON",
                "- Influence trimming by customer value: ON for the weighted run",
                "- `max_svc_m = 25`",
                "- `min_customers_per_tap = 1`",
                "- `max_feeder_cable_m = 55`",
                "- Keep `max_service_cable_m = 0` / unlimited for this test",
                "",
                "## Customer value popup",
                "",
                "- Choose field: `unit_type`",
                "- Rank: `Clinic > School > House`",
                "",
                "## Expected logic",
                "",
                "- Weighting OFF:",
                "  - The program should prefer keeping the 3-house branch.",
                "  - The program should be more willing to cut the 2-customer high-value branch.",
                "- Weighting ON:",
                "  - The program should prefer keeping `Clinic` and `School`.",
                "  - The program should be more willing to cut the 3-house branch.",
                "",
                "## Important",
                "",
                "- Do not reuse the old straight-line validation project for this check.",
                "- Use this new branch-validation project instead.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    csv_path = project_dir / "expected_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label", "unit_type", "branch_id", "expected_weighting_on", "expected_weighting_off"])
        for row in customers.itertuples(index=False):
            writer.writerow([row.label, row.unit_type, row.branch_id, row.exp_w_on, row.exp_w_off])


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
