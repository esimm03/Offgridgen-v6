import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
from shapely.geometry import LineString, Point

import stage12_export_and_map as s12


class Stage12SummaryTests(unittest.TestCase):
    def test_build_final_summary_accepts_legacy_stage10_keys(self):
        poles = gpd.GeoDataFrame(
            {"ptype": ["term"], "pole_id": ["P1"], "pme": [1], "is_feeder": [0], "sup_req": [0]},
            geometry=[Point(0, 0)],
            crs="EPSG:32735",
        )
        pme = gpd.GeoDataFrame({"pole_id": ["P1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")
        net = gpd.GeoDataFrame(
            {"from_id": ["P1"], "to_id": ["P1"], "is_trunk": [1], "len_m": [1.0]},
            geometry=[LineString([(0, 0), (1, 0)])],
            crs="EPSG:32735",
        )
        cust = gpd.GeoDataFrame(
            {"cust_id": ["C1"], "pole_id": ["P1"], "served": [1], "status": ["SERVED"]},
            geometry=[Point(1, 1)],
            crs="EPSG:32735",
        )
        exc = gpd.GeoDataFrame({"cust_id": [], "status": [], "reason": []}, geometry=[], crs="EPSG:32735")
        svc = gpd.GeoDataFrame(
            {"cust_id": ["C1"], "pole_id": ["P1"], "len_m": [1.0]},
            geometry=[LineString([(0, 0), (1, 1)])],
            crs="EPSG:32735",
        )
        empty_support = gpd.GeoDataFrame({"pole_id": [], "sup_type": []}, geometry=[], crs="EPSG:32735")
        route = gpd.GeoDataFrame(
            {"route_id": ["R1"]},
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )

        def fake_read(_ctx, path, _epsg, _name):
            stem = Path(path).stem.lower()
            lookup = {
                "poles_all": poles,
                "pme_poles": pme,
                "net_lns": net,
                "svc_cbl": svc,
                "cust_out": cust,
                "exceptions": exc,
                "supports_lns": empty_support,
                "supports_pts": empty_support,
                "main_route": route,
            }
            return lookup.get(stem)

        ctx = {
            "project_name": "TestProj",
            "run_id": "RunID_Test",
            "run_dir": str(Path.cwd() / "__summary_run__"),
            "final_dir": str(Path.cwd() / "__summary_final__"),
            "inter_dir": str(Path.cwd() / "__summary_inter__"),
            "maps_dir": str(Path.cwd() / "__summary_maps__"),
            "stage10_furthest_customer_id": "C1",
            "stage10_furthest_pole_id": "P1",
            "stage10_assigned_root_id": "P1",
            "stage10_net_len_m": 100.0,
            "stage10_total_len_m": 120.0,
            "stage10_vdrop_pct_max": 7.5,
            "stage10_vdrop_pct_avg": 4.2,
            "stage10_root_poles": ["P1"],
            "stage10_served_eval": 1,
            "stage10_no_path": 0,
            "stage10_components": 1,
        }

        with patch.object(s12, "_read_layer_if_exists", side_effect=fake_read):
            lines = s12._build_final_summary(ctx, 32735)
        joined = "\n".join(lines)
        self.assertIn("furthest_cust=C1", joined)
        self.assertIn("Voltage drop (Stage10):", joined)

    def test_material_budget_report_uses_exported_trunk_and_feeder_layers(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2"], "pole_role": ["TRUNK", "FEEDER"], "is_feeder": [0, 1]},
            geometry=[Point(0, 0), Point(10, 0)],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(
            {"ln_id": ["T1"], "from_id": ["P1"], "to_id": ["P2"], "is_trunk": [1], "ln_kind": ["TRUNK"], "len_m": [10.0]},
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(
            {"ln_id": ["F1"], "from_id": ["P2"], "to_id": ["P3"], "is_trunk": [0], "ln_kind": ["FEEDER"], "len_m": [25.0]},
            geometry=[LineString([(10, 0), (35, 0)])],
            crs="EPSG:32735",
        )
        cust = gpd.GeoDataFrame(
            {"cust_id": ["C1"], "pole_id": ["P2"], "served": [1], "status": ["SERVED"]},
            geometry=[Point(12, 1)],
            crs="EPSG:32735",
        )

        def fake_read(_ctx, path, _epsg, _name):
            stem = Path(path).stem.lower()
            lookup = {
                "poles_all": poles,
                "net_lns": None,
                "trunk_line": trunk,
                "feeder_lines": feeder,
                "customer_points": cust,
                "cust_out": cust,
            }
            return lookup.get(stem)

        ctx = {
            "final_dir": str(Path.cwd() / "__material_final__"),
            "parameters": {"material_mode": "strict_cap", "max_feeder_cable_m": 20.0},
        }
        with patch.object(s12, "_read_layer_if_exists", side_effect=fake_read):
            report = s12._material_budget_report_from_layers(ctx, 32735)  # noqa: SLF001
        self.assertEqual(report["status"], "OVER_LIMIT")
        self.assertAlmostEqual(report["usage"]["trunk_cable_m"], 10.0)
        self.assertAlmostEqual(report["usage"]["feeder_cable_m"], 25.0)
        self.assertAlmostEqual(report["overages"]["feeder_cable_m"], 5.0)

    def test_stage12_allows_best_effort_material_overage_to_continue(self):
        allow = s12._allow_material_overage_to_continue(  # noqa: SLF001
            {"stage10a_best_effort_proceeded": 1, "stage10a_best_effort_notice": "Best effort notice"},
            {"mode": "strict_cap", "status": "OVER_LIMIT", "overages": {"service_cable_m": 6.0}},
        )
        self.assertTrue(allow)

    def test_stage12_packages_support_layers_into_supports_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            final_dir = run_dir / "02_final_layers"
            inter_dir = run_dir / "01_intermediate_layers"
            maps_dir = run_dir / "03_maps"
            final_dir.mkdir(parents=True)
            inter_dir.mkdir(parents=True)
            maps_dir.mkdir(parents=True)

            poles = gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"], "ptype": ["term", "term"], "keep_cls": [1, 1]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            )
            net = gpd.GeoDataFrame(
                {"ln_id": ["L1"], "from_id": ["P1"], "to_id": ["P2"], "ln_kind": ["TRUNK"], "is_trunk": [1], "len_m": [10.0]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            )
            svc = gpd.GeoDataFrame(
                {"cust_id": ["C1"], "pole_id": ["P2"], "len_m": [1.0]},
                geometry=[LineString([(10, 0), (11, 0)])],
                crs="EPSG:32735",
            )
            cust = gpd.GeoDataFrame(
                {"cust_id": ["C1"], "served": [1], "status": ["SERVED"], "pole_id": ["P2"]},
                geometry=[Point(11, 0)],
                crs="EPSG:32735",
            )
            gu = gpd.GeoDataFrame({"src_id": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")
            support_points = gpd.GeoDataFrame(
                {"pole_id": ["P1"], "sup_type": ["anchor"]},
                geometry=[Point(-5, 0)],
                crs="EPSG:32735",
            )
            support_lines = gpd.GeoDataFrame(
                {"pole_id": ["P1"], "sup_type": ["anchor"]},
                geometry=[LineString([(0, 0), (-5, 0)])],
                crs="EPSG:32735",
            )

            poles.to_file(final_dir / "poles_all.shp")
            net.to_file(final_dir / "net_lns.shp")
            svc.to_file(final_dir / "svc_cbl.shp")
            cust.to_file(final_dir / "cust_out.shp")
            gu.to_file(final_dir / "gu.shp")
            support_points.to_file(final_dir / "supports_points.shp")
            support_lines.to_file(final_dir / "supports_lines.shp")
            cust.to_file(inter_dir / "cust_buf.shp")

            ctx = {
                "project_name": "SupportPackage",
                "run_id": "SupportPackageRun",
                "run_dir": str(run_dir),
                "final_dir": str(final_dir),
                "inter_dir": str(inter_dir),
                "maps_dir": str(maps_dir),
                "run_settings_path": str(root / "run_settings.json"),
                "src_shp": str(final_dir / "gu.shp"),
                "parameters": {"crs_epsg": 32735},
                "crs_epsg": 32735,
            }

            out = s12.run_stage(ctx)

            self.assertEqual(out["status"], "OK")
            self.assertTrue((run_dir / "shp" / "supports" / "supports_lines.shp").exists())
            self.assertTrue((run_dir / "shp" / "supports" / "supports_points.shp").exists())
            self.assertTrue((run_dir / "kml" / "supports" / "supports_lines.kml").exists())
            self.assertTrue((run_dir / "kml" / "supports" / "supports_points.kml").exists())


if __name__ == "__main__":
    unittest.main()
