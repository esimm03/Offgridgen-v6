import unittest
import tempfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon

import stage01_setup_and_params as s01
import stage05_poles_and_types as s05


class Stage05MaterialCheckpointTests(unittest.TestCase):
    def _sample_trunk(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2", "P3", "P4"],
                "pole_role": ["TRUNK", "TRUNK", "TRUNK", "TRUNK"],
                "root_i": [1, 1, 1, 1],
                "d_root": [0.0, 40.0, 80.0, 120.0],
            },
            geometry=[Point(0, 0), Point(40, 0), Point(80, 0), Point(120, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1", "E2", "E3"],
                "a_pid": ["P1", "P2", "P3"],
                "b_pid": ["P2", "P3", "P4"],
                "len_m": [40.0, 40.0, 40.0],
                "ln_kind": ["TRUNK", "TRUNK", "TRUNK"],
                "is_trunk": [1, 1, 1],
            },
            geometry=[
                LineString([(0, 0), (40, 0)]),
                LineString([(40, 0), (80, 0)]),
                LineString([(80, 0), (120, 0)]),
            ],
            crs="EPSG:32735",
        )
        return poles, net

    def test_trunk_material_report_flags_trunk_overage(self):
        poles, net = self._sample_trunk()
        report = s05._trunk_material_report(  # noqa: SLF001
            poles,
            net,
            {"material_mode": "strict_cap", "max_trunk_cable_m": 80.0, "max_poles": 4},
        )
        self.assertEqual(report["trunk_status"], "OVER_LIMIT")
        self.assertAlmostEqual(report["trunk_overages"]["trunk_cable_m"], 40.0)

    def test_auto_trim_keeps_connected_root_proximal_trunk(self):
        poles, net = self._sample_trunk()
        trimmed_poles, trimmed_net, stats = s05._auto_trim_trunk_to_material(  # noqa: SLF001
            poles,
            net,
            {"material_mode": "strict_cap", "max_trunk_cable_m": 80.0, "max_poles": 3},
        )
        self.assertEqual(set(trimmed_poles["pole_id"].astype(str)), {"P1", "P2", "P3"})
        self.assertEqual(set(trimmed_net["edge_id"].astype(str)), {"E1", "E2"})
        self.assertEqual(stats["poles_after"], 3)
        self.assertAlmostEqual(stats["trunk_cable_after_m"], 80.0)

    def test_customer_polygon_guard_moves_poles_outside_footprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cust_path = tmp_path / "customers_poly.shp"
            customers = gpd.GeoDataFrame(
                {"cust_id": ["C1"]},
                geometry=[Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])],
                crs="EPSG:32735",
            )
            customers.to_file(cust_path)

            poles = gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2", "P3"]},
                geometry=[Point(0, 0), Point(1, 0), Point(5, 0)],
                crs="EPSG:32735",
            )
            ctx = {"cust_shp_original": str(cust_path)}

            fixed, report = s01.enforce_poles_outside_customer_polygons(poles, ctx, 32735)

            self.assertEqual(int(report["moved_count"]), 2)
            footprint = customers.geometry.iloc[0]
            moved = {pid: geom for pid, geom in zip(fixed["pole_id"].astype(str), fixed.geometry.tolist())}
            self.assertFalse(footprint.intersects(moved["P1"]))
            self.assertFalse(footprint.intersects(moved["P2"]))
            self.assertEqual((moved["P3"].x, moved["P3"].y), (5.0, 0.0))

    def test_customer_point_guard_keeps_poles_two_metres_away(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cust_path = tmp_path / "customers_point.shp"
            customers = gpd.GeoDataFrame(
                {"cust_id": ["C1", "C2"]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            )
            customers.to_file(cust_path)

            poles = gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2", "P3"]},
                geometry=[Point(0, 0), Point(11, 0), Point(20, 0)],
                crs="EPSG:32735",
            )
            ctx = {"cust_shp_original": str(cust_path)}

            fixed, report = s01.enforce_poles_outside_customer_polygons(poles, ctx, 32735)

            self.assertEqual(int(report["moved_count"]), 2)
            self.assertEqual(int(report["point_count"]), 2)
            moved = {pid: geom for pid, geom in zip(fixed["pole_id"].astype(str), fixed.geometry.tolist())}
            self.assertGreater(float(moved["P1"].distance(Point(0, 0))), 2.0)
            self.assertGreater(float(moved["P2"].distance(Point(10, 0))), 2.0)
            self.assertEqual((moved["P3"].x, moved["P3"].y), (20.0, 0.0))


if __name__ == "__main__":
    unittest.main()
