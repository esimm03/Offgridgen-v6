import unittest

import geopandas as gpd
from shapely.geometry import LineString, Point

from gridplanner_core import material_budget as mb
from gridplanner_core import spec_profile as spec


class MaterialBudgetTests(unittest.TestCase):
    def test_limits_apply_waste_and_reserves(self):
        limits = mb.limits_from_params(
            {
                "max_feeder_cable_m": 110.0,
                "max_poles": 12,
                "cable_waste_pct": 10.0,
                "reserve_cable_m": 5.0,
                "reserve_poles": 2,
            }
        )
        self.assertAlmostEqual(limits["feeder_cable_m"], 95.0)
        self.assertAlmostEqual(limits["total_poles"], 10.0)

    def test_usage_from_layers_splits_cable_and_counts_meters(self):
        poles = gpd.GeoDataFrame(
            {"pole_role": ["TRUNK", "FEEDER"], "is_feeder": [0, 1]},
            geometry=[Point(0, 0), Point(10, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {"is_trunk": [1, 0]},
            geometry=[LineString([(0, 0), (10, 0)]), LineString([(10, 0), (30, 0)])],
            crs="EPSG:32735",
        )
        svc = gpd.GeoDataFrame(
            {"cust_id": ["C1"]},
            geometry=[LineString([(30, 0), (30, 5)])],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {"served": [1, 0]},
            geometry=[Point(30, 5), Point(40, 5)],
            crs="EPSG:32735",
        )

        usage = mb.usage_from_layers(poles=poles, net=net, svc=svc, cust_out=cust_out)
        self.assertAlmostEqual(usage["trunk_cable_m"], 10.0)
        self.assertAlmostEqual(usage["feeder_cable_m"], 20.0)
        self.assertAlmostEqual(usage["service_cable_m"], 5.0)
        self.assertAlmostEqual(usage["meters"], 1.0)
        self.assertAlmostEqual(usage["total_poles"], 2.0)

    def test_trim_service_rows_to_budget_keeps_shortest_connections(self):
        svc_rows = [
            {"cust_id": "C1", "pole_id": "P1", "len_m": 5.0, "geometry": LineString([(0, 0), (5, 0)])},
            {"cust_id": "C2", "pole_id": "P1", "len_m": 9.0, "geometry": LineString([(0, 0), (9, 0)])},
            {"cust_id": "C3", "pole_id": "P2", "len_m": 4.0, "geometry": LineString([(0, 0), (4, 0)])},
        ]
        cust_rows = [
            {"cust_id": "C1", "pole_id": "P1", "served": 1, "svc_len_m": 5.0, "svc_exc": 0, "status": "SERVED", "geometry": Point(5, 0)},
            {"cust_id": "C2", "pole_id": "P1", "served": 1, "svc_len_m": 9.0, "svc_exc": 0, "status": "SERVED", "geometry": Point(9, 0)},
            {"cust_id": "C3", "pole_id": "P2", "served": 1, "svc_len_m": 4.0, "svc_exc": 0, "status": "SERVED", "geometry": Point(4, 0)},
        ]

        new_svc, new_cust, stats = mb.trim_service_rows_to_budget(
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            params={"material_mode": "strict_cap", "max_service_cable_m": 9.0},
        )

        self.assertEqual({r["cust_id"] for r in new_svc}, {"C1", "C3"})
        self.assertEqual(stats["trimmed"], 1)
        c2 = next(r for r in new_cust if r["cust_id"] == "C2")
        self.assertEqual(c2["served"], 0)
        self.assertEqual(c2["status"], "MATERIAL_LIMIT")

    def test_trim_service_rows_to_budget_respects_meter_stock(self):
        svc_rows = [
            {"cust_id": "C1", "pole_id": "P1", "len_m": 7.0, "geometry": LineString([(0, 0), (7, 0)])},
            {"cust_id": "C2", "pole_id": "P1", "len_m": 2.0, "geometry": LineString([(0, 0), (2, 0)])},
            {"cust_id": "C3", "pole_id": "P2", "len_m": 3.0, "geometry": LineString([(0, 0), (3, 0)])},
        ]
        cust_rows = [
            {"cust_id": "C1", "pole_id": "P1", "served": 1, "svc_len_m": 7.0, "svc_exc": 0, "status": "SERVED", "geometry": Point(7, 0)},
            {"cust_id": "C2", "pole_id": "P1", "served": 1, "svc_len_m": 2.0, "svc_exc": 0, "status": "SERVED", "geometry": Point(2, 0)},
            {"cust_id": "C3", "pole_id": "P2", "served": 1, "svc_len_m": 3.0, "svc_exc": 0, "status": "SERVED", "geometry": Point(3, 0)},
        ]

        new_svc, new_cust, stats = mb.trim_service_rows_to_budget(
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            params={"material_mode": "strict_cap", "max_customer_meters": 2},
        )

        self.assertEqual({r["cust_id"] for r in new_svc}, {"C2", "C3"})
        self.assertEqual(stats["trimmed"], 1)
        c1 = next(r for r in new_cust if r["cust_id"] == "C1")
        self.assertEqual(c1["status"], "MATERIAL_LIMIT")

    def test_trim_service_rows_to_budget_keeps_higher_priority_customer_first(self):
        svc_rows = [
            {"cust_id": "C_LOW", "pole_id": "P1", "len_m": 4.0, "geometry": LineString([(0, 0), (4, 0)])},
            {"cust_id": "C_HIGH", "pole_id": "P1", "len_m": 8.0, "geometry": LineString([(0, 0), (8, 0)])},
        ]
        cust_rows = [
            {"cust_id": "C_LOW", "pole_id": "P1", "served": 1, "svc_len_m": 4.0, "svc_exc": 0, "status": "SERVED", "cv_band": "LOW", "cv_wt": 0.5, "geometry": Point(4, 0)},
            {"cust_id": "C_HIGH", "pole_id": "P1", "served": 1, "svc_len_m": 8.0, "svc_exc": 0, "status": "SERVED", "cv_band": "CRITICAL", "cv_wt": 100.0, "geometry": Point(8, 0)},
        ]

        new_svc, new_cust, stats = mb.trim_service_rows_to_budget(
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            params={"material_mode": "strict_cap", "max_service_cable_m": 8.0},
        )

        self.assertEqual({r["cust_id"] for r in new_svc}, {"C_HIGH"})
        self.assertEqual(stats["trimmed"], 1)
        low = next(r for r in new_cust if r["cust_id"] == "C_LOW")
        self.assertEqual(low["status"], "MATERIAL_LIMIT")

    def test_material_parameters_have_dedicated_tab_list(self):
        material_names = set(spec.get_material_limitation_parameter_names())
        visible_names = set(spec.get_user_visible_parameter_names())
        for name in ("material_mode", "max_feeder_cable_m", "max_service_cable_m", "max_poles"):
            self.assertIn(name, material_names)
            self.assertNotIn(name, visible_names)


if __name__ == "__main__":
    unittest.main()
