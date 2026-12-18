import unittest

import geopandas as gpd
from shapely.geometry import LineString, Point

from gridplanner_core import network_truth


class NetworkTruthTests(unittest.TestCase):
    def test_network_truth_detects_unrooted_served_customer(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["R1", "A1", "B1"]},
            geometry=[Point(0, 0), Point(1, 0), Point(10, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["R1"],
                "to_id": ["A1"],
            },
            geometry=[LineString([(0, 0), (1, 0)])],
            crs="EPSG:32735",
        )
        cust = gpd.GeoDataFrame(
            {
                "cust_id": ["C1", "C2"],
                "pole_id": ["A1", "B1"],
                "served": [1, 1],
            },
            geometry=[Point(1, 1), Point(10, 1)],
            crs="EPSG:32735",
        )

        truth = network_truth.build_network_truth(poles, net, cust, ["R1"])
        self.assertEqual(truth["root_count"], 1)
        self.assertEqual(truth["reachable_pole_count"], 2)
        self.assertEqual(truth["served_customers_rooted_count"], 1)
        self.assertEqual(truth["served_customers_unrooted_count"], 1)

    def test_enforce_radial_no_cycles_prunes_triangle(self):
        net = gpd.GeoDataFrame(
            {
                "from_id": ["A", "B", "C"],
                "to_id": ["B", "C", "A"],
                "ln_kind": ["FEEDER", "FEEDER", "FEEDER"],
                "len_m": [10.0, 10.0, 30.0],
            },
            geometry=[
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (1, 1)]),
                LineString([(1, 1), (0, 0)]),
            ],
            crs="EPSG:32735",
        )
        net2, report = network_truth.enforce_radial_no_cycles(net)
        self.assertEqual(report["status"], "pruned")
        self.assertEqual(report["cycle_count_before"], 1)
        self.assertEqual(report["cycle_edges_removed"], 1)
        self.assertEqual(len(net2), 2)

    def test_enforce_radial_no_cycles_supports_a_pid_b_pid(self):
        net = gpd.GeoDataFrame(
            {
                "a_pid": ["A", "B", "C"],
                "b_pid": ["B", "C", "A"],
                "len_m": [5.0, 5.0, 9.0],
            },
            geometry=[
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (1, 1)]),
                LineString([(1, 1), (0, 0)]),
            ],
            crs="EPSG:32735",
        )
        net2, report = network_truth.enforce_radial_no_cycles(net)
        self.assertEqual(report["status"], "pruned")
        self.assertEqual(report["cycle_edges_removed"], 1)
        self.assertEqual(len(net2), 2)


if __name__ == "__main__":
    unittest.main()
