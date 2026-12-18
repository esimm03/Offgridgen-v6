import unittest

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point

from gridplanner_core import pole_truth_boq as ptb


class PoleTruthBoqTests(unittest.TestCase):
    def test_assign_pme_flags_resets_after_branch_split(self):
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)])

        flags = ptb.assign_pme_flags(graph, [(0, 0.0)], interval=2)

        self.assertEqual(flags[0], "N")
        self.assertEqual(flags[1], "Y")
        self.assertEqual(flags[2], "N")
        self.assertEqual(flags[3], "N")
        self.assertEqual(flags[4], "N")
        self.assertEqual(flags[5], "Y")

    def test_run_pole_truth_pipeline_marks_off_network_service_poles_by_topology_not_role(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2", "P3", "P4", "P5", "S1"],
                "pole_role": ["MAIN", "MAIN", "MAIN", "MAIN", "MAIN", "SERVICE"],
            },
            geometry=[
                Point(0, 0),
                Point(10, 0),
                Point(20, 0),
                Point(30, 0),
                Point(40, 0),
                Point(45, 5),
            ],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(
            {"cbl_mm2": [35, 35, 35, 35]},
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
                LineString([(30, 0), (40, 0)]),
            ],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(geometry=[], crs="EPSG:32735")
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu)

        authoritative_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype"]))
        self.assertEqual(authoritative_types, {"P1": "term", "P2": "inter", "P3": "inter", "P4": "inter", "P5": "term"})
        final_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype_fin"]))
        self.assertEqual(final_types["P4"], "inter_pme")

        full_lookup = result.full_poles.set_index("pole_id")
        self.assertEqual(int(full_lookup.loc["S1", "keep_cls"]), 0)
        self.assertEqual(full_lookup.loc["S1", "res_stat"], "OFF_NETWORK")
        self.assertEqual(full_lookup.loc["S1", "qa_flag"], "POLE_OFF_NETWORK")

        boq = result.boq.set_index("Item")["Quantity"].to_dict()
        self.assertEqual(boq["TRUNK_M"], 40.0)
        self.assertEqual(boq["POLES_TOTAL"], 5.0)
        self.assertEqual(boq["POLE_TERM"], 2.0)
        self.assertEqual(boq["POLE_INTER"], 3.0)
        self.assertEqual(boq["POLE_REVIEW"], 0.0)
        self.assertEqual(boq["PME_POLES"], 1.0)
        self.assertEqual(boq["POLE_INTER_PME"], 1.0)

        pme_lookup = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["pme"]))
        self.assertEqual(pme_lookup["P4"], 1)
        self.assertEqual(sum(pme_lookup.values()), 1)

    def test_run_pole_truth_pipeline_classifies_service_designated_terminal_on_main_network(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2", "S1"],
                "pole_role": ["MAIN", "MAIN", "SERVICE"],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0)],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(
            {"cbl_mm2": [35, 35]},
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
            ],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(geometry=[], crs="EPSG:32735")
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu)

        authoritative_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype"]))
        self.assertEqual(authoritative_types, {"P1": "term", "P2": "inter", "S1": "term"})

        full_lookup = result.full_poles.set_index("pole_id")
        self.assertEqual(int(full_lookup.loc["S1", "keep_cls"]), 1)
        self.assertEqual(full_lookup.loc["S1", "res_stat"], "RESOLVED")

        boq = result.boq.set_index("Item")["Quantity"].to_dict()
        self.assertEqual(boq["POLES_TOTAL"], 3.0)
        self.assertEqual(boq["POLE_TERM"], 2.0)
        self.assertEqual(boq["POLE_INTER"], 1.0)

    def test_run_pole_truth_pipeline_keeps_service_bridge_in_topology(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2", "S1", "P3"],
                "pole_role": ["MAIN", "MAIN", "SERVICE", "MAIN"],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(30, 0)],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(
            {"cbl_mm2": [35, 35, 35]},
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
            ],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(geometry=[], crs="EPSG:32735")
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu)

        authoritative_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype"]))
        self.assertEqual(authoritative_types, {"P1": "term", "P2": "inter", "S1": "inter", "P3": "term"})

    def test_run_pole_truth_pipeline_classifies_t_off_with_empty_trunk(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "P3", "P4"]},
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(10, 10)],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(
            {"cbl_mm2": [25, 25, 25]},
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(10, 0), (10, 10)]),
            ],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(geometry=[], crs="EPSG:32735")
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu)

        authoritative_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype"]))
        self.assertEqual(authoritative_types, {"P1": "term", "P2": "toff", "P3": "term", "P4": "term"})
        self.assertEqual(float(result.boq.set_index("Item").loc["POLE_TOFF", "Quantity"]), 1.0)

    def test_run_pole_truth_pipeline_uses_explicit_root_poles_for_pme(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "P3", "P4", "P5"]},
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(30, 0), Point(40, 0)],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(
            {"cbl_mm2": [35, 35, 35, 35]},
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
                LineString([(30, 0), (40, 0)]),
            ],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(geometry=[], crs="EPSG:32735")
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(22, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu, root_pole_ids=["P1"])

        final_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype_fin"]))
        self.assertEqual(final_types["P4"], "inter_pme")
        self.assertNotIn("inter_pme", {final_types["P2"], final_types["P3"]})

    def test_run_pole_truth_pipeline_counts_short_terminal_tail(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "P3", "P4"]},
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(10, 3)],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(
            {"cbl_mm2": [25, 25, 25]},
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(10, 0), (10, 3)]),
            ],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(geometry=[], crs="EPSG:32735")
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu)

        authoritative_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype"]))
        self.assertEqual(authoritative_types["P2"], "toff")
        self.assertEqual(authoritative_types["P4"], "term")
        qa_lookup = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["qa_flag"]))
        self.assertEqual(qa_lookup["P2"], "")

    def test_run_pole_truth_pipeline_keeps_mixed_size_toff_as_toff(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "P3", "P4"]},
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(10, 8)],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(
            {"cbl_mm2": [35, 35]},
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
            ],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(
            {"cbl_mm2": [25]},
            geometry=[LineString([(10, 0), (10, 8)])],
            crs="EPSG:32735",
        )
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu)

        authoritative_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype"]))
        self.assertEqual(authoritative_types["P2"], "toff")
        row = result.authoritative_poles.set_index("pole_id").loc["P2"]
        self.assertEqual(int(row["size_ovrd"]), 1)

    def test_run_pole_truth_pipeline_keeps_mixed_size_true_three_way_as_tri(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "P3", "P4"]},
            geometry=[
                Point(0, 0),
                Point(10, 0),
                Point(-5, 8.6602540378),
                Point(-5, -8.6602540378),
            ],
            crs="EPSG:32735",
        )
        trunk = gpd.GeoDataFrame(
            {"cbl_mm2": [35]},
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )
        feeder = gpd.GeoDataFrame(
            {"cbl_mm2": [25, 16]},
            geometry=[
                LineString([(0, 0), (-5, 8.6602540378)]),
                LineString([(0, 0), (-5, -8.6602540378)]),
            ],
            crs="EPSG:32735",
        )
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(10, 0)], crs="EPSG:32735")

        result = ptb.run_pole_truth_pipeline(trunk, feeder, poles, gu)

        authoritative_types = dict(zip(result.authoritative_poles["pole_id"], result.authoritative_poles["ptype"]))
        self.assertEqual(authoritative_types["P1"], "tri")
        row = result.authoritative_poles.set_index("pole_id").loc["P1"]
        self.assertEqual(int(row["size_ovrd"]), 1)


if __name__ == "__main__":
    unittest.main()
