import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, Point

import stage10a_material_trim as s10a


class Stage10AMaterialTrimTests(unittest.TestCase):
    def _linear_branch_layers(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "A", "B", "C", "F"],
                "pole_role": ["TRUNK", "FEEDER", "FEEDER", "FEEDER", "FEEDER"],
                "is_feeder": [0, 1, 1, 1, 1],
            },
            geometry=[
                Point(0, 0),
                Point(10, 0),
                Point(20, 0),
                Point(30, 0),
                Point(0, 10),
            ],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1", "E2", "E3", "E4"],
                "from_id": ["R", "A", "B", "R"],
                "to_id": ["A", "B", "C", "F"],
                "ln_kind": ["FEEDER", "FEEDER", "FEEDER", "FEEDER"],
                "is_trunk": [0, 0, 0, 0],
                "len_m": [10.0, 10.0, 10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
                LineString([(0, 0), (0, 10)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["C1", "C2", "C3", "C4", "C5", "CF"],
                "pole_id": ["C", "C", "C", "C", "C", "F"],
                "served": [1, 1, 1, 1, 1, 1],
                "status": ["SERVED"] * 6,
            },
            geometry=[
                Point(30, 1),
                Point(30, 2),
                Point(30, 3),
                Point(30, 4),
                Point(30, 5),
                Point(1, 10),
            ],
            crs="EPSG:32735",
        )
        return poles, net, cust_out

    def test_subtree_candidates_inherit_downstream_customers(self):
        poles, net, cust_out = self._linear_branch_layers()
        candidates = s10a._candidate_subtrees(  # noqa: SLF001
            poles=poles,
            net=net,
            svc=None,
            cust_out=cust_out,
            pme_poles=None,
            supports_pts=None,
            supports_lns=None,
            ctx={"stage7_root_pole_ids": ["R"]},
            scope="FULL_NETWORK",
        )
        by_node = {str(row["cut_node_id"]): row for row in candidates}
        self.assertEqual(by_node["F"]["customers_lost"], 1)
        self.assertEqual(by_node["C"]["customers_lost"], 5)
        self.assertEqual(by_node["B"]["customers_lost"], 5)
        self.assertEqual(by_node["A"]["customers_lost"], 5)
        self.assertEqual(set(by_node["A"]["node_ids"]), {"A", "B", "C"})

    def test_trim_plan_prefers_low_customer_subtree_first(self):
        poles, net, cust_out = self._linear_branch_layers()
        layers = {
            "poles": poles,
            "net": net,
            "svc": None,
            "cust_out": cust_out,
            "pme_poles": None,
            "supports_pts": None,
            "supports_lns": None,
        }
        trimmed_layers, stats = s10a._select_trim_plan(  # noqa: SLF001
            layers=layers,
            params={"material_mode": "strict_cap", "max_feeder_cable_m": 30.0},
            ctx={"stage7_root_pole_ids": ["R"]},
            scope="FULL_NETWORK",
        )
        self.assertEqual(stats["trimmed"], 1)
        self.assertEqual(stats["history"][0]["cut_node_id"], "F")
        self.assertEqual(set(trimmed_layers["poles"]["pole_id"].astype(str)), {"R", "A", "B", "C"})
        self.assertEqual(stats["final_report"]["status"], "OK")

    def test_trim_plan_prefers_lower_customer_value_loss_when_weighted(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "A", "F"],
                "pole_role": ["TRUNK", "FEEDER", "FEEDER"],
                "is_feeder": [0, 1, 1],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(0, 10)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1", "E2"],
                "from_id": ["R", "R"],
                "to_id": ["A", "F"],
                "ln_kind": ["FEEDER", "FEEDER"],
                "is_trunk": [0, 0],
                "len_m": [10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(0, 0), (0, 10)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["A_LOW1", "A_LOW2", "F_CRIT"],
                "pole_id": ["A", "A", "F"],
                "served": [1, 1, 1],
                "status": ["SERVED", "SERVED", "SERVED"],
                "cv_band": ["LOW", "LOW", "CRITICAL"],
                "cv_wt": [0.5, 0.5, 100.0],
            },
            geometry=[Point(10, 1), Point(10, 2), Point(1, 10)],
            crs="EPSG:32735",
        )
        layers = {
            "poles": poles,
            "net": net,
            "svc": None,
            "cust_out": cust_out,
            "pme_poles": None,
            "supports_pts": None,
            "supports_lns": None,
        }
        trimmed_layers, stats = s10a._select_trim_plan(  # noqa: SLF001
            layers=layers,
            params={"material_mode": "strict_cap", "max_feeder_cable_m": 10.0},
            ctx={"stage7_root_pole_ids": ["R"]},
            scope="FULL_NETWORK",
        )
        self.assertEqual(stats["trimmed"], 1)
        self.assertEqual(stats["history"][0]["cut_node_id"], "A")
        self.assertEqual(set(trimmed_layers["poles"]["pole_id"].astype(str)), {"R", "F"})

    def test_trim_packets_strip_empty_tail_before_high_value_anchor(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "A", "B", "C", "F"],
                "pole_role": ["TRUNK", "FEEDER", "FEEDER", "FEEDER", "FEEDER"],
                "is_feeder": [0, 1, 1, 1, 1],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(30, 0), Point(0, 10)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1", "E2", "E3", "E4"],
                "from_id": ["R", "A", "B", "R"],
                "to_id": ["A", "B", "C", "F"],
                "ln_kind": ["FEEDER", "FEEDER", "FEEDER", "FEEDER"],
                "is_trunk": [0, 0, 0, 0],
                "len_m": [10.0, 10.0, 10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
                LineString([(0, 0), (0, 10)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["CA1", "CA2", "CA3", "CA4", "CA5", "CF"],
                "pole_id": ["A", "A", "A", "A", "A", "F"],
                "served": [1, 1, 1, 1, 1, 1],
                "status": ["SERVED"] * 6,
            },
            geometry=[
                Point(10, 1),
                Point(10, 2),
                Point(10, 3),
                Point(10, 4),
                Point(10, 5),
                Point(1, 10),
            ],
            crs="EPSG:32735",
        )
        packets = s10a._candidate_trim_packets(  # noqa: SLF001
            poles=poles,
            net=net,
            svc=None,
            cust_out=cust_out,
            pme_poles=None,
            supports_pts=None,
            supports_lns=None,
            ctx={"stage7_root_pole_ids": ["R"]},
            scope="FULL_NETWORK",
        )
        by_leaf = {str(row["leaf_id"]): row for row in packets}
        self.assertEqual(set(by_leaf["C"]["node_ids"]), {"B", "C"})
        self.assertEqual(by_leaf["C"]["customers_lost"], 0)
        self.assertEqual(by_leaf["C"]["feeder_cable_saved_m"], 20.0)
        self.assertEqual(by_leaf["F"]["customers_lost"], 1)

    def test_refresh_dependent_stages_sets_freeze_flag(self):
        seen = []

        def _runner(name):
            class _Mod:
                __name__ = name

                @staticmethod
                def run_stage(ctx):
                    seen.append((name, int(ctx.get("stage10a_freeze_topology", 0) or 0)))
                    return {**ctx, "status": "OK"}

            return _Mod

        with (
            patch.object(s10a, "s07", _runner("s07")),
            patch.object(s10a, "s08", _runner("s08")),
            patch.object(s10a, "s09", _runner("s09")),
            patch.object(s10a, "s10", _runner("s10")),
        ):
            out = s10a._refresh_dependent_stages({"run_dir": "x"})  # noqa: SLF001
        self.assertEqual(out["status"], "OK")
        self.assertEqual(seen, [("s07", 1), ("s08", 1), ("s09", 1), ("s10", 1)])

    def test_trim_scope_defaults_to_feeders_only_when_trunk_not_over_budget(self):
        scope = s10a._trim_scope_for_report(  # noqa: SLF001
            {"parameters": {"max_trunk_cable_m": 0.0, "max_feeder_cable_m": 3000.0}},
            {"overages": {"feeder_cable_m": 25.0}},
        )
        self.assertEqual(scope, "FEEDERS_ONLY")

    def test_trim_scope_allows_full_network_when_trunk_metric_over_budget(self):
        scope = s10a._trim_scope_for_report(  # noqa: SLF001
            {"parameters": {"max_trunk_cable_m": 100.0}},
            {"overages": {"trunk_cable_m": 5.0}},
        )
        self.assertEqual(scope, "FULL_NETWORK")

    def test_feeder_only_budget_never_selects_trunk_only_cut(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "T", "F", "S"],
                "pole_role": ["TRUNK", "TRUNK", "FEEDER", "FEEDER"],
                "is_feeder": [0, 0, 1, 1],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(0, 10), Point(0, 20)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1", "E2", "E3"],
                "from_id": ["R", "R", "F"],
                "to_id": ["T", "F", "S"],
                "ln_kind": ["TRUNK", "FEEDER", "FEEDER"],
                "is_trunk": [1, 0, 0],
                "len_m": [10.0, 10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(0, 0), (0, 10)]),
                LineString([(0, 10), (0, 20)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["CF", "CS"],
                "pole_id": ["F", "S"],
                "served": [1, 1],
                "status": ["SERVED", "SERVED"],
            },
            geometry=[Point(0, 11), Point(0, 21)],
            crs="EPSG:32735",
        )
        layers = {
            "poles": poles,
            "net": net,
            "svc": None,
            "cust_out": cust_out,
            "pme_poles": None,
            "supports_pts": None,
            "supports_lns": None,
        }
        trimmed_layers, stats = s10a._select_trim_plan(  # noqa: SLF001
            layers=layers,
            params={"material_mode": "strict_cap", "max_trunk_cable_m": 0.0, "max_feeder_cable_m": 15.0},
            ctx={"stage7_root_pole_ids": ["R"]},
            scope="FULL_NETWORK",
        )
        self.assertEqual(stats["trimmed"], 1)
        first_cut = stats["history"][0]
        self.assertGreater(float(first_cut["feeder_cable_saved_m"]), 0.0)
        self.assertEqual(float(first_cut["trunk_cable_saved_m"]), 0.0)
        self.assertEqual(set(trimmed_layers["poles"]["pole_id"].astype(str)), {"R", "T", "F"})

    def test_service_trim_plan_drops_long_trunk_service_without_mutating_trunk(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "T"],
                "pole_role": ["TRUNK", "TRUNK"],
                "is_feeder": [0, 0],
            },
            geometry=[Point(0, 0), Point(10, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1"],
                "from_id": ["R"],
                "to_id": ["T"],
                "ln_kind": ["TRUNK"],
                "is_trunk": [1],
                "len_m": [10.0],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )
        svc = gpd.GeoDataFrame(
            {
                "cust_id": ["C_LONG", "C_SHORT"],
                "pole_id": ["T", "T"],
                "len_m": [10.0, 3.0],
            },
            geometry=[LineString([(10, 0), (20, 0)]), LineString([(10, 0), (13, 0)])],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["C_LONG", "C_SHORT"],
                "pole_id": ["T", "T"],
                "served": [1, 1],
                "svc_len_m": [10.0, 3.0],
                "status": ["SERVED", "SERVED"],
            },
            geometry=[Point(20, 0), Point(13, 0)],
            crs="EPSG:32735",
        )
        layers = {
            "poles": poles,
            "net": net,
            "svc": svc,
            "cust_out": cust_out,
            "pme_poles": None,
            "supports_pts": None,
            "supports_lns": None,
        }
        report = s10a._evaluate_layers(layers, {"material_mode": "strict_cap", "max_service_cable_m": 5.0})  # noqa: SLF001
        trimmed_layers, stats = s10a._select_service_trim_plan(  # noqa: SLF001
            layers=layers,
            params={"material_mode": "strict_cap", "max_service_cable_m": 5.0},
            ctx={"stage7_root_pole_ids": ["R"]},
            report=report,
        )
        self.assertEqual(stats["trimmed"], 1)
        self.assertEqual(stats["dropped_customer_ids"], ["C_LONG"])
        self.assertEqual(set(trimmed_layers["poles"]["pole_id"].astype(str)), {"R", "T"})
        self.assertEqual(len(trimmed_layers["net"]), 1)
        self.assertEqual(set(trimmed_layers["cust_out"].loc[trimmed_layers["cust_out"]["served"].fillna(0).astype(int) == 1, "cust_id"].astype(str)), {"C_SHORT"})

    def test_service_trim_plan_prunes_empty_feeder_tail_after_customer_drop(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "F", "S"],
                "pole_role": ["TRUNK", "FEEDER", "FEEDER"],
                "is_feeder": [0, 1, 1],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1", "E2"],
                "from_id": ["R", "F"],
                "to_id": ["F", "S"],
                "ln_kind": ["FEEDER", "FEEDER"],
                "is_trunk": [0, 0],
                "len_m": [10.0, 10.0],
            },
            geometry=[LineString([(0, 0), (10, 0)]), LineString([(10, 0), (20, 0)])],
            crs="EPSG:32735",
        )
        svc = gpd.GeoDataFrame(
            {"cust_id": ["C1"], "pole_id": ["S"], "len_m": [12.0]},
            geometry=[LineString([(20, 0), (32, 0)])],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["C1"],
                "pole_id": ["S"],
                "served": [1],
                "svc_len_m": [12.0],
                "status": ["SERVED"],
            },
            geometry=[Point(32, 0)],
            crs="EPSG:32735",
        )
        layers = {
            "poles": poles,
            "net": net,
            "svc": svc,
            "cust_out": cust_out,
            "pme_poles": None,
            "supports_pts": None,
            "supports_lns": None,
        }
        report = s10a._evaluate_layers(layers, {"material_mode": "strict_cap", "max_service_cable_m": 0.0, "max_customer_meters": 0.0})  # noqa: SLF001
        manual_report = {"overages": {"service_cable_m": 12.0}, "status": "OVER_LIMIT"}
        trimmed_layers, stats = s10a._select_service_trim_plan(  # noqa: SLF001
            layers=layers,
            params={"material_mode": "strict_cap", "max_service_cable_m": 5.0},
            ctx={"stage7_root_pole_ids": ["R"]},
            report=manual_report,
        )
        self.assertEqual(stats["trimmed"], 1)
        self.assertEqual(stats["cleanup"]["trimmed"], 1)
        self.assertEqual(set(trimmed_layers["poles"]["pole_id"].astype(str)), {"R"})
        self.assertEqual(len(trimmed_layers["net"]), 0)

    def test_best_effort_accepts_unprunable_overage(self):
        ctx = {"run_settings_path": "dummy_run_settings.json"}
        with patch("stage10a_material_trim.U._write_json", return_value=None):
            out = s10a._accept_best_effort(  # noqa: SLF001
                ctx,
                {"status": "OVER_LIMIT", "overages": {"service_cable_m": 12.0}},
                "no_prunable_subtrees",
                [],
                service_trimmed_total=0,
            )
        self.assertEqual(out["status"], "OK")
        self.assertEqual(out["stage10a_best_effort_proceeded"], 1)
        self.assertEqual(out["stage10a_material_trim_reason"], "no_prunable_subtrees")
        self.assertIn("cannot be pruned lower", out["stage10a_best_effort_notice"])

    def test_feeders_only_scope_keeps_trunk_cut_points_protected(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "T", "F"],
                "pole_role": ["TRUNK", "TRUNK", "FEEDER"],
                "is_feeder": [0, 0, 1],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "edge_id": ["E1", "E2"],
                "from_id": ["R", "T"],
                "to_id": ["T", "F"],
                "ln_kind": ["TRUNK", "FEEDER"],
                "is_trunk": [1, 0],
                "len_m": [10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {"cust_id": ["CF"], "pole_id": ["F"], "served": [1], "status": ["SERVED"]},
            geometry=[Point(20, 2)],
            crs="EPSG:32735",
        )
        candidates = s10a._candidate_subtrees(  # noqa: SLF001
            poles=poles,
            net=net,
            svc=None,
            cust_out=cust_out,
            pme_poles=None,
            supports_pts=None,
            supports_lns=None,
            ctx={"stage7_root_pole_ids": ["R"]},
            scope="FEEDERS_ONLY",
        )
        self.assertEqual({str(row["cut_node_id"]) for row in candidates}, {"F"})

    def test_net_path_prefers_authoritative_ctx_network(self):
        preferred = r"C:\authoritative\net_lns.shp"
        fallback = r"C:\fallback\net_work.shp"
        ctx = {
            "final_dir": r"C:\authoritative",
            "inter_dir": r"C:\fallback",
            "net_lns_shp": preferred,
        }
        with patch("stage10a_material_trim.os.path.exists", side_effect=lambda p: str(p) in {preferred, fallback}):
            chosen = s10a._net_path(ctx)  # noqa: SLF001
        self.assertEqual(chosen, preferred)


if __name__ == "__main__":
    unittest.main()
