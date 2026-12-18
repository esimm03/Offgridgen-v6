import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import geopandas as gpd
from shapely.geometry import LineString, Point

import stage09_service_cables as s09
from gridplanner_core import customer_value as CV


class Stage09ServicePolicyTests(unittest.TestCase):
    def test_zero_length_service_drop_remains_served(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["F1"]},
            geometry=[Point(10, 10)],
            crs="EPSG:32735",
        )
        svc_rows = [{"cust_id": "C1", "pole_id": "F1", "len_m": 0.0, "geometry": None}]
        cust_rows = [{"cust_id": "C1", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(10, 10)}]

        svc_fixed, cust_fixed, dropped, rebuilt = s09._final_sanitize_service_outputs(  # noqa: SLF001
            ctx={"parameters": {}},
            poles=poles,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            thr_lenient_m=30.0,
        )

        self.assertEqual(dropped, 0)
        self.assertEqual(rebuilt, 1)
        self.assertEqual(len(svc_fixed), 1)
        self.assertEqual(float(svc_fixed[0]["len_m"]), 0.0)
        self.assertEqual(int(cust_fixed[0]["served"]), 1)
        self.assertEqual(str(cust_fixed[0]["status"]), "SERVED")

    def test_outlier_rescue_attaches_to_reachable_existing_pole(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "F1", "F2"],
                "pole_role": ["TRUNK", "FEEDER", "FEEDER"],
                "is_feeder": [0, 1, 1],
            },
            geometry=[Point(0, 0), Point(20, 0), Point(100, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1", "F1"],
                "to_id": ["F1", "F2"],
                "ln_kind": ["TRUNK", "FEEDER"],
                "len_m": [20.0, 80.0],
            },
            geometry=[LineString([(0, 0), (20, 0)]), LineString([(20, 0), (100, 0)])],
            crs="EPSG:32735",
        )
        svc_rows = [{"cust_id": "C0", "pole_id": "P1", "len_m": 1.0, "geometry": LineString([(0, 0), (0, 1)])}]
        cust_rows = [
            {"cust_id": "C0", "pole_id": "P1", "served": 1, "svc_len_m": 1.0, "svc_exc": 0, "status": "SERVED", "geometry": Point(0, 1)},
            {"cust_id": "C1", "pole_id": "", "served": 0, "svc_len_m": None, "svc_exc": 1, "status": "OUTLIER", "geometry": Point(23, 4)},
        ]

        svc2, cust2, rescued, rescued_cids = s09._rescue_outliers_to_reachable_poles(  # noqa: SLF001
            {"stage3_root_pole_ids": ["P1"], "parameters": {}},
            poles,
            net,
            svc_rows,
            cust_rows,
            max_cust_per_pole=6,
            thr_lenient_m=33.0,
        )

        c1 = next(r for r in cust2 if str(r.get("cust_id")) == "C1")
        self.assertEqual(rescued, 1)
        self.assertEqual(rescued_cids, ["C1"])
        self.assertEqual(c1["pole_id"], "F1")
        self.assertEqual(int(c1["served"]), 1)
        self.assertEqual(c1["status"], "SERVED")
        self.assertEqual(len([r for r in svc2 if str(r.get("cust_id")) == "C1"]), 1)

    def test_invalid_service_pole_policy_fails_early(self):
        tmp = tempfile.mkdtemp(prefix="s09_policy_", dir=str(Path.cwd()))
        run_dir = str(Path(tmp) / "run")
        final_dir = str(Path(tmp) / "final")
        inter_dir = str(Path(tmp) / "inter")
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        Path(final_dir).mkdir(parents=True, exist_ok=True)
        Path(inter_dir).mkdir(parents=True, exist_ok=True)

        ctx = {
            "run_dir": run_dir,
            "final_dir": final_dir,
            "inter_dir": inter_dir,
            "parameters": {
                "crs_epsg": 32736,
                "max_svc_m": 30.0,
                "svc_allow_m": 5.0,
                "max_cust_per_pole": 6,
                "service_pole_policy": "not_valid",
            },
        }
        out = s09.run_stage(ctx)
        self.assertEqual(out.get("status"), "FAIL")
        self.assertIn("service_pole_policy", str(out.get("error", "")))

    def test_enforce_pole_capacity_limits_drops_lower_value_customer_first(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1"]},
            geometry=[Point(0, 0)],
            crs="EPSG:32735",
        )
        svc_rows = [
            {"cust_id": "HIGH", "pole_id": "P1", "len_m": 15.0, "geometry": LineString([(0, 0), (15, 0)])},
            {"cust_id": "LOW", "pole_id": "P1", "len_m": 2.0, "geometry": LineString([(0, 0), (2, 0)])},
        ]
        cust_rows = [
            {
                "cust_id": "HIGH",
                "pole_id": "P1",
                "served": 1,
                "svc_len_m": 15.0,
                "svc_exc": 0,
                "status": "SERVED",
                CV.FIELD_BAND: "CRITICAL",
                CV.FIELD_WEIGHT: 100.0,
                "geometry": Point(15, 0),
            },
            {
                "cust_id": "LOW",
                "pole_id": "P1",
                "served": 1,
                "svc_len_m": 2.0,
                "svc_exc": 0,
                "status": "SERVED",
                CV.FIELD_BAND: "LOW",
                CV.FIELD_WEIGHT: 0.5,
                "geometry": Point(2, 0),
            },
        ]

        svc2, cust2, moved, dropped, dropped_ids = s09._enforce_pole_capacity_limits(  # noqa: SLF001
            ctx={"parameters": {}},
            poles=poles,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            max_cust_per_pole=1,
            thr_lenient_m=10.0,
        )

        self.assertEqual(moved, 0)
        self.assertEqual(dropped, 1)
        self.assertEqual(dropped_ids, ["LOW"])
        self.assertEqual({str(r.get("cust_id")) for r in svc2}, {"HIGH"})
        low_row = next(r for r in cust2 if str(r.get("cust_id")) == "LOW")
        high_row = next(r for r in cust2 if str(r.get("cust_id")) == "HIGH")
        self.assertEqual(int(low_row["served"]), 0)
        self.assertEqual(str(low_row["status"]), "OUTLIER")
        self.assertEqual(int(high_row["served"]), 1)

    def test_prune_unserved_feeder_splinters_drops_short_leaf(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["R1", "P2", "P3", "S1"]},
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(10, 2)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["R1", "P2", "P2"],
                "to_id": ["P2", "P3", "S1"],
                "ln_kind": ["TRUNK", "FEEDER", "FEEDER"],
                "len_m": [10.0, 10.0, 2.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(10, 0), (10, 2)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {"cust_id": ["C1"], "pole_id": ["P3"], "served": [1]},
            geometry=[Point(20, 1)],
            crs="EPSG:32735",
        )
        ctx = {"run_dir": str(Path.cwd())}
        poles2, net2, dropped_e, dropped_p = s09._prune_unserved_feeder_splinters(  # noqa: SLF001
            ctx,
            poles,
            net,
            cust_out,
            root_ids={"R1"},
            max_len_m=5.0,
        )
        self.assertEqual(dropped_e, 1)
        self.assertGreaterEqual(dropped_p, 1)
        self.assertEqual(len(net2), 2)
        sids = set(poles2["pole_id"].astype(str))
        self.assertNotIn("S1", sids)

    def test_merge_close_service_poles_merges_within_distance(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["S1", "S2", "F1"],
                "pole_role": ["SERVICE", "SERVICE", "FEEDER"],
                "ptype": ["svc", "svc", "int"],
                "ptype_eng": ["svc", "svc", "int"],
                "is_feeder": [0, 0, 1],
            },
            geometry=[Point(0, 0), Point(1, 0), Point(10, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["F1", "F1"],
                "to_id": ["S1", "S2"],
                "ln_kind": ["FEEDER", "FEEDER"],
                "len_m": [10.0, 9.0],
            },
            geometry=[LineString([(10, 0), (0, 0)]), LineString([(10, 0), (1, 0)])],
            crs="EPSG:32735",
        )
        svc_rows = [
            {"cust_id": "C1", "pole_id": "S1", "len_m": 8.0, "geometry": LineString([(0, 0), (0, 1)])},
            {"cust_id": "C2", "pole_id": "S2", "len_m": 8.0, "geometry": LineString([(1, 0), (1, 1)])},
        ]
        cust_rows = [
            {"cust_id": "C1", "pole_id": "S1", "served": 1, "geometry": Point(0, 1)},
            {"cust_id": "C2", "pole_id": "S2", "served": 1, "geometry": Point(1, 1)},
        ]

        poles2, net2, svc2, cust2, merged = s09._merge_close_service_poles(  # noqa: SLF001
            {"run_dir": str(Path.cwd())},
            poles,
            net,
            svc_rows,
            cust_rows,
            max_cust_per_pole=6,
            merge_dist_m=2.0,
        )
        self.assertEqual(merged, 1)
        sids = set(poles2["pole_id"].astype(str))
        self.assertEqual(len([x for x in sids if x.startswith("S")]), 1)
        assigned = {str(r.get("pole_id")) for r in svc2}
        self.assertEqual(len(assigned), 1)
        winner = next(iter([x for x in sids if x.startswith("S")]))
        loser = "S1" if winner == "S2" else "S2"
        self.assertNotIn(loser, set(net2["from_id"].astype(str)))
        self.assertNotIn(loser, set(net2["to_id"].astype(str)))

    def test_feeder_buffer_merge_consolidates_overlapping_feeders(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["F1", "F2", "F3", "T1"],
                "pole_role": ["FEEDER", "FEEDER", "FEEDER", "TRUNK"],
                "is_feeder": [1, 1, 1, 0],
                "ptype": ["int", "int", "int", "int"],
                "ptype_eng": ["int", "int", "int", "int"],
            },
            geometry=[Point(0, 0), Point(6, 0), Point(25, 0), Point(-5, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["T1", "F1", "F2"],
                "to_id": ["F1", "F2", "F3"],
                "ln_kind": ["TRUNK", "FEEDER", "FEEDER"],
                "len_m": [5.0, 6.0, 19.0],
            },
            geometry=[
                LineString([(-5, 0), (0, 0)]),
                LineString([(0, 0), (6, 0)]),
                LineString([(6, 0), (25, 0)]),
            ],
            crs="EPSG:32735",
        )
        svc_rows = []
        cust_rows = []
        poles2, net2, _svc2, _cust2, groups, merged = s09._consolidate_overlapping_feeder_poles(  # noqa: SLF001
            {"run_dir": str(Path.cwd())},
            poles,
            net,
            svc_rows,
            cust_rows,
            feeder_buffer_m=5.0,  # overlap if distance <= 10
        )
        self.assertGreaterEqual(groups, 1)
        self.assertGreaterEqual(merged, 1)
        fids = set(poles2.loc[poles2["is_feeder"] == 1, "pole_id"].astype(str))
        self.assertLess(len(fids), 3)
        self.assertTrue(len(net2) <= 3)

    def test_floating_disconnected_component_without_customers_auto_connects(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "F1"]},
            geometry=[Point(0, 0), Point(10, 0), Point(100, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P2"],
                "ln_kind": ["TRUNK"],
                "len_m": [10.0],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )
        svc_rows = []
        cust_rows = []
        ctx = {
            "run_dir": str(Path.cwd()),
            "run_id": "R1",
            "stage3_root_pole_ids": ["P1"],
            "parameters": {
                "pole_spac_m": 40.0,
                "min_edge_len_m": 0.25,
            },
        }
        poles2, net2, _svc2, _cust2, n_conn, n_drop = s09._connect_or_drop_floating_service_poles(  # noqa: SLF001
            ctx=ctx,
            poles=poles,
            net=net,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            connect_limit_m=999999.0,
        )
        self.assertEqual(n_conn, 1)
        self.assertEqual(n_drop, 0)
        feeder = net2[net2["ln_kind"].astype(str).str.upper() == "FEEDER"].copy()
        self.assertGreaterEqual(len(feeder), 1)
        self.assertIn("F1", set(poles2["pole_id"].astype(str)))

    def test_floating_actions_with_matching_meta_connect_spacing_compliant(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "F1"]},
            geometry=[Point(0, 0), Point(30, 0), Point(130, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P2"],
                "ln_kind": ["TRUNK"],
                "len_m": [30.0],
            },
            geometry=[LineString([(0, 0), (30, 0)])],
            crs="EPSG:32735",
        )
        svc_rows = [
            {"cust_id": "C1", "pole_id": "F1", "len_m": 5.0, "geometry": LineString([(130, 0), (130, 1)])},
            {"cust_id": "C2", "pole_id": "F1", "len_m": 6.0, "geometry": LineString([(130, 0), (130, 2)])},
            {"cust_id": "C3", "pole_id": "F1", "len_m": 7.0, "geometry": LineString([(130, 0), (130, 3)])},
        ]
        cust_rows = [
            {"cust_id": "C1", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(130, 1)},
            {"cust_id": "C2", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(130, 2)},
            {"cust_id": "C3", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(130, 3)},
        ]
        ctx = {
            "run_dir": str(Path.cwd()),
            "run_id": "RUN_META_OK",
            "stage3_root_pole_ids": ["P1"],
            "parameters": {
                "pole_spac_m": 30.0,
                "floating_min_cust": 1,
                "min_edge_len_m": 0.25,
            },
        }
        out = s09._connect_or_drop_floating_service_poles(  # noqa: SLF001
            ctx=ctx,
            poles=poles,
            net=net,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            connect_limit_m=999999.0,
        )
        self.assertIsInstance(out, tuple)
        poles2, net2, _svc2, _cust2, n_conn, n_drop = out
        self.assertEqual(n_conn, 1)
        self.assertEqual(n_drop, 0)

        base_ids = {"P1", "P2", "F1"}
        new_ids = set(poles2["pole_id"].astype(str)) - base_ids
        self.assertGreaterEqual(len(new_ids), 1)

        feeder = net2[net2["ln_kind"].astype(str).str.upper() == "FEEDER"].copy()
        self.assertGreaterEqual(len(feeder), 1)
        self.assertTrue(bool((feeder.geometry.length <= 30.0 + 1e-6).all()))

    def test_floating_low_score_still_auto_connects(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "F1"]},
            geometry=[Point(0, 0), Point(30, 0), Point(530, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P2"],
                "ln_kind": ["TRUNK"],
                "len_m": [30.0],
            },
            geometry=[LineString([(0, 0), (30, 0)])],
            crs="EPSG:32735",
        )
        svc_rows = [
            {"cust_id": "C1", "pole_id": "F1", "len_m": 5.0, "geometry": LineString([(530, 0), (530, 1)])},
            {"cust_id": "C2", "pole_id": "F1", "len_m": 6.0, "geometry": LineString([(530, 0), (530, 2)])},
        ]
        cust_rows = [
            {"cust_id": "C1", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(530, 1)},
            {"cust_id": "C2", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(530, 2)},
        ]
        ctx = {
            "run_dir": str(Path.cwd()),
            "run_id": "RUN_SCORE_DELETE",
            "stage3_root_pole_ids": ["P1"],
            "parameters": {
                "pole_spac_m": 30.0,
                "floating_min_cust": 1,
                "floating_score_cust_prize": 10.0,
                "floating_score_line_cost_per_m": 5.0,
                "floating_score_new_pole_cost": 10.0,
                "floating_score_fixed_cost": 10.0,
                "floating_score_margin": 0.0,
            },
        }
        out = s09._connect_or_drop_floating_service_poles(  # noqa: SLF001
            ctx=ctx,
            poles=poles,
            net=net,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            connect_limit_m=999999.0,
        )
        self.assertIsInstance(out, tuple)
        poles2, net2, svc2, cust2, n_conn, n_drop = out
        self.assertGreaterEqual(n_conn, 1)
        self.assertEqual(n_drop, 0)
        self.assertEqual(len(svc2), 2)
        served_sum = int(sum(int(r.get("served", 0) or 0) for r in cust2))
        self.assertEqual(served_sum, 2)
        self.assertIn("F1", set(poles2["pole_id"].astype(str)))
        feeder = net2[net2["ln_kind"].astype(str).str.upper() == "FEEDER"].copy()
        self.assertGreaterEqual(len(feeder), 1)

    def test_floating_unattended_uses_score_policy_connect(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2", "F1"]},
            geometry=[Point(0, 0), Point(30, 0), Point(130, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P2"],
                "ln_kind": ["TRUNK"],
                "len_m": [30.0],
            },
            geometry=[LineString([(0, 0), (30, 0)])],
            crs="EPSG:32735",
        )
        svc_rows = [
            {"cust_id": "C1", "pole_id": "F1", "len_m": 5.0, "geometry": LineString([(130, 0), (130, 1)])},
            {"cust_id": "C2", "pole_id": "F1", "len_m": 6.0, "geometry": LineString([(130, 0), (130, 2)])},
            {"cust_id": "C3", "pole_id": "F1", "len_m": 7.0, "geometry": LineString([(130, 0), (130, 3)])},
        ]
        cust_rows = [
            {"cust_id": "C1", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(130, 1)},
            {"cust_id": "C2", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(130, 2)},
            {"cust_id": "C3", "pole_id": "F1", "served": 1, "status": "SERVED", "geometry": Point(130, 3)},
        ]
        ctx = {
            "run_dir": str(Path.cwd()),
            "run_id": "RUN_SCORE_CONNECT",
            "run_mode": "batch_assisted",
            "stage3_root_pole_ids": ["P1"],
            "parameters": {
                "run_mode": "batch_assisted",
                "pole_spac_m": 30.0,
                "floating_min_cust": 1,
                "floating_score_cust_prize": 120.0,
                "floating_score_line_cost_per_m": 0.5,
                "floating_score_new_pole_cost": 5.0,
                "floating_score_fixed_cost": 5.0,
                "floating_score_margin": 0.0,
                "min_edge_len_m": 0.25,
            },
        }
        out = s09._connect_or_drop_floating_service_poles(  # noqa: SLF001
            ctx=ctx,
            poles=poles,
            net=net,
            svc_rows=svc_rows,
            cust_rows=cust_rows,
            connect_limit_m=999999.0,
        )
        self.assertIsInstance(out, tuple)
        _poles2, net2, _svc2, _cust2, n_conn, n_drop = out
        self.assertGreaterEqual(n_conn, 1)
        self.assertEqual(n_drop, 0)
        feeder = net2[net2["ln_kind"].astype(str).str.upper() == "FEEDER"].copy()
        self.assertGreaterEqual(len(feeder), 1)
        self.assertTrue(bool((feeder.geometry.length <= 30.0 + 1e-6).all()))

    def test_final_span_enforcer_splits_long_edges(self):
        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2"], "pole_role": ["TRUNK", "TRUNK"], "is_feeder": [0, 0], "ptype": ["int", "int"], "ptype_eng": ["int", "int"]},
            geometry=[Point(0, 0), Point(120, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P2"],
                "ln_kind": ["FEEDER"],
                "is_trunk": [0],
                "len_m": [120.0],
            },
            geometry=[LineString([(0, 0), (120, 0)])],
            crs="EPSG:32735",
        )
        poles2, net2, stats = s09._enforce_max_span_by_edge_split(  # noqa: SLF001
            {"run_dir": str(Path.cwd())},
            poles,
            net,
            max_span_m=40.0,
            tol_frac=0.10,
            min_edge_len_m=0.25,
        )
        self.assertGreaterEqual(int(stats.get("edges_split", 0)), 1)
        self.assertGreaterEqual(int(stats.get("new_poles_added", 0)), 2)
        self.assertGreaterEqual(len(net2), 3)
        self.assertTrue(bool((net2.geometry.length <= 44.0 + 1e-6).all()))
        self.assertEqual(int(stats.get("over_limit_after", 0)), 0)
        self.assertGreaterEqual(len(poles2), 4)

    def test_run_stage_uses_max_service_m_alias_and_generates_service_lines(self):
        base = Path.cwd()
        run_dir = str(base / "__mock_run__")
        final_dir = str(base / "__mock_final__")
        inter_dir = str(base / "__mock_inter__")
        poles_path = str(Path(final_dir) / "poles_all.shp")
        net_path = str(Path(final_dir) / "net_lns.shp")

        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2"]},
            geometry=[Point(0, 0), Point(50, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P2"],
                "ln_kind": ["TRUNK"],
                "is_trunk": [1],
                "len_m": [50.0],
            },
            geometry=[LineString([(0, 0), (50, 0)])],
            crs="EPSG:32735",
        )
        cust = gpd.GeoDataFrame(
            {"cust_id": ["C1"]},
            geometry=[Point(10, 0)],
            crs="EPSG:32735",
        )

        ctx = {
            "run_dir": run_dir,
            "final_dir": final_dir,
            "inter_dir": inter_dir,
            "run_id": "R_UNROOTED_KEEP",
            "stage3_root_pole_ids": ["P1"],
            "floating_component_actions": {"P2": "LEAVE"},
            "floating_component_actions_meta": {
                "run_id": "R_UNROOTED_KEEP",
                "component_sig": s09._floating_component_signature("R_UNROOTED_KEEP", ["P2"]),  # noqa: SLF001
                "component_count": 1,
                "component_keys": ["P2"],
            },
            "parameters": {
                "crs_epsg": 32735,
                "max_service_m": 20.0,
                "svc_allow_m": 0.0,
                "max_cust_per_pole": 6,
                "service_pole_policy": "forbidden",
            },
        }

        writes = {}
        real_exists = s09.os.path.exists

        def _capture_write(gdf, path):
            writes[str(path)] = gdf.copy()

        def _exists(path):
            sp = str(path)
            if sp in {poles_path, net_path}:
                return True
            return real_exists(path)

        with (
            patch.object(s09.gpd, "read_file", return_value=poles.copy()),
            patch.object(s09, "_read_customers_points", return_value=cust.copy()),
            patch.object(s09, "_load_network_lines", return_value=(net.copy(), net_path)),
            patch.object(s09.os.path, "exists", side_effect=_exists),
            patch.object(s09.NTRUTH, "update_network_truth", return_value=str(Path(run_dir) / "network_truth.json")),
            patch.object(
                s09,
                "_load_or_create_exceptions",
                return_value=gpd.GeoDataFrame(
                    {"cust_id": [], "status": [], "reason": [], "ext_m": [], "add_p": [], "dist_m": [], "geometry": []},
                    geometry="geometry",
                    crs="EPSG:32735",
                ),
            ),
            patch.object(s09.U, "_write_shp", side_effect=_capture_write),
            patch.object(s09.U, "_write_json", return_value=None),
        ):
            out = s09.run_stage(ctx)
        self.assertEqual(out.get("status"), "OK")

        svc_path = str(Path(final_dir) / "svc_cbl.shp")
        self.assertIn(svc_path, writes)
        svc = writes[svc_path]
        self.assertEqual(len(svc), 1)
        self.assertEqual(str(svc.iloc[0]["cust_id"]), "C1")

    def test_run_stage_keeps_unrooted_service_when_root_enforcement_disabled(self):
        base = Path.cwd()
        run_dir = str(base / "__mock_run_unrooted_keep__")
        final_dir = str(base / "__mock_final_unrooted_keep__")
        inter_dir = str(base / "__mock_inter_unrooted_keep__")
        poles_path = str(Path(final_dir) / "poles_all.shp")
        net_path = str(Path(final_dir) / "net_lns.shp")

        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P3", "P2"]},
            geometry=[Point(0, 0), Point(10, 0), Point(200, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P3"],
                "ln_kind": ["TRUNK"],
                "is_trunk": [1],
                "len_m": [10.0],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )
        cust = gpd.GeoDataFrame(
            {"cust_id": ["C1"]},
            geometry=[Point(200, 5)],
            crs="EPSG:32735",
        )
        ctx = {
            "run_dir": run_dir,
            "final_dir": final_dir,
            "inter_dir": inter_dir,
            "run_id": "R_UNROOTED_DROP",
            "stage3_root_pole_ids": ["P1"],
            "floating_component_actions": {"P2": "LEAVE"},
            "floating_component_actions_meta": {
                "run_id": "R_UNROOTED_DROP",
                "component_sig": s09._floating_component_signature("R_UNROOTED_DROP", ["P2"]),  # noqa: SLF001
                "component_count": 1,
                "component_keys": ["P2"],
            },
            "parameters": {
                "crs_epsg": 32735,
                "max_service_m": 20.0,
                "svc_allow_m": 0.0,
                "max_cust_per_pole": 6,
                "service_pole_policy": "forbidden",
                "enforce_rooted_service_validation": 0,
            },
        }

        writes = {}
        real_exists = s09.os.path.exists

        def _exists(path):
            sp = str(path)
            if sp in {poles_path, net_path}:
                return True
            return real_exists(path)

        def _capture_write(gdf, path):
            writes[str(path)] = gdf.copy()

        def _noop_floating(*, ctx, poles, net, svc_rows, cust_rows, connect_limit_m):
            return poles, net, svc_rows, cust_rows, 0, 0

        with (
            patch.object(s09.gpd, "read_file", return_value=poles.copy()),
            patch.object(s09, "_read_customers_points", return_value=cust.copy()),
            patch.object(s09, "_load_network_lines", return_value=(net.copy(), net_path)),
            patch.object(s09, "_connect_or_drop_floating_service_poles", side_effect=_noop_floating),
            patch.object(s09.os.path, "exists", side_effect=_exists),
            patch.object(s09.NTRUTH, "update_network_truth", return_value=str(Path(run_dir) / "network_truth.json")),
            patch.object(
                s09,
                "_load_or_create_exceptions",
                return_value=gpd.GeoDataFrame(
                    {"cust_id": [], "status": [], "reason": [], "ext_m": [], "add_p": [], "dist_m": [], "geometry": []},
                    geometry="geometry",
                    crs="EPSG:32735",
                ),
            ),
            patch.object(s09.U, "_write_shp", side_effect=_capture_write),
            patch.object(s09.U, "_write_json", return_value=None),
        ):
            out = s09.run_stage(ctx)

        self.assertEqual(out.get("status"), "OK")
        svc_path = str(Path(final_dir) / "svc_cbl.shp")
        cust_path = str(Path(final_dir) / "cust_out.shp")
        self.assertIn(svc_path, writes)
        self.assertIn(cust_path, writes)
        self.assertEqual(len(writes[svc_path]), 1)
        cust_out = writes[cust_path]
        served_sum = int(cust_out["served"].fillna(0).astype(int).sum())
        self.assertEqual(served_sum, 1)
        self.assertEqual(str(cust_out.iloc[0]["status"]).upper(), "SERVED")

    def test_run_stage_demotes_unrooted_service_when_root_enforcement_enabled(self):
        base = Path.cwd()
        run_dir = str(base / "__mock_run_unrooted_drop__")
        final_dir = str(base / "__mock_final_unrooted_drop__")
        inter_dir = str(base / "__mock_inter_unrooted_drop__")
        poles_path = str(Path(final_dir) / "poles_all.shp")
        net_path = str(Path(final_dir) / "net_lns.shp")

        poles = gpd.GeoDataFrame(
            {"pole_id": ["P1", "P3", "P2"]},
            geometry=[Point(0, 0), Point(10, 0), Point(200, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "from_id": ["P1"],
                "to_id": ["P3"],
                "ln_kind": ["TRUNK"],
                "is_trunk": [1],
                "len_m": [10.0],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )
        cust = gpd.GeoDataFrame(
            {"cust_id": ["C1"]},
            geometry=[Point(200, 5)],
            crs="EPSG:32735",
        )
        ctx = {
            "run_dir": run_dir,
            "final_dir": final_dir,
            "inter_dir": inter_dir,
            "stage3_root_pole_ids": ["P1"],
            "parameters": {
                "crs_epsg": 32735,
                "max_service_m": 20.0,
                "svc_allow_m": 0.0,
                "max_cust_per_pole": 6,
                "service_pole_policy": "forbidden",
                "enforce_rooted_service_validation": 1,
            },
        }

        writes = {}
        real_exists = s09.os.path.exists

        def _exists(path):
            sp = str(path)
            if sp in {poles_path, net_path}:
                return True
            return real_exists(path)

        def _capture_write(gdf, path):
            writes[str(path)] = gdf.copy()

        def _noop_floating(*, ctx, poles, net, svc_rows, cust_rows, connect_limit_m):
            return poles, net, svc_rows, cust_rows, 0, 0

        with (
            patch.object(s09.gpd, "read_file", return_value=poles.copy()),
            patch.object(s09, "_read_customers_points", return_value=cust.copy()),
            patch.object(s09, "_load_network_lines", return_value=(net.copy(), net_path)),
            patch.object(s09, "_connect_or_drop_floating_service_poles", side_effect=_noop_floating),
            patch.object(s09.os.path, "exists", side_effect=_exists),
            patch.object(s09.NTRUTH, "update_network_truth", return_value=str(Path(run_dir) / "network_truth.json")),
            patch.object(
                s09,
                "_load_or_create_exceptions",
                return_value=gpd.GeoDataFrame(
                    {"cust_id": [], "status": [], "reason": [], "ext_m": [], "add_p": [], "dist_m": [], "geometry": []},
                    geometry="geometry",
                    crs="EPSG:32735",
                ),
            ),
            patch.object(s09.U, "_write_shp", side_effect=_capture_write),
            patch.object(s09.U, "_write_json", return_value=None),
        ):
            out = s09.run_stage(ctx)

        self.assertEqual(out.get("status"), "OK")
        svc_path = str(Path(final_dir) / "svc_cbl.shp")
        cust_path = str(Path(final_dir) / "cust_out.shp")
        self.assertIn(svc_path, writes)
        self.assertIn(cust_path, writes)
        self.assertEqual(len(writes[svc_path]), 0)
        cust_out = writes[cust_path]
        served_sum = int(cust_out["served"].fillna(0).astype(int).sum())
        self.assertEqual(served_sum, 0)
        self.assertEqual(str(cust_out.iloc[0]["status"]).upper(), "NO_PATH")


if __name__ == "__main__":
    unittest.main()
