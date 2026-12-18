import unittest
import tempfile
import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import LineString, MultiPoint, Point

import stage06_qa_feeders_remote as s06
from gridplanner_core import customer_value as CV


@contextmanager
def _test_tmpdir():
    base = os.environ.get("GRIDGEN_TEST_TMP", "").strip()
    if not base:
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp
        return

    root = Path(base)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"stage06_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        yield str(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Stage06CapacityTests(unittest.TestCase):
    def test_rpcst_customer_table_collapses_multipoint_customers(self):
        customers = gpd.GeoDataFrame(
            [
                {"cust_id": "C1", "geometry": MultiPoint([(0, 0), (1, 0)])},
                {"cust_id": "C2", "geometry": Point(2, 0)},
            ],
            geometry="geometry",
            crs="EPSG:32735",
        )

        out = s06._rpcst_customer_table(customers)  # noqa: SLF001

        self.assertEqual(list(out["customer_id"]), ["C1", "C2"])
        self.assertTrue(all(getattr(g, "geom_type", "") == "Point" for g in out["geometry"]))

    def test_rpcst_customer_table_uses_customer_value_weight_fields(self):
        customers = gpd.GeoDataFrame(
            [
                {
                    "cust_id": "C1",
                    CV.FIELD_WEIGHT_ALIAS: 25.0,
                    CV.FIELD_BAND_ALIAS: "HIGH",
                    "geometry": Point(0, 0),
                },
                {
                    "cust_id": "C2",
                    CV.FIELD_WEIGHT_ALIAS: None,
                    CV.FIELD_BAND_ALIAS: "CRITICAL",
                    "geometry": Point(1, 0),
                },
            ],
            geometry="geometry",
            crs="EPSG:32735",
        )

        out = s06._rpcst_customer_table(customers)  # noqa: SLF001

        self.assertEqual(list(out["customer_id"]), ["C1", "C2"])
        self.assertEqual(float(out.loc[0, "customer_value_weight"]), 25.0)
        self.assertEqual(float(out.loc[1, "customer_value_weight"]), 100.0)

    def test_rpcst_trunk_roots_only_existing_trunk_poles(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2"],
                "pole_role": ["TRUNK", "TRUNK"],
            },
            geometry=[Point(0, 0), Point(120, 0)],
            crs="EPSG:32735",
        )
        trunk_rows = [
            {
                "from_id": "P1",
                "to_id": "P2",
                "ln_kind": "TRUNK",
                "is_trunk": 1,
                "geometry": LineString([(0, 0), (120, 0)]),
            }
        ]

        roots = s06._rpcst_build_trunk_roots(  # noqa: SLF001
            ctx={},
            poles=poles,
            trunk_rows=trunk_rows,
            pole_spac=30.0,
            service_range_m=50.0,
            geometry_tolerance_m=0.05,
            allowed_trunk_pole_ids={"P1", "P2"},
        )

        self.assertEqual(set(roots.keys()), {"R_P1", "R_P2"})
        self.assertTrue(all(str(rec.get("node_type")) == "trunk_root" for rec in roots.values()))
        self.assertFalse(any(str(rid).startswith("R_GEN_") for rid in roots))

    def test_density_spine_builds_dense_branch_and_honors_min_customers(self):
        customers = gpd.GeoDataFrame(
            [
                {"cust_id": "C1", "geometry": Point(0, 35)},
                {"cust_id": "C2", "geometry": Point(0, 45)},
                {"cust_id": "C3", "geometry": Point(0, 55)},
                {"cust_id": "ISO", "geometry": Point(120, 80)},
            ],
            geometry="geometry",
            crs="EPSG:32735",
        )
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2"],
                "pole_role": ["TRUNK", "TRUNK"],
                "is_feeder": [0, 0],
            },
            geometry=[Point(0, 0), Point(120, 0)],
            crs="EPSG:32735",
        )
        trunk_rows = [
            {
                "from_id": "P1",
                "to_id": "P2",
                "ln_kind": "TRUNK",
                "is_trunk": 1,
                "geometry": LineString([(0, 0), (120, 0)]),
            }
        ]
        with _test_tmpdir() as tmp:
            ctx = {
                "inter_dir": tmp,
                "final_dir": tmp,
                "parameters": {
                    "feeder_generation_mode": "DENSITY_SPINE",
                    "coverage_mode": "target",
                    "minimum_coverage_target": 1.0,
                    "min_customers_per_tap": 2,
                    "density_spine_search_radius_m": 30.0,
                    "density_spine_candidate_targets_per_root": 10,
                    "material_mode": "warn_only",
                },
            }
            out = s06._density_spine_run_planner(  # noqa: SLF001
                ctx=ctx,
                epsg=32735,
                params=ctx["parameters"],
                cust=customers,
                poles=poles,
                trunk_rows=trunk_rows,
                feeder_rows_existing=[],
                pole_spac=40.0,
                max_cust_per_pole=6,
                max_svc_m=30.0,
                svc_allow_m=0.0,
                min_sep_m=3.0,
                min_line_snap_dist=0.0,
                min_angle_deg=150.0,
                road_primary_corridor=None,
                road_outer_corridor=None,
                road_outside_forbidden=False,
            )

        self.assertEqual(str(out["density_spine_report"]["method"]), "DENSITY_SPINE")
        self.assertGreater(int(out["added_feeder_lines"]), 0)
        self.assertEqual(int(out["density_spine_report"]["branches_built"]), 1)
        self.assertTrue(out["customer_status"]["C1"]["served"])
        self.assertTrue(out["customer_status"]["C2"]["served"])
        self.assertTrue(out["customer_status"]["C3"]["served"])
        self.assertFalse(out["customer_status"]["ISO"]["served"])

    def test_rpcst_assign_trunk_served_respects_capacity(self):
        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "C1", "connection_allowed": True, "must_serve": False},
                {"customer_id": "C2", "connection_allowed": True, "must_serve": False},
            ]
        )
        cust_to_taps = {
            "C1": [{"tap_node_id": "R1", "service_len_m": 10.0, "service_cost": 10.0, "service_geometry": None}],
            "C2": [{"tap_node_id": "R1", "service_len_m": 12.0, "service_cost": 12.0, "service_geometry": None}],
        }
        assignments, served = s06._rpcst_assign_trunk_served(  # noqa: SLF001
            cust_tbl=cust_tbl,
            cust_to_taps=cust_to_taps,
            root_node_ids={"R1"},
            max_customers_per_tap=1,
        )
        self.assertEqual(len(assignments), 1)
        self.assertEqual(len(served), 1)
        self.assertIn("C1", assignments)
        self.assertNotIn("C2", assignments)

    def test_rpcst_assign_trunk_served_prefers_higher_value_customer_when_capacity_is_tight(self):
        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "LOW", "connection_allowed": True, "must_serve": False, "customer_value_weight": 1.0},
                {"customer_id": "HIGH", "connection_allowed": True, "must_serve": False, "customer_value_weight": 100.0},
            ]
        )
        cust_to_taps = {
            "LOW": [{"tap_node_id": "R1", "service_len_m": 5.0, "service_cost": 5.0, "service_geometry": None}],
            "HIGH": [{"tap_node_id": "R1", "service_len_m": 9.0, "service_cost": 9.0, "service_geometry": None}],
        }
        assignments, served = s06._rpcst_assign_trunk_served(  # noqa: SLF001
            cust_tbl=cust_tbl,
            cust_to_taps=cust_to_taps,
            root_node_ids={"R1"},
            max_customers_per_tap=1,
        )
        self.assertEqual(served, {"HIGH"})
        self.assertIn("HIGH", assignments)
        self.assertNotIn("LOW", assignments)

    def test_target_mode_zero_coverage_does_not_prune_all_feeders(self):
        selected_edges = [
            {
                "edge_id": "E1",
                "u": "R1",
                "v": "N1",
                "construction_cost": 20.0,
                "geometry": LineString([(0, 0), (20, 0)]),
            }
        ]
        status = {
            "C1": {
                "served": True,
                "state": "SERVED_BY_NEW_FEEDER",
                "tap_node_id": "N1",
                "service_cost": 5.0,
            }
        }

        pruned_edges, pruned_status = s06._rpcst_prune_selected_tree(  # noqa: SLF001
            selected_edge_rows=selected_edges,
            customer_status=status,
            prize_by_customer={"C1": 100.0},
            root_node_ids={"R1"},
            mode="target",
            minimum_coverage_target=0.0,
        )

        self.assertEqual(len(pruned_edges), 1)
        self.assertTrue(pruned_status["C1"]["served"])

    def test_rpcst_finalize_assignments_respects_capacity(self):
        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "C1", "connection_allowed": True, "must_serve": False},
                {"customer_id": "C2", "connection_allowed": True, "must_serve": False},
            ]
        )
        cust_to_taps = {
            "C1": [{"tap_node_id": "T1", "service_len_m": 10.0, "service_cost": 10.0, "service_geometry": None}],
            "C2": [{"tap_node_id": "T1", "service_len_m": 11.0, "service_cost": 11.0, "service_geometry": None}],
        }
        out = s06._rpcst_finalize_assignments(  # noqa: SLF001
            cust_tbl=cust_tbl,
            cust_to_taps=cust_to_taps,
            root_node_ids={"R1"},
            selected_edge_rows=[{"u": "R1", "v": "T1"}],
            reachable_from_roots={"R1", "T1"},
            max_customers_per_tap=1,
        )
        served = [cid for cid, rec in out.items() if bool(rec.get("served", False))]
        unserved_capacity = [cid for cid, rec in out.items() if str(rec.get("state", "")).upper() == "UNSERVED_POLE_CAPACITY"]
        self.assertEqual(len(served), 1)
        self.assertEqual(len(unserved_capacity), 1)

    def test_rpcst_finalize_assignments_prefers_higher_value_customer_when_capacity_is_tight(self):
        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "LOW", "connection_allowed": True, "must_serve": False, "customer_value_weight": 1.0},
                {"customer_id": "HIGH", "connection_allowed": True, "must_serve": False, "customer_value_weight": 100.0},
            ]
        )
        cust_to_taps = {
            "LOW": [{"tap_node_id": "T1", "service_len_m": 5.0, "service_cost": 5.0, "service_geometry": None}],
            "HIGH": [{"tap_node_id": "T1", "service_len_m": 11.0, "service_cost": 11.0, "service_geometry": None}],
        }
        out = s06._rpcst_finalize_assignments(  # noqa: SLF001
            cust_tbl=cust_tbl,
            cust_to_taps=cust_to_taps,
            root_node_ids={"R1"},
            selected_edge_rows=[{"u": "R1", "v": "T1"}],
            reachable_from_roots={"R1", "T1"},
            max_customers_per_tap=1,
        )
        self.assertTrue(out["HIGH"]["served"])
        self.assertFalse(out["LOW"]["served"])
        self.assertEqual(str(out["LOW"]["state"]), "UNSERVED_POLE_CAPACITY")

    def test_rpcst_solver_rejects_feeder_over_material_limit(self):
        graph = nx.Graph()
        graph.add_node("R1", pt=Point(0, 0))
        graph.add_node("N1", pt=Point(50, 0))
        graph.add_edge(
            "R1",
            "N1",
            edge_id="E1",
            length_m=50.0,
            edge_cost=1.0,
            crossing_cost=0.0,
            geometry=LineString([(0, 0), (50, 0)]),
        )
        cust_tbl = pd.DataFrame(
            [{"customer_id": "C1", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0}]
        )
        solve = s06._rpcst_greedy_solver(  # noqa: SLF001
            ctx={"parameters": {"material_mode": "strict_cap", "max_feeder_cable_m": 40.0}},
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps={
                "C1": [
                    {
                        "tap_node_id": "N1",
                        "service_len_m": 5.0,
                        "service_cost": 1.0,
                        "service_geometry": LineString([(50, 0), (50, 5)]),
                    }
                ]
            },
            tap_to_customers={"N1": ["C1"]},
            root_node_ids={"R1"},
            preassignments={},
            served_by_trunk=set(),
            coverage_mode="prize",
            minimum_coverage_target=None,
            radial_only=True,
            max_total_feeder_length_m=0.0,
            max_feeders=0,
            max_runtime_s=0.0,
            budget_limit=0.0,
            min_angle_deg=0.0,
            cost_new_pole=0.0,
            cost_branch_connection=0.0,
            cost_bend_base=0.0,
            cost_bend_per_degree=0.0,
            cost_non_orthogonal_bend=0.0,
            orthogonal_tolerance=10.0,
            cost_guy_anchor=0.0,
            electrical_precheck_enabled=False,
            pole_spac=40.0,
            existing_pole_count=1,
        )

        self.assertEqual(len(solve["selected_edges"]), 0)
        self.assertEqual(solve["material_reject_stats"].get("feeder_cable_m"), 1)
        self.assertFalse(solve["customer_status"]["C1"]["served"])

    def test_rpcst_solver_does_not_credit_existing_root_taps_to_new_branch(self):
        graph = nx.Graph()
        graph.add_node("R1", pt=Point(0, 0))
        graph.add_node("N1", pt=Point(100, 0))
        graph.add_edge(
            "R1",
            "N1",
            edge_id="E1",
            length_m=100.0,
            edge_cost=1.0,
            crossing_cost=0.0,
            geometry=LineString([(0, 0), (100, 0)]),
        )
        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "C_ROOT_USED", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0},
                {"customer_id": "C_ROOT_UNSERVED", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0},
            ]
        )
        preassignments = {
            "C_ROOT_USED": {
                "customer_id": "C_ROOT_USED",
                "served": True,
                "state": "SERVED_BY_TRUNK",
                "tap_node_id": "R1",
                "service_len_m": 5.0,
                "service_cost": 5.0,
                "service_geometry": LineString([(0, 0), (0, 5)]),
            }
        }

        solve = s06._rpcst_greedy_solver(  # noqa: SLF001
            ctx={"parameters": {"material_mode": "strict_cap"}},
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps={
                "C_ROOT_USED": [
                    {
                        "tap_node_id": "R1",
                        "service_len_m": 5.0,
                        "service_cost": 5.0,
                        "service_geometry": LineString([(0, 0), (0, 5)]),
                    }
                ],
                "C_ROOT_UNSERVED": [
                    {
                        "tap_node_id": "R1",
                        "service_len_m": 6.0,
                        "service_cost": 6.0,
                        "service_geometry": LineString([(0, 0), (0, 6)]),
                    }
                ],
            },
            tap_to_customers={"R1": ["C_ROOT_USED", "C_ROOT_UNSERVED"]},
            root_node_ids={"R1"},
            preassignments=preassignments,
            served_by_trunk={"C_ROOT_USED"},
            coverage_mode="prize",
            minimum_coverage_target=None,
            radial_only=True,
            max_total_feeder_length_m=0.0,
            max_feeders=0,
            max_runtime_s=0.0,
            budget_limit=0.0,
            min_angle_deg=0.0,
            cost_new_pole=0.0,
            cost_branch_connection=0.0,
            cost_bend_base=0.0,
            cost_bend_per_degree=0.0,
            cost_non_orthogonal_bend=0.0,
            orthogonal_tolerance=10.0,
            cost_guy_anchor=0.0,
            electrical_precheck_enabled=False,
            pole_spac=40.0,
            existing_pole_count=1,
        )

        self.assertEqual(solve["selected_edges"], set())
        self.assertTrue(solve["customer_status"]["C_ROOT_USED"]["served"])
        self.assertFalse(solve["customer_status"]["C_ROOT_UNSERVED"]["served"])

    def test_rpcst_solver_retargets_equal_cost_root_to_shorter_physical_route(self):
        graph = nx.Graph()
        graph.add_node("R1_FAR", pt=Point(0, 0))
        graph.add_node("R2_NEAR", pt=Point(80, 0))
        graph.add_node("N1", pt=Point(100, 0))
        graph.add_edge(
            "R1_FAR",
            "N1",
            edge_id="E_FAR",
            length_m=100.0,
            edge_cost=10.0,
            crossing_cost=0.0,
            geometry=LineString([(0, 0), (100, 0)]),
        )
        graph.add_edge(
            "R2_NEAR",
            "N1",
            edge_id="E_NEAR",
            length_m=20.0,
            edge_cost=10.0,
            crossing_cost=0.0,
            geometry=LineString([(80, 0), (100, 0)]),
        )
        cust_tbl = pd.DataFrame(
            [{"customer_id": "C1", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0}]
        )

        solve = s06._rpcst_greedy_solver(  # noqa: SLF001
            ctx={"parameters": {"material_mode": "strict_cap", "rpcst_root_alternative_k": 4}},
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps={
                "C1": [
                    {
                        "tap_node_id": "N1",
                        "service_len_m": 5.0,
                        "service_cost": 5.0,
                        "service_geometry": LineString([(100, 0), (100, 5)]),
                    }
                ]
            },
            tap_to_customers={"N1": ["C1"]},
            root_node_ids={"R1_FAR", "R2_NEAR"},
            preassignments={},
            served_by_trunk=set(),
            coverage_mode="prize",
            minimum_coverage_target=None,
            radial_only=True,
            max_total_feeder_length_m=0.0,
            max_feeders=0,
            max_runtime_s=0.0,
            budget_limit=0.0,
            min_angle_deg=0.0,
            cost_new_pole=0.0,
            cost_branch_connection=0.0,
            cost_bend_base=0.0,
            cost_bend_per_degree=0.0,
            cost_non_orthogonal_bend=0.0,
            orthogonal_tolerance=10.0,
            cost_guy_anchor=0.0,
            electrical_precheck_enabled=False,
            pole_spac=40.0,
            existing_pole_count=2,
        )

        self.assertEqual(solve["selected_edges"], {"E_NEAR"})
        self.assertEqual(int(solve["root_retargeted_count"]), 1)
        self.assertTrue(solve["customer_status"]["C1"]["served"])

    def test_rpcst_solver_prefers_trunk_over_incremental_feeder_detour(self):
        graph = nx.Graph()
        graph.add_node("R1", pt=Point(0, 0))
        graph.add_node("R2", pt=Point(200, 0))
        graph.add_node("F_EXIST", pt=Point(10, 0))
        graph.add_node("T_CLUSTER", pt=Point(200, 60))
        graph.add_edge(
            "R1",
            "F_EXIST",
            edge_id="E_SEED",
            length_m=10.0,
            edge_cost=1.0,
            crossing_cost=0.0,
            geometry=LineString([(0, 0), (10, 0)]),
        )
        graph.add_edge(
            "F_EXIST",
            "T_CLUSTER",
            edge_id="E_FEEDER_DETOUR",
            length_m=200.0,
            edge_cost=10.0,
            crossing_cost=0.0,
            geometry=LineString([(10, 0), (200, 60)]),
        )
        graph.add_edge(
            "R2",
            "T_CLUSTER",
            edge_id="E_TRUNK_DIRECT",
            length_m=60.0,
            edge_cost=20.0,
            crossing_cost=0.0,
            geometry=LineString([(200, 0), (200, 60)]),
        )
        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "C_SEED", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0, "priority_class": "critical"},
                {"customer_id": "C_CLUSTER", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0, "priority_class": "low"},
            ]
        )

        solve = s06._rpcst_greedy_solver(  # noqa: SLF001
            ctx={
                "parameters": {
                    "material_mode": "strict_cap",
                    "rpcst_root_alternative_k": 4,
                    "rpcst_trunk_preference_enabled": True,
                    "rpcst_trunk_preference_detour_ratio": 1.2,
                    "rpcst_trunk_preference_cost_slack_mult": 5.0,
                }
            },
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps={
                "C_SEED": [{"tap_node_id": "F_EXIST", "service_len_m": 1.0, "service_cost": 1.0, "service_geometry": LineString([(10, 0), (10, 1)])}],
                "C_CLUSTER": [{"tap_node_id": "T_CLUSTER", "service_len_m": 1.0, "service_cost": 1.0, "service_geometry": LineString([(200, 60), (200, 61)])}],
            },
            tap_to_customers={"F_EXIST": ["C_SEED"], "T_CLUSTER": ["C_CLUSTER"]},
            root_node_ids={"R1", "R2"},
            preassignments={},
            served_by_trunk=set(),
            coverage_mode="prize",
            minimum_coverage_target=None,
            radial_only=True,
            max_total_feeder_length_m=0.0,
            max_feeders=0,
            max_runtime_s=0.0,
            budget_limit=0.0,
            min_angle_deg=0.0,
            cost_new_pole=0.0,
            cost_branch_connection=5.0,
            cost_bend_base=0.0,
            cost_bend_per_degree=0.0,
            cost_non_orthogonal_bend=0.0,
            orthogonal_tolerance=10.0,
            cost_guy_anchor=0.0,
            electrical_precheck_enabled=False,
            pole_spac=40.0,
            existing_pole_count=2,
        )

        self.assertIn("E_SEED", solve["selected_edges"])
        self.assertIn("E_TRUNK_DIRECT", solve["selected_edges"])
        self.assertNotIn("E_FEEDER_DETOUR", solve["selected_edges"])
        self.assertEqual(int(solve["trunk_preference_retargeted_count"]), 1)
        self.assertTrue(solve["customer_status"]["C_CLUSTER"]["served"])

    def test_rpcst_midspan_trunk_tap_materializes_selected_virtual_root(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P000001", "P000002"],
                "pole_role": ["TRUNK", "TRUNK"],
                "is_feeder": [0, 0],
            },
            geometry=[Point(0, 0), Point(50, 50)],
            crs="EPSG:32735",
        )
        trunk_rows = [
            {
                "from_id": "P000001",
                "to_id": "P000002",
                "ln_kind": "TRUNK",
                "is_trunk": 1,
                "geometry": LineString([(0, 0), (50, 0), (50, 50)]),
            }
        ]
        root_nodes = s06._rpcst_build_trunk_roots(  # noqa: SLF001
            ctx={},
            poles=poles,
            trunk_rows=trunk_rows,
            pole_spac=40.0,
            service_range_m=30.0,
            geometry_tolerance_m=0.05,
            allowed_trunk_pole_ids={"P000001", "P000002"},
        )
        report = s06._rpcst_add_midspan_trunk_tap_roots(  # noqa: SLF001
            ctx={"parameters": {"rpcst_midspan_trunk_tap_spacing_m": 60.0, "rpcst_midspan_trunk_tap_min_separation_m": 10.0}},
            root_nodes=root_nodes,
            trunk_rows=trunk_rows,
            pole_spac=40.0,
            geometry_tolerance_m=0.05,
        )
        tap_id = next(rid for rid, rec in root_nodes.items() if bool(rec.get("is_virtual_trunk_tap", False)))
        node_map = dict(root_nodes)
        node_map["N1"] = {"node_id": "N1", "pt": Point(60, 10), "is_root": False, "is_tap_allowed": True}

        poles2, net_rows, _pole_xy, _idx, _added_poles, _added_lines, materialized, stats = s06._rpcst_materialize_selected_edges(  # noqa: SLF001
            ctx={},
            epsg=32735,
            poles=poles,
            pole_xy={"P000001": Point(0, 0), "P000002": Point(50, 50)},
            existing_ids={"P000001", "P000002"},
            pole_ids_all_current=["P000001", "P000002"],
            pole_pts_all_current=[Point(0, 0), Point(50, 50)],
            pole_index_pack_all=s06._build_point_index([Point(0, 0), Point(50, 50)]),  # noqa: SLF001
            net_rows_out=list(trunk_rows),
            feeder_segments_no_cross=[],
            selected_edge_rows=[
                {
                    "edge_id": "E_TAP_N1",
                    "u": tap_id,
                    "v": "N1",
                    "geometry": LineString([(50, 10), (60, 10)]),
                    "length_m": 10.0,
                    "construction_cost": 10.0,
                }
            ],
            node_map=node_map,
            root_node_ids={tap_id},
            pole_spac=40.0,
            min_sep_m=0.1,
            min_line_snap_dist=0.0,
            no_go_union=None,
            road_primary_corridor=None,
            road_outer_corridor=None,
            road_outside_forbidden=False,
            geometry_tolerance_m=0.05,
        )

        self.assertEqual(int(report["created"]), 1)
        self.assertEqual(int(stats.get("virtual_trunk_taps_materialized", 0)), 1)
        self.assertIn("P000003", set(poles2["pole_id"].astype(str)))
        trunk_split = [row for row in net_rows if str(row.get("ln_kind", "")).upper() == "TRUNK"]
        self.assertEqual(len(trunk_split), 2)
        self.assertIn((50.0, 0.0), [(float(x), float(y)) for x, y in trunk_split[0]["geometry"].coords])
        self.assertAlmostEqual(sum(float(row["geometry"].length) for row in trunk_split), 100.0, places=6)
        self.assertEqual(materialized[0]["edge_id"], "E_TAP_N1")

    def test_rpcst_empty_stretch_repair_reroutes_more_than_four_empty_poles(self):
        graph = nx.Graph()
        points = {
            "R_FAR": Point(0, 0),
            "E1": Point(40, 0),
            "E2": Point(80, 0),
            "E3": Point(120, 0),
            "E4": Point(160, 0),
            "E5": Point(200, 0),
            "T_CLUSTER": Point(240, 0),
            "R_NEAR": Point(240, 40),
        }
        for node_id, point in points.items():
            graph.add_node(node_id, pt=point)
        edge_specs = [
            ("E_FAR_1", "R_FAR", "E1"),
            ("E_1_2", "E1", "E2"),
            ("E_2_3", "E2", "E3"),
            ("E_3_4", "E3", "E4"),
            ("E_4_5", "E4", "E5"),
            ("E_5_T", "E5", "T_CLUSTER"),
            ("E_NEAR_T", "R_NEAR", "T_CLUSTER"),
        ]
        for edge_id, u, v in edge_specs:
            geom = LineString([(points[u].x, points[u].y), (points[v].x, points[v].y)])
            graph.add_edge(
                u,
                v,
                edge_id=edge_id,
                length_m=float(geom.length),
                edge_cost=float(geom.length),
                crossing_cost=0.0,
                geometry=geom,
                route_class="offroad",
            )

        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "C1", "connection_allowed": True, "must_serve": False},
                {"customer_id": "C2", "connection_allowed": True, "must_serve": False},
                {"customer_id": "C3", "connection_allowed": True, "must_serve": False},
            ]
        )
        cust_to_taps = {
            cid: [{"tap_node_id": "T_CLUSTER", "service_len_m": 10.0, "service_cost": 10.0, "service_geometry": None}]
            for cid in ["C1", "C2", "C3"]
        }
        status = {
            cid: {
                "customer_id": cid,
                "served": True,
                "state": "SERVED_BY_NEW_FEEDER",
                "tap_node_id": "T_CLUSTER",
                "service_len_m": 10.0,
                "service_cost": 10.0,
                "service_geometry": None,
            }
            for cid in ["C1", "C2", "C3"]
        }
        selected_rows = [
            {
                "edge_id": graph[u][v]["edge_id"],
                "u": u,
                "v": v,
                "geometry": graph[u][v]["geometry"],
                "length_m": graph[u][v]["length_m"],
                "route_class": "offroad",
                "construction_cost": graph[u][v]["edge_cost"],
            }
            for _edge_id, u, v in edge_specs[:-1]
        ]

        repaired_rows, repaired_status, report = s06._rpcst_repair_empty_stretches(  # noqa: SLF001
            ctx={"parameters": {"rpcst_empty_stretch_min_saving_m": 10.0}},
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps=cust_to_taps,
            selected_edge_rows=selected_rows,
            customer_status=status,
            prize_by_customer={"C1": 100.0, "C2": 100.0, "C3": 100.0},
            root_node_ids={"R_FAR", "R_NEAR"},
            node_map={node_id: {"pt": point} for node_id, point in points.items()},
            pole_spac=40.0,
            max_customers_per_tap=0,
        )

        self.assertEqual(int(report["reroutes_accepted"]), 1)
        self.assertEqual({str(row["edge_id"]) for row in repaired_rows}, {"E_NEAR_T"})
        self.assertLess(sum(float(row["length_m"]) for row in repaired_rows), sum(float(row["length_m"]) for row in selected_rows))
        self.assertTrue(all(bool(repaired_status[cid]["served"]) for cid in ["C1", "C2", "C3"]))

    def test_rpcst_empty_stretch_repair_reroutes_long_abstract_edge(self):
        graph = nx.Graph()
        points = {
            "R_FAR": Point(0, 0),
            "T_CLUSTER": Point(240, 0),
            "R_NEAR": Point(240, 40),
        }
        for node_id, point in points.items():
            graph.add_node(node_id, pt=point)
        for edge_id, u, v in [
            ("E_LONG_ABSTRACT", "R_FAR", "T_CLUSTER"),
            ("E_SHORT_TRUNK", "R_NEAR", "T_CLUSTER"),
        ]:
            geom = LineString([(points[u].x, points[u].y), (points[v].x, points[v].y)])
            graph.add_edge(
                u,
                v,
                edge_id=edge_id,
                length_m=float(geom.length),
                edge_cost=float(geom.length),
                crossing_cost=0.0,
                geometry=geom,
                route_class="offroad",
            )
        cust_tbl = pd.DataFrame([{"customer_id": "C1", "connection_allowed": True, "must_serve": False}])
        selected_rows = [
            {
                "edge_id": "E_LONG_ABSTRACT",
                "u": "R_FAR",
                "v": "T_CLUSTER",
                "geometry": graph["R_FAR"]["T_CLUSTER"]["geometry"],
                "length_m": graph["R_FAR"]["T_CLUSTER"]["length_m"],
                "route_class": "offroad",
                "construction_cost": graph["R_FAR"]["T_CLUSTER"]["edge_cost"],
            }
        ]
        status = {
            "C1": {
                "customer_id": "C1",
                "served": True,
                "state": "SERVED_BY_NEW_FEEDER",
                "tap_node_id": "T_CLUSTER",
                "service_len_m": 10.0,
                "service_cost": 10.0,
                "service_geometry": None,
            }
        }

        repaired_rows, repaired_status, report = s06._rpcst_repair_empty_stretches(  # noqa: SLF001
            ctx={"parameters": {"rpcst_empty_stretch_min_saving_m": 10.0, "rpcst_empty_stretch_long_edge_m": 120.0}},
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps={"C1": [{"tap_node_id": "T_CLUSTER", "service_len_m": 10.0, "service_cost": 10.0, "service_geometry": None}]},
            selected_edge_rows=selected_rows,
            customer_status=status,
            prize_by_customer={"C1": 100.0},
            root_node_ids={"R_FAR", "R_NEAR"},
            node_map={node_id: {"pt": point} for node_id, point in points.items()},
            pole_spac=40.0,
            max_customers_per_tap=0,
        )

        self.assertEqual(int(report["abstract_long_edges_found"]), 1)
        self.assertEqual(int(report["reroutes_accepted"]), 1)
        self.assertEqual({str(row["edge_id"]) for row in repaired_rows}, {"E_SHORT_TRUNK"})
        self.assertTrue(repaired_status["C1"]["served"])

    def test_rpcst_empty_stretch_repair_ignores_four_empty_poles(self):
        graph = nx.Graph()
        points = {
            "R_FAR": Point(0, 0),
            "E1": Point(40, 0),
            "E2": Point(80, 0),
            "E3": Point(120, 0),
            "E4": Point(160, 0),
            "T_CLUSTER": Point(200, 0),
            "R_NEAR": Point(200, 40),
        }
        for node_id, point in points.items():
            graph.add_node(node_id, pt=point)
        edge_specs = [
            ("E_FAR_1", "R_FAR", "E1"),
            ("E_1_2", "E1", "E2"),
            ("E_2_3", "E2", "E3"),
            ("E_3_4", "E3", "E4"),
            ("E_4_T", "E4", "T_CLUSTER"),
            ("E_NEAR_T", "R_NEAR", "T_CLUSTER"),
        ]
        for edge_id, u, v in edge_specs:
            geom = LineString([(points[u].x, points[u].y), (points[v].x, points[v].y)])
            graph.add_edge(
                u,
                v,
                edge_id=edge_id,
                length_m=float(geom.length),
                edge_cost=float(geom.length),
                crossing_cost=0.0,
                geometry=geom,
                route_class="offroad",
            )
        cust_tbl = pd.DataFrame([{"customer_id": "C1", "connection_allowed": True, "must_serve": False}])
        selected_rows = [
            {
                "edge_id": graph[u][v]["edge_id"],
                "u": u,
                "v": v,
                "geometry": graph[u][v]["geometry"],
                "length_m": graph[u][v]["length_m"],
                "route_class": "offroad",
                "construction_cost": graph[u][v]["edge_cost"],
            }
            for _edge_id, u, v in edge_specs[:-1]
        ]

        repaired_rows, _repaired_status, report = s06._rpcst_repair_empty_stretches(  # noqa: SLF001
            ctx={"parameters": {"rpcst_empty_stretch_min_saving_m": 10.0}},
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps={"C1": [{"tap_node_id": "T_CLUSTER", "service_len_m": 10.0, "service_cost": 10.0, "service_geometry": None}]},
            selected_edge_rows=selected_rows,
            customer_status={
                "C1": {
                    "customer_id": "C1",
                    "served": True,
                    "state": "SERVED_BY_NEW_FEEDER",
                    "tap_node_id": "T_CLUSTER",
                    "service_len_m": 10.0,
                    "service_cost": 10.0,
                    "service_geometry": None,
                }
            },
            prize_by_customer={"C1": 100.0},
            root_node_ids={"R_FAR", "R_NEAR"},
            node_map={node_id: {"pt": point} for node_id, point in points.items()},
            pole_spac=40.0,
            max_customers_per_tap=0,
        )

        self.assertEqual(int(report["reroutes_accepted"]), 0)
        self.assertEqual([str(row["edge_id"]) for row in repaired_rows], [str(row["edge_id"]) for row in selected_rows])

    def test_rpcst_solver_prefers_higher_weight_branch_under_branch_limit(self):
        graph = nx.Graph()
        graph.add_node("R1", pt=Point(0, 0))
        graph.add_node("N_HIGH", pt=Point(35, 0))
        graph.add_node("N_LOW", pt=Point(40, 0))
        graph.add_edge(
            "R1",
            "N_HIGH",
            edge_id="E_HIGH",
            length_m=35.0,
            edge_cost=35.0,
            crossing_cost=0.0,
            geometry=LineString([(0, 0), (35, 0)]),
        )
        graph.add_edge(
            "R1",
            "N_LOW",
            edge_id="E_LOW",
            length_m=40.0,
            edge_cost=40.0,
            crossing_cost=0.0,
            geometry=LineString([(0, 0), (40, 0)]),
        )
        cust_tbl = pd.DataFrame(
            [
                {"customer_id": "CLINIC", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0, "customer_value_weight": 100.0},
                {"customer_id": "SCHOOL", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0, "customer_value_weight": 25.0},
                {"customer_id": "HOUSE_A", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0, "customer_value_weight": 1.0},
                {"customer_id": "HOUSE_B", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0, "customer_value_weight": 1.0},
                {"customer_id": "HOUSE_C", "connection_allowed": True, "must_serve": False, "peak_kw": 0.0, "customer_value_weight": 1.0},
            ]
        )
        solve = s06._rpcst_greedy_solver(  # noqa: SLF001
            ctx={"parameters": {"material_mode": "strict_cap"}},
            G=graph,
            cust_tbl=cust_tbl,
            cust_to_taps={
                "CLINIC": [{"tap_node_id": "N_HIGH", "service_len_m": 20.0, "service_cost": 20.0, "service_geometry": LineString([(35, 0), (35, 20)])}],
                "SCHOOL": [{"tap_node_id": "N_HIGH", "service_len_m": 25.0, "service_cost": 25.0, "service_geometry": LineString([(35, 0), (35, 25)])}],
                "HOUSE_A": [{"tap_node_id": "N_LOW", "service_len_m": 20.0, "service_cost": 20.0, "service_geometry": LineString([(40, 0), (40, -20)])}],
                "HOUSE_B": [{"tap_node_id": "N_LOW", "service_len_m": 22.0, "service_cost": 22.0, "service_geometry": LineString([(40, 0), (42, -22)])}],
                "HOUSE_C": [{"tap_node_id": "N_LOW", "service_len_m": 24.0, "service_cost": 24.0, "service_geometry": LineString([(40, 0), (44, -24)])}],
            },
            tap_to_customers={
                "N_HIGH": ["CLINIC", "SCHOOL"],
                "N_LOW": ["HOUSE_A", "HOUSE_B", "HOUSE_C"],
            },
            root_node_ids={"R1"},
            preassignments={},
            served_by_trunk=set(),
            coverage_mode="prize",
            minimum_coverage_target=None,
            radial_only=True,
            max_total_feeder_length_m=0.0,
            max_feeders=1,
            max_runtime_s=0.0,
            budget_limit=0.0,
            min_angle_deg=0.0,
            cost_new_pole=0.0,
            cost_branch_connection=0.0,
            cost_bend_base=0.0,
            cost_bend_per_degree=0.0,
            cost_non_orthogonal_bend=0.0,
            orthogonal_tolerance=10.0,
            cost_guy_anchor=0.0,
            electrical_precheck_enabled=False,
            pole_spac=40.0,
            existing_pole_count=1,
        )

        self.assertEqual(solve["selected_edges"], {"E_HIGH"})
        self.assertTrue(solve["customer_status"]["CLINIC"]["served"])
        self.assertTrue(solve["customer_status"]["SCHOOL"]["served"])
        self.assertFalse(solve["customer_status"]["HOUSE_A"]["served"])
        self.assertFalse(solve["customer_status"]["HOUSE_B"]["served"])
        self.assertFalse(solve["customer_status"]["HOUSE_C"]["served"])


if __name__ == "__main__":
    unittest.main()
