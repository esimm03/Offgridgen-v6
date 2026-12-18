import json
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, Point

import stage11_trunk_feeder_tag as s11
from gridplanner_core import trunk_deadend_review as tdr


class TrunkDeadendReviewTests(unittest.TestCase):
    def _base_layers(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "A", "B", "C", "F"],
                "pole_role": ["TRUNK", "TRUNK", "TRUNK", "TRUNK", "FEEDER"],
                "is_feeder": [0, 0, 0, 0, 1],
            },
            geometry=[
                Point(0, 0),
                Point(10, 0),
                Point(20, 0),
                Point(30, 0),
                Point(20, 10),
            ],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "ln_id": ["L1", "L2", "L3", "L4"],
                "from_id": ["R", "A", "B", "B"],
                "to_id": ["A", "B", "C", "F"],
                "ln_kind": ["TRUNK", "TRUNK", "TRUNK", "FEEDER"],
                "is_trunk": [1, 1, 1, 0],
                "len_m": [10.0, 10.0, 10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
                LineString([(20, 0), (20, 10)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["CF1"],
                "pole_id": ["F"],
                "served": [1],
                "status": ["SERVED"],
            },
            geometry=[Point(20, 11)],
            crs="EPSG:32735",
        )
        return poles, net, cust_out

    def _write_stage11_inputs(self, tmp_path: Path, poles, net, cust_out):
        final_dir = tmp_path / "final"
        inter_dir = tmp_path / "inter"
        final_dir.mkdir()
        inter_dir.mkdir()

        gpd.GeoDataFrame(poles, geometry="geometry", crs=poles.crs).to_file(final_dir / "poles_all.shp")
        gpd.GeoDataFrame(cust_out, geometry="geometry", crs=cust_out.crs).to_file(final_dir / "cust_out.shp")
        gpd.GeoDataFrame(net, geometry="geometry", crs=net.crs).to_file(inter_dir / "net_work.shp")

        run_settings_path = tmp_path / "run_settings.json"
        ctx = {
            "parameters": {"crs_epsg": 32735, "trunk_mm2": 50, "feeder_mm2": 25, "pole_spac_m": 40.0},
            "crs_epsg": 32735,
            "final_dir": str(final_dir),
            "inter_dir": str(inter_dir),
            "run_settings_path": str(run_settings_path),
            "user_trunk_enabled": 1,
            "stage10_root_pole_ids": ["R"],
        }
        run_settings_path.write_text(json.dumps(ctx), encoding="utf-8")
        return ctx, final_dir

    def test_find_deadend_candidates_keeps_customer_branch_and_flags_terminal_tail(self):
        poles, net, cust_out = self._base_layers()
        review = tdr.find_dead_end_candidates(
            poles=poles,
            net=net,
            cust_out=cust_out,
            ctx={"stage10_root_pole_ids": ["R"]},
            svc=None,
        )
        self.assertEqual(review["candidate_count"], 1)
        candidate = review["candidates"][0]
        self.assertEqual(candidate["cut_node_id"], "C")
        self.assertEqual(candidate["terminal_pole_id"], "C")
        self.assertEqual(candidate["customers_attached"], 0)
        self.assertAlmostEqual(float(candidate["trunk_cable_saved_m"]), 10.0)

    def test_find_deadend_candidates_groups_empty_trunk_chain(self):
        poles, net, _cust_out = self._base_layers()
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["CA1"],
                "pole_id": ["A"],
                "served": [1],
                "status": ["SERVED"],
            },
            geometry=[Point(10, 2)],
            crs="EPSG:32735",
        )
        net = net[net["ln_id"] != "L4"].copy()
        review = tdr.find_dead_end_candidates(
            poles=poles[poles["pole_id"].isin(["R", "A", "B", "C"])].copy(),
            net=net,
            cust_out=cust_out,
            ctx={"stage10_root_pole_ids": ["R"]},
            svc=None,
        )
        self.assertEqual(review["candidate_count"], 1)
        candidate = review["candidates"][0]
        self.assertEqual(candidate["cut_node_id"], "B")
        self.assertEqual(set(candidate["node_ids"]), {"B", "C"})
        self.assertAlmostEqual(float(candidate["trunk_cable_saved_m"]), 20.0)

    def test_find_deadend_candidates_finds_two_terminal_empty_tails_without_roots(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["A", "B", "C", "D", "E"],
                "pole_role": ["TRUNK", "TRUNK", "TRUNK", "TRUNK", "TRUNK"],
                "is_feeder": [0, 0, 0, 0, 0],
            },
            geometry=[
                Point(0, 0),
                Point(10, 0),
                Point(20, 0),
                Point(30, 0),
                Point(40, 0),
            ],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "ln_id": ["L1", "L2", "L3", "L4"],
                "from_id": ["A", "B", "C", "D"],
                "to_id": ["B", "C", "D", "E"],
                "ln_kind": ["TRUNK", "TRUNK", "TRUNK", "TRUNK"],
                "is_trunk": [1, 1, 1, 1],
                "len_m": [10.0, 10.0, 10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
                LineString([(30, 0), (40, 0)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["CC1"],
                "pole_id": ["C"],
                "served": [1],
                "status": ["SERVED"],
            },
            geometry=[Point(20, 2)],
            crs="EPSG:32735",
        )
        review = tdr.find_dead_end_candidates(
            poles=poles,
            net=net,
            cust_out=cust_out,
            ctx={},
            svc=None,
        )
        self.assertEqual(review["candidate_count"], 2)
        by_terminal = {row["terminal_pole_id"]: row for row in review["candidates"]}
        self.assertEqual(set(by_terminal["A"]["node_ids"]), {"A", "B"})
        self.assertEqual(by_terminal["A"]["cut_parent_id"], "C")
        self.assertEqual(set(by_terminal["E"]["node_ids"]), {"D", "E"})
        self.assertEqual(by_terminal["E"]["cut_parent_id"], "C")

    def test_find_deadend_candidates_protects_explicit_root_side_tail(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["R", "A", "B", "C"],
                "pole_role": ["TRUNK", "TRUNK", "TRUNK", "TRUNK"],
                "is_feeder": [0, 0, 0, 0],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(30, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "ln_id": ["L1", "L2", "L3"],
                "from_id": ["R", "A", "B"],
                "to_id": ["A", "B", "C"],
                "ln_kind": ["TRUNK", "TRUNK", "TRUNK"],
                "is_trunk": [1, 1, 1],
                "len_m": [10.0, 10.0, 10.0],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
                LineString([(20, 0), (30, 0)]),
            ],
            crs="EPSG:32735",
        )
        cust_out = gpd.GeoDataFrame(
            {
                "cust_id": ["CR1"],
                "pole_id": ["C"],
                "served": [1],
                "status": ["SERVED"],
            },
            geometry=[Point(30, 1)],
            crs="EPSG:32735",
        )
        review = tdr.find_dead_end_candidates(
            poles=poles,
            net=net,
            cust_out=cust_out,
            ctx={"stage10_root_pole_ids": ["R"]},
            svc=None,
        )
        self.assertEqual(review["candidate_count"], 0)

    def test_find_deadend_candidates_adds_component_root_for_unrooted_trunk_island(self):
        poles_a, net_a, cust_a = self._base_layers()
        poles_b = gpd.GeoDataFrame(
            {
                "pole_id": ["U", "V", "W"],
                "pole_role": ["TRUNK", "TRUNK", "TRUNK"],
                "is_feeder": [0, 0, 0],
            },
            geometry=[Point(100, 0), Point(110, 0), Point(120, 0)],
            crs="EPSG:32735",
        )
        net_b = gpd.GeoDataFrame(
            {
                "ln_id": ["LB1", "LB2"],
                "from_id": ["U", "V"],
                "to_id": ["V", "W"],
                "ln_kind": ["TRUNK", "TRUNK"],
                "is_trunk": [1, 1],
                "len_m": [10.0, 10.0],
            },
            geometry=[
                LineString([(100, 0), (110, 0)]),
                LineString([(110, 0), (120, 0)]),
            ],
            crs="EPSG:32735",
        )
        cust_b = gpd.GeoDataFrame(
            {
                "cust_id": ["CU1"],
                "pole_id": ["U"],
                "served": [1],
                "status": ["SERVED"],
            },
            geometry=[Point(100, 1)],
            crs="EPSG:32735",
        )

        poles = gpd.GeoDataFrame(
            __import__("pandas").concat([poles_a, poles_b], ignore_index=True),
            geometry="geometry",
            crs=poles_a.crs,
        )
        net = gpd.GeoDataFrame(
            __import__("pandas").concat([net_a, net_b], ignore_index=True),
            geometry="geometry",
            crs=net_a.crs,
        )
        cust_out = gpd.GeoDataFrame(
            __import__("pandas").concat([cust_a, cust_b], ignore_index=True),
            geometry="geometry",
            crs=cust_a.crs,
        )

        review = tdr.find_dead_end_candidates(
            poles=poles,
            net=net,
            cust_out=cust_out,
            ctx={"stage10_root_pole_ids": ["R"]},
            svc=None,
        )
        self.assertEqual(review["candidate_count"], 2)
        by_cut = {row["cut_node_id"]: row for row in review["candidates"]}
        self.assertIn("C", by_cut)
        self.assertIn("V", by_cut)
        self.assertEqual(set(by_cut["V"]["node_ids"]), {"V", "W"})
        self.assertEqual(by_cut["V"]["terminal_pole_id"], "W")

    def test_stage11_requests_primary_review_then_applies_delete(self):
        poles, net, cust_out = self._base_layers()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctx, final_dir = self._write_stage11_inputs(tmp_path, poles, net, cust_out)

            out1 = s11.run_stage(ctx)
            self.assertEqual(out1["status"], "NEED_USER_INPUT")
            self.assertEqual(out1["need"]["kind"], "TRUNK_DEADEND_DECISION")
            payload = out1["need"]["payload"]
            self.assertEqual(len(payload["candidates"]), 1)
            self.assertTrue(Path(payload["preview_png_path"]).exists())
            self.assertTrue(Path(payload["preview_html_path"]).exists())
            self.assertIn("All poles", Path(payload["preview_html_path"]).read_text(encoding="utf-8"))
            candidate_id = payload["candidates"][0]["candidate_id"]

            ctx2 = dict(ctx)
            ctx2["stage11_deadend_primary_actions"] = {candidate_id: "DELETE_AND_KEEP_FEEDER"}
            ctx2["stage11_deadend_primary_actions_meta"] = payload["actions_meta"]
            out2 = s11.run_stage(ctx2)
            self.assertEqual(out2["status"], "OK")
            self.assertEqual(int(out2.get("stage11_deadend_segments_removed", 0) or 0), 1)

            poles_after = gpd.read_file(final_dir / "poles_all.shp")
            net_after = gpd.read_file(final_dir / "net_lns.shp")
            self.assertEqual(set(poles_after["pole_id"].astype(str)), {"R", "A", "B", "F"})
            self.assertEqual(set(net_after["ln_id"].astype(str)), {"L1", "L2", "L4"})

    def test_stage11_try_redraw_then_apply_redraw(self):
        poles, net, cust_out = self._base_layers()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctx, final_dir = self._write_stage11_inputs(tmp_path, poles, net, cust_out)

            out1 = s11.run_stage(ctx)
            self.assertEqual(out1["status"], "NEED_USER_INPUT")
            self.assertEqual(out1["need"]["kind"], "TRUNK_DEADEND_DECISION")
            payload1 = out1["need"]["payload"]
            candidate_id = payload1["candidates"][0]["candidate_id"]

            ctx2 = dict(ctx)
            ctx2["stage11_deadend_primary_actions"] = {candidate_id: "TRY_REDRAW_USING_TRUNK"}
            ctx2["stage11_deadend_primary_actions_meta"] = payload1["actions_meta"]
            out2 = s11.run_stage(ctx2)
            self.assertEqual(out2["status"], "NEED_USER_INPUT")
            self.assertEqual(out2["need"]["kind"], "TRUNK_DEADEND_REDRAW_REVIEW")
            payload2 = out2["need"]["payload"]
            self.assertEqual(len(payload2.get("proposals") or []), 1)

            ctx3 = dict(ctx2)
            ctx3["stage11_deadend_redraw_decisions"] = {candidate_id: "APPLY_REDRAW"}
            ctx3["stage11_deadend_redraw_decisions_meta"] = payload2["actions_meta"]
            out3 = s11.run_stage(ctx3)
            self.assertEqual(out3["status"], "OK")
            self.assertEqual(int(out3.get("stage11_deadend_redraw_segments_applied", 0) or 0), 1)
            self.assertEqual(int(out3.get("stage11_deadend_segments_removed", 0) or 0), 0)

            net_after = gpd.read_file(final_dir / "net_lns.shp")
            edge_pairs = {
                tuple(sorted([str(row["from_id"]), str(row["to_id"])]))
                for _, row in net_after[["from_id", "to_id"]].iterrows()
            }
            self.assertIn(("C", "F"), edge_pairs)
            self.assertNotIn(("B", "F"), edge_pairs)
            self.assertIn(("B", "C"), edge_pairs)

            poles_after = gpd.read_file(final_dir / "poles_all.shp")
            review_after = tdr.find_dead_end_candidates(
                poles=poles_after,
                net=net_after,
                cust_out=cust_out,
                ctx={"stage10_root_pole_ids": ["R"]},
                svc=None,
            )
            self.assertEqual(int(review_after.get("candidate_count", 0) or 0), 0)

    def test_stage11_non_interactive_defaults_to_delete_deadend(self):
        poles, net, cust_out = self._base_layers()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctx, final_dir = self._write_stage11_inputs(tmp_path, poles, net, cust_out)
            ctx["non_interactive"] = 1

            out = s11.run_stage(ctx)
            self.assertEqual(out["status"], "OK")
            self.assertEqual(int(out.get("stage11_deadend_segments_removed", 0) or 0), 1)
            self.assertEqual(str(out.get("stage11_deadend_resolution_mode", "") or ""), "DELETE_ONLY")

            poles_after = gpd.read_file(final_dir / "poles_all.shp")
            net_after = gpd.read_file(final_dir / "net_lns.shp")
            self.assertEqual(set(poles_after["pole_id"].astype(str)), {"R", "A", "B", "F"})
            self.assertEqual(set(net_after["ln_id"].astype(str)), {"L1", "L2", "L4"})


if __name__ == "__main__":
    unittest.main()
