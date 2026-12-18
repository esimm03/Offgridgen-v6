import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point

import stage11a_final_pole_truth_and_boq as s11a


class Stage11APoleReviewTests(unittest.TestCase):
    def _write_inputs(self, tmp_path: Path):
        final_dir = tmp_path / "final"
        final_dir.mkdir()

        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2", "P3"],
                "pole_role": ["TRUNK", "TRUNK", "TRUNK"],
            },
            geometry=[Point(0, 0), Point(10, 0), Point(20, 0)],
            crs="EPSG:32735",
        )
        net = gpd.GeoDataFrame(
            {
                "ln_id": ["L1", "L2"],
                "from_id": ["P1", "P2"],
                "to_id": ["P2", "P3"],
                "ln_kind": ["TRUNK", "TRUNK"],
                "is_trunk": [1, 1],
                "len_m": [10.0, 10.0],
                "cbl_mm2": [35, 35],
            },
            geometry=[
                LineString([(0, 0), (10, 0)]),
                LineString([(10, 0), (20, 0)]),
            ],
            crs="EPSG:32735",
        )
        gu = gpd.GeoDataFrame({"name": ["GU1"]}, geometry=[Point(0, 0)], crs="EPSG:32735")

        poles.to_file(final_dir / "poles_all.shp")
        net.to_file(final_dir / "net_lns.shp")
        gu.to_file(final_dir / "gu.shp")

        run_settings_path = tmp_path / "run_settings.json"
        ctx = {
            "parameters": {"crs_epsg": 32735},
            "crs_epsg": 32735,
            "final_dir": str(final_dir),
            "run_settings_path": str(run_settings_path),
            "src_shp": str(final_dir / "gu.shp"),
            "stage10_root_pole_ids": ["P1"],
            "allow_interactive_prompts": True,
            "run_id": "TEST_RUN",
        }
        run_settings_path.write_text(json.dumps(ctx), encoding="utf-8")
        return ctx, final_dir

    def test_stage11a_requests_pole_review_before_boq_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, final_dir = self._write_inputs(Path(tmp))
            with mock.patch.object(s11a.s08, "run_stage", return_value={"status": "OK"}):
                out = s11a.run_stage(ctx)

            self.assertEqual(out["status"], "NEED_USER_INPUT")
            self.assertEqual(out["need"]["kind"], "POLE_CLASSIFICATION_REVIEW")
            payload = out["need"]["payload"]
            self.assertEqual(int(payload["summary"]["total_poles"]), 3)
            self.assertEqual(len(payload["poles"]), 3)
            self.assertFalse((final_dir / "bill_of_quantities.csv").exists())

    def test_stage11a_applies_user_reclassification_before_boq(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, final_dir = self._write_inputs(Path(tmp))
            with mock.patch.object(s11a.s08, "run_stage", return_value={"status": "OK"}):
                out1 = s11a.run_stage(ctx)
                payload = out1["need"]["payload"]

                ctx2 = dict(ctx)
                ctx2["stage11a_pole_review_overrides"] = {"P2": "four"}
                ctx2["stage11a_pole_review_decision_meta"] = payload["actions_meta"]

                out2 = s11a.run_stage(ctx2)

            self.assertEqual(out2["status"], "OK")
            self.assertEqual(int(out2.get("stage11a_pole_review_count", 0) or 0), 1)

            poles_after = gpd.read_file(final_dir / "poles_all.shp").set_index("pole_id")
            self.assertEqual(str(poles_after.loc["P2", "ptype_base"]), "four")
            self.assertEqual(str(poles_after.loc["P2", "ptype_auto"]), "inter")
            self.assertEqual(str(poles_after.loc["P2", "ptype_user"]), "four")
            self.assertEqual(str(poles_after.loc["P2", "ptype_src"]), "USER")
            self.assertEqual(int(poles_after.loc["P2", "ptype_ovrd"]), 1)

            boq = pd.read_csv(final_dir / "bill_of_quantities.csv").set_index("Item")["Quantity"].to_dict()
            self.assertEqual(float(boq["POLE_FOUR"]), 1.0)
            self.assertEqual(float(boq["POLE_INTER"]), 0.0)

    def test_stage11a_can_refresh_boq_without_reclassifying_or_supports(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, final_dir = self._write_inputs(Path(tmp))
            poles = gpd.read_file(final_dir / "poles_all.shp")
            poles["ptype"] = ["term", "inter", "term"]
            poles["ptype_base"] = ["term", "inter", "term"]
            poles["ptype_fin"] = ["term", "inter", "term"]
            poles["SupportReq"] = ["Y", "N", "Y"]
            poles["DrillReq"] = ["N", "N", "N"]
            poles["Final_PME"] = ["Y", "N", "N"]
            poles["keep_cls"] = [1, 1, 1]
            poles.to_file(final_dir / "poles_all.shp")

            ctx.update(
                {
                    "stage11a_regen_poles": 0,
                    "stage11a_regen_boq": 1,
                    "stage11a_refresh_supports": 0,
                    "allow_interactive_prompts": False,
                }
            )
            with mock.patch.object(s11a.s08, "run_stage") as support_run:
                out = s11a.run_stage(ctx)

            self.assertEqual(out["status"], "OK")
            support_run.assert_not_called()
            boq = pd.read_csv(final_dir / "bill_of_quantities.csv").set_index("Item")["Quantity"].to_dict()
            self.assertEqual(float(boq["POLE_TERM"]), 2.0)
            self.assertEqual(float(boq["SUPPORT_REQ"]), 2.0)
            self.assertEqual(float(boq["PME_POLES"]), 1.0)

    def test_stage11a_refreshes_supports_before_boq_when_not_regenerating_poles(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, final_dir = self._write_inputs(Path(tmp))
            poles = gpd.read_file(final_dir / "poles_all.shp")
            poles["ptype"] = ["term", "inter", "term"]
            poles["ptype_base"] = ["term", "inter", "term"]
            poles["ptype_fin"] = ["term", "inter", "term"]
            poles["SupportReq"] = ["N", "N", "N"]
            poles["DrillReq"] = ["N", "N", "N"]
            poles["Final_PME"] = ["N", "N", "N"]
            poles["keep_cls"] = [1, 1, 1]
            poles.to_file(final_dir / "poles_all.shp")

            ctx.update(
                {
                    "stage11a_regen_poles": 0,
                    "stage11a_regen_boq": 1,
                    "stage11a_refresh_supports": 1,
                    "allow_interactive_prompts": False,
                }
            )

            call_order = []

            def fake_support_run(run_ctx):
                call_order.append("supports")
                poles2 = gpd.read_file(final_dir / "poles_all.shp")
                poles2["SupportReq"] = ["Y", "Y", "N"]
                poles2.to_file(final_dir / "poles_all.shp")
                return {**run_ctx, "status": "OK"}

            with mock.patch.object(s11a.s08, "run_stage", side_effect=fake_support_run):
                out = s11a.run_stage(ctx)

            self.assertEqual(out["status"], "OK")
            self.assertEqual(call_order, ["supports"])
            boq = pd.read_csv(final_dir / "bill_of_quantities.csv").set_index("Item")["Quantity"].to_dict()
            self.assertEqual(float(boq["SUPPORT_REQ"]), 2.0)


if __name__ == "__main__":
    unittest.main()
