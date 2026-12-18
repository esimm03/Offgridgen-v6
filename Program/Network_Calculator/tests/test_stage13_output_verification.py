import unittest
import tempfile
from pathlib import Path
from unittest import mock

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point

import stage08_supports as s08
import stage13_main_controller as s13


class Stage13OutputVerificationTests(unittest.TestCase):
    def _write_min_recalc_layers(
        self,
        root: Path,
        *,
        include_source: bool = False,
        include_customers: bool = False,
    ) -> dict:
        poles_path = root / "poles.shp"
        network_path = root / "net.shp"
        gpd.GeoDataFrame(
            {"pole_id": ["P1", "P2"]},
            geometry=[Point(0, 0), Point(10, 0)],
            crs="EPSG:32735",
        ).to_file(poles_path)
        gpd.GeoDataFrame(
            {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"], "is_trunk": [1], "len_m": [10.0]},
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        ).to_file(network_path)
        out = {
            "poles_path": str(poles_path),
            "network_path": str(network_path),
        }
        if include_source:
            source_path = root / "gu.shp"
            gpd.GeoDataFrame(
                {"name": ["GU"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(source_path)
            out["source_path"] = str(source_path)
        if include_customers:
            customers_path = root / "customers.shp"
            gpd.GeoDataFrame(
                {"cust_id": ["C1"]},
                geometry=[Point(11, 0)],
                crs="EPSG:32735",
            ).to_file(customers_path)
            out["customers_path"] = str(customers_path)
        return out

    def test_customer_value_response_ctx_helper_applies_enabled_mapping(self):
        ctx = {}
        s13._apply_customer_value_response_to_ctx(  # noqa: SLF001
            ctx,
            {
                "enabled": 1,
                "field_name": "unit_type",
                "value_map": {"clinic": {"raw": "Clinic", "band": "CRITICAL", "weight": 100.0}},
                "profile_name": "Important sites",
                "source": "mapped_type_field",
            },
        )
        self.assertEqual(ctx["customer_value_trim_enabled"], 1)
        self.assertEqual(ctx["customer_value_requested"], 1)
        self.assertEqual(ctx["customer_value_type_field"], "unit_type")
        self.assertEqual(ctx["customer_value_profile_name"], "Important sites")
        self.assertEqual(ctx["customer_value_source"], "mapped_type_field")
        self.assertEqual(ctx["customer_value_generation_prompt_handled"], 1)

    def test_customer_value_response_ctx_helper_applies_equal_priority_skip(self):
        ctx = {
            "customer_value_trim_enabled": 1,
            "customer_value_requested": 1,
            "customer_value_type_field": "unit_type",
            "customer_value_value_map": {"clinic": {"raw": "Clinic", "band": "CRITICAL", "weight": 100.0}},
            "customer_value_profile_name": "Important sites",
        }
        s13._apply_customer_value_response_to_ctx(ctx, {"enabled": 0})  # noqa: SLF001
        self.assertEqual(ctx["customer_value_trim_enabled"], 0)
        self.assertEqual(ctx["customer_value_requested"], 0)
        self.assertEqual(ctx["customer_value_type_field"], "")
        self.assertEqual(ctx["customer_value_value_map"], {})
        self.assertEqual(ctx["customer_value_profile_name"], "")
        self.assertEqual(ctx["customer_value_source"], "equal_priority_user_skipped_generation_prompt")

    def test_allows_missing_pme_output_when_final_exact_count_is_zero(self):
        ctx = {"run_dir": r"Z:\definitely_missing_run_dir", "stage11a_pme_total": 0}
        s13._verify_outputs_exist(ctx, ["02_final_layers/pme_poles.shp"])  # noqa: SLF001

    def test_allows_missing_pme_output_when_stage7_count_is_zero(self):
        ctx = {"run_dir": r"Z:\definitely_missing_run_dir", "stage7_pme_total": 0}
        s13._verify_outputs_exist(ctx, ["02_final_layers/pme_poles.shp"])  # noqa: SLF001

    def test_still_requires_pme_output_when_count_is_positive(self):
        ctx = {"run_dir": r"Z:\definitely_missing_run_dir", "stage11a_pme_total": 2}
        with self.assertRaisesRegex(RuntimeError, "pme_poles"):
            s13._verify_outputs_exist(ctx, ["02_final_layers/pme_poles.shp"])  # noqa: SLF001

    def test_invalid_customer_geometry_can_be_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            shp = Path(tmp) / "customers.shp"
            gdf = gpd.GeoDataFrame(
                {"cust_id": ["C1", "C_BAD", "C2"]},
                geometry=[Point(0, 0), None, Point(10, 0)],
                crs="EPSG:32735",
            )
            gdf.to_file(shp)

            records = s13._invalid_customer_geometry_records(str(shp))  # noqa: SLF001
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["row_pos"], 1)

            stats = s13._apply_customer_geometry_review(  # noqa: SLF001
                str(shp),
                {1: {"action": "IGNORE"}},
            )
            fixed = gpd.read_file(shp)

            self.assertEqual(stats["ignored"], 1)
            self.assertEqual(len(fixed), 2)
            self.assertEqual(s13._invalid_customer_geometry_records(str(shp)), [])  # noqa: SLF001

    def test_invalid_customer_geometry_can_be_assigned_as_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            shp = Path(tmp) / "customers.shp"
            gdf = gpd.GeoDataFrame(
                {"cust_id": ["C1", "C_BAD"]},
                geometry=[Point(0, 0), None],
                crs="EPSG:32735",
            )
            gdf.to_file(shp)

            stats = s13._apply_customer_geometry_review(  # noqa: SLF001
                str(shp),
                {1: {"action": "ASSIGN_POINT", "x": 5.0, "y": 6.0}},
            )
            fixed = gpd.read_file(shp)
            repaired = fixed.loc[fixed["cust_id"].astype(str) == "C_BAD"].geometry.iloc[0]

            self.assertEqual(stats["assigned"], 1)
            self.assertAlmostEqual(float(repaired.x), 5.0)
            self.assertAlmostEqual(float(repaired.y), 6.0)
            self.assertEqual(s13._invalid_customer_geometry_records(str(shp)), [])  # noqa: SLF001

    def test_invalid_customer_geometry_infers_common_coordinate_fields(self):
        self.assertEqual(
            s13._infer_point_xy_from_attrs({"x": "100.5", "y": "200.25"}),  # noqa: SLF001
            (100.5, 200.25),
        )
        self.assertEqual(
            s13._infer_point_xy_from_attrs({"Easting": 10, "Northing": 20}),  # noqa: SLF001
            (10.0, 20.0),
        )
        self.assertEqual(
            s13._infer_point_xy_from_attrs({"longitude": "31.1", "latitude": "-12.2"}),  # noqa: SLF001
            (31.1, -12.2),
        )

    def test_edited_grid_folder_discovery_prefers_generated_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shp = root / "shp"
            shp.mkdir()
            for name in ("poles_all.shp", "net_lns.shp", "gu.shp", "customer_points.shp"):
                (shp / name).write_text("", encoding="utf-8")

            found = s13._discover_edited_grid_paths(str(root))  # noqa: SLF001

            self.assertEqual(Path(found["poles"]).name, "poles_all.shp")
            self.assertEqual(Path(found["network"]).name, "net_lns.shp")
            self.assertEqual(Path(found["source"]).name, "gu.shp")
            self.assertEqual(Path(found["customers"]).name, "customer_points.shp")

    def test_edited_grid_network_infers_kind_and_lengths(self):
        gdf = gpd.GeoDataFrame(
            {"Name": ["edited trunk", "local feeder"]},
            geometry=[LineString([(0, 0), (10, 0)]), LineString([(0, 0), (0, 5)])],
            crs="EPSG:32735",
        )

        out = s13._coerce_edited_grid_network(gdf, fallback_kind="FEEDER")  # noqa: SLF001

        self.assertEqual(out["ln_kind"].tolist(), ["TRUNK", "FEEDER"])
        self.assertEqual(out["is_trunk"].tolist(), [1, 0])
        self.assertAlmostEqual(float(out["len_m"].iloc[0]), 10.0)
        self.assertAlmostEqual(float(out["len_m"].iloc[1]), 5.0)

    def test_edited_grid_prepare_writes_stage11a_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"
            source_path = root / "gu.shp"
            service_path = root / "svc.shp"
            output_root = root / "custom_output"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"name": ["GU"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(source_path)
            gpd.GeoDataFrame(
                {"svc_id": ["S1"]},
                geometry=[LineString([(10, 0), (11, 0)])],
                crs="EPSG:32735",
            ).to_file(service_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            ctx = s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                base,
                {"parameters": {"crs_epsg": 32735}},
                {
                    "poles_path": str(poles_path),
                    "network_path": str(network_path),
                    "source_path": str(source_path),
                    "service_path": str(service_path),
                    "epsg": 32735,
                    "output_name": "ManualGrid",
                    "output_root": str(output_root),
                    "fallback_kind": "FEEDER",
                },
            )

            final_dir = Path(ctx["final_dir"])
            self.assertTrue(str(final_dir).startswith(str(output_root)))
            self.assertTrue((final_dir / "poles_all.shp").exists())
            self.assertTrue((final_dir / "net_lns.shp").exists())
            self.assertTrue((final_dir / "gu.shp").exists())
            self.assertTrue((final_dir / "svc_cbl.shp").exists())
            self.assertTrue(Path(ctx["run_settings_path"]).exists())
            self.assertTrue(Path(ctx["edited_grid_recalc_manifest"]).exists())

    def test_edited_grid_prepare_skips_empty_line_layers_when_trunk_is_usable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            empty_network_path = root / "net_lns.shp"
            trunk_path = root / "trunk_line.shp"
            empty_feeder_path = root / "feeder_lines.shp"
            output_root = root / "custom_output"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"], "ptype": ["term", "term"], "sup_req2": [0, 0]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": [], "is_trunk": []},
                geometry=[],
                crs="EPSG:32735",
            ).to_file(empty_network_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(trunk_path)
            gpd.GeoDataFrame(
                {"ln_kind": [], "is_trunk": []},
                geometry=[],
                crs="EPSG:32735",
            ).to_file(empty_feeder_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            ctx = s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                base,
                {"parameters": {"crs_epsg": 32735}},
                {
                    "poles_path": str(poles_path),
                    "network_path": str(empty_network_path),
                    "trunk_path": str(trunk_path),
                    "feeder_path": str(empty_feeder_path),
                    "epsg": 32735,
                    "output_name": "ManualGrid",
                    "output_root": str(output_root),
                    "regen_options": {"service": False, "poles": False, "boq": False, "supports": True},
                },
            )

            final_dir = Path(ctx["final_dir"])
            combined = gpd.read_file(final_dir / "net_lns.shp")
            self.assertEqual(len(combined), 1)
            self.assertEqual(combined["ln_kind"].astype(str).str.upper().tolist(), ["TRUNK"])
            self.assertEqual(Path(ctx["net_lns_shp"]), final_dir / "net_lns.shp")
            self.assertTrue((final_dir / "trunk_line.shp").exists())
            self.assertFalse((final_dir / "feeder_lines.shp").exists())

    def test_edited_grid_prepare_supports_only_does_not_require_source_or_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"], "ptype": ["term", "term"], "sup_req2": [1, 1]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            ctx = s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                base,
                {"parameters": {"crs_epsg": 32735}},
                {
                    "poles_path": str(poles_path),
                    "network_path": str(network_path),
                    "epsg": 32735,
                    "output_name": "SupportsOnly",
                    "output_root": str(root / "custom_output"),
                    "regen_options": {"poles": False, "boq": False, "supports": True},
                },
            )

            final_dir = Path(ctx["final_dir"])
            self.assertTrue((final_dir / "poles_all.shp").exists())
            self.assertTrue((final_dir / "net_lns.shp").exists())
            self.assertFalse((final_dir / "gu.shp").exists())
            self.assertFalse((final_dir / "svc_cbl.shp").exists())
            self.assertEqual(ctx["stage11a_regen_poles"], 0)
            self.assertEqual(ctx["stage11a_regen_boq"], 0)
            self.assertEqual(ctx["stage11a_refresh_supports"], 1)

    def test_edited_grid_prepare_supports_only_ignores_stale_service_and_customer_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"], "ptype": ["term", "term"], "sup_req2": [1, 1]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            ctx = s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                base,
                {
                    "parameters": {"crs_epsg": 32735},
                    "svc_cbl_shp": str(root / "missing_service.shp"),
                    "cust_shp": str(root / "missing_customers.shp"),
                    "cust_out_shp": str(root / "missing_cust_out.shp"),
                    "src_shp": str(root / "missing_source.shp"),
                },
                {
                    "poles_path": str(poles_path),
                    "network_path": str(network_path),
                    "epsg": 32735,
                    "output_name": "SupportsOnlyNoStaleFallbacks",
                    "output_root": str(root / "custom_output"),
                    "regen_options": {"service": False, "poles": False, "boq": False, "supports": True},
                },
            )

            final_dir = Path(ctx["final_dir"])
            inter_dir = Path(ctx["inter_dir"])
            self.assertFalse((final_dir / "svc_cbl.shp").exists())
            self.assertFalse((final_dir / "cust_out.shp").exists())
            self.assertFalse((inter_dir / "customers_pts.shp").exists())

    def test_edited_grid_prepare_missing_poles_without_generation_still_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            network_path = root / "net.shp"
            source_path = root / "gu.shp"

            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"name": ["GU"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(source_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            with self.assertRaisesRegex(ValueError, "poles layer"):
                s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        "network_path": str(network_path),
                        "source_path": str(source_path),
                        "epsg": 32735,
                        "output_name": "MissingPoles",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": False, "poles": True, "boq": False, "supports": False},
                    },
                )

    def test_edited_grid_prepare_generates_poles_when_missing_and_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            network_path = root / "net.shp"
            source_path = root / "gu.shp"

            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"], "is_trunk": [1]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"name": ["GU"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(source_path)

            def fake_stage5(ctx):
                final_dir = Path(ctx["final_dir"])
                inter_dir = Path(ctx["inter_dir"])
                poles = gpd.GeoDataFrame(
                    {"pole_id": ["P1", "P2"], "pole_role": ["TRUNK", "TRUNK"], "ptype": ["inter", "inter"]},
                    geometry=[Point(0, 0), Point(10, 0)],
                    crs="EPSG:32735",
                )
                net = gpd.GeoDataFrame(
                    {"a_pid": ["P1"], "b_pid": ["P2"], "ln_kind": ["TRUNK"], "is_trunk": [1], "len_m": [10.0]},
                    geometry=[LineString([(0, 0), (10, 0)])],
                    crs="EPSG:32735",
                )
                poles.to_file(final_dir / "poles_all.shp")
                net.to_file(inter_dir / "net_lns_work.shp")
                return {**ctx, "status": "OK", "stage5_generated": 1, "stage5_net_work_shp": str(inter_dir / "net_lns_work.shp")}

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            with mock.patch.object(s13.s03, "run_stage", side_effect=lambda ctx: {**ctx, "status": "OK"}), mock.patch.object(
                s13.s05, "run_stage", side_effect=fake_stage5
            ):
                ctx = s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        "network_path": str(network_path),
                        "source_path": str(source_path),
                        "epsg": 32735,
                        "output_name": "GeneratePoles",
                        "output_root": str(root / "custom_output"),
                        "generate_poles_if_missing": True,
                        "regen_options": {"service": False, "poles": True, "boq": False, "supports": False},
                    },
                )

            final_dir = Path(ctx["final_dir"])
            self.assertTrue((final_dir / "poles_all.shp").exists())
            self.assertTrue((final_dir / "net_lns.shp").exists())
            self.assertEqual(ctx["edited_grid_generated_poles"], 1)
            self.assertEqual(ctx["edited_grid_generated_pole_count"], 2)

    def test_edited_grid_prepare_service_regen_requires_customers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            with self.assertRaisesRegex(ValueError, "customer points"):
                s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        "poles_path": str(poles_path),
                        "network_path": str(network_path),
                        "epsg": 32735,
                        "output_name": "ServiceOnly",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": True, "poles": False, "boq": False, "supports": False},
                    },
                )

    def test_edited_grid_prepare_service_regen_writes_customer_working_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"
            customers_path = root / "customers.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"cust_id": ["C1"]},
                geometry=[Point(12, 0)],
                crs="EPSG:32735",
            ).to_file(customers_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            ctx = s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                base,
                {"parameters": {"crs_epsg": 32735}},
                {
                    "poles_path": str(poles_path),
                    "network_path": str(network_path),
                    "customers_path": str(customers_path),
                    "epsg": 32735,
                    "output_name": "ServiceOnly",
                    "output_root": str(root / "custom_output"),
                    "regen_options": {"service": True, "poles": False, "boq": False, "supports": False},
                },
            )

            final_dir = Path(ctx["final_dir"])
            inter_dir = Path(ctx["inter_dir"])
            self.assertTrue((final_dir / "cust_out.shp").exists())
            self.assertTrue((inter_dir / "customers_pts.shp").exists())
            self.assertFalse((final_dir / "svc_cbl.shp").exists())
            self.assertEqual(Path(ctx["cust_shp"]).name, "customers_pts.shp")
            self.assertEqual(ctx["stage9_regen_service"], 1)
            self.assertEqual(ctx["stage11a_regen_poles"], 0)
            self.assertEqual(ctx["stage11a_regen_boq"], 0)

    def test_edited_grid_prepare_service_regen_ignores_existing_service_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"
            customers_path = root / "customers.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2"]},
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"cust_id": ["C1"]},
                geometry=[Point(12, 0)],
                crs="EPSG:32735",
            ).to_file(customers_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            ctx = s13._prepare_edited_grid_recalc_run(  # noqa: SLF001
                base,
                {
                    "parameters": {"crs_epsg": 32735},
                    "svc_cbl_shp": str(root / "stale_service.shp"),
                },
                {
                    "poles_path": str(poles_path),
                    "network_path": str(network_path),
                    "customers_path": str(customers_path),
                    "epsg": 32735,
                    "output_name": "IgnoreStaleService",
                    "output_root": str(root / "custom_output"),
                    "regen_options": {"service": True, "poles": False, "boq": False, "supports": False},
                },
            )

            final_dir = Path(ctx["final_dir"])
            self.assertFalse((final_dir / "svc_cbl.shp").exists())
            self.assertNotIn("svc_cbl_shp", ctx)

    def test_edited_grid_recalc_service_stage_handles_default_customer_id_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"
            customers_path = root / "customers.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P1A"]},
                geometry=[LineString([(0, 0), (1, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"name": ["cust"]},
                geometry=[Point(1, 0)],
                crs="EPSG:32735",
            ).to_file(customers_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            calls = {"stage9": 0}

            def fake_stage9(ctx):
                calls["stage9"] += 1
                if not ctx.get("allow_default_cust_ids"):
                    return {
                        **ctx,
                        "status": "NEED_USER_INPUT",
                        "need": {"kind": "NEED_ASSIGN_DEFAULT_CUST_IDS", "message": "Need IDs"},
                    }
                final_dir = Path(ctx["final_dir"])
                svc = gpd.GeoDataFrame(
                    {"cust_id": ["AUTO_1"], "pole_id": ["P1"], "len_m": [1.0]},
                    geometry=[LineString([(0, 0), (1, 0)])],
                    crs="EPSG:32735",
                )
                cust = gpd.GeoDataFrame(
                    {"cust_id": ["AUTO_1"], "pole_id": ["P1"], "served": [1], "svc_len_m": [1.0], "svc_exc": [0], "status": ["SERVED"]},
                    geometry=[Point(1, 0)],
                    crs="EPSG:32735",
                )
                ex = gpd.GeoDataFrame(
                    {"cust_id": ["AUTO_1"], "status": ["SERVED"]},
                    geometry=[Point(1, 0)],
                    crs="EPSG:32735",
                )
                svc.to_file(final_dir / "svc_cbl.shp")
                cust.to_file(final_dir / "cust_out.shp")
                ex.to_file(final_dir / "exceptions.shp")
                return {
                    **ctx,
                    "status": "OK",
                    "svc_cbl_shp": str(final_dir / "svc_cbl.shp"),
                    "cust_out_shp": str(final_dir / "cust_out.shp"),
                }

            with mock.patch.object(s13.s09, "run_stage", side_effect=fake_stage9):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        "poles_path": str(poles_path),
                        "network_path": str(network_path),
                        "customers_path": str(customers_path),
                        "epsg": 32735,
                        "output_name": "PromptedService",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": True, "poles": False, "boq": False, "supports": False},
                    },
                    need_input_handler=lambda _ctx, _need: {
                        "ok": True,
                        "prefix": "AUTO",
                        "start": 1,
                        "customer_value": {"enabled": 0},
                    },
                )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(calls["stage9"], 2)
            self.assertTrue(out["allow_default_cust_ids"])
            self.assertEqual(out["default_cust_id_prefix"], "AUTO")
            self.assertEqual(out["edited_grid_service_output_verified"], 1)

    def test_edited_grid_recalc_service_runs_before_boq_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"
            customers_path = root / "customers.shp"
            source_path = root / "gu.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P1A"]},
                geometry=[LineString([(0, 0), (1, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"cust_id": ["C1"]},
                geometry=[Point(1, 0)],
                crs="EPSG:32735",
            ).to_file(customers_path)
            gpd.GeoDataFrame(
                {"name": ["GU"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(source_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            call_order = []

            def fake_stage9(ctx):
                call_order.append("stage9")
                final_dir = Path(ctx["final_dir"])
                svc = gpd.GeoDataFrame(
                    {"cust_id": ["C1"], "pole_id": ["P1"], "len_m": [1.0]},
                    geometry=[LineString([(0, 0), (1, 0)])],
                    crs="EPSG:32735",
                )
                cust = gpd.GeoDataFrame(
                    {"cust_id": ["C1"], "pole_id": ["P1"], "served": [1], "svc_len_m": [1.0], "svc_exc": [0], "status": ["SERVED"]},
                    geometry=[Point(1, 0)],
                    crs="EPSG:32735",
                )
                ex = gpd.GeoDataFrame(
                    {"cust_id": ["C1"], "status": ["SERVED"]},
                    geometry=[Point(1, 0)],
                    crs="EPSG:32735",
                )
                svc.to_file(final_dir / "svc_cbl.shp")
                cust.to_file(final_dir / "cust_out.shp")
                ex.to_file(final_dir / "exceptions.shp")
                return {**ctx, "status": "OK"}

            def fake_stage11a(ctx):
                call_order.append("stage11a")
                final_dir = Path(ctx["final_dir"])
                self.assertTrue((final_dir / "svc_cbl.shp").exists())
                self.assertTrue((final_dir / "cust_out.shp").exists())
                (final_dir / "bill_of_quantities.csv").write_text("Item,Description,Unit,Quantity\n", encoding="utf-8")
                return {**ctx, "status": "OK", "exact_bill_of_quantities_csv": str(final_dir / "bill_of_quantities.csv")}

            with mock.patch.object(s13.s09, "run_stage", side_effect=fake_stage9), mock.patch.object(
                s13.s11a, "run_stage", side_effect=fake_stage11a
            ):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        "poles_path": str(poles_path),
                        "network_path": str(network_path),
                        "customers_path": str(customers_path),
                        "source_path": str(source_path),
                        "epsg": 32735,
                        "output_name": "ServiceThenBoq",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": True, "poles": False, "boq": True, "supports": False},
                    },
                )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(call_order, ["stage9", "stage11a"])

    def test_edited_grid_recalc_supports_only_runs_stage8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self._write_min_recalc_layers(root)
            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            call_order = []

            def fake_stage8(ctx):
                call_order.append("stage8")
                final_dir = Path(ctx["final_dir"])
                gpd.GeoDataFrame({"pole_id": ["P2"]}, geometry=[Point(10, 2)], crs="EPSG:32735").to_file(final_dir / "supports_points.shp")
                gpd.GeoDataFrame({"pole_id": ["P2"]}, geometry=[LineString([(10, 0), (10, 2)])], crs="EPSG:32735").to_file(final_dir / "supports_lines.shp")
                return {**ctx, "status": "OK", "supports_ran": 1}

            with mock.patch.object(s13.s08, "run_stage", side_effect=fake_stage8):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        **paths,
                        "epsg": 32735,
                        "output_name": "SupportsOnlyRun",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": False, "poles": False, "boq": False, "supports": True},
                    },
                )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(call_order, ["stage8"])
            self.assertEqual(out["supports_ran"], 1)

    def test_edited_grid_recalc_generates_poles_then_runs_stage11a(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            network_path = root / "net.shp"
            source_path = root / "gu.shp"
            gpd.GeoDataFrame(
                {"ln_kind": ["TRUNK"], "from_id": ["P1"], "to_id": ["P2"], "is_trunk": [1]},
                geometry=[LineString([(0, 0), (10, 0)])],
                crs="EPSG:32735",
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"name": ["GU"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(source_path)
            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            call_order = []

            def fake_stage5(ctx):
                call_order.append("stage5")
                final_dir = Path(ctx["final_dir"])
                inter_dir = Path(ctx["inter_dir"])
                poles = gpd.GeoDataFrame(
                    {"pole_id": ["P1", "P2"], "pole_role": ["TRUNK", "TRUNK"], "ptype": ["inter", "inter"]},
                    geometry=[Point(0, 0), Point(10, 0)],
                    crs="EPSG:32735",
                )
                net = gpd.GeoDataFrame(
                    {"a_pid": ["P1"], "b_pid": ["P2"], "ln_kind": ["TRUNK"], "is_trunk": [1], "len_m": [10.0]},
                    geometry=[LineString([(0, 0), (10, 0)])],
                    crs="EPSG:32735",
                )
                poles.to_file(final_dir / "poles_all.shp")
                net.to_file(inter_dir / "net_lns_work.shp")
                return {**ctx, "status": "OK", "stage5_generated": 1, "stage5_net_work_shp": str(inter_dir / "net_lns_work.shp")}

            def fake_stage11a(ctx):
                call_order.append("stage11a")
                self.assertEqual(int(ctx.get("edited_grid_generated_poles", 0) or 0), 1)
                self.assertTrue((Path(ctx["final_dir"]) / "poles_all.shp").exists())
                return {**ctx, "status": "OK"}

            with mock.patch.object(s13.s03, "run_stage", side_effect=lambda ctx: {**ctx, "status": "OK"}), mock.patch.object(
                s13.s05, "run_stage", side_effect=fake_stage5
            ), mock.patch.object(
                s13.s11a, "run_stage", side_effect=fake_stage11a
            ), mock.patch.object(
                s13, "_verify_edited_grid_exact_outputs", side_effect=lambda ctx, require_boq=True: {**ctx, "edited_grid_exact_output_verified": 1}
            ):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        "network_path": str(network_path),
                        "source_path": str(source_path),
                        "epsg": 32735,
                        "output_name": "GenerateThenClassify",
                        "output_root": str(root / "custom_output"),
                        "generate_poles_if_missing": True,
                        "regen_options": {"service": False, "poles": True, "boq": False, "supports": False},
                    },
                )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(call_order, ["stage5", "stage11a"])
            self.assertEqual(out["edited_grid_exact_output_verified"], 1)

    def test_edited_grid_recalc_service_then_supports_runs_stage9_then_stage8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self._write_min_recalc_layers(root, include_customers=True)
            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            call_order = []

            def fake_stage9(ctx):
                call_order.append("stage9")
                final_dir = Path(ctx["final_dir"])
                svc = gpd.GeoDataFrame(
                    {"cust_id": ["C1"], "pole_id": ["P2"], "len_m": [1.0]},
                    geometry=[LineString([(10, 0), (11, 0)])],
                    crs="EPSG:32735",
                )
                cust = gpd.GeoDataFrame(
                    {"cust_id": ["C1"], "pole_id": ["P2"], "served": [1], "svc_len_m": [1.0], "svc_exc": [0], "status": ["SERVED"]},
                    geometry=[Point(11, 0)],
                    crs="EPSG:32735",
                )
                ex = gpd.GeoDataFrame({"cust_id": [], "status": [], "geometry": []}, geometry="geometry", crs="EPSG:32735")
                svc.to_file(final_dir / "svc_cbl.shp")
                cust.to_file(final_dir / "cust_out.shp")
                ex.to_file(final_dir / "exceptions.shp")
                return {**ctx, "status": "OK"}

            def fake_stage8(ctx):
                call_order.append("stage8")
                self.assertTrue((Path(ctx["final_dir"]) / "svc_cbl.shp").exists())
                final_dir = Path(ctx["final_dir"])
                gpd.GeoDataFrame(
                    {"pole_id": ["P2"]},
                    geometry=[Point(10, 2)],
                    crs="EPSG:32735",
                ).to_file(final_dir / "supports_points.shp")
                gpd.GeoDataFrame(
                    {"pole_id": ["P2"]},
                    geometry=[LineString([(10, 0), (10, 2)])],
                    crs="EPSG:32735",
                ).to_file(final_dir / "supports_lines.shp")
                return {**ctx, "status": "OK", "supports_ran": 1}

            with mock.patch.object(s13.s09, "run_stage", side_effect=fake_stage9), mock.patch.object(
                s13.s08, "run_stage", side_effect=fake_stage8
            ):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        **paths,
                        "epsg": 32735,
                        "output_name": "ServiceSupports",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": True, "poles": False, "boq": False, "supports": True},
                    },
                )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(call_order, ["stage9", "stage8"])
            self.assertEqual(out["edited_grid_support_points_written"], 1)
            self.assertEqual(out["edited_grid_support_lines_written"], 1)

    def test_edited_grid_recalc_poles_then_supports_runs_in_requested_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self._write_min_recalc_layers(root, include_source=True)
            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            call_order = []

            def fake_stage11a(ctx):
                call_order.append("stage11a")
                return {**ctx, "status": "OK"}

            def fake_stage8(ctx):
                call_order.append("stage8")
                final_dir = Path(ctx["final_dir"])
                gpd.GeoDataFrame({"pole_id": ["P2"]}, geometry=[Point(10, 2)], crs="EPSG:32735").to_file(final_dir / "supports_points.shp")
                gpd.GeoDataFrame({"pole_id": ["P2"]}, geometry=[LineString([(10, 0), (10, 2)])], crs="EPSG:32735").to_file(final_dir / "supports_lines.shp")
                return {**ctx, "status": "OK"}

            with mock.patch.object(s13.s11a, "run_stage", side_effect=fake_stage11a), mock.patch.object(
                s13, "_verify_edited_grid_exact_outputs", side_effect=lambda ctx, require_boq=True: {**ctx, "edited_grid_exact_output_verified": 1}
            ), mock.patch.object(s13.s08, "run_stage", side_effect=fake_stage8), mock.patch.object(
                s13.s11a, "_load_layer",
                side_effect=lambda *args, **kwargs: gpd.GeoDataFrame(
                    {"pole_id": ["P1", "P2"], "keep_cls": [1, 1], "ptype": ["term", "term"], "ptype_base": ["term", "term"], "ptype_fin": ["term", "term"], "pme": [0, 0]},
                    geometry=[Point(0, 0), Point(10, 0)],
                    crs="EPSG:32735",
                ),
            ), mock.patch.object(
                s13.s11a, "_sync_exact_output_layers", side_effect=lambda ctx, final_dir, poles_all: (poles_all, poles_all)
            ):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        **paths,
                        "epsg": 32735,
                        "output_name": "PolesSupports",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": False, "poles": True, "boq": False, "supports": True},
                    },
                )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(call_order, ["stage11a", "stage8"])
            self.assertEqual(out["edited_grid_exact_output_verified"], 1)

    def test_edited_grid_recalc_full_order_is_poles_service_supports_boq(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self._write_min_recalc_layers(root, include_source=True, include_customers=True)
            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            call_order = []

            def fake_stage11a(ctx):
                if int(ctx.get("stage11a_regen_poles", 0) or 0) == 1:
                    call_order.append("poles")
                elif int(ctx.get("stage11a_regen_boq", 0) or 0) == 1:
                    call_order.append("boq")
                return {**ctx, "status": "OK"}

            def fake_stage9(ctx):
                call_order.append("service")
                final_dir = Path(ctx["final_dir"])
                svc = gpd.GeoDataFrame(
                    {"cust_id": ["C1"], "pole_id": ["P2"], "len_m": [1.0]},
                    geometry=[LineString([(10, 0), (11, 0)])],
                    crs="EPSG:32735",
                )
                cust = gpd.GeoDataFrame(
                    {"cust_id": ["C1"], "pole_id": ["P2"], "served": [1], "svc_len_m": [1.0], "svc_exc": [0], "status": ["SERVED"]},
                    geometry=[Point(11, 0)],
                    crs="EPSG:32735",
                )
                ex = gpd.GeoDataFrame({"cust_id": [], "status": [], "geometry": []}, geometry="geometry", crs="EPSG:32735")
                svc.to_file(final_dir / "svc_cbl.shp")
                cust.to_file(final_dir / "cust_out.shp")
                ex.to_file(final_dir / "exceptions.shp")
                return {**ctx, "status": "OK"}

            def fake_stage8(ctx):
                call_order.append("supports")
                final_dir = Path(ctx["final_dir"])
                gpd.GeoDataFrame({"pole_id": ["P2"]}, geometry=[Point(10, 2)], crs="EPSG:32735").to_file(final_dir / "supports_points.shp")
                gpd.GeoDataFrame({"pole_id": ["P2"]}, geometry=[LineString([(10, 0), (10, 2)])], crs="EPSG:32735").to_file(final_dir / "supports_lines.shp")
                return {**ctx, "status": "OK"}

            with mock.patch.object(s13.s11a, "run_stage", side_effect=fake_stage11a), mock.patch.object(
                s13.s09, "run_stage", side_effect=fake_stage9
            ), mock.patch.object(
                s13.s08, "run_stage", side_effect=fake_stage8
            ), mock.patch.object(
                s13, "_verify_edited_grid_exact_outputs", side_effect=lambda ctx, require_boq=True: {**ctx, "edited_grid_exact_output_verified": 1}
            ), mock.patch.object(
                s13.s11a, "_load_layer",
                side_effect=lambda *args, **kwargs: gpd.GeoDataFrame(
                    {"pole_id": ["P1", "P2"], "keep_cls": [1, 1], "ptype": ["term", "term"], "ptype_base": ["term", "term"], "ptype_fin": ["term", "term"], "pme": [0, 0]},
                    geometry=[Point(0, 0), Point(10, 0)],
                    crs="EPSG:32735",
                ),
            ), mock.patch.object(
                s13.s11a, "_sync_exact_output_layers", side_effect=lambda ctx, final_dir, poles_all: (poles_all, poles_all)
            ):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}},
                    {
                        **paths,
                        "epsg": 32735,
                        "output_name": "FullOrder",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": True, "poles": True, "boq": True, "supports": True},
                    },
                )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(call_order, ["poles", "service", "supports", "boq"])

    def test_edited_grid_recalc_boq_only_uses_existing_service_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self._write_min_recalc_layers(root, include_source=True)
            stale_service = root / "existing_service.shp"
            gpd.GeoDataFrame(
                {"cust_id": ["C1"], "pole_id": ["P2"], "len_m": [1.0]},
                geometry=[LineString([(10, 0), (11, 0)])],
                crs="EPSG:32735",
            ).to_file(stale_service)
            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}

            def fake_stage11a(ctx):
                self.assertTrue((Path(ctx["final_dir"]) / "svc_cbl.shp").exists())
                return {**ctx, "status": "OK"}

            with mock.patch.object(s13.s11a, "run_stage", side_effect=fake_stage11a):
                out = s13._run_edited_grid_recalc(  # noqa: SLF001
                    base,
                    {"parameters": {"crs_epsg": 32735}, "svc_cbl_shp": str(stale_service)},
                    {
                        **paths,
                        "epsg": 32735,
                        "output_name": "BoqOnly",
                        "output_root": str(root / "custom_output"),
                        "regen_options": {"service": False, "poles": False, "boq": True, "supports": False},
                    },
                )

            self.assertEqual(out["status"], "OK")

    def test_verify_edited_grid_service_outputs_rejects_duplicate_customer_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            final_dir = Path(tmp) / "02_final_layers"
            final_dir.mkdir()
            svc = gpd.GeoDataFrame(
                {"cust_id": ["C1", "C1"], "pole_id": ["P1", "P2"], "len_m": [1.0, 2.0]},
                geometry=[LineString([(0, 0), (1, 0)]), LineString([(2, 0), (1, 0)])],
                crs="EPSG:32735",
            )
            cust = gpd.GeoDataFrame(
                {"cust_id": ["C1"], "pole_id": ["P1"], "served": [1], "svc_len_m": [1.0], "svc_exc": [0], "status": ["SERVED"]},
                geometry=[Point(1, 0)],
                crs="EPSG:32735",
            )
            ex = gpd.GeoDataFrame({"cust_id": [], "status": [], "geometry": []}, geometry="geometry", crs="EPSG:32735")
            svc.to_file(final_dir / "svc_cbl.shp")
            cust.to_file(final_dir / "cust_out.shp")
            ex.to_file(final_dir / "exceptions.shp")

            with self.assertRaisesRegex(RuntimeError, "duplicate service cables remain"):
                s13._verify_edited_grid_service_outputs({"final_dir": str(final_dir)})  # noqa: SLF001

    def test_normalise_edited_grid_poles_for_supports_backfills_compatibility_fields(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1", "P2"],
                "ptype_fin": ["term", "review"],
                "SupportReq": ["Y", "N"],
                "DrillReq": ["N", "Y"],
                s13.PTB.SHP_FIELDS[s13.PTB.EXACT_FIELDS["Final_PME"]]: ["N", "Y"],
                "sup_need": [[1], [0]],
                "sup_req": [(0,), (1,)],
            },
            geometry=[Point(0, 0), Point(10, 0)],
            crs="EPSG:32735",
        )

        out = s13._normalise_edited_grid_poles_for_supports(poles)  # noqa: SLF001

        self.assertEqual(out["sup_req2"].astype(int).tolist(), [1, 0])
        self.assertEqual(out["anch_req"].astype(int).tolist(), [1, 0])
        self.assertEqual(out["drill_req"].astype(int).tolist(), [0, 1])
        self.assertEqual(out["man_calc"].astype(int).tolist(), [0, 1])
        self.assertEqual(out["pme"].astype(int).tolist(), [0, 1])
        self.assertEqual(out["sup_need"].astype(int).tolist(), [1, 0])
        self.assertEqual(out["sup_req"].astype(int).tolist(), [0, 1])

    def test_stage8_get_int_accepts_sequence_like_values(self):
        poles = gpd.GeoDataFrame(
            {"sup_req2": [[1], (0,)]},
            geometry=[Point(0, 0), Point(1, 0)],
            crs="EPSG:32735",
        )

        self.assertEqual(s08._get_int(poles, 0, "sup_req2", 0), 1)  # noqa: SLF001
        self.assertEqual(s08._get_int(poles, 1, "sup_req2", 0), 0)  # noqa: SLF001

    def test_normalise_edited_grid_poles_for_supports_accepts_numpy_array_values(self):
        poles = gpd.GeoDataFrame(
            {
                "pole_id": ["P1"],
                "ptype_fin": [np.array(["term"])],
                "SupportReq": [np.array(["Y"])],
                "DrillReq": [np.array(["N"])],
                s13.PTB.SHP_FIELDS[s13.PTB.EXACT_FIELDS["Final_PME"]]: [np.array(["Y"])],
                "sup_need": [np.array([1])],
                "sup_req": [np.array([0])],
            },
            geometry=[Point(0, 0)],
            crs="EPSG:32735",
        )

        out = s13._normalise_edited_grid_poles_for_supports(poles)  # noqa: SLF001

        self.assertEqual(out["ptype"].tolist(), ["term"])
        self.assertEqual(out["sup_req2"].astype(int).tolist(), [1])
        self.assertEqual(out["pme"].astype(int).tolist(), [1])
        self.assertEqual(out["sup_need"].astype(int).tolist(), [1])

    def test_coerce_edited_grid_network_accepts_sequence_like_attributes(self):
        gdf = gpd.GeoDataFrame(
            {
                "from_id": [np.array(["P1"])],
                "to_id": [("P2",)],
                "line_type": [["trunk"]],
                "meta": [np.array([1, 2])],
            },
            geometry=[LineString([(0, 0), (10, 0)])],
            crs="EPSG:32735",
        )

        out = s13._coerce_edited_grid_network(gdf, fallback_kind="FEEDER")  # noqa: SLF001

        self.assertEqual(out["from_id"].tolist(), ["P1"])
        self.assertEqual(out["to_id"].tolist(), ["P2"])
        self.assertEqual(out["ln_kind"].tolist(), ["TRUNK"])
        self.assertTrue(isinstance(out["meta"].iloc[0], str))

    def test_coerce_edited_grid_optional_lines_accepts_sequence_like_attributes(self):
        gdf = gpd.GeoDataFrame(
            {
                "cust_id": [np.array(["C1"])],
                "pole_id": [("P2",)],
                "meta": [np.array([1, 2])],
            },
            geometry=[LineString([(10, 0), (11, 0)])],
            crs="EPSG:32735",
        )

        out = s13._coerce_edited_grid_optional_lines(gdf, "Service cables")  # noqa: SLF001

        self.assertEqual(out["cust_id"].tolist(), ["C1"])
        self.assertEqual(out["pole_id"].tolist(), ["P2"])
        self.assertTrue(isinstance(out["meta"].iloc[0], str))

    def test_verify_edited_grid_support_outputs_rejects_missing_support_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            final_dir = Path(tmp) / "02_final_layers"
            final_dir.mkdir()
            gpd.GeoDataFrame(
                {"pole_id": ["P1"]},
                geometry=[Point(0, 1)],
                crs="EPSG:32735",
            ).to_file(final_dir / "supports_points.shp")

            with self.assertRaisesRegex(RuntimeError, "supports_lines.shp was not written"):
                s13._verify_edited_grid_support_outputs({"final_dir": str(final_dir)})  # noqa: SLF001

    def test_edited_grid_recalc_reuses_pole_review_for_manual_reclassification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poles_path = root / "poles.shp"
            network_path = root / "net.shp"
            source_path = root / "gu.shp"

            gpd.GeoDataFrame(
                {"pole_id": ["P1", "P2", "P3"], "pole_role": ["TRUNK", "TRUNK", "TRUNK"]},
                geometry=[Point(0, 0), Point(10, 0), Point(20, 0)],
                crs="EPSG:32735",
            ).to_file(poles_path)
            gpd.GeoDataFrame(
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
            ).to_file(network_path)
            gpd.GeoDataFrame(
                {"name": ["GU"]},
                geometry=[Point(0, 0)],
                crs="EPSG:32735",
            ).to_file(source_path)

            base = {"program_root": str(root), "projects_dir": str(root / "projects"), "status": "OK"}
            current_ctx = {"parameters": {"crs_epsg": 32735}, "allow_interactive_prompts": True}
            seen_needs = []

            def review_handler(review_ctx, need):
                self.assertTrue(review_ctx.get("allow_interactive_prompts"))
                self.assertEqual(str(need.get("kind", "")).upper(), "POLE_CLASSIFICATION_REVIEW")
                seen_needs.append(need)
                return {"overrides": {"P2": "four"}}

            out = s13._run_edited_grid_recalc(  # noqa: SLF001
                base,
                current_ctx,
                {
                    "poles_path": str(poles_path),
                    "network_path": str(network_path),
                    "source_path": str(source_path),
                    "epsg": 32735,
                    "output_name": "PoleReviewRedo",
                    "output_root": str(root / "custom_output"),
                    "regen_options": {"poles": True, "boq": False, "supports": False},
                },
                need_input_handler=review_handler,
            )

            self.assertEqual(out["status"], "OK")
            self.assertEqual(len(seen_needs), 1)

            poles_after = gpd.read_file(Path(out["final_dir"]) / "poles_all.shp").set_index("pole_id")
            self.assertEqual(str(poles_after.loc["P2", "ptype_base"]), "four")
            self.assertEqual(str(poles_after.loc["P2", "ptype_auto"]), "inter")
            self.assertEqual(str(poles_after.loc["P2", "ptype_user"]), "four")
            self.assertEqual(str(poles_after.loc["P2", "ptype_src"]), "USER")
            self.assertEqual(int(poles_after.loc["P2", "ptype_ovrd"]), 1)

    def test_edited_grid_verifier_requires_type_plus_pme_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            final_dir = Path(tmp) / "02_final_layers"
            final_dir.mkdir()
            poles = gpd.GeoDataFrame(
                {
                    "pole_id": ["P1", "P2"],
                    "ptype": ["term_pme", "inter"],
                    "ptype_base": ["term", "inter"],
                    "ptype_fin": ["term_pme", "inter"],
                    "Final_PME": ["Y", "N"],
                    "keep_cls": [1, 1],
                },
                geometry=[Point(0, 0), Point(10, 0)],
                crs="EPSG:32735",
            )
            poles.to_file(final_dir / "poles_all.shp")
            poles.iloc[[0]].to_file(final_dir / "terminal_poles_pme.shp")
            poles.iloc[[1]].to_file(final_dir / "intermediate_poles.shp")
            poles.iloc[[0]].to_file(final_dir / "pme_poles.shp")

            boq_items = [
                "POLE_INTER",
                "POLE_TOFF",
                "POLE_SECT",
                "POLE_FOUR",
                "POLE_TERM",
                "POLE_TRI",
                "POLE_REVIEW",
                "POLE_INTER_PME",
                "POLE_TOFF_PME",
                "POLE_SECT_PME",
                "POLE_FOUR_PME",
                "POLE_TERM_PME",
                "POLE_TRI_PME",
                "POLE_REVIEW_PME",
                "PME_POLES",
            ]
            pd_rows = [{"Item": item, "Description": item, "Unit": "No.", "Quantity": 0.0} for item in boq_items]
            import pandas as pd

            pd.DataFrame(pd_rows).to_csv(final_dir / "bill_of_quantities.csv", index=False)

            out = s13._verify_edited_grid_exact_outputs(  # noqa: SLF001
                {"final_dir": str(final_dir), "exact_bill_of_quantities_csv": str(final_dir / "bill_of_quantities.csv")}
            )

            self.assertEqual(out["edited_grid_exact_output_verified"], 1)
            self.assertEqual(out["edited_grid_pme_poles"], 1)
            self.assertEqual(out["edited_grid_per_type_counts"]["term_pme"], 1)

    def test_pole_review_map_html_includes_legend_and_sync_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "02_final_layers"
            maps_dir = root / "03_maps"
            final_dir.mkdir()
            maps_dir.mkdir()

            poles = gpd.GeoDataFrame(
                {
                    "pole_id": ["P1", "P2"],
                    "pole_role": ["TRUNK", "TRUNK"],
                    "current_type": ["term", "four"],
                    "is_pme": [0, 1],
                    "needs_review": [1, 0],
                    "support_required": ["Y", ""],
                    "drilling_required": ["", "N"],
                    "qa_flag": ["MANUAL_REVIEW_REQUIRED", ""],
                    "x": [0.0, 10.0],
                    "y": [0.0, 0.0],
                }
            )

            net = gpd.GeoDataFrame(
                {
                    "ln_id": ["L1", "L2"],
                    "ln_kind": ["TRUNK", "FEEDER"],
                    "is_trunk": [1, 0],
                },
                geometry=[LineString([(0, 0), (10, 0)]), LineString([(10, 0), (20, 0)])],
                crs="EPSG:32735",
            )
            pole_gdf = gpd.GeoDataFrame(
                poles,
                geometry=gpd.points_from_xy(poles["x"], poles["y"]),
                crs="EPSG:32735",
            )
            net.to_file(final_dir / "net_lns.shp")
            pole_gdf.to_file(final_dir / "poles_all.shp")

            ctx = {
                "final_dir": str(final_dir),
                "maps_dir": str(maps_dir),
                "run_dir": str(root),
                "crs_epsg": 32735,
                "parameters": {"crs_epsg": 32735},
            }

            html_path = s13._write_pole_review_map_html(  # noqa: SLF001
                ctx,
                poles.to_dict(orient="records"),
                request_id="TEST_REVIEW",
                type_labels={"term": "Terminal", "four": "4 way"},
                type_colors={"term": "#f28b82", "four": "#76d7c4"},
            )

            html = Path(html_path).read_text(encoding="utf-8")
            self.assertTrue(Path(html_path).exists())
            self.assertIn("Pole review key", html)
            self.assertIn("PME border", html)
            self.assertIn("svgMap", html)
            self.assertIn("net-line", html)
            self.assertIn("window.setSelectedPole", html)
            self.assertIn("window.clearSelectedPole", html)
            self.assertIn("window.setFilteredPoles", html)
            self.assertIn("window.clearFilteredPoles", html)
            self.assertIn("POLE_SELECT|", html)
            self.assertIn("poleBridge.poleClicked", html)
            self.assertIn("qrc:///qtwebchannel/qwebchannel.js", html)
            self.assertNotIn("leaflet.js", html)
            self.assertIn("const offsetTop =", html)
            self.assertNotIn("const top =", html)
            self.assertIn("zoom-controls", html)
            self.assertIn("zoomInBtn", html)
            self.assertIn("svg.addEventListener('wheel'", html)

            source = Path(s13.__file__).read_text(encoding="utf-8")
            self.assertIn("Apply table filters to map", source)
            self.assertIn("Scroll horizontally to the Reclassify To ▼ column", source)
            self.assertIn("QScrollBar:horizontal", source)
            self.assertIn("_on_web_title_changed", source)
