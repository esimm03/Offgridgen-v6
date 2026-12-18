import unittest
import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
from shapely.geometry import MultiPoint, Point

import stage01_setup_and_params as s01


@contextmanager
def _test_tmpdir():
    base = os.environ.get("GRIDGEN_TEST_TMP", "").strip()
    if not base:
        with TemporaryDirectory() as tmp:
            yield tmp
        return

    root = Path(base)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"stage01_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        yield str(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Stage01ParameterTests(unittest.TestCase):
    def test_live_parameters_keys_are_all_in_schema(self):
        root = Path(__file__).resolve().parents[1]
        params_txt = root / "parameters.txt"
        raw_keys = []
        for line in params_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                raw_keys.append(line.split("=", 1)[0].strip())
        schema = s01.get_parameter_schema()
        missing = [k for k in raw_keys if s01._PARAM_ALIASES.get(k, k) not in schema]  # noqa: SLF001
        self.assertEqual(missing, [])

    def test_parse_and_validate_new_types(self):
        schema = s01.get_parameter_schema()
        self.assertEqual(
            s01._validate_value("run_mode", s01._parse_value("batch_strict", schema["run_mode"]), schema["run_mode"]),  # noqa: SLF001
            "batch_strict",
        )
        self.assertIs(
            s01._validate_value("remote_rule_enabled", s01._parse_value("true", schema["remote_rule_enabled"]), schema["remote_rule_enabled"]),  # noqa: SLF001
            True,
        )
        self.assertEqual(
            s01._validate_value("remote_exception_dw_types", s01._parse_value("clinic,school", schema["remote_exception_dw_types"]), schema["remote_exception_dw_types"]),  # noqa: SLF001
            ["clinic", "school"],
        )

    def test_enforce_parameters_keeps_user_pole_bend_value(self):
        with _test_tmpdir() as tmp:
            p = Path(tmp) / "parameters.txt"
            p.write_text("pole_bend_d=162\n", encoding="utf-8")
            ctx = {"program_root": str(Path(tmp))}
            params, _changed, _schema = s01.enforce_parameters(ctx)
            self.assertAlmostEqual(float(params["pole_bend_d"]), 162.0, places=6)

    def test_legacy_pole_spacing_migrates_to_average_spacing(self):
        with _test_tmpdir() as tmp:
            p = Path(tmp) / "parameters.txt"
            p.write_text(
                "schema_version=2\npole_spac_m=55\nfinal_max_span_m=40\n",
                encoding="utf-8",
            )
            ctx = {"program_root": str(Path(tmp))}
            params, changed, _schema = s01.enforce_parameters(ctx)
            text = p.read_text(encoding="utf-8")

            self.assertAlmostEqual(float(params["average_pole_spacing_m"]), 55.0, places=6)
            self.assertAlmostEqual(float(params["final_max_span_m"]), 0.0, places=6)
            self.assertEqual(int(params["schema_version"]), int(s01.SPEC.SCHEMA_VERSION))
            self.assertIn("average_pole_spacing_m=55.0", text)
            self.assertNotIn("pole_spac_m=", text)
            self.assertIn("final_max_span_m=0.0", text)
            self.assertIn(f"schema_version={int(s01.SPEC.SCHEMA_VERSION)}", text)
            self.assertIn("final_max_span_m", changed)

    def test_legacy_zero_target_coverage_migrates_to_real_target(self):
        with _test_tmpdir() as tmp:
            p = Path(tmp) / "parameters.txt"
            p.write_text(
                "schema_version=3\ncoverage_mode=target\nminimum_coverage_target=0\nmin_customers_per_tap=8\n",
                encoding="utf-8",
            )
            ctx = {"program_root": str(Path(tmp))}
            params, changed, _schema = s01.enforce_parameters(ctx)
            text = p.read_text(encoding="utf-8")

            self.assertAlmostEqual(float(params["minimum_coverage_target"]), 0.85, places=6)
            self.assertEqual(int(params["min_customers_per_tap"]), 2)
            self.assertEqual(int(params["schema_version"]), int(s01.SPEC.SCHEMA_VERSION))
            self.assertIn("minimum_coverage_target=0.85", text)
            self.assertIn("min_customers_per_tap=2", text)
            self.assertIn("minimum_coverage_target", changed)

    def test_customer_multipoints_convert_to_representative_points(self):
        customers = gpd.GeoDataFrame(
            {"cust_id": ["C1", "C2"]},
            geometry=[
                Point(0, 0),
                MultiPoint([(10, 10), (20, 20)]),
            ],
            crs="EPSG:32735",
        )

        out = s01._ensure_customers_points_by_centroid(customers, {}, "customers")  # noqa: SLF001

        self.assertEqual(out.geom_type.tolist(), ["Point", "Point"])
        self.assertTrue(all(geom is not None and geom.geom_type == "Point" for geom in out.geometry))
        self.assertTrue(out.geometry.iloc[1].within(customers.geometry.iloc[1]))

    def test_write_shp_sanitizes_sequence_like_attribute_values(self):
        with _test_tmpdir() as tmp:
            out_path = Path(tmp) / "sequence_attrs.shp"
            gdf = gpd.GeoDataFrame(
                {
                    "cust_id": [np.array(["C1"]), ["C2"]],
                    "meta": [np.array([1, 2]), {"a": 1}],
                },
                geometry=[Point(0, 0), Point(1, 1)],
                crs="EPSG:32735",
            )

            s01._write_shp(gdf, str(out_path))  # noqa: SLF001
            loaded = gpd.read_file(out_path)

            self.assertEqual(str(loaded.iloc[0]["cust_id"]).strip(), "C1")
            self.assertEqual(str(loaded.iloc[1]["cust_id"]).strip(), "C2")


if __name__ == "__main__":
    unittest.main()
