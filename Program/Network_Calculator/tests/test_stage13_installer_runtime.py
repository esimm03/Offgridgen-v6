import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import stage13_main_controller as s13


class Stage13InstallerRuntimeTests(unittest.TestCase):
    def test_app_version_matches_pyproject_version(self):
        pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
        content = pyproject_path.read_text(encoding="utf-8")
        match = re.search(r'version\s*=\s*"([^"]+)"', content)
        self.assertIsNotNone(match)
        self.assertEqual(s13.APP_VERSION, match.group(1))

    def test_credits_message_matches_expected_text(self):
        expected = (
            "This program was desined and written by Ethan Simmonds "
            "(https://www.linkedin.com/in/ethan-simmonds/), and Chris Rollins, PE "
            "(https://www.linkedin.com/in/chrisrollins/) for Ignite Energy Access"
        )
        self.assertEqual(s13.CREDITS_MESSAGE, expected)

    def test_frozen_runtime_uses_local_appdata_and_seeds_defaults(self):
        with tempfile.TemporaryDirectory() as local_appdata, tempfile.TemporaryDirectory() as bundle_dir:
            bundle = Path(bundle_dir)
            (bundle / "parameters.txt").write_text("alpha=1\n", encoding="utf-8")
            (bundle / "customer_value_profiles.json").write_text("{}", encoding="utf-8")

            with (
                mock.patch.object(s13, "_IS_FROZEN", True),
                mock.patch.object(s13, "_BUNDLE_DIR", str(bundle)),
                mock.patch.dict(os.environ, {"LOCALAPPDATA": local_appdata}, clear=False),
            ):
                ctx = s13._ensure_program_root_context()  # noqa: SLF001

            expected_root = Path(local_appdata) / s13.APP_NAME
            self.assertEqual(Path(ctx["program_root"]), expected_root)
            self.assertEqual(Path(ctx["projects_dir"]), expected_root / "projects")
            self.assertTrue((expected_root / "inbox_inputs").exists())
            self.assertEqual((expected_root / "parameters.txt").read_text(encoding="utf-8"), "alpha=1\n")
            self.assertEqual((expected_root / "customer_value_profiles.json").read_text(encoding="utf-8"), "{}")

    def test_runtime_defaults_do_not_overwrite_existing_user_files(self):
        with tempfile.TemporaryDirectory() as program_root, tempfile.TemporaryDirectory() as bundle_dir:
            root = Path(program_root)
            bundle = Path(bundle_dir)
            (bundle / "parameters.txt").write_text("default=true\n", encoding="utf-8")
            (bundle / "customer_value_profiles.json").write_text("{\"default\":true}", encoding="utf-8")
            (root / "parameters.txt").write_text("user=true\n", encoding="utf-8")
            (root / "customer_value_profiles.json").write_text("{\"user\":true}", encoding="utf-8")

            with mock.patch.object(s13, "_BUNDLE_DIR", str(bundle)):
                s13._ensure_runtime_defaults(str(root))  # noqa: SLF001

            self.assertEqual((root / "parameters.txt").read_text(encoding="utf-8"), "user=true\n")
            self.assertEqual((root / "customer_value_profiles.json").read_text(encoding="utf-8"), "{\"user\":true}")
