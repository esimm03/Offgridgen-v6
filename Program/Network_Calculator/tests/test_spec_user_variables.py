import unittest

from gridplanner_core import spec_profile as spec


class SpecUserVariableTests(unittest.TestCase):
    def test_user_editable_list_matches_schema(self):
        schema = spec.get_parameter_schema()
        names = spec.get_user_editable_parameter_names(schema)
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(names)
        self.assertTrue(all(n in schema for n in names))

    def test_user_editable_variables_have_display_and_help(self):
        names = spec.get_user_editable_parameter_names()
        for name in names:
            self.assertTrue(spec.get_user_parameter_display_name(name).strip())
            self.assertTrue(spec.get_user_parameter_plain_help(name).strip())

    def test_hidden_variables_not_in_visible_list(self):
        visible = set(spec.get_user_visible_parameter_names())
        self.assertNotIn("run_mode", visible)
        self.assertNotIn("crs_epsg", visible)

    def test_average_pole_spacing_replaces_legacy_key_in_ui(self):
        schema = spec.get_parameter_schema()
        visible = set(spec.get_user_visible_parameter_names(schema))
        self.assertIn("average_pole_spacing_m", schema)
        self.assertIn("average_pole_spacing_m", visible)
        self.assertNotIn("pole_spac_m", schema)
        self.assertEqual(spec.PARAMETER_ALIASES["pole_spac_m"], "average_pole_spacing_m")

    def test_feeder_generation_mode_is_visible_and_defaults_to_current_method(self):
        schema = spec.get_parameter_schema()
        visible = set(spec.get_user_visible_parameter_names(schema))
        self.assertEqual(schema["feeder_generation_mode"]["default"], "RPCST_C")
        self.assertEqual(set(schema["feeder_generation_mode"]["choices"]), {"RPCST_C", "DENSITY_SPINE"})
        self.assertIn("feeder_generation_mode", visible)


if __name__ == "__main__":
    unittest.main()
