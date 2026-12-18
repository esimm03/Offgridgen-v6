import unittest

import stage01_setup_and_params as s01


class Stage01ContextSyncTests(unittest.TestCase):
    def test_user_editable_parameters_are_mirrored_to_top_level_context(self):
        ctx = {
            "parameters": {
                "max_svc_m": 44.0,
                "service_pole_policy": "forbidden",
                "pf": 0.88,
                "cov_tgt_p": 95.0,
                "average_pole_spacing_m": 52.0,
            }
        }
        s01._sync_user_editable_parameters_to_context(ctx)  # noqa: SLF001
        self.assertEqual(ctx.get("max_svc_m"), 44.0)
        self.assertEqual(ctx.get("service_pole_policy"), "forbidden")
        self.assertEqual(ctx.get("pf"), 0.88)
        self.assertEqual(ctx.get("average_pole_spacing_m"), 52.0)
        self.assertEqual(ctx.get("pole_spac_m"), 52.0)
        self.assertNotIn("cov_tgt_p", {k for k in ctx.keys() if k != "parameters"})


if __name__ == "__main__":
    unittest.main()
