import unittest

from gridplanner_core import rules


class RulesTests(unittest.TestCase):
    def test_remote_rule_or_logic(self):
        params = {
            "remote_rule_enabled": True,
            "remote_rule_join": "OR",
            "remote_rule_dist_enabled": True,
            "remote_rule_dist_m": 1000,
            "remote_rule_poles_enabled": True,
            "remote_rule_poles_n": 3,
            "remote_exception_dw_types": ["clinic"],
        }
        remote, reasons, rule = rules.evaluate_remote_rule(
            params=params,
            distance_from_source_m=1200,
            additional_poles=1,
            dwelling_type="house",
        )
        self.assertTrue(remote)
        self.assertIn("distance>1000.0", reasons)
        self.assertEqual(rule["join"], "OR")

    def test_remote_rule_exception(self):
        params = {
            "remote_rule_enabled": True,
            "remote_exception_dw_types": ["clinic"],
        }
        remote, reasons, _ = rules.evaluate_remote_rule(
            params=params,
            distance_from_source_m=5000,
            additional_poles=10,
            dwelling_type="clinic",
        )
        self.assertFalse(remote)
        self.assertEqual(reasons, ["exception_dwelling_type"])


if __name__ == "__main__":
    unittest.main()
