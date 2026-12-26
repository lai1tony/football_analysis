import unittest

from strategy_validation import issue_bootstrap_lower_bound, promotion_flags


class StrategyValidationTests(unittest.TestCase):
    def test_issue_bootstrap_is_deterministic(self) -> None:
        values = {str(index): 0.01 for index in range(12)}
        self.assertAlmostEqual(issue_bootstrap_lower_bound(values), 0.01)

    def test_promotion_requires_every_gate(self) -> None:
        baseline = {"hit_rate": 0.60, "brier_score": 0.60, "log_loss": 1.0, "max_drawdown": 0.2}
        candidate = {
            "data_eligibility_rate": 0.96,
            "action_share": 0.71,
            "rolling_10_min_action_share": 0.70,
            "hit_rate": 0.595,
            "brier_score": 0.59,
            "log_loss": 0.99,
            "roi_on_stake": 0.02,
            "issue_returns": {str(index): 0.01 for index in range(12)},
        }
        flags = promotion_flags(candidate, baseline)
        self.assertTrue(flags["promotion_met"])
        candidate["rolling_10_min_action_share"] = 0.69
        self.assertFalse(promotion_flags(candidate, baseline)["promotion_met"])


if __name__ == "__main__":
    unittest.main()
