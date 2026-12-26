from __future__ import annotations

import unittest

import pandas as pd

from football_data_handicap_feasibility_audit import prefix_frontier


class FootballDataHandicapFeasibilityAuditTests(unittest.TestCase):
    def test_frontier_finds_best_prefix_subject_to_coverage(self) -> None:
        predictions = pd.DataFrame(
            {
                "best_ev": [0.4, 0.3, 0.2, 0.1],
                "hit": [True, False, True, False],
                "profit": [1.0, -1.0, 1.0, -1.0],
            }
        )

        report = prefix_frontier(predictions)

        self.assertEqual(report["minimum_actions_at_65pct"], 3)
        self.assertEqual(report["best_hit_rate_with_coverage_at_least_65pct"]["actions"], 3)
        self.assertAlmostEqual(
            report["best_hit_rate_with_coverage_at_least_65pct"]["hit_rate"],
            2.0 / 3.0,
        )
        self.assertFalse(report["any_threshold_meets_hit_and_roi_at_65pct_coverage"])


if __name__ == "__main__":
    unittest.main()
