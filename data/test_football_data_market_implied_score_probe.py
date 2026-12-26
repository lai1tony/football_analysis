from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from football_data_market_implied_score_probe import (
    LAMBDA_GRID,
    action_metrics,
    infer_total_lambdas,
    total_over_effective_probability_curve,
)
from football_data_training_store import STATE_INDEX


class FootballDataMarketImpliedScoreProbeTests(unittest.TestCase):
    def test_total_over_probability_is_monotonic_in_goal_expectation(self) -> None:
        curve = total_over_effective_probability_curve(2.25)
        self.assertTrue(np.all(np.diff(curve) >= -1e-12))
        self.assertLess(curve[0], curve[-1])

    def test_total_lambda_inversion_recovers_grid_probability(self) -> None:
        curve = total_over_effective_probability_curve(2.5)
        index = 240
        inferred = infer_total_lambdas([2.5], [curve[index]])
        self.assertAlmostEqual(float(inferred[0]), float(LAMBDA_GRID[index]), places=6)

    def test_push_is_an_action_but_not_a_strict_hit(self) -> None:
        frame = pd.DataFrame(
            {
                "home_label": [STATE_INDEX["push"]],
                "handicap_home_odds": [1.95],
                "handicap_away_odds": [1.95],
            }
        )
        metrics = action_metrics(
            frame,
            np.array([0]),
            np.array([0.75]),
            0.50,
            np.array([True]),
        )
        self.assertEqual(metrics["actions"], 1)
        self.assertEqual(metrics["hits"], 0)
        self.assertEqual(metrics["hit_rate"], 0.0)
        self.assertEqual(metrics["roi"], 0.0)


if __name__ == "__main__":
    unittest.main()
