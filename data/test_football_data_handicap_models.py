from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from football_data_handicap_models import (
    action_metrics,
    poisson_state_probabilities,
    probability_metrics,
)
from football_data_training_store import STATE_INDEX


class FootballDataHandicapModelTests(unittest.TestCase):
    def test_poisson_state_probabilities_are_normalized(self) -> None:
        probabilities = poisson_state_probabilities(
            [1.6, 1.1],
            [1.0, 1.4],
            [-0.75, 0.25],
        )
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2), atol=1e-12)
        self.assertTrue((probabilities > 0.0).all())

    def test_probability_metrics_reward_the_correct_state(self) -> None:
        labels = np.array([STATE_INDEX["full_win"], STATE_INDEX["full_loss"]])
        strong = np.array([[0.9, 0.025, 0.025, 0.025, 0.025], [0.025, 0.025, 0.025, 0.025, 0.9]])
        weak = np.full((2, 5), 0.2)
        self.assertLess(
            probability_metrics(labels, strong)["five_state_log_loss"],
            probability_metrics(labels, weak)["five_state_log_loss"],
        )

    def test_push_counts_as_an_action_but_not_a_hit(self) -> None:
        frame = pd.DataFrame(
            {
                "home_label": [STATE_INDEX["push"]],
                "handicap_home_odds": [1.95],
                "handicap_away_odds": [1.95],
            }
        )
        probabilities = np.array([[0.8, 0.05, 0.05, 0.05, 0.05]])
        metrics = action_metrics(frame, probabilities, threshold=-1.0)
        self.assertEqual(metrics["actions"], 1)
        self.assertEqual(metrics["hit_rate"], 0.0)
        self.assertEqual(metrics["roi"], 0.0)


if __name__ == "__main__":
    unittest.main()
