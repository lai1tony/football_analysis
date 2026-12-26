from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from football_data_strict_hit_market_probe import (
    action_metrics,
    choose_threshold,
    market_only_columns,
    strict_target_labels,
)
from football_data_training_store import STATE_INDEX


class FootballDataStrictHitMarketProbeTests(unittest.TestCase):
    def test_strict_target_collapses_five_states_without_counting_push(self) -> None:
        frame = pd.DataFrame(
            {
                "home_label": [
                    STATE_INDEX["full_win"],
                    STATE_INDEX["half_win"],
                    STATE_INDEX["push"],
                    STATE_INDEX["half_loss"],
                    STATE_INDEX["full_loss"],
                ]
            }
        )
        np.testing.assert_array_equal(strict_target_labels(frame), [0, 0, 2, 1, 1])

    def test_push_action_is_not_a_hit(self) -> None:
        labels = np.array([2])
        probabilities = np.array([[0.60, 0.30, 0.10]])
        metrics = action_metrics(labels, probabilities, 0.50, "strict_probability")
        self.assertEqual(metrics["actions"], 1)
        self.assertEqual(metrics["hits"], 0)
        self.assertEqual(metrics["hit_rate"], 0.0)

    def test_threshold_selection_preserves_minimum_coverage(self) -> None:
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array(
            [
                [0.80, 0.10, 0.10],
                [0.70, 0.20, 0.10],
                [0.20, 0.70, 0.10],
                [0.45, 0.40, 0.15],
            ]
        )
        selected = choose_threshold(labels, probabilities, "strict_probability")
        self.assertGreaterEqual(selected["coverage"], 0.65)
        self.assertEqual(selected["hit_rate"], 1.0)

    def test_market_only_columns_exclude_score_and_team_form(self) -> None:
        frame = pd.DataFrame(
            {
                "handicap_line": [0.0, 0.25],
                "wdl_home_probability": [0.5, 0.6],
                "mb_handicap_home_probability_mean": [0.5, 0.55],
                "bk_handicap_p_home_probability": [0.51, 0.56],
                "home_goals": [1, 2],
                "home_elo": [1500.0, 1510.0],
            }
        )
        columns = market_only_columns(frame)
        self.assertIn("handicap_line", columns)
        self.assertIn("mb_handicap_home_probability_mean", columns)
        self.assertIn("bk_handicap_p_home_probability", columns)
        self.assertNotIn("home_goals", columns)
        self.assertNotIn("home_elo", columns)


if __name__ == "__main__":
    unittest.main()
