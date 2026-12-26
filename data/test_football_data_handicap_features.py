from __future__ import annotations

import unittest

import pandas as pd

from football_data_handicap_features import (
    add_market_features,
    build_rolling_match_features,
    feature_columns,
)


class FootballDataHandicapFeatureTests(unittest.TestCase):
    def test_same_day_results_are_not_visible_until_the_next_day(self) -> None:
        matches = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-01",
                    "home_team": "A",
                    "away_team": "B",
                    "home_goals": 3,
                    "away_goals": 0,
                },
                {
                    "match_id": "m2",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-01",
                    "home_team": "A",
                    "away_team": "C",
                    "home_goals": 0,
                    "away_goals": 1,
                },
                {
                    "match_id": "m3",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-02",
                    "home_team": "A",
                    "away_team": "D",
                    "home_goals": 1,
                    "away_goals": 1,
                },
            ]
        )

        features = build_rolling_match_features(matches).set_index("match_id")

        self.assertEqual(features.loc["m2", "home_history_games"], 0.0)
        self.assertEqual(features.loc["m2", "home_elo"], 1500.0)
        self.assertEqual(features.loc["m3", "home_history_games"], 2.0)
        self.assertEqual(features.loc["m3", "home_points_5"], 1.5)
        self.assertEqual(features.loc["m3", "home_rest_days"], 1.0)

    def test_market_probabilities_are_devigged_and_early_movements_are_zero(self) -> None:
        frame = add_market_features(
            pd.DataFrame(
                [
                    {
                        "phase": "early",
                        "division": "E0",
                        "season": "2324",
                        "match_date": "2023-08-12",
                        "handicap_line": -0.5,
                        "handicap_home_odds": 1.91,
                        "handicap_away_odds": 1.99,
                        "wdl_home_odds": 2.10,
                        "wdl_draw_odds": 3.40,
                        "wdl_away_odds": 3.60,
                        "totals_line": 2.5,
                        "totals_over_odds": 1.88,
                        "totals_under_odds": 2.02,
                        "early_handicap_line": -0.5,
                        "early_handicap_home_odds": 1.91,
                        "early_handicap_away_odds": 1.99,
                        "early_wdl_home_odds": 2.10,
                        "early_wdl_draw_odds": 3.40,
                        "early_wdl_away_odds": 3.60,
                        "early_totals_line": 2.5,
                        "early_totals_over_odds": 1.88,
                        "early_totals_under_odds": 2.02,
                    }
                ]
            )
        ).iloc[0]

        self.assertAlmostEqual(
            frame["handicap_home_probability"] + frame["handicap_away_probability"],
            1.0,
        )
        self.assertAlmostEqual(
            frame["wdl_home_probability"]
            + frame["wdl_draw_probability"]
            + frame["wdl_away_probability"],
            1.0,
        )
        self.assertAlmostEqual(
            frame["totals_over_probability"] + frame["totals_under_probability"],
            1.0,
        )
        self.assertAlmostEqual(
            frame["early_handicap_home_probability"]
            + frame["early_handicap_away_probability"],
            1.0,
        )
        self.assertAlmostEqual(
            frame["early_wdl_home_probability"]
            + frame["early_wdl_draw_probability"]
            + frame["early_wdl_away_probability"],
            1.0,
        )
        self.assertAlmostEqual(
            frame["early_totals_over_probability"]
            + frame["early_totals_under_probability"],
            1.0,
        )
        movement_columns = [column for column in frame.index if column.endswith("_movement")]
        self.assertTrue(movement_columns)
        self.assertTrue(all(frame[column] == 0.0 for column in movement_columns))

    def test_outcomes_are_not_model_features(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "phase": "early",
                    "division": "E0",
                    "league": "ENG-Premier League",
                    "season": "2324",
                    "match_date": "2023-08-12",
                    "kickoff_at_local": "2023-08-12 15:00:00",
                    "home_team": "A",
                    "away_team": "B",
                    "home_goals": 2,
                    "away_goals": 0,
                    "goal_difference": 2,
                    "home_settlement_state": "full_win",
                    "away_settlement_state": "full_loss",
                    "home_label": 4,
                    "handicap_home_odds": 1.95,
                    "handicap_away_odds": 1.95,
                    "market_complete": 1,
                    "handicap_line": -0.5,
                    "home_elo": 1500.0,
                }
            ]
        )

        columns = feature_columns(frame)

        self.assertNotIn("home_goals", columns)
        self.assertNotIn("away_goals", columns)
        self.assertNotIn("goal_difference", columns)
        self.assertNotIn("home_label", columns)
        self.assertIn("handicap_line", columns)
        self.assertIn("home_elo", columns)


if __name__ == "__main__":
    unittest.main()
