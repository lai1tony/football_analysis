from __future__ import annotations

import unittest

import pandas as pd

from football_data_multibook_features import add_early_multibook_features, aggregate_market_quotes


class FootballDataMultibookFeatureTests(unittest.TestCase):
    def test_aggregates_devigged_bookmaker_consensus(self) -> None:
        quotes = pd.DataFrame(
            [
                {"match_id": "m1", "phase": "early", "market_type": "wdl", "bookmaker": "A", "home_odds": 2.0, "draw_odds": 4.0, "away_odds": 4.0},
                {"match_id": "m1", "phase": "early", "market_type": "wdl", "bookmaker": "B", "home_odds": 2.2, "draw_odds": 3.8, "away_odds": 3.7},
            ]
        )

        result = aggregate_market_quotes(quotes).iloc[0]

        self.assertEqual(result["mb_wdl_bookmaker_count"], 2)
        self.assertAlmostEqual(result["mb_wdl_home_probability_mean"], (0.5 + (1 / 2.2) / (1 / 2.2 + 1 / 3.8 + 1 / 3.7)) / 2)

    def test_early_rows_have_zero_movements(self) -> None:
        features = pd.DataFrame([{"match_id": "m1", "phase": "early"}, {"match_id": "m1", "phase": "close"}])
        aggregates = pd.DataFrame(
            [
                {"match_id": "m1", "phase": "early", "mb_wdl_home_probability_mean": 0.4, "mb_wdl_bookmaker_count": 2},
                {"match_id": "m1", "phase": "close", "mb_wdl_home_probability_mean": 0.5, "mb_wdl_bookmaker_count": 3},
            ]
        )

        result = add_early_multibook_features(features, aggregates).set_index("phase")

        self.assertEqual(result.loc["early", "mb_wdl_home_probability_mean_movement"], 0.0)
        self.assertAlmostEqual(result.loc["close", "mb_wdl_home_probability_mean_movement"], 0.1)


if __name__ == "__main__":
    unittest.main()
