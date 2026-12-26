from __future__ import annotations

import unittest

import pandas as pd

from football_data_market_structure_features import build_market_structure_features


class FootballDataMarketStructureFeatureTests(unittest.TestCase):
    def test_home_favorite_has_higher_implied_home_lambda(self) -> None:
        frame = pd.DataFrame(
            {
                "totals_line": [2.5],
                "totals_over_probability": [0.5],
                "wdl_home_probability": [0.62],
                "wdl_draw_probability": [0.23],
                "wdl_away_probability": [0.15],
                "early_totals_line": [2.5],
                "early_totals_over_probability": [0.5],
                "early_wdl_home_probability": [0.60],
                "early_wdl_draw_probability": [0.24],
                "early_wdl_away_probability": [0.16],
                "handicap_line": [-0.75],
                "early_handicap_line": [-0.5],
                "handicap_home_probability": [0.5],
                "handicap_home_odds": [1.9],
                "handicap_away_odds": [1.95],
            }
        )
        features = build_market_structure_features(frame)
        self.assertEqual(features.loc[0, "ms_valid"], 1)
        self.assertGreater(
            features.loc[0, "ms_current_lambda_home"],
            features.loc[0, "ms_current_lambda_away"],
        )
        self.assertGreater(features.loc[0, "ms_current_strict_side_margin"], 0.0)

    def test_missing_market_row_stays_invalid(self) -> None:
        frame = pd.DataFrame({column: [None] for column in (
            "totals_line",
            "totals_over_probability",
            "wdl_home_probability",
            "wdl_draw_probability",
            "wdl_away_probability",
            "early_totals_line",
            "early_totals_over_probability",
            "early_wdl_home_probability",
            "early_wdl_draw_probability",
            "early_wdl_away_probability",
            "handicap_line",
            "early_handicap_line",
            "handicap_home_probability",
            "handicap_home_odds",
            "handicap_away_odds",
        )})
        features = build_market_structure_features(frame)
        self.assertEqual(features.loc[0, "ms_valid"], 0)
        self.assertTrue(pd.isna(features.loc[0, "ms_current_lambda_home"]))


if __name__ == "__main__":
    unittest.main()
