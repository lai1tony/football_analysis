from __future__ import annotations

import unittest

import pandas as pd

from football_data_exchange_features import (
    add_early_exchange_features,
    build_exchange_snapshot_features,
    devig_wdl_quotes,
)


def quote(
    match_id: str,
    phase: str,
    bookmaker: str,
    home: float,
    draw: float,
    away: float,
) -> dict[str, object]:
    return {
        "match_id": match_id,
        "market_type": "wdl",
        "phase": phase,
        "bookmaker": bookmaker,
        "home_odds": home,
        "draw_odds": draw,
        "away_odds": away,
    }


class FootballDataExchangeFeatureTests(unittest.TestCase):
    def test_devig_probabilities_sum_to_one(self) -> None:
        result = devig_wdl_quotes(pd.DataFrame([quote("m1", "early", "BFE", 2.0, 4.0, 4.0)]))

        self.assertAlmostEqual(float(result.iloc[0]["home_probability"]), 0.5)
        self.assertAlmostEqual(
            float(result.iloc[0][["home_probability", "draw_probability", "away_probability"]].sum()),
            1.0,
        )

    def test_consensus_excludes_exchange_and_synthetic_rows(self) -> None:
        quotes = pd.DataFrame(
            [
                quote("m1", "early", "BFE", 2.0, 4.0, 4.0),
                quote("m1", "early", "PS", 2.5, 3.0, 3.0),
                quote("m1", "early", "B365", 3.0, 3.0, 2.5),
                quote("m1", "early", "Avg", 1.2, 9.0, 9.0),
            ]
        )

        result = build_exchange_snapshot_features(quotes).iloc[0]
        devigged = devig_wdl_quotes(quotes).set_index("bookmaker")
        expected_consensus_home = float(
            devigged.loc[["PS", "B365"], "home_probability"].mean()
        )

        self.assertEqual(float(result["bfe_consensus_bookmaker_count"]), 2.0)
        self.assertAlmostEqual(
            float(result["bfe_minus_consensus_home_probability"]),
            float(devigged.loc["BFE", "home_probability"]) - expected_consensus_home,
        )
        self.assertAlmostEqual(
            float(result["bfe_minus_ps_home_probability"]),
            float(devigged.loc["BFE", "home_probability"])
            - float(devigged.loc["PS", "home_probability"]),
        )

    def test_early_row_never_receives_close_movement(self) -> None:
        quotes = pd.DataFrame(
            [
                quote("m1", "early", "BFE", 2.0, 4.0, 4.0),
                quote("m1", "early", "PS", 2.1, 3.8, 3.8),
                quote("m1", "close", "BFE", 1.5, 5.0, 5.0),
                quote("m1", "close", "PS", 1.6, 4.8, 4.8),
            ]
        )
        base = pd.DataFrame({"match_id": ["m1", "m1"], "phase": ["early", "close"]})

        result = add_early_exchange_features(base, build_exchange_snapshot_features(quotes)).set_index("phase")

        self.assertEqual(float(result.loc["early", "bfe_home_probability_movement"]), 0.0)
        self.assertAlmostEqual(
            float(result.loc["close", "bfe_home_probability_movement"]),
            float(result.loc["close", "bfe_home_probability"])
            - float(result.loc["close", "bfe_early_home_probability"]),
        )
        self.assertNotEqual(
            float(result.loc["early", "bfe_home_probability"]),
            float(result.loc["close", "bfe_home_probability"]),
        )

    def test_missing_exchange_is_explicit(self) -> None:
        quotes = pd.DataFrame([quote("m1", "early", "PS", 2.0, 3.5, 4.0)])

        result = build_exchange_snapshot_features(quotes).iloc[0]

        self.assertEqual(float(result["bfe_available"]), 0.0)
        self.assertTrue(pd.isna(result["bfe_home_probability"]))


if __name__ == "__main__":
    unittest.main()
