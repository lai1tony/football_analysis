from __future__ import annotations

import unittest

import pandas as pd

from football_data_bookmaker_identity_features import build_identity_matrix


class FootballDataBookmakerIdentityFeatureTests(unittest.TestCase):
    def test_builds_sharp_minus_average_probability(self) -> None:
        quotes = pd.DataFrame(
            [
                {"match_id": "m1", "phase": "close", "market_type": "asian_handicap", "bookmaker": "P", "line": -0.5, "home_odds": 2.0, "away_odds": 2.0},
                {"match_id": "m1", "phase": "close", "market_type": "asian_handicap", "bookmaker": "Avg", "line": -0.25, "home_odds": 1.8, "away_odds": 2.2},
            ]
        )

        result = build_identity_matrix(quotes).iloc[0]

        self.assertAlmostEqual(result["bk_handicap_p_home_probability"], 0.5)
        self.assertAlmostEqual(
            result["bk_handicap_p_minus_avg_home_probability"],
            0.5 - ((1 / 1.8) / (1 / 1.8 + 1 / 2.2)),
        )
        self.assertEqual(result["bk_handicap_p_minus_avg_line"], -0.25)


if __name__ == "__main__":
    unittest.main()
