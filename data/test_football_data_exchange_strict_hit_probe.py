from __future__ import annotations

import unittest

import pandas as pd

from football_data_exchange_strict_hit_probe import (
    chronological_date_split,
    selected_feature_columns,
)


class FootballDataExchangeStrictHitProbeTests(unittest.TestCase):
    def test_feature_variants_add_only_the_requested_market_family(self) -> None:
        frame = pd.DataFrame(
            {
                "handicap_line": [-0.5, -0.75],
                "wdl_home_probability": [0.55, 0.60],
                "home_elo": [1510.0, 1520.0],
                "mb_wdl_home_probability_mean": [0.54, 0.59],
                "bfe_home_probability": [0.56, 0.61],
                "home_label": [4, 0],
            }
        )

        base = selected_feature_columns(frame, "base_market")
        base_exchange = selected_feature_columns(frame, "base_market_plus_exchange")
        multibook = selected_feature_columns(frame, "multibook_market")
        multibook_exchange = selected_feature_columns(frame, "multibook_plus_exchange")

        self.assertIn("handicap_line", base)
        self.assertNotIn("home_elo", base)
        self.assertNotIn("mb_wdl_home_probability_mean", base)
        self.assertNotIn("bfe_home_probability", base)
        self.assertIn("bfe_home_probability", base_exchange)
        self.assertIn("mb_wdl_home_probability_mean", multibook)
        self.assertNotIn("bfe_home_probability", multibook)
        self.assertIn("mb_wdl_home_probability_mean", multibook_exchange)
        self.assertIn("bfe_home_probability", multibook_exchange)
        self.assertNotIn("home_label", multibook_exchange)

    def test_chronological_split_keeps_whole_dates_together(self) -> None:
        rows = []
        for day in range(1, 11):
            for suffix in ("a", "b"):
                rows.append(
                    {
                        "match_id": f"m{day}{suffix}",
                        "match_date": f"2025-01-{day:02d}",
                        "bfe_available": 1.0,
                    }
                )
        splits = chronological_date_split(pd.DataFrame(rows))

        date_sets = {
            name: set(segment["match_date"])
            for name, segment in splits.items()
        }
        self.assertFalse(date_sets["train"] & date_sets["calibration"])
        self.assertFalse(date_sets["train"] & date_sets["internal_check"])
        self.assertFalse(date_sets["calibration"] & date_sets["internal_check"])
        self.assertLess(
            splits["train"]["match_date"].max(),
            splits["calibration"]["match_date"].min(),
        )
        self.assertLess(
            splits["calibration"]["match_date"].max(),
            splits["internal_check"]["match_date"].min(),
        )
        self.assertEqual(sum(len(segment) for segment in splits.values()), len(rows))


if __name__ == "__main__":
    unittest.main()
