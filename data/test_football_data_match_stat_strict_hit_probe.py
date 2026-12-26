from __future__ import annotations

import unittest

import pandas as pd

from football_data_match_stat_strict_hit_probe import selected_feature_columns


class FootballDataMatchStatStrictHitProbeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "match_id": ["m1", "m2"],
                "phase": ["early", "early"],
                "division": ["E0", "E0"],
                "league": ["Premier League", "Premier League"],
                "season": ["2122", "2122"],
                "match_date": ["2021-08-01", "2021-08-02"],
                "kickoff_at_local": ["", ""],
                "home_team": ["A", "B"],
                "away_team": ["C", "D"],
                "home_goals": [1, 2],
                "away_goals": [0, 1],
                "goal_difference": [1, 1],
                "home_settlement_state": ["full_win", "full_win"],
                "away_settlement_state": ["full_loss", "full_loss"],
                "home_label": [4, 4],
                "handicap_home_odds": [1.95, 1.96],
                "handicap_away_odds": [1.95, 1.94],
                "market_complete": [1, 1],
                "is_core": [1, 1],
                "handicap_line": [-0.5, -0.75],
                "wdl_home_probability": [0.55, 0.60],
                "home_elo": [1510.0, 1520.0],
                "stat_home_shots_for_5": [11.0, 12.0],
                "stat_shots_for_5_difference": [1.0, 2.0],
            }
        )

    def test_market_variant_adds_stats_but_not_team_context(self) -> None:
        columns = selected_feature_columns(self.frame, "market_plus_match_stats")

        self.assertIn("handicap_line", columns)
        self.assertIn("stat_home_shots_for_5", columns)
        self.assertNotIn("home_elo", columns)
        self.assertNotIn("home_goals", columns)

    def test_full_variant_keeps_base_context_and_excludes_labels(self) -> None:
        columns = selected_feature_columns(self.frame, "all_base_plus_match_stats")

        self.assertIn("home_elo", columns)
        self.assertIn("stat_shots_for_5_difference", columns)
        self.assertNotIn("home_label", columns)
        self.assertNotIn("goal_difference", columns)


if __name__ == "__main__":
    unittest.main()
