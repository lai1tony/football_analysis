import unittest
from collections import defaultdict

import handicap_exact_block_walk_strategy as handicap_strategy
import prediction_engine as pe


class StrategyQuotaTests(unittest.TestCase):
    def test_quota_covers_cumulative_and_trailing_window(self) -> None:
        history = [(10, 7)] * 8 + [(10, 4)]
        self.assertEqual(
            pe._quota_required_for_issue(history, 10, target_share=0.70, window_size=10),
            10,
        )

    def test_quota_does_not_add_unneeded_actions(self) -> None:
        history = [(10, 8)] * 9
        self.assertEqual(
            pe._quota_required_for_issue(history, 10, target_share=0.70, window_size=10),
            0,
        )

    def test_handicap_quota_covers_trailing_window(self) -> None:
        history = [(10, 7)] * 8 + [(10, 4)]
        self.assertEqual(handicap_strategy._quota_required(history, 10), 10)

    def test_wdl_coverage_fill_requires_alignment_and_uses_fixed_stake(self) -> None:
        row = {
            "match_id": "fill-1",
            "market_home_prob": 0.50,
            "market_draw_prob": 0.30,
            "market_away_prob": 0.20,
            "market_odds_home": 2.0,
            "market_odds_draw": 3.2,
            "market_odds_away": 4.5,
            "final_home_prob": 0.49,
            "final_draw_prob": 0.30,
            "final_away_prob": 0.21,
            "calibrated_home_prob": 0.495,
            "calibrated_draw_prob": 0.30,
            "calibrated_away_prob": 0.205,
            "quality_score": 0.80,
        }
        candidate = pe._wdl_fill_candidate(row, defaultdict(lambda: [0, 0]), prior=0.56)
        self.assertEqual(candidate["outcome"], "home")
        self.assertEqual(candidate["stake_pct"], 0.25)
        self.assertTrue(candidate["coverage_fill"])


if __name__ == "__main__":
    unittest.main()
