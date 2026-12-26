from __future__ import annotations

import unittest

import settle_unseen_holdout_decisions as settle


def decision(match_id: str, line: float, side: str = "home") -> dict:
    return {
        "issue": "26094",
        "match_id": match_id,
        "side": side,
        "target_handicap_line": line,
        "target_home_odds": 0.9,
        "target_away_odds": 0.9,
    }


class SettleUnseenHoldoutDecisionsTests(unittest.TestCase):
    def test_half_win_is_hit_and_push_is_not_hit(self) -> None:
        result = settle.settle_decisions(
            [decision("M1", -0.75), decision("M2", -1.0)],
            {"M1": "1-0", "M2": "1-0"},
        )
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["state_counts"], {"half_win": 1, "push": 1})
        self.assertEqual(result["hit_rate"], 0.5)

    def test_coverage_uses_full_universe_and_pending_prevents_pass(self) -> None:
        decisions = [decision(f"M{index}", -0.5) for index in range(7)] + [
            decision(f"W{index}", 0.0, side="") for index in range(3)
        ]
        scores = {f"M{index}": "1-0" for index in range(6)}
        result = settle.settle_decisions(decisions, scores)
        self.assertEqual(result["coverage"], 0.7)
        self.assertEqual(result["hit_rate"], 1.0)
        self.assertEqual(result["pending_action_count"], 1)
        self.assertEqual(result["max_possible_hit_rate"], 1.0)
        self.assertTrue(result["can_still_reach_70pct_hit_rate"])
        self.assertFalse(result["passes_65_70_goal"])

    def test_pending_losses_can_make_seventy_percent_mathematically_impossible(self) -> None:
        decisions = [decision(f"M{index}", -0.5) for index in range(10)]
        scores = {f"M{index}": "0-1" for index in range(8)}
        result = settle.settle_decisions(decisions, scores)
        self.assertEqual(result["pending_action_count"], 2)
        self.assertEqual(result["max_possible_hit_rate"], 0.2)
        self.assertFalse(result["can_still_reach_70pct_hit_rate"])


if __name__ == "__main__":
    unittest.main()
