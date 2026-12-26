from __future__ import annotations

import unittest

import strict_independent_quote_count_challenger as challenger


def quote(bookmaker: str, home_odds: float, away_odds: float) -> dict:
    return {
        "bookmaker": bookmaker,
        "handicap_line": -0.5,
        "handicap_home_odds": home_odds,
        "handicap_away_odds": away_odds,
        "captured_at": "2026-07-27 02:00:00",
    }


class QuoteCountChallengerTests(unittest.TestCase):
    def test_primary_rule_accepts_four_quotes_and_fifty_percent_agreement(self):
        decision = challenger.select_transparent_challenger(
            [
                quote("立博", 0.84, 1.02),
                quote("Bet365", 0.86, 1.00),
                quote("澳门", 1.01, 0.85),
                quote("威廉希尔", 1.02, 0.84),
            ]
        )
        self.assertTrue(decision["action"])
        self.assertEqual(decision["side"], "home")
        self.assertEqual(decision["quote_count"], 4)
        self.assertEqual(decision["agreement"], 0.5)

    def test_missing_target_bookmaker_is_watch(self):
        decision = challenger.select_transparent_challenger(
            [
                quote("Bet365", 0.86, 1.00),
                quote("澳门", 0.88, 0.98),
                quote("威廉希尔", 0.90, 0.96),
                quote("Interwetten", 0.92, 0.94),
            ]
        )
        self.assertFalse(decision["action"])
        self.assertEqual(decision["reason_code"], "missing_bid2_quote")

    def test_duplicate_bookmaker_does_not_inflate_quote_count(self):
        decision = challenger.select_transparent_challenger(
            [
                quote("立博", 0.84, 1.02),
                quote("立博", 0.82, 1.04),
                quote("Bet365", 0.86, 1.00),
                quote("澳门", 0.88, 0.98),
                quote("威廉希尔", 0.90, 0.96),
            ]
        )
        self.assertTrue(decision["action"])
        self.assertEqual(decision["quote_count"], 4)

    def test_decision_artifact_rejects_settlement_fields(self):
        with self.assertRaises(RuntimeError):
            challenger._assert_no_settlement_fields(
                {"decisions": [{"match_id": "1", "actual_score": "2-1"}]}
            )


if __name__ == "__main__":
    unittest.main()
