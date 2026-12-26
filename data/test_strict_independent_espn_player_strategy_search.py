from __future__ import annotations

import unittest

from strict_independent_espn_player_strategy_search import replay_player_models


def lineup(prefix: str) -> dict[str, object]:
    return {
        "formation": "4-3-3",
        "starters": [
            {"athlete_id": f"{prefix}{index}", "position": "M"} for index in range(11)
        ],
    }


class StrictIndependentEspnPlayerTests(unittest.TestCase):
    def test_current_issue_player_history_updates_only_after_batch(self) -> None:
        base = {
            "match_no": 1,
            "league": "L",
            "home_team": "A",
            "away_team": "B",
            "decision_cutoff": "2025-01-01 00:00:00",
            "bookmaker_id": "2",
            "line": 0.0,
            "home_odds": 0.95,
            "away_odds": 0.95,
            "market_home": 0.5,
            "aggregate_market_home": 0.5,
            "home_vote_share": 0.5,
            "executable": True,
        }
        rows = [
            {**base, "match_id": "1", "issue": "1", "match_no": 1},
            {**base, "match_id": "2", "issue": "1", "match_no": 2},
            {**base, "match_id": "3", "issue": "2", "match_no": 1},
        ]
        entries = {
            match_id: {
                "match_id": match_id,
                "lineup": {"home": lineup("h"), "away": lineup("a")},
            }
            for match_id in ("1", "2", "3")
        }
        calls: list[list[str]] = []

        def fetch(match_ids: list[str]) -> dict[str, tuple[int, int]]:
            calls.append(match_ids)
            return {match_id: (1, 0) for match_id in match_ids}

        cache, _ordered, _settlements, audit = replay_player_models(
            rows, entries, {}, fetch
        )
        self.assertEqual(rows[0]["player_feature_meta"]["home_prior_start_mean"], 0.0)
        self.assertEqual(rows[1]["player_feature_meta"]["home_prior_start_mean"], 0.0)
        self.assertEqual(rows[2]["player_feature_meta"]["home_prior_start_mean"], 2.0)
        self.assertEqual(calls, [["1", "2"], ["3"]])
        self.assertTrue(audit["current_issue_updates_deferred"])
        self.assertEqual(set(cache), {"1", "2", "3"})


if __name__ == "__main__":
    unittest.main()
