from __future__ import annotations

import unittest

from strict_independent_espn_player_form_strategy_search import replay_player_form_models


def lineup(prefix: str) -> dict[str, object]:
    return {
        "formation": "4-3-3",
        "starters": [
            {"athlete_id": f"{prefix}{index}", "position": "M"} for index in range(11)
        ],
    }


class StrictIndependentEspnPlayerFormTests(unittest.TestCase):
    def test_player_stats_update_after_issue_batch(self) -> None:
        base = {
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
        lineups = {
            match_id: {"match_id": match_id, "lineup": {"home": lineup("h"), "away": lineup("a")}}
            for match_id in ("1", "2", "3")
        }
        stat_players = {
            "home": [
                {"athlete_id": f"h{index}", "stats": {"appearances": 1, "totalGoals": 1}}
                for index in range(11)
            ],
            "away": [],
        }
        stats = {
            "1": {"player_stats": stat_players},
            "2": {"player_stats": stat_players},
            "3": {"player_stats": stat_players},
        }
        calls: list[list[str]] = []

        def fetch(match_ids: list[str]) -> dict[str, tuple[int, int]]:
            calls.append(match_ids)
            return {match_id: (1, 0) for match_id in match_ids}

        _cache, _ordered, _settlements, _audit = replay_player_form_models(
            rows, lineups, {}, stats, fetch
        )
        self.assertEqual(rows[0]["player_feature_meta"]["home_form_sample_mean"], 0.0)
        self.assertEqual(rows[1]["player_feature_meta"]["home_form_sample_mean"], 0.0)
        self.assertGreater(rows[2]["player_feature_meta"]["home_form_sample_mean"], 0.0)
        self.assertEqual(calls, [["1", "2"], ["3"]])


if __name__ == "__main__":
    unittest.main()
