from __future__ import annotations

import unittest

from rebuild_historical_espn_player_stats import STAT_NAMES, parse_player_stats


class HistoricalEspnPlayerStatsTests(unittest.TestCase):
    def test_parse_player_stats_keeps_only_whitelisted_player_fields(self) -> None:
        payload = {
            "winner": True,
            "odds": [{"details": "forbidden"}],
            "rosters": [
                {
                    "homeAway": side,
                    "roster": [
                        {
                            "starter": True,
                            "athlete": {"id": f"{side}-1", "displayName": "Name"},
                            "position": {"abbreviation": "M"},
                            "stats": [
                                {"name": "totalGoals", "value": 2},
                                {"name": "unknownMetric", "value": 99},
                            ],
                        }
                    ],
                }
                for side in ("home", "away")
            ],
        }
        parsed = parse_player_stats(payload)
        self.assertIsNotNone(parsed)
        player = parsed["home"][0]
        self.assertEqual(set(player), {"athlete_id", "starter", "position", "stats"})
        self.assertEqual(set(player["stats"]), set(STAT_NAMES))
        self.assertEqual(player["stats"]["totalGoals"], 2.0)
        self.assertNotIn("unknownMetric", player["stats"])


if __name__ == "__main__":
    unittest.main()
