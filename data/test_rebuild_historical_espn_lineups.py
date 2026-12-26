from __future__ import annotations

import unittest

from rebuild_historical_espn_lineups import enrich_lineups, parse_events, parse_lineup, team_key


class HistoricalEspnLineupTests(unittest.TestCase):
    def test_team_key_keeps_inter_turku_distinct_from_inter(self) -> None:
        self.assertNotEqual(team_key("Inter Turku"), team_key("Inter Milan"))

    def test_parse_events_does_not_read_scores(self) -> None:
        payload = {
            "events": [{
                "id": "1", "date": "2025-01-01T12:00Z",
                "competitions": [{"competitors": [
                    {"homeAway": "home", "score": "9", "team": {"id": "h", "displayName": "Home", "abbreviation": "H"}},
                    {"homeAway": "away", "score": "0", "team": {"id": "a", "displayName": "Away", "abbreviation": "A"}},
                ]}],
            }]
        }
        event = parse_events(payload)[0]
        self.assertNotIn("score", event)
        self.assertEqual(event["home"]["name"], "Home")

    def test_parse_lineup_whitelists_only_starters(self) -> None:
        def player(i: int, starter: bool) -> dict[str, object]:
            return {"starter": starter, "athlete": {"id": str(i), "displayName": f"P{i}"}, "position": {"abbreviation": "M"}}
        payload = {"rosters": [
            {"homeAway": "home", "formation": "4-3-3", "roster": [player(i, i < 11) for i in range(12)]},
            {"homeAway": "away", "formation": "4-4-2", "roster": [player(i + 20, i < 11) for i in range(12)]},
        ]}
        lineup = parse_lineup(payload)
        self.assertEqual(len(lineup["home"]["starters"]), 11)
        self.assertNotIn("stats", lineup["home"]["starters"][0])

    def test_retry_reuses_existing_lineup_without_clearing_event(self) -> None:
        lineup = {"home": {"starters": []}, "away": {"starters": []}}
        entries, errors = enrich_lineups(
            [{"match_id": "1", "event_id": "10"}],
            [{"match_id": "1", "lineup": lineup}],
        )
        self.assertEqual(errors, [])
        self.assertEqual(entries[0]["event_id"], "10")
        self.assertEqual(entries[0]["lineup"], lineup)


if __name__ == "__main__":
    unittest.main()
