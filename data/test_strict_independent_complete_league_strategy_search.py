from __future__ import annotations

import unittest

from strict_independent_complete_league_strategy_search import (
    build_history_vector,
    build_team_histories,
    records_before_cutoff,
)


class StrictCompleteLeagueSearchTests(unittest.TestCase):
    def test_team_history_orients_away_statistics(self) -> None:
        histories = build_team_histories(
            [
                {
                    "home_team": "A",
                    "away_team": "B",
                    "match_time_utc": "2025-01-01 15:00:00",
                    "available_from": "2025-01-02 02:00:00",
                    "fthg": 2,
                    "ftag": 1,
                    "hs": 10,
                    "as": 7,
                    "hst": 5,
                    "ast": 3,
                    "hc": 6,
                    "ac": 2,
                }
            ]
        )
        self.assertEqual(histories["B"][0]["goals_for"], 1)
        self.assertEqual(histories["B"][0]["shots_for"], 7)
        self.assertEqual(histories["B"][0]["shots_against"], 10)

    def test_cutoff_is_strict(self) -> None:
        histories = {
            "A": [
                {"available_from": "2025-01-01 01:00:00"},
                {"available_from": "2025-01-02 01:00:00"},
            ]
        }
        selected = records_before_cutoff(histories, "A", "2025-01-02 01:00:00")
        self.assertEqual(len(selected), 1)

    def test_vector_audit_reports_latest_source_row(self) -> None:
        row = {"available_from": "2025-01-01 01:00:00"}
        vector, audit = build_history_vector([row], [row], "2025-01-05 01:00:00")
        self.assertTrue(vector[2])
        self.assertEqual(audit["max_used_available_from"], "2025-01-01 01:00:00")


if __name__ == "__main__":
    unittest.main()
