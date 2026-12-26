from __future__ import annotations

import unittest

from strict_independent_understat_strategy_search import (
    build_understat_vector,
    records_before_cutoff,
)


class StrictUnderstatSearchTests(unittest.TestCase):
    def test_history_is_strictly_before_frozen_cutoff(self) -> None:
        key = ("2025", "EPL", "83")
        histories = {
            key: [
                {"available_from": "2025-10-01 02:00:00", "match_time_utc": "a"},
                {"available_from": "2025-10-10 02:00:00", "match_time_utc": "b"},
                {"available_from": "2025-10-10 03:00:00", "match_time_utc": "c"},
            ]
        }
        mapping = [{"season": "2025", "league": "EPL", "team_id": "83"}]
        selected = records_before_cutoff(histories, mapping, "2025-10-10 02:00:00")
        self.assertEqual([row["match_time_utc"] for row in selected], ["a"])

    def test_vector_audit_reports_latest_used_record(self) -> None:
        row = {
            "available_from": "2025-10-01 02:00:00",
            "xg": 1.5,
            "xga": 0.8,
            "npxg": 1.4,
            "npxga": 0.8,
            "xpts": 2.1,
            "goals_for": 2,
            "goals_against": 1,
            "deep": 8,
            "deep_allowed": 4,
            "ppda_att": 100,
            "ppda_def": 10,
            "ppda_allowed_att": 140,
            "ppda_allowed_def": 10,
        }
        vector, audit = build_understat_vector([row], [row], "2025-10-10 02:00:00")
        self.assertTrue(vector[2])
        self.assertEqual(audit["home_history_count"], 1)
        self.assertEqual(audit["max_used_available_from"], "2025-10-01 02:00:00")


if __name__ == "__main__":
    unittest.main()
