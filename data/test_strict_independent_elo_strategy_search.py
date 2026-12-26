from __future__ import annotations

import unittest

from strict_independent_elo_strategy_search import build_elo_vector, feature_audit


class StrictIndependentEloSearchTests(unittest.TestCase):
    def test_vector_uses_only_rating_payload(self) -> None:
        entry = {
            "home": {"rating": 1700, "rank": 10, "level": 1, "source_kind": "clubelo", "country": "ENG"},
            "away": {"rating": 1500, "rank": 30, "level": 1, "source_kind": "clubelo", "country": "ENG"},
            "actual_score": "9:0",
            "hit": True,
        }
        self.assertEqual(build_elo_vector(entry), build_elo_vector({"home": entry["home"], "away": entry["away"]}))

    def test_audit_rejects_source_date_at_rating_date(self) -> None:
        rows = [
            {
                "match_id": "1",
                "issue": "A",
                "elo_feature_meta": {
                    "decision_cutoff": "2025-01-03 10:00:00",
                    "rating_date": "2025-01-02",
                    "home_available": True,
                    "away_available": True,
                    "home_source_kind": "national_elo",
                    "away_source_kind": "national_elo",
                    "home_source_available_from": "2025-01-02",
                    "away_source_available_from": "2025-01-01",
                },
            }
        ]
        self.assertEqual(feature_audit(rows)["source_date_violations"], ["1"])


if __name__ == "__main__":
    unittest.main()
