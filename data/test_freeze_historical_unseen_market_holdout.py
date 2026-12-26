from __future__ import annotations

import unittest
from datetime import datetime

import freeze_historical_unseen_market_holdout as freeze


class FreezeHistoricalUnseenMarketHoldoutTests(unittest.TestCase):
    def test_european_history_ignores_points_after_cutoff(self) -> None:
        payload = [
            [2.0, 3.0, 4.0, 92.0, "2026-01-01 10:00:00"],
            [1.9, 3.1, 4.2, 93.0, "2026-01-01 12:01:00"],
        ]
        rows = freeze.parse_european_history(
            payload, datetime(2026, 1, 1, 12, 0, 0)
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["home_odds"], 2.0)

    def test_asian_history_merges_static_points_before_cutoff(self) -> None:
        kickoff = datetime(2026, 1, 1, 12, 0, 0)
        history = [
            {
                "home_odds": 0.9,
                "line_text": "半球",
                "line_value": -0.5,
                "away_odds": 0.95,
                "changed_at": datetime(2026, 1, 1, 10, 0, 0),
            }
        ]
        static = {
            "initial": {
                "home_odds": 0.92,
                "line_text": "平/半",
                "line_value": -0.25,
                "away_odds": 0.93,
                "changed_at": datetime(2026, 1, 1, 9, 0, 0),
            },
            "current": {
                "home_odds": 0.88,
                "line_text": "半/一",
                "line_value": -0.75,
                "away_odds": 0.98,
                "changed_at": kickoff,
            },
        }
        rows = freeze.merge_asian_points(
            history, static, datetime(2026, 1, 1, 11, 59, 0)
        )
        self.assertEqual([row["line_value"] for row in rows], [-0.25, -0.5])

    def test_forbidden_settlement_keys_are_detected(self) -> None:
        paths = freeze.forbidden_row_paths([{"match_id": "M1", "actual_score": "1-0"}])
        self.assertEqual(paths, ["rows[0].actual_score"])

    def test_artifact_requires_label_free_unique_expected_rows(self) -> None:
        manifest = {
            "issues": ["26094"],
            "expected_match_count": 1,
            "prior_research_last_issue": "26093",
            "decision_cutoff_minutes_before_kickoff": 1,
            "existing_decision_artifact_match_overlap": 0,
        }
        row = {
            "match_id": "M1",
            "issue": "26094",
            "authoritative_kickoff": "2026-01-01 12:00:00",
            "error": "",
            "asian": {str(index): {"history": [{}]} for index in range(1, 7)},
            "european": {str(index): {"history": [{}]} for index in range(1, 4)},
        }
        row["asian"]["2"] = {"history": [{}]}
        artifact = freeze.build_artifact(manifest, [row], manifest_sha256="abc")
        self.assertFalse(artifact["contains_settlement_labels"])
        self.assertEqual(artifact["metrics"]["eligible_market_matches"], 1)
        self.assertEqual(artifact["metrics"]["forbidden_row_fields"], [])


if __name__ == "__main__":
    unittest.main()
