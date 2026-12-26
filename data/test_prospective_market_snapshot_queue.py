from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import patch

import prospective_market_snapshot_queue as queue


BOOKMAKERS = ("立博", "Bet365", "Interwetten", "澳门", "威廉希尔", "皇冠")


def snapshots_for(stage: str, captured_at: str, kickoff_at: str) -> list[dict]:
    market_types = (
        ("wdl_opening", "handicap_opening", "wdl", "handicap")
        if stage == "opening"
        else ("wdl", "handicap")
    )
    return [
        {
            "market_type": market_type,
            "bookmaker": bookmaker,
            "captured_at": captured_at,
            "kickoff_at": kickoff_at,
            "is_executable": 1,
        }
        for market_type in market_types
        for bookmaker in BOOKMAKERS
    ]


class ProspectiveMarketSnapshotQueueTests(unittest.TestCase):
    def test_capture_stages_use_non_overlapping_windows(self) -> None:
        self.assertEqual(queue.capture_stage_for_lead_seconds(48 * 3600), "opening")
        self.assertEqual(queue.capture_stage_for_lead_seconds(6 * 3600), "t6")
        self.assertEqual(queue.capture_stage_for_lead_seconds(60 * 60), "t1")
        self.assertEqual(queue.capture_stage_for_lead_seconds(15 * 60), "t15")
        self.assertEqual(queue.capture_stage_for_lead_seconds(3 * 3600), "")
        self.assertEqual(queue.capture_stage_for_lead_seconds(25 * 60), "")
        self.assertEqual(queue.capture_stage_for_lead_seconds(9 * 60), "")

    def test_opening_requires_initial_and_observed_markets(self) -> None:
        rows = snapshots_for(
            "opening", "2026-07-30 12:00:00", "2026-08-01 12:00:00"
        )
        quality = queue.stage_snapshot_quality(rows, "opening")
        self.assertTrue(quality["complete"])
        self.assertEqual(quality["market_bookmaker_counts"]["wdl_opening"], 6)
        self.assertTrue(quality["handicap_has_ladbrokes"])

    def test_missing_market_is_incomplete(self) -> None:
        rows = [
            row
            for row in snapshots_for(
                "t6", "2026-08-01 06:00:00", "2026-08-01 12:00:00"
            )
            if row["market_type"] == "handicap"
        ]
        quality = queue.stage_snapshot_quality(rows, "t6")
        self.assertFalse(quality["complete"])
        self.assertEqual(quality["market_bookmaker_counts"]["wdl"], 0)

    def test_due_match_collects_without_prediction(self) -> None:
        match = {
            "match_id": "M1",
            "issue": "20260801",
            "match_time": "2026-08-01 12:00:00",
            "kickoff_at": "",
            "home_team": "Home",
            "away_team": "Away",
        }
        completed = snapshots_for(
            "t6", "2026-08-01 06:00:00", "2026-08-01 12:00:00"
        )
        with (
            patch.object(queue.repository, "init_db"),
            patch.object(queue.repository, "list_matches", return_value=[match]),
            patch.object(queue.repository, "update_match_kickoff_at") as update_kickoff,
            patch.object(
                queue.repository,
                "list_odds_snapshots_for_match",
                side_effect=[[], completed],
            ),
            patch.object(queue.collection_service, "collect_match") as collect_match,
        ):
            result = queue.run_snapshot_queue(
                collect=True,
                now=datetime(2026, 8, 1, 6, 0, 0),
            )
        update_kickoff.assert_called_once_with("M1", "2026-08-01 12:00:00")
        collect_match.assert_called_once_with("M1", fast_mode=True)
        self.assertEqual(result["complete_matches"], 1)
        self.assertEqual(result["matches"][0]["stage"], "t6")


if __name__ == "__main__":
    unittest.main()
