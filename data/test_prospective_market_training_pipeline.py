from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import prospective_market_result_sync as result_sync
import prospective_market_training_dataset as dataset


BOOKMAKERS = ("立博", "Bet365", "Interwetten", "澳门", "威廉希尔", "皇冠")


def market_batch(
    match_id: str,
    captured_at: datetime,
    kickoff_at: datetime,
    *,
    opening: bool,
    handicap_line: float,
) -> list[dict[str, object]]:
    market_types = (
        ("wdl_opening", "handicap_opening", "wdl", "handicap")
        if opening
        else ("wdl", "handicap")
    )
    rows: list[dict[str, object]] = []
    for index, bookmaker in enumerate(BOOKMAKERS):
        for market_type in market_types:
            row: dict[str, object] = {
                "match_id": match_id,
                "market_type": market_type,
                "bookmaker": bookmaker,
                "captured_at": captured_at.isoformat(sep=" "),
                "kickoff_at": kickoff_at.isoformat(sep=" "),
                "home_odds": 0.0,
                "draw_odds": 0.0,
                "away_odds": 0.0,
                "handicap_line": 0.0,
                "handicap_home_odds": 0.0,
                "handicap_away_odds": 0.0,
                "is_executable": 1,
            }
            if market_type.startswith("wdl"):
                shift = 0.01 * index
                row.update(
                    {
                        "home_odds": 1.90 + shift,
                        "draw_odds": 3.20 + shift,
                        "away_odds": 4.10 + shift,
                    }
                )
            else:
                row.update(
                    {
                        "handicap_line": (
                            -0.5 if market_type == "handicap_opening" else handicap_line
                        ),
                        "handicap_home_odds": 0.91 + 0.01 * index,
                        "handicap_away_odds": 0.95 + 0.01 * index,
                    }
                )
            rows.append(row)
    return rows


class ProspectiveMarketTrainingPipelineTests(unittest.TestCase):
    def test_synced_score_feeds_separate_opening_and_t15_training_rows(self) -> None:
        kickoff = datetime(2026, 8, 3, 12, 0, 0)
        match = {
            "match_id": "M1",
            "issue": "26099",
            "league": "英超",
            "home_team": "Home",
            "away_team": "Away",
            "kickoff_at": kickoff.isoformat(sep=" "),
            "actual_score": "",
        }
        snapshots = market_batch(
            "M1",
            kickoff - timedelta(days=2),
            kickoff,
            opening=True,
            handicap_line=-0.75,
        ) + market_batch(
            "M1",
            kickoff - timedelta(minutes=15),
            kickoff,
            opening=False,
            handicap_line=-1.0,
        )

        def apply_results(payloads: list[dict[str, object]]) -> None:
            self.assertEqual(len(payloads), 1)
            match.update(payloads[0])

        with tempfile.TemporaryDirectory() as directory, patch.object(
            result_sync.repository, "init_db"
        ), patch.object(
            result_sync.repository, "list_matches", return_value=[match]
        ), patch.object(
            result_sync.repository,
            "list_all_odds_snapshots",
            return_value=snapshots,
        ), patch.object(
            result_sync,
            "fetch_issue_results",
            return_value=[
                {
                    "match_id": "M1",
                    "actual_score": "1-0",
                    "actual_result": "home",
                    "result_source_url": "https://example.test/result",
                }
            ],
        ), patch.object(
            result_sync.repository,
            "upsert_match_results",
            side_effect=apply_results,
        ):
            sync_report = result_sync.sync_due_snapshot_results(
                now=kickoff + timedelta(hours=4),
                state_path=Path(directory) / "state.json",
            )

        opening_report, opening_rows = dataset.build_training_dataset(
            [match], snapshots, phase="opening", minimum_rows=1
        )
        close_report, close_rows = dataset.build_training_dataset(
            [match], snapshots, phase="close", close_stage="t15", minimum_rows=1
        )

        self.assertEqual(sync_report["synced_match_ids"], ["M1"])
        self.assertEqual(match["actual_score"], "1-0")
        self.assertTrue(opening_report["readiness"]["ready"])
        self.assertTrue(close_report["readiness"]["ready"])
        self.assertEqual(len(opening_rows), 1)
        self.assertEqual(len(close_rows), 1)
        self.assertEqual(opening_rows[0]["target_handicap_line"], -0.75)
        self.assertEqual(opening_rows[0]["home_settlement_state"], "half_win")
        self.assertEqual(opening_rows[0]["home_hit"], 1)
        self.assertEqual(close_rows[0]["target_handicap_line"], -1.0)
        self.assertEqual(close_rows[0]["home_settlement_state"], "push")
        self.assertEqual(close_rows[0]["home_hit"], 0)
        self.assertEqual(opening_report["leakage_audit"]["forbidden_feature_columns"], [])
        self.assertEqual(close_report["leakage_audit"]["forbidden_feature_columns"], [])


if __name__ == "__main__":
    unittest.main()
