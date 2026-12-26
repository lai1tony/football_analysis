from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import prospective_market_result_sync as result_sync
import prospective_market_snapshot_runner as runner


BOOKMAKERS = ("立博", "Bet365", "威廉希尔", "澳门", "Interwetten", "易胜博")


def opening_snapshots(match_id: str, kickoff: datetime) -> list[dict[str, object]]:
    captured = kickoff - timedelta(days=2)
    rows = []
    for market_type in ("wdl_opening", "handicap_opening", "wdl", "handicap"):
        for bookmaker in BOOKMAKERS:
            rows.append(
                {
                    "match_id": match_id,
                    "captured_at": captured.isoformat(sep=" "),
                    "kickoff_at": kickoff.isoformat(sep=" "),
                    "market_type": market_type,
                    "bookmaker": bookmaker,
                    "is_executable": 1,
                }
            )
    return rows


def match(
    match_id: str,
    issue: str,
    kickoff: datetime,
    *,
    actual_score: str = "",
) -> dict[str, object]:
    return {
        "match_id": match_id,
        "issue": issue,
        "kickoff_at": kickoff.isoformat(sep=" "),
        "actual_score": actual_score,
    }


class ProspectiveMarketResultSyncTests(unittest.TestCase):
    def test_syncs_only_due_matches_with_complete_opening_snapshots(self) -> None:
        now = datetime(2026, 8, 2, 12, 0, 0)
        due = match("m1", "26098", now - timedelta(hours=4))
        incomplete = match("m2", "26098", now - timedelta(hours=5))
        future = match("m3", "26098", now + timedelta(hours=1))
        settled = match("m4", "26098", now - timedelta(hours=5), actual_score="1-0")
        snapshots = [
            *opening_snapshots("m1", now - timedelta(hours=4)),
            *opening_snapshots("m3", now + timedelta(hours=1)),
            *opening_snapshots("m4", now - timedelta(hours=5)),
        ]

        with tempfile.TemporaryDirectory() as directory, patch.object(
            result_sync.repository, "init_db"
        ), patch.object(
            result_sync.repository,
            "list_matches",
            return_value=[due, incomplete, future, settled],
        ), patch.object(
            result_sync.repository,
            "list_all_odds_snapshots",
            return_value=snapshots,
        ), patch.object(
            result_sync,
            "fetch_issue_results",
            return_value=[
                {
                    "match_id": "m1",
                    "actual_score": "2-1",
                    "actual_result": "home",
                    "result_source_url": "https://example.test/result",
                },
                {
                    "match_id": "m2",
                    "actual_score": "0-1",
                    "actual_result": "away",
                    "result_source_url": "https://example.test/result",
                },
            ],
        ) as fetch, patch.object(
            result_sync.repository, "upsert_match_results"
        ) as upsert:
            report = result_sync.sync_due_snapshot_results(
                now=now,
                state_path=Path(directory) / "state.json",
            )

        fetch.assert_called_once_with("26098")
        payloads = upsert.call_args.args[0]
        self.assertEqual([payload["match_id"] for payload in payloads], ["m1"])
        self.assertEqual(payloads[0]["actual_score"], "2-1")
        self.assertEqual(report["opening_complete_due_matches"], 1)
        self.assertEqual(report["synced_match_ids"], ["m1"])
        self.assertFalse(report["snapshots_modified"])

    def test_issue_cooldown_prevents_repeated_result_fetches(self) -> None:
        now = datetime(2026, 8, 2, 12, 0, 0)
        due = match("m1", "26098", now - timedelta(hours=4))
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            result_sync.save_state(
                state_path,
                {
                    "issues": {
                        "26098": {
                            "last_attempt_at": (now - timedelta(hours=1)).isoformat(),
                            "attempted_match_ids": ["m1"],
                        }
                    }
                },
            )
            with patch.object(result_sync.repository, "init_db"), patch.object(
                result_sync.repository, "list_matches", return_value=[due]
            ), patch.object(
                result_sync.repository,
                "list_all_odds_snapshots",
                return_value=opening_snapshots("m1", now - timedelta(hours=4)),
            ), patch.object(result_sync, "fetch_issue_results") as fetch, patch.object(
                result_sync.repository, "upsert_match_results"
            ) as upsert:
                report = result_sync.sync_due_snapshot_results(now=now, state_path=state_path)

        fetch.assert_not_called()
        upsert.assert_not_called()
        self.assertEqual(report["cooldown_issues"], ["26098"])
        self.assertEqual(report["synced_match_count"], 0)

    def test_new_due_match_bypasses_issue_cooldown(self) -> None:
        now = datetime(2026, 8, 2, 12, 0, 0)
        due = match("m2", "26098", now - timedelta(hours=4))
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            result_sync.save_state(
                state_path,
                {
                    "issues": {
                        "26098": {
                            "last_attempt_at": (now - timedelta(hours=1)).isoformat(),
                            "attempted_match_ids": ["m1"],
                        }
                    }
                },
            )
            with patch.object(result_sync.repository, "init_db"), patch.object(
                result_sync.repository, "list_matches", return_value=[due]
            ), patch.object(
                result_sync.repository,
                "list_all_odds_snapshots",
                return_value=opening_snapshots("m2", now - timedelta(hours=4)),
            ), patch.object(
                result_sync,
                "fetch_issue_results",
                return_value=[
                    {
                        "match_id": "m2",
                        "actual_score": "1-1",
                        "actual_result": "draw",
                        "result_source_url": "https://example.test/result",
                    }
                ],
            ) as fetch, patch.object(
                result_sync.repository, "upsert_match_results"
            ):
                report = result_sync.sync_due_snapshot_results(now=now, state_path=state_path)

        fetch.assert_called_once_with("26098")
        self.assertEqual(report["synced_match_ids"], ["m2"])
        self.assertEqual(report["cooldown_issue_count"], 0)

    def test_runner_logs_result_sync_summary(self) -> None:
        snapshot_result = {
            "generated_at": "2026-08-02 12:00:00",
            "issue": "",
            "scanned_matches": 1,
            "due_matches": 0,
            "collected_matches": 0,
            "complete_matches": 0,
            "failures": [],
            "matches": [],
        }
        result_report = {"synced_match_count": 1, "failures": []}
        with patch.object(sys, "argv", ["prospective_market_snapshot_runner.py"]), patch.object(
            runner, "sync_current_matches", return_value={"synced_matches": 1, "sync_error": ""}
        ), patch.object(
            runner, "run_snapshot_queue", return_value=snapshot_result
        ), patch.object(
            runner, "sync_due_snapshot_results", return_value=result_report
        ), patch.object(runner, "append_summary") as append:
            exit_code = runner.main()

        self.assertEqual(exit_code, 0)
        summary = append.call_args.args[1]
        self.assertEqual(summary["result_sync"], result_report)


if __name__ == "__main__":
    unittest.main()
