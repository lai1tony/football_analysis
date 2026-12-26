from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prospective_market_snapshot_runner as runner
from prospective_market_snapshot_runner import append_summary, summarize_result


class ProspectiveMarketSnapshotRunnerTest(unittest.TestCase):
    def test_summary_counts_statuses_without_full_match_payload(self) -> None:
        summary = summarize_result(
            {
                "generated_at": "2026-07-29 06:30:00",
                "issue": "",
                "scanned_matches": 14,
                "due_matches": 3,
                "collected_matches": 1,
                "complete_matches": 2,
                "failures": [{"match_id": "m3", "reason": "network"}],
                "matches": [
                    {"match_id": "m1", "status": "complete", "after": {"large": "payload"}},
                    {"match_id": "m2", "status": "already_complete"},
                    {"match_id": "m3", "status": "failed", "error": "network"},
                ],
            }
        )

        self.assertEqual(summary["failure_count"], 1)
        self.assertEqual(
            summary["statuses"],
            {"already_complete": 1, "complete": 1, "failed": 1},
        )
        self.assertNotIn("matches", summary)

    def test_append_summary_writes_one_json_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queue.jsonl"
            append_summary(path, {"complete_matches": 2})

            lines = path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0]), {"complete_matches": 2})

    def test_sync_failure_is_reported_without_raising(self) -> None:
        with patch.object(
            runner.collection_service,
            "sync_matches",
            side_effect=RuntimeError("network unavailable"),
        ):
            result = runner.sync_current_matches()

        self.assertEqual(result["synced_matches"], 0)
        self.assertEqual(result["sync_error"], "network unavailable")


if __name__ == "__main__":
    unittest.main()
