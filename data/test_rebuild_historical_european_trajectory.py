from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import rebuild_historical_european_trajectory as trajectory


class HistoricalEuropeanTrajectoryRebuildTests(unittest.TestCase):
    def test_artifact_version_uses_configured_company_id(self) -> None:
        original_id = trajectory.COMPANY_ID
        original_name = trajectory.COMPANY_NAME
        original_output = trajectory.OUTPUT_PATH
        try:
            with tempfile.TemporaryDirectory() as directory:
                trajectory.COMPANY_ID = "293"
                trajectory.COMPANY_NAME = "cid293"
                trajectory.OUTPUT_PATH = Path(directory) / "trajectory.json"
                trajectory.write_artifact(
                    [("match-1", "2026-01-01 11:59:00")],
                    {
                        "match-1": {
                            "match_id": "match-1",
                            "company_id": "293",
                            "company_name": "cid293",
                            "history": [],
                            "error": "",
                        }
                    },
                )
                payload = json.loads(
                    trajectory.OUTPUT_PATH.read_text(encoding="utf-8")
                )
                self.assertEqual(
                    payload["artifact_version"],
                    "european_cid293_ajax_trajectory_v1_cutoff1",
                )
                self.assertEqual(payload["company_id"], "293")
                self.assertFalse(payload["contains_settlement_labels"])
        finally:
            trajectory.COMPANY_ID = original_id
            trajectory.COMPANY_NAME = original_name
            trajectory.OUTPUT_PATH = original_output


if __name__ == "__main__":
    unittest.main()
