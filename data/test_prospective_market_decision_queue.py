from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import prospective_market_decision_queue as queue


BOOKMAKERS = ("立博", "Bet365", "Interwetten", "澳门", "威廉希尔", "皇冠")


def contract_file(root: Path, *, interim_target: int = 500) -> Path:
    path = root / "contract.json"
    path.write_text(
        json.dumps(
            {
                "contract_version": "opening_t15_independent_v1",
                "block_id": "test_block",
                "start_issue": "26098",
                "interim_blind_block_matches": interim_target,
                "stages": ["opening", "t15"],
                "fixed_baseline_strategy": queue.STRATEGY_KEY,
            }
        ),
        encoding="utf-8",
    )
    return path


def match_row() -> dict:
    return {
        "issue": "26098",
        "match_id": "M1",
        "match_no": "1",
        "league": "Test",
        "home_team": "Home",
        "away_team": "Away",
        "kickoff_at": "2026-08-01 12:00:00",
        "actual_score": "9-9",
    }


def stage_rows(stage: str, captured_at: str) -> list[dict]:
    market_types = (
        ("wdl_opening", "handicap_opening", "wdl", "handicap")
        if stage == "opening"
        else ("wdl", "handicap")
    )
    rows = []
    for market_type in market_types:
        for index, bookmaker in enumerate(BOOKMAKERS):
            rows.append(
                {
                    "match_id": "M1",
                    "market_type": market_type,
                    "bookmaker": bookmaker,
                    "captured_at": captured_at,
                    "kickoff_at": "2026-08-01 12:00:00",
                    "home_odds": 2.0 if market_type.startswith("wdl") else 0.0,
                    "draw_odds": 3.2 if market_type.startswith("wdl") else 0.0,
                    "away_odds": 3.8 if market_type.startswith("wdl") else 0.0,
                    "handicap_line": -0.5 if market_type.startswith("handicap") else 0.0,
                    "handicap_home_odds": 0.82 + index * 0.01 if market_type.startswith("handicap") else 0.0,
                    "handicap_away_odds": 0.98 - index * 0.01 if market_type.startswith("handicap") else 0.0,
                    "is_executable": 1,
                }
            )
    return rows


class ProspectiveMarketDecisionQueueTests(unittest.TestCase):
    def test_rerun_appends_each_match_stage_once_without_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            contract = contract_file(root)
            decisions = root / "decisions.jsonl"
            manifests = root / "manifests"
            snapshots = stage_rows("opening", "2026-07-30 12:00:00")
            snapshots += stage_rows("t15", "2026-08-01 11:45:00")
            with (
                patch.object(queue.repository, "init_db"),
                patch.object(queue.repository, "list_matches", return_value=[match_row()]),
                patch.object(queue.repository, "list_all_odds_snapshots", return_value=snapshots),
            ):
                first = queue.run_decision_queue(
                    contract_path=contract,
                    decisions_path=decisions,
                    manifest_dir=manifests,
                    now=datetime(2026, 8, 1, 11, 50),
                )
                first_bytes = decisions.read_bytes()
                second = queue.run_decision_queue(
                    contract_path=contract,
                    decisions_path=decisions,
                    manifest_dir=manifests,
                    now=datetime(2026, 8, 1, 11, 55),
                )

            self.assertEqual(first["new_decisions"], 2)
            self.assertEqual(first["decisions_by_stage"], {"opening": 1, "t15": 1})
            self.assertEqual(second["new_decisions"], 0)
            self.assertEqual(decisions.read_bytes(), first_bytes)
            rows = [json.loads(line) for line in decisions.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertFalse(queue.FORBIDDEN_DECISION_KEYS.intersection(rows[0]))

    def test_post_kickoff_snapshot_is_never_frozen_retroactively(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            contract = contract_file(root)
            decisions = root / "decisions.jsonl"
            manifests = root / "manifests"
            with (
                patch.object(queue.repository, "init_db"),
                patch.object(queue.repository, "list_matches", return_value=[match_row()]),
                patch.object(queue.repository, "list_all_odds_snapshots", return_value=[]),
            ):
                queue.run_decision_queue(
                    contract_path=contract,
                    decisions_path=decisions,
                    manifest_dir=manifests,
                    now=datetime(2026, 8, 1, 10, 0),
                )

            snapshots = stage_rows("opening", "2026-07-30 12:00:00")
            with (
                patch.object(queue.repository, "init_db"),
                patch.object(queue.repository, "list_matches", return_value=[match_row()]),
                patch.object(queue.repository, "list_all_odds_snapshots", return_value=snapshots),
            ):
                result = queue.run_decision_queue(
                    contract_path=contract,
                    decisions_path=decisions,
                    manifest_dir=manifests,
                    now=datetime(2026, 8, 1, 12, 1),
                )

            self.assertEqual(result["new_decisions"], 0)
            self.assertEqual(result["post_kickoff_rows_refused"], {"opening": 1, "t15": 1})
            self.assertFalse(decisions.exists())

    def test_interim_block_stops_accepting_new_issue_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            contract = contract_file(root, interim_target=1)
            matches = [
                match_row(),
                {
                    **match_row(),
                    "issue": "26099",
                    "match_id": "M2",
                    "match_no": "2",
                },
            ]
            with (
                patch.object(queue.repository, "init_db"),
                patch.object(queue.repository, "list_matches", return_value=matches),
                patch.object(queue.repository, "list_all_odds_snapshots", return_value=[]),
            ):
                result = queue.run_decision_queue(
                    contract_path=contract,
                    decisions_path=root / "decisions.jsonl",
                    manifest_dir=root / "manifests",
                    now=datetime(2026, 8, 1, 10, 0),
                )

            self.assertEqual(result["manifest_count"], 1)
            self.assertTrue(result["interim_block_frozen"])
            self.assertEqual(
                result["skipped_issues"],
                [{"issue": "26099", "reason": "interim_blind_block_closed"}],
            )


if __name__ == "__main__":
    unittest.main()
