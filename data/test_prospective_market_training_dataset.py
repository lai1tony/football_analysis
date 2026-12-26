from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prospective_market_training_dataset as dataset


BOOKMAKERS = ("立博", "Bet365", "Interwetten", "澳门", "威廉希尔", "皇冠")
KICKOFF = "2026-08-03 12:00:00"


def market_batch(
    captured_at: str,
    *,
    opening: bool,
    initial_line: float = -0.5,
    current_line: float = -0.75,
) -> list[dict]:
    rows: list[dict] = []
    market_types = (
        ("wdl_opening", "handicap_opening", "wdl", "handicap")
        if opening
        else ("wdl", "handicap")
    )
    for index, bookmaker in enumerate(BOOKMAKERS):
        for market_type in market_types:
            row = {
                "match_id": "M1",
                "market_type": market_type,
                "bookmaker": bookmaker,
                "captured_at": captured_at,
                "kickoff_at": KICKOFF,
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
                            initial_line if market_type == "handicap_opening" else current_line
                        ),
                        "handicap_home_odds": 0.91 + 0.01 * index,
                        "handicap_away_odds": 0.95 + 0.01 * index,
                    }
                )
            rows.append(row)
    return rows


def match(actual_score: str = "1-0") -> dict:
    return {
        "match_id": "M1",
        "issue": "26099",
        "league": "英超",
        "home_team": "Home",
        "away_team": "Away",
        "actual_score": actual_score,
    }


class ProspectiveMarketTrainingDatasetTests(unittest.TestCase):
    def test_opening_uses_current_executable_line_not_historical_initial_line(self) -> None:
        snapshots = market_batch(
            "2026-08-01 12:00:00",
            opening=True,
            initial_line=-0.5,
            current_line=-0.75,
        )
        report, rows = dataset.build_training_dataset(
            [match()], snapshots, phase="opening", minimum_rows=1
        )
        self.assertTrue(report["readiness"]["ready"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["target_handicap_line"], -0.75)
        self.assertEqual(rows[0]["home_settlement_state"], "half_win")
        self.assertEqual(rows[0]["home_hit"], 1)
        self.assertEqual(report["leakage_audit"]["forbidden_feature_columns"], [])

    def test_close_requires_paired_opening_and_selected_stage(self) -> None:
        close_only = market_batch(
            "2026-08-03 11:45:00", opening=False, current_line=-1.0
        )
        report, rows = dataset.build_training_dataset(
            [match()], close_only, phase="close", close_stage="t15", minimum_rows=1
        )
        self.assertEqual(rows, [])
        self.assertEqual(report["output_counts"]["exclusions"]["missing_complete_opening"], 1)

        paired = market_batch("2026-08-01 12:00:00", opening=True) + close_only
        report, rows = dataset.build_training_dataset(
            [match()], paired, phase="close", close_stage="t15", minimum_rows=1
        )
        self.assertTrue(report["readiness"]["ready"])
        self.assertEqual(rows[0]["stage"], "t15")
        self.assertEqual(rows[0]["target_handicap_line"], -1.0)
        self.assertEqual(rows[0]["home_settlement_state"], "push")
        self.assertEqual(rows[0]["home_hit"], 0)
        self.assertLess(
            rows[0]["current_vs_opening_observed_handicap_line_delta_mean"], 0.0
        )

    def test_one_match_one_stage_and_post_kickoff_rows_are_excluded(self) -> None:
        opening = market_batch("2026-08-01 12:00:00", opening=True)
        post_kickoff = market_batch("2026-08-03 12:05:00", opening=False)
        report, rows = dataset.build_training_dataset(
            [match(), match()], opening + post_kickoff, phase="opening", minimum_rows=1
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["leakage_audit"]["duplicate_match_stage_rows"], 0)
        self.assertEqual(report["output_counts"]["exclusions"]["duplicate_match_input"], 1)
        self.assertTrue(report["readiness"]["ready"])

    def test_export_refuses_under_minimum_without_writing_dataset(self) -> None:
        opening = market_batch("2026-08-01 12:00:00", opening=True)
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "training.csv"
            report_path = Path(temp_dir) / "report.json"
            with (
                patch.object(dataset.repository, "init_db"),
                patch.object(dataset.repository, "list_matches", return_value=[match()]),
                patch.object(
                    dataset.repository,
                    "list_all_odds_snapshots",
                    return_value=opening,
                ),
            ):
                with self.assertRaises(dataset.TrainingDataNotReady):
                    dataset.export_training_dataset(
                        phase="opening",
                        close_stage="t15",
                        minimum_rows=2,
                        output_path=output,
                        report_path=report_path,
                    )
            self.assertFalse(output.exists())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["readiness"]["ready"])
            self.assertIn("at least 2", report["training_refusal"])


if __name__ == "__main__":
    unittest.main()
