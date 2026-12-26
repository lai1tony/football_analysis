from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import prospective_market_model_training as training


def synthetic_frame(issue_count: int = 15, rows_per_issue: int = 12) -> pd.DataFrame:
    rows = []
    match_number = 0
    for issue_index in range(issue_count):
        for row_index in range(rows_per_issue):
            label = row_index % 3
            signal = -4.0 if label == 0 else 4.0 if label == 1 else 0.0
            rows.append(
                {
                    "match_id": f"M{match_number}",
                    "issue": f"I{issue_index:03d}",
                    "league": "L",
                    "home_team": "H",
                    "away_team": "A",
                    "phase": "opening",
                    "stage": "opening",
                    "opening_captured_at": "2026-01-01 00:00:00",
                    "captured_at": "2026-01-01 00:00:00",
                    "kickoff_at": f"2026-01-{issue_index + 1:02d} 12:00:00",
                    "target_bookmaker": "立博",
                    "market_signal": signal,
                    "market_strength": abs(signal) + issue_index * 0.001,
                    "actual_score": "1-0",
                    "actual_home_goals": 1,
                    "actual_away_goals": 0,
                    "home_settlement_state": "full_win" if label == 0 else "full_loss",
                    "away_settlement_state": "full_win" if label == 1 else "full_loss",
                    "home_hit": int(label == 0),
                    "away_hit": int(label == 1),
                }
            )
            match_number += 1
    return pd.DataFrame(rows)


class ProspectiveMarketModelTrainingTests(unittest.TestCase):
    def test_issue_split_is_chronological_and_disjoint(self) -> None:
        splits = training.chronological_issue_split(synthetic_frame())
        issue_sets = {name: set(frame["issue"]) for name, frame in splits.items()}
        self.assertTrue(issue_sets["train"].isdisjoint(issue_sets["calibration"]))
        self.assertTrue(issue_sets["train"].isdisjoint(issue_sets["test"]))
        self.assertTrue(issue_sets["calibration"].isdisjoint(issue_sets["test"]))
        self.assertLess(
            pd.to_datetime(splits["train"]["kickoff_at"]).max(),
            pd.to_datetime(splits["calibration"]["kickoff_at"]).min(),
        )
        self.assertLess(
            pd.to_datetime(splits["calibration"]["kickoff_at"]).max(),
            pd.to_datetime(splits["test"]["kickoff_at"]).min(),
        )

    def test_threshold_selection_targets_coverage_without_top_n(self) -> None:
        labels = np.array([0] * 56 + [1] * 13 + [0] + [1] * 30, dtype=int)
        probabilities = np.zeros((100, 3), dtype=float)
        probabilities[:56] = (0.85, 0.10, 0.05)
        probabilities[56:70] = (0.10, 0.85, 0.05)
        probabilities[70:] = (0.51, 0.44, 0.05)
        selected = training.select_threshold(labels, probabilities)["selected"]
        self.assertGreaterEqual(selected["coverage"], 0.65)
        self.assertGreaterEqual(selected["hit_rate"], 0.70)
        self.assertGreaterEqual(selected["threshold"], 0.52)

    def test_fixed_threshold_decisions_are_order_invariant(self) -> None:
        labels = np.array([0, 1, 2, 0], dtype=int)
        probabilities = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.2, 0.7, 0.1],
                [0.2, 0.2, 0.6],
                [0.55, 0.35, 0.1],
            ]
        )
        original = training.decision_metrics(labels, probabilities, 0.6)
        order = np.array([2, 0, 3, 1])
        shuffled = training.decision_metrics(labels[order], probabilities[order], 0.6)
        self.assertEqual(original, shuffled)

    def test_synthetic_blind_gate_can_pass_with_independent_signal(self) -> None:
        report, bundle = training.train_and_gate(
            synthetic_frame(),
            phase="opening",
            minimum_rows=100,
            minimum_test_actions=10,
            candidate_models=("market_logistic",),
        )
        self.assertTrue(report["production_integration_allowed"])
        self.assertGreaterEqual(report["blind_test"]["action_metrics"]["coverage"], 0.65)
        self.assertGreaterEqual(report["blind_test"]["action_metrics"]["hit_rate"], 0.70)
        self.assertIsNotNone(bundle)

    def test_missing_dataset_writes_refusal_without_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report, exit_code = training.run_training_file(
                dataset_path=root / "missing.csv",
                report_path=root / "report.json",
                model_output=root / "model.joblib",
                phase="opening",
            )
            self.assertEqual(exit_code, 2)
            self.assertFalse(report["blind_test_consumed"])
            self.assertFalse(report["production_integration_allowed"])
            self.assertFalse((root / "model.joblib").exists())


if __name__ == "__main__":
    unittest.main()
