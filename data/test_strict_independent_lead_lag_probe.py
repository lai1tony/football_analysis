from __future__ import annotations

import json
import math
import unittest
from datetime import datetime

from strict_independent_lead_lag_probe import (
    DECISION_PATH,
    REPORT_PATH,
    model_names,
    trajectory_pressure_features,
)


FORBIDDEN = {"actual", "actual_score", "settlement_state", "hit", "roi", "result"}


class StrictIndependentLeadLagProbeTests(unittest.TestCase):
    def test_model_grid_is_fixed_and_has_no_warmup_variant(self) -> None:
        names = model_names()
        self.assertEqual(len(names), 10)
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(any("warmup" in name or "quota" in name for name in names))

    def test_trajectory_features_ignore_points_after_cutoff(self) -> None:
        history = [
            {
                "changed_at": "2026-01-01 10:00:00",
                "line_value": 0.50,
                "home_odds": 0.95,
                "away_odds": 0.95,
            },
            {
                "changed_at": "2026-01-01 11:00:00",
                "line_value": 0.25,
                "home_odds": 0.90,
                "away_odds": 1.00,
            },
            {
                "changed_at": "2026-01-01 12:00:00",
                "line_value": 1.50,
                "home_odds": 1.20,
                "away_odds": 0.70,
            },
        ]
        values = trajectory_pressure_features(
            history, datetime(2026, 1, 1, 11, 30)
        )
        self.assertEqual(values["point_count"], 2.0)
        self.assertEqual(values["last_line"], 0.25)
        self.assertGreater(values["last_direction"], 0.0)

    def test_generated_report_and_decisions(self) -> None:
        if not REPORT_PATH.exists() or not DECISION_PATH.exists():
            self.skipTest("run strict_independent_lead_lag_probe.py first")
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(report["sample_count"], 1344)
        self.assertEqual(report["minimum_action_count"], math.ceil(1344 * 0.65))
        self.assertEqual(report["model_count"], 10)
        self.assertFalse(decisions["contains_settlement_labels"])
        rows = decisions["decisions"]
        self.assertEqual(len(rows), 1344)
        self.assertEqual(len({str(row["match_id"]) for row in rows}), 1344)
        fields = set().union(*(set(row) for row in rows))
        self.assertFalse(FORBIDDEN.intersection(fields))


if __name__ == "__main__":
    unittest.main()
