from __future__ import annotations

import json
import math
import unittest

import numpy as np

from strict_independent_neighbor_probe import (
    DECISION_PATH,
    REPORT_PATH,
    model_names,
    weighted_probability,
)


FORBIDDEN = {"actual", "actual_score", "settlement_state", "hit", "roi", "result", "goals"}


class StrictIndependentNeighborProbeTests(unittest.TestCase):
    def test_model_grid_is_predeclared_and_has_no_warmup_variant(self) -> None:
        names = model_names()
        self.assertEqual(len(names), 32)
        self.assertFalse(any("warmup" in name or "quota" in name for name in names))

    def test_weighted_probability_uses_only_supplied_neighbors(self) -> None:
        probability = weighted_probability(
            np.asarray([0.1, 0.2, 0.3]), np.asarray([1.0, 0.0, 0.0]), 2
        )
        self.assertAlmostEqual(probability, 2.0 / 3.0)

    def test_generated_report_and_decisions(self) -> None:
        if not REPORT_PATH.exists() or not DECISION_PATH.exists():
            self.skipTest("run strict_independent_neighbor_probe.py first")
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(report["sample_count"], 1344)
        self.assertEqual(report["minimum_action_count"], math.ceil(1344 * 0.65))
        self.assertEqual(report["model_count"], 32)
        self.assertEqual(report["spec_count"], 3200)
        self.assertFalse(decisions["contains_settlement_labels"])
        rows = decisions["decisions"]
        self.assertEqual(len(rows), 1344)
        self.assertEqual(len({str(row["match_id"]) for row in rows}), 1344)
        fields = set().union(*(set(row) for row in rows))
        self.assertFalse(FORBIDDEN.intersection(fields))


if __name__ == "__main__":
    unittest.main()
