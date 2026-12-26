from __future__ import annotations

import json
import math
import unittest

from strict_independent_poisson_probe import (
    DECISION_PATH,
    REPORT_PATH,
    build_poisson_models,
    poisson_cover_probability,
)


FORBIDDEN = {"actual", "actual_score", "settlement_state", "hit", "roi", "result"}


class StrictIndependentPoissonProbeTests(unittest.TestCase):
    def test_model_grid_is_fixed_and_has_no_warmup_variant(self) -> None:
        names = [model["name"] for model in build_poisson_models()]
        self.assertEqual(len(names), 18)
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(any("warmup" in name or "quota" in name for name in names))

    def test_cover_probability_is_symmetric_and_increases_with_strength(self) -> None:
        balanced_home = poisson_cover_probability(1.25, 1.25, 0.0, "home")
        balanced_away = poisson_cover_probability(1.25, 1.25, 0.0, "away")
        stronger_home = poisson_cover_probability(1.75, 0.85, 0.0, "home")
        self.assertAlmostEqual(balanced_home, balanced_away, places=12)
        self.assertGreater(stronger_home, balanced_home)

    def test_half_win_counts_as_hit(self) -> None:
        quarter = poisson_cover_probability(1.45, 1.05, -0.25, "home")
        three_quarter = poisson_cover_probability(1.45, 1.05, -0.75, "home")
        self.assertAlmostEqual(quarter, three_quarter, places=12)

    def test_generated_report_and_decisions(self) -> None:
        if not REPORT_PATH.exists() or not DECISION_PATH.exists():
            self.skipTest("run strict_independent_poisson_probe.py first")
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(report["sample_count"], 1344)
        self.assertEqual(report["minimum_action_count"], math.ceil(1344 * 0.65))
        self.assertEqual(report["model_count"], 18)
        self.assertFalse(decisions["contains_settlement_labels"])
        rows = decisions["decisions"]
        self.assertEqual(len(rows), 1344)
        self.assertEqual(len({str(row["match_id"]) for row in rows}), 1344)
        fields = set().union(*(set(row) for row in rows))
        self.assertFalse(FORBIDDEN.intersection(fields))


if __name__ == "__main__":
    unittest.main()
