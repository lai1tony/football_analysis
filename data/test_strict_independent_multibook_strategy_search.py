from __future__ import annotations

import json
import math
import unittest

from strict_independent_multibook_strategy_search import (
    DECISION_PATH,
    REPORT_PATH,
    TRAJECTORY_PATHS,
)


FORBIDDEN = {"actual", "actual_score", "settlement_state", "hit", "roi", "result"}


class StrictIndependentMultibookStrategySearchTests(unittest.TestCase):
    def test_extension_is_fixed_to_eight_prematch_trajectory_artifacts(self) -> None:
        self.assertEqual(
            tuple(TRAJECTORY_PATHS), ("2", "3", "4", "5", "6", "9", "14", "280")
        )
        self.assertTrue(all(path.exists() for path in TRAJECTORY_PATHS.values()))

    def test_generated_report_and_decisions(self) -> None:
        if not REPORT_PATH.exists() or not DECISION_PATH.exists():
            self.skipTest("run strict_independent_multibook_strategy_search.py first")
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(report["sample_count"], 1344)
        self.assertEqual(report["minimum_action_count"], math.ceil(1344 * 0.65))
        self.assertEqual(
            set(decisions["trajectory_artifact_sha256s"]),
            {"2", "3", "4", "5", "6", "9", "14", "280"},
        )
        self.assertFalse(decisions["contains_settlement_labels"])
        rows = decisions["decisions"]
        self.assertEqual(len(rows), 1344)
        self.assertEqual(len({str(row["match_id"]) for row in rows}), 1344)
        fields = set().union(*(set(row) for row in rows))
        self.assertFalse(FORBIDDEN.intersection(fields))


if __name__ == "__main__":
    unittest.main()
