from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from strict_independent_market_value_strategy_search import (
    build_specs,
    find_forbidden_field,
    metric,
    walk_forward_predict,
)


class StrictIndependentMarketValueStrategyTests(unittest.TestCase):
    def test_each_issue_is_checkpointed_before_its_settlement_is_read(self) -> None:
        rows = [
            {
                "match_id": "a",
                "issue": "1",
                "match_no": 1,
                "line": 0.0,
                "executable": True,
                "market_home": 0.60,
                "value_home": 0.70,
                "value_available": True,
                "features": [0.60, 0.70, 1.0],
            },
            {
                "match_id": "b",
                "issue": "1",
                "match_no": 2,
                "line": 0.0,
                "executable": True,
                "market_home": 0.40,
                "value_home": 0.30,
                "value_available": True,
                "features": [0.40, 0.30, 1.0],
            },
            {
                "match_id": "c",
                "issue": "2",
                "match_no": 1,
                "line": 0.0,
                "executable": True,
                "market_home": 0.55,
                "value_home": 0.65,
                "value_available": True,
                "features": [0.55, 0.65, 1.0],
            },
        ]
        events: list[tuple[str, str]] = []

        def checkpoint(issue: str, _decisions: list[dict], _thresholds: dict) -> None:
            events.append(("checkpoint", issue))

        def settlements(issue: str, _match_ids: list[str]) -> dict[str, tuple[int, int]]:
            events.append(("settle", issue))
            return {"a": (1, 0), "b": (0, 1)} if issue == "1" else {"c": (2, 0)}

        decisions, settled = walk_forward_predict(
            rows,
            build_specs(model_names=("market",)),
            settlements,
            checkpoint,
            trained_model_names=(),
        )
        self.assertEqual(
            events,
            [("checkpoint", "1"), ("settle", "1"), ("checkpoint", "2"), ("settle", "2")],
        )
        self.assertEqual([row["training_examples"] for row in decisions], [0, 0, 2])
        self.assertEqual(set(settled), {"a", "b", "c"})
        self.assertFalse(find_forbidden_field({"rows": decisions}))

    def test_specs_are_fixed_and_do_not_use_issue_quotas(self) -> None:
        specs = build_specs(model_names=("market", "value"))
        names = [spec["name"] for spec in specs]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(any("value_only" in name for name in names))
        self.assertTrue(all("quota" not in name for name in names))

    def test_push_counts_as_action_but_not_hit(self) -> None:
        rows = {"a": {"line": 0.0}}
        decisions = [{"match_id": "a", "side": "home"}]
        result = metric(decisions, {"a": (1, 1)}, rows, universe_count=1)
        self.assertEqual(result["actions"], 1)
        self.assertEqual(result["hits"], 0)
        self.assertEqual(result["hit_rate"], 0.0)

    def test_real_decision_artifact_is_complete_and_label_free(self) -> None:
        root = Path(__file__).resolve().parent
        decision_path = root / "strict_independent_market_value_decisions_latest.json"
        report_path = root / "strict_independent_market_value_strategy_search_latest.json"
        decisions = json.loads(decision_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows = decisions["rows"]
        self.assertEqual(len(rows), 1344)
        self.assertEqual(len({row["match_id"] for row in rows}), 1344)
        self.assertFalse(find_forbidden_field(decisions))
        self.assertEqual(report["candidate_count"], 60)
        self.assertEqual(report["qualified_counts"]["full_history"], 0)
        self.assertEqual(hashlib.sha256(decision_path.read_bytes()).hexdigest(), report["decision_artifact_sha256"])


if __name__ == "__main__":
    unittest.main()
