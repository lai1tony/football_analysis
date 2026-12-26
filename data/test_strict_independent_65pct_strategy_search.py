from __future__ import annotations

import json
import math
import unittest
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_REPORT = ROOT / "strict_independent_65pct_strategy_search_latest.json"
MODEL_DECISIONS = ROOT / "strict_independent_65pct_decisions_latest.json"
RULE_REPORT = ROOT / "strict_independent_quote_rule_grid_latest.json"
RULE_DECISIONS = ROOT / "strict_independent_quote_rule_grid_decisions_latest.json"
TRAJECTORIES = (
    ROOT / "historical_handicap_bid2_trajectory_v1.json",
    ROOT / "historical_handicap_bid3_trajectory_v1.json",
    ROOT / "historical_european_cid3_trajectory_v1.json",
)
FORBIDDEN = {"actual", "actual_score", "settlement_state", "hit", "roi", "result", "goals"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class StrictIndependent65PctTests(unittest.TestCase):
    def test_revised_threshold_and_qualified_counts(self) -> None:
        model = load(MODEL_REPORT)
        rules = load(RULE_REPORT)
        self.assertEqual(model["sample_count"], 1344)
        self.assertEqual(model["minimum_coverage_pct"], 65.0)
        self.assertEqual(model["minimum_hit_rate_pct"], 70.0)
        self.assertEqual(model["minimum_action_count"], math.ceil(1344 * 0.65))
        self.assertEqual(model["model_count"], 28)
        self.assertEqual(model["spec_count"], 2800)
        for report in (model, rules):
            self.assertEqual(report["qualified_development_count"], 0)
            self.assertEqual(report["qualified_all_history_count"], 0)
        self.assertEqual(model["qualified_holdout_count"], 0)
        self.assertEqual(rules["qualified_holdout_count"], 0)

    def test_decision_artifacts_are_unique_and_label_free(self) -> None:
        for path in (MODEL_DECISIONS, RULE_DECISIONS):
            payload = load(path)
            decisions = payload["decisions"]
            ids = [str(row["match_id"]) for row in decisions]
            self.assertFalse(payload["contains_settlement_labels"])
            self.assertEqual(len(decisions), 1344)
            self.assertEqual(len(set(ids)), 1344)
            fields = set().union(*(set(row) for row in decisions))
            self.assertFalse(FORBIDDEN.intersection(fields))

    def test_model_decisions_exclude_current_issue_from_training(self) -> None:
        decisions = load(MODEL_DECISIONS)["decisions"]
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in decisions:
            grouped[str(row["issue"])].append(row)
        issues = sorted(grouped, key=int)
        prior_samples = 0
        for history_issue_count, issue in enumerate(issues):
            for row in grouped[issue]:
                self.assertEqual(row["training_sample_count"], prior_samples)
                self.assertEqual(row["history_issue_count"], history_issue_count)
            prior_samples += len(grouped[issue])

    def test_best_reported_candidates_still_miss_hit_target(self) -> None:
        rules = load(RULE_REPORT)
        all_history = rules["best_all_history_at_65"]["all_history"]
        holdout = rules["best_holdout_at_65"]["holdout_last20"]
        self.assertGreaterEqual(all_history["coverage_pct"], 65.0)
        self.assertLess(all_history["hit_rate_pct"], 70.0)
        self.assertGreaterEqual(holdout["coverage_pct"], 65.0)
        self.assertLess(holdout["hit_rate_pct"], 70.0)

    def test_margin_regression_probability_tracks_prior_cover_margin(self) -> None:
        from strict_independent_65pct_strategy_search import (
            fit_margin,
            margin_probabilities,
        )

        train = [
            {"numeric": [float(value)], "cover_margin": value / 5.0}
            for value in range(-20, 20)
        ]
        fitted = fit_margin(train, "margin_ridge")
        probabilities = margin_probabilities(
            fitted, [{"numeric": [-10.0]}, {"numeric": [10.0]}]
        )
        self.assertLess(probabilities[0], 0.5)
        self.assertGreater(probabilities[1], 0.5)

    def test_model_expert_uses_only_supplied_prior_reliability(self) -> None:
        from strict_independent_65pct_strategy_search import (
            model_expert_probabilities,
            update_model_expert_stats,
        )

        record = {
            "line": -0.5,
            "agreement": 0.7,
            "market_home": 0.6,
            "league": "Test",
            "bookmaker_id": "2",
        }
        probabilities = {"market": [0.8], "elo": [0.2]}
        empty = model_expert_probabilities([record], probabilities, {})
        self.assertAlmostEqual(empty["model_expert_global"][0], 0.5)

        stats = {
            ("market", "global", "*"): [0, 100],
            ("elo", "global", "*"): [100, 100],
        }
        before = {key: value[:] for key, value in stats.items()}
        learned = model_expert_probabilities([record], probabilities, stats)
        self.assertLess(learned["model_expert_global"][0], 0.5)
        self.assertEqual(stats, before)
        update_model_expert_stats(record, "away", probabilities, 0, stats)
        self.assertEqual(stats[("market", "global", "*")], [0, 101])
        self.assertEqual(stats[("elo", "global", "*")], [101, 101])

    def test_trajectory_grids_use_only_quotes_available_at_each_horizon(self) -> None:
        from strict_independent_65pct_strategy_search import (
            TRAJECTORY_HORIZON_MINUTES,
            asian_trajectory_grid_vector,
            european_trajectory_grid_vector,
        )

        item = {"authoritative_kickoff": "2026-01-02 12:00:00"}
        asian = asian_trajectory_grid_vector(
            item,
            {
                "history": [
                    {"changed_at": "2026-01-02 10:00:00", "line_value": -0.25, "home_odds": 1.9, "away_odds": 2.0},
                    {"changed_at": "2026-01-02 11:40:00", "line_value": -0.5, "home_odds": 1.8, "away_odds": 2.1},
                    {"changed_at": "2026-01-02 12:01:00", "line_value": -0.75, "home_odds": 1.7, "away_odds": 2.2},
                ]
            },
        )
        one_hour = TRAJECTORY_HORIZON_MINUTES.index(60) * 5
        ten_minutes = TRAJECTORY_HORIZON_MINUTES.index(10) * 5
        self.assertEqual(asian[one_hour], -0.25)
        self.assertEqual(asian[ten_minutes], -0.5)
        self.assertNotIn(-0.75, asian)

        european = european_trajectory_grid_vector(
            item,
            {
                "history": [
                    {"changed_at": "2026-01-02 10:00:00", "home_odds": 2.0, "draw_odds": 3.0, "away_odds": 4.0, "return_rate": 0.92},
                    {"changed_at": "2026-01-02 11:40:00", "home_odds": 1.8, "draw_odds": 3.2, "away_odds": 4.2, "return_rate": 0.94},
                ]
            },
        )
        self.assertEqual(len(european), len(TRAJECTORY_HORIZON_MINUTES) * 8)
        self.assertEqual(european[TRAJECTORY_HORIZON_MINUTES.index(10) * 8], 1.8)

    def test_trajectories_are_complete_and_contain_no_labels(self) -> None:
        from strict_independent_65pct_strategy_search import iter_artifact_items

        for path in TRAJECTORIES:
            with path.open("r", encoding="utf-8") as handle:
                header = handle.read(4096)
            self.assertRegex(header, r'"contains_settlement_labels"\s*:\s*false')
            self.assertRegex(header, r'"row_count"\s*:\s*1344')
            self.assertRegex(header, r'"success_count"\s*:\s*1344')
            count = 0
            fields: set[str] = set()
            for row in iter_artifact_items(path, "rows"):
                count += 1
                pending = [row]
                while pending:
                    value = pending.pop()
                    if isinstance(value, dict):
                        fields.update(value)
                        pending.extend(value.values())
                    elif isinstance(value, list):
                        pending.extend(value)
            self.assertEqual(count, 1344, path.name)
            self.assertFalse(FORBIDDEN.intersection(fields), path.name)


if __name__ == "__main__":
    unittest.main()
