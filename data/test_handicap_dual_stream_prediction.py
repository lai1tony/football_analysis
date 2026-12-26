from __future__ import annotations

import unittest

import prediction_engine as pe


def base_risk() -> dict[str, object]:
    return {
        "recommendation": "轻仓",
        "recommended_side": "home",
        "line": -0.25,
        "initial_line": -0.25,
        "home_odds": 1.85,
        "away_odds": 1.95,
        "home_cover_prob": 0.62,
        "away_cover_prob": 0.38,
        "expected_value": 0.0,
        "confidence": 0.65,
        "quality_score": 0.82,
        "reason": "base",
    }


def keyed_bucket(side: str) -> dict[str, object]:
    key = pe._handicap_bucket_key(base_risk(), ["line25", "coverdiff10", "evdiff10", "conf10"])
    return {
        "strategy_kind": "handicap_bucket_table",
        "action": "轻仓",
        "features": ["line25", "coverdiff10", "evdiff10", "conf10"],
        "buckets": {
            key: {
                "side": side,
                "sample_count": 10,
                "hit_rate": 0.8,
            }
        },
    }


class HandicapDualStreamPredictionTests(unittest.TestCase):
    def test_dual_stream_meta_current_only_does_not_need_backup_db(self) -> None:
        strategy = {
            "strategy_kind": "handicap_dual_stream_meta",
            "action": "轻仓",
            "policy": {"min_actions": 120, "gap": 0.005, "default": "agree"},
            "current_strategy": keyed_bucket("home"),
        }

        result = pe._apply_handicap_learning_strategy(
            base_risk(),
            {"target_strategy": strategy},
        )

        self.assertEqual(result["recommended_side"], "")
        self.assertIn("双流让球元策略", result["reason"])

    def test_dual_stream_meta_selects_performance_leader(self) -> None:
        strategy = {
            "strategy_kind": "handicap_dual_stream_meta",
            "action": "轻仓",
            "policy": {"min_actions": 120, "gap": 0.005, "default": "agree"},
            "stream_metrics": {
                "backup": {"actions": 120, "hits": 96},
                "current": {"actions": 120, "hits": 70},
            },
            "legacy_strategy": keyed_bucket("home"),
            "current_strategy": keyed_bucket("away"),
        }

        result = pe._apply_handicap_learning_strategy(
            base_risk(),
            {"target_strategy": strategy},
        )

        self.assertEqual(result["recommended_side"], "home")
        self.assertIn("来源=backup_perf_lead", result["reason"])

    def test_dual_stream_meta_can_use_saved_stream_side_maps(self) -> None:
        strategy = {
            "strategy_kind": "handicap_dual_stream_meta",
            "action": "轻仓",
            "policy": {"min_actions": 120, "gap": 0.005, "default": "agree"},
            "stream_metrics": {
                "backup": {"actions": 943, "hits": 697},
                "current": {"actions": 866, "hits": 591},
            },
            "legacy_side_by_match_id": {"m1": "home"},
            "current_side_by_match_id": {"m1": "away"},
            "current_strategy": keyed_bucket("away"),
        }

        result = pe._apply_handicap_learning_strategy(
            base_risk(),
            {"target_strategy": strategy},
            match_id="m1",
        )

        self.assertEqual(result["recommended_side"], "home")
        self.assertIn("legacy流为历史报告映射", result["reason"])


if __name__ == "__main__":
    unittest.main()
