from __future__ import annotations

import json
import unittest

import handicap_independent_walk_forward_search as search


class IndependentHandicapSearchTests(unittest.TestCase):
    def test_search_space_includes_unrestricted_high_coverage_specs(self) -> None:
        candidates = search.specs()
        self.assertTrue(
            any(spec.target_share == 1.0 and spec.min_ev == -9.0 for spec in candidates)
        )

    def test_only_broad_logit_expands_model_training_windows(self) -> None:
        candidates = search.specs()
        broad_windows = {
            spec.training_window
            for spec in candidates
            if spec.model_kind == "broad_logit"
        }
        other_windows = {
            spec.training_window
            for spec in candidates
            if spec.model_kind != "broad_logit"
        }
        self.assertEqual(broad_windows, {0, 84, 120, 168, 240, 336, 480, 720})
        self.assertEqual(other_windows, {0})

    def test_model_training_rows_uses_only_the_latest_prior_rows(self) -> None:
        rows = [{"match_id": str(index)} for index in range(10)]
        self.assertEqual(search.model_training_rows(rows, 3), rows[-3:])
        self.assertIs(search.model_training_rows(rows, 0), rows)

    def test_feature_vector_ignores_results_and_other_model_outputs(self) -> None:
        row = {
            "handicap_line": -0.25,
            "handicap_initial_line": -0.5,
            "handicap_home_odds": 0.91,
            "handicap_away_odds": 0.93,
            "handicap_initial_home_odds": 0.88,
            "handicap_initial_away_odds": 0.96,
            "handicap_home_cover_prob": 0.56,
            "handicap_away_cover_prob": 0.44,
            "quality_score": 0.8,
            "handicap_confidence": 0.7,
            "actual_score": "3-0",
            "handicap_actual_result": "home",
            "predicted_score": "2-0",
            "final_home_prob": 0.9,
            "recommended_outcome": "home",
            "handicap_recommended_side": "home",
            "feature_payload": "{}",
        }
        altered = {
            **row,
            "actual_score": "0-4",
            "handicap_actual_result": "away",
            "predicted_score": "0-3",
            "final_home_prob": 0.01,
            "recommended_outcome": "away",
            "handicap_recommended_side": "away",
        }
        for family in ("market", "broad"):
            self.assertEqual(
                search.feature_vector(row, "home", family),
                search.feature_vector(altered, "home", family),
            )

    def test_threshold_uses_only_supplied_history(self) -> None:
        history = [0.1, 0.2, 0.3, 0.4, 0.5]
        threshold = search.historical_threshold(history, 0.60, 0)
        self.assertEqual(threshold, 0.3)
        self.assertEqual(search.historical_threshold([], 0.70, 0), float("-inf"))

    def test_row_decision_does_not_depend_on_current_issue_rank(self) -> None:
        history = [0.2, 0.4, 0.6, 0.8]
        threshold = search.historical_threshold(history, 0.50, 0)
        current_scores = [0.55, 0.95, 0.10]
        first_order = [value >= threshold for value in current_scores]
        second_order = [value >= threshold for value in reversed(current_scores)]
        self.assertEqual(first_order, list(reversed(second_order)))

    def test_handicap_native_settlement_probabilities_are_model_inputs(self) -> None:
        base_row = {
            "handicap_line": -0.25,
            "handicap_home_odds": 0.91,
            "handicap_away_odds": 0.93,
            "feature_payload": "{}",
            "handicap_settlement_probs": json.dumps(
                {
                    "home": {"full_win": 0.6, "full_loss": 0.4},
                    "away": {"full_win": 0.4, "full_loss": 0.6},
                }
            ),
        }
        altered = {
            **base_row,
            "handicap_settlement_probs": json.dumps(
                {
                    "home": {"full_win": 0.2, "full_loss": 0.8},
                    "away": {"full_win": 0.8, "full_loss": 0.2},
                }
            ),
        }
        self.assertNotEqual(
            search.feature_vector(base_row, "home", "market"),
            search.feature_vector(altered, "home", "market"),
        )

    def test_history_features_do_not_read_current_issue_results(self) -> None:
        history = [
            {
                "issue": "1",
                "league": "L",
                "handicap_line": -0.25,
                "handicap_initial_line": -0.25,
                "handicap_actual_result": "home",
            }
        ]
        current = {
            "issue": "2",
            "league": "L",
            "handicap_line": -0.25,
            "handicap_initial_line": -0.25,
            "handicap_actual_result": "home",
        }
        altered = {**current, "handicap_actual_result": "away"}
        self.assertEqual(
            search.history_feature_vector(history, current),
            search.history_feature_vector(history, altered),
        )

    def test_hashed_features_exclude_results_and_other_model_outputs(self) -> None:
        row = {
            "match_id": "a",
            "league": "L1",
            "home_team": "H",
            "away_team": "A",
            "handicap_line": -0.25,
            "handicap_initial_line": -0.5,
            "handicap_home_odds": 0.91,
            "handicap_away_odds": 0.93,
            "handicap_actual_result": "home",
            "actual_score": "2-0",
            "predicted_score": "1-0",
            "final_home_prob": 0.8,
            "recommended_outcome": "home",
            "handicap_recommended_side": "home",
            "feature_payload": "{}",
            "_strict_history_features": [0.1, 0.2],
        }
        altered = {
            **row,
            "match_id": "b",
            "handicap_actual_result": "away",
            "actual_score": "0-3",
            "predicted_score": "0-2",
            "final_home_prob": 0.01,
            "recommended_outcome": "away",
            "handicap_recommended_side": "away",
        }
        self.assertEqual(
            search.hashed_feature_dict(row, "home"),
            search.hashed_feature_dict(altered, "home"),
        )
        self.assertNotEqual(
            search.hashed_feature_dict(row, "home"),
            search.hashed_feature_dict({**row, "league": "L2"}, "home"),
        )

    def test_prediction_artifact_audit_recomputes_prior_thresholds(self) -> None:
        spec = search.Spec("test", "market_logit", "prob", 0.5, 0, -1.0, 5.0)
        rows = [
            {"issue": "1", "match_id": "a"},
            {"issue": "1", "match_id": "b"},
            {"issue": "2", "match_id": "c"},
        ]
        predictions = [
            {
                "issue": "1",
                "match_id": "a",
                "score": 0.2,
                "threshold_from_prior_rows": None,
                "training_sample_count": 0,
                "history_issue_count": 0,
            },
            {
                "issue": "1",
                "match_id": "b",
                "score": 0.8,
                "threshold_from_prior_rows": None,
                "training_sample_count": 0,
                "history_issue_count": 0,
            },
            {
                "issue": "2",
                "match_id": "c",
                "score": 0.5,
                "threshold_from_prior_rows": 0.8,
                "training_sample_count": 2,
                "history_issue_count": 1,
            },
        ]
        audit = search.audit_prediction_artifact(rows, predictions, spec)
        self.assertEqual(audit["prediction_count"], 3)
        self.assertTrue(audit["threshold_provenance_verified"])

    def test_prediction_artifact_audit_rejects_duplicate_match(self) -> None:
        spec = search.Spec("test", "market_logit", "prob", 0.5, 0, -1.0, 5.0)
        rows = [{"issue": "1", "match_id": "a"}, {"issue": "1", "match_id": "b"}]
        predictions = [
            {"issue": "1", "match_id": "a"},
            {"issue": "1", "match_id": "a"},
        ]
        with self.assertRaisesRegex(AssertionError, "duplicate match_id"):
            search.audit_prediction_artifact(rows, predictions, spec)

    def test_live_prediction_does_not_read_current_result(self) -> None:
        history = []
        for index in range(40):
            history.append(
                {
                    "issue": str(index // 10 + 1),
                    "match_id": f"h{index}",
                    "league": "L",
                    "handicap_line": -0.25,
                    "handicap_initial_line": -0.25,
                    "handicap_home_odds": 0.92,
                    "handicap_away_odds": 0.94,
                    "handicap_home_cover_prob": 0.55 if index % 2 == 0 else 0.45,
                    "handicap_away_cover_prob": 0.45 if index % 2 == 0 else 0.55,
                    "handicap_actual_result": "home" if index % 2 == 0 else "away",
                    "feature_payload": "{}",
                }
            )
        current = {
            "issue": "5",
            "match_id": "current",
            "league": "L",
            "handicap_line": -0.25,
            "handicap_initial_line": -0.25,
            "handicap_home_odds": 0.92,
            "handicap_away_odds": 0.94,
            "handicap_home_cover_prob": 0.56,
            "handicap_away_cover_prob": 0.44,
            "handicap_actual_result": "home",
            "feature_payload": "{}",
        }
        first = search.predict_live_rows(history, [current])
        second = search.predict_live_rows(
            history,
            [{**current, "handicap_actual_result": "away", "actual_score": "0-4"}],
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
