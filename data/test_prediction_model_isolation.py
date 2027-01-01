from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import current_only_handicap_strategy_search as handicap_strategy
import handicap_exact_block_walk_strategy as exact_block_walk_strategy
import prediction_engine as pe


def base_context() -> dict:
    row = {
        "match_id": "iso-1",
        "issue": "20260701",
        "home_team": "Alpha",
        "away_team": "Beta",
        "league": "Test League",
        "match_time": "2026-07-01 20:00",
        "betting_ratio_summary": "必发交易比 胜50% 平25% 负25%",
    }
    features = {
        "recent_home": {
            "matches": 6,
            "points_per_game": 2.0,
            "goal_diff_per_game": 0.8,
            "goals_for_per_game": 1.8,
            "goals_against_per_game": 1.0,
            "win_rate": 0.5,
        },
        "recent_away": {
            "matches": 6,
            "points_per_game": 1.0,
            "goal_diff_per_game": -0.4,
            "goals_for_per_game": 1.1,
            "goals_against_per_game": 1.5,
            "win_rate": 0.3,
        },
        "split": {
            "home_wins": 4,
            "home_draws": 1,
            "home_losses": 1,
            "home_gf": 10,
            "home_ga": 5,
            "home_ppg": 2.17,
            "away_wins": 1,
            "away_draws": 2,
            "away_losses": 3,
            "away_gf": 6,
            "away_ga": 9,
            "away_ppg": 0.83,
        },
        "lineup": {
            "data_available": 1,
            "home_availability": 0.95,
            "away_availability": 0.86,
            "home_absent_count": 1,
            "away_absent_count": 2,
            "home_doubtful_count": 0,
            "away_doubtful_count": 1,
        },
        "schedule": {
            "rest_advantage": 2.0,
            "schedule_gap": 1.0,
            "home_rest_days": 5.0,
            "away_rest_days": 3.0,
            "home_load_14": 2,
            "away_load_14": 3,
        },
        "h2h": {"matches": 4, "edge": 0.25},
        "h2h_edge": 0.25,
        "xg": {
            "coverage": 1,
            "home_xg_per_game": 1.7,
            "away_xg_per_game": 1.0,
            "home_xga_per_game": 0.9,
            "away_xga_per_game": 1.4,
        },
        "market_value": {"coverage": 1},
        "market_value_rating_gap": 80.0,
        "market_odds": {"home": 1.85, "draw": 3.45, "away": 4.6},
        "market_probs": {"home": 0.52, "draw": 0.28, "away": 0.20},
        "asian_handicap": {
            "initial_line": -0.25,
            "current_line": -0.25,
            "initial_home_odds": 1.90,
            "current_home_odds": 1.88,
            "initial_away_odds": 1.96,
            "current_away_odds": 1.98,
        },
        "rating_gap": 120.0,
        "motivation_signal": 0.0,
        "form_residual_gap": 0.45,
        "goal_diff_residual_gap": 0.55,
        "feature_snapshot_id": 1,
    }
    return {
        "row": row,
        "snapshot": {"snapshot_id": 1, "home_rating": 1600.0, "away_rating": 1480.0},
        "features": features,
        "quality": {"score": 0.86, "problems": [], "weight_adjustment": 0.96},
    }


class PredictionModelIsolationTests(unittest.TestCase):
    def test_handicap_and_score_do_not_call_outcome_model(self) -> None:
        context = base_context()
        with patch("prediction_engine.run_quant_model", side_effect=AssertionError("outcome quant leaked")):
            handicap = pe.predict_handicap_model(copy.deepcopy(context))
            score = pe.predict_score_model(copy.deepcopy(context), use_llm=False)

        self.assertIn(handicap["risk"]["recommended_side"], {"", "home", "away"})
        self.assertTrue(score["prediction"]["quant_score_candidates"])

    def test_score_does_not_call_handicap_model(self) -> None:
        context = base_context()
        with patch("prediction_engine.run_handicap_goal_model", side_effect=AssertionError("handicap leaked")):
            score = pe.predict_score_model(context, use_llm=False)

        self.assertTrue(score["prediction"]["score"])

    def test_handicap_does_not_call_score_model(self) -> None:
        context = base_context()
        with patch("prediction_engine.run_score_quant_model", side_effect=AssertionError("score leaked")):
            handicap = pe.predict_handicap_model(context)

        self.assertIn("home_cover_prob", handicap["risk"])

    def test_shared_context_has_no_model_outputs(self) -> None:
        context = base_context()
        forbidden = {
            "quant",
            "ml",
            "legacy",
            "blended",
            "algo_risk",
            "handicap_risk",
            "score_prediction",
            "recommended_outcome",
            "handicap_recommended_side",
            "predicted_score",
        }

        self.assertTrue(forbidden.isdisjoint(context.keys()))

    def test_wdl_strategy_uses_baseline_evidence_not_final_decisions(self) -> None:
        row = {
            "match_id": "wdl-evidence-1",
            "issue": "20260701",
            "league": "Test League",
            "market_home_prob": 0.34,
            "market_draw_prob": 0.31,
            "market_away_prob": 0.35,
            "market_odds_home": 2.2,
            "market_odds_draw": 3.2,
            "market_odds_away": 2.9,
            "final_home_prob": 0.61,
            "final_draw_prob": 0.21,
            "final_away_prob": 0.18,
            "ev_home": 0.03,
            "ev_draw": -0.04,
            "ev_away": -0.06,
            "predicted_score": "1-1",
            "handicap_home_cover_prob": 0.64,
            "handicap_away_cover_prob": 0.36,
            "handicap_recommended_side": "away",
            "recommended_outcome": "away",
            "algo_recommended_outcome": "home",
        }

        item = pe._wdl_strategy_item(row)

        self.assertEqual(item["context"]["recommended_pick"], "home")
        self.assertNotIn("handicap_pick", item["context"])
        self.assertNotIn("score_pick", item["context"])
        self.assertEqual(item["candidates"]["recommended"], "home")
        self.assertNotIn("handicap", item["candidates"])
        self.assertNotIn("score", item["candidates"])

    def test_wdl_strategy_is_unchanged_when_other_model_outputs_are_perturbed(self) -> None:
        base = {
            "match_id": "wdl-perturb",
            "market_home_prob": 0.50,
            "market_draw_prob": 0.28,
            "market_away_prob": 0.22,
            "market_odds_home": 2.10,
            "market_odds_draw": 3.20,
            "market_odds_away": 4.20,
            "final_home_prob": 0.52,
            "final_draw_prob": 0.27,
            "final_away_prob": 0.21,
            "calibrated_home_prob": 0.51,
            "calibrated_draw_prob": 0.28,
            "calibrated_away_prob": 0.21,
            "quality_score": 0.80,
            "algo_recommended_outcome": "home",
            "predicted_score": "1-0",
            "handicap_recommended_side": "home",
            "handicap_confidence": 0.90,
            "llm_review_decision": "keep",
        }
        perturbed = {
            **base,
            "predicted_score": "0-5",
            "handicap_recommended_side": "away",
            "handicap_confidence": 0.01,
            "handicap_line": 2.75,
            "llm_review_decision": "abstain",
        }
        first = pe._wdl_strategy_item(base)
        second = pe._wdl_strategy_item(perturbed)
        self.assertEqual(first["context"], second["context"])
        self.assertEqual(first["candidates"], second["candidates"])
        self.assertEqual(first["candidate_keys"], second["candidate_keys"])

    def test_handicap_runtime_row_is_unchanged_when_wdl_outputs_are_perturbed(self) -> None:
        base = {
            "match_id": "handicap-perturb",
            "handicap_line": -0.25,
            "handicap_home_odds": 0.92,
            "handicap_away_odds": 0.96,
            "final_home_prob": 0.60,
            "calibrated_home_prob": 0.62,
            "ev_home": 0.10,
            "recommendation": "主推",
            "llm_review_decision": "keep",
        }
        perturbed = {
            **base,
            "final_home_prob": 0.05,
            "calibrated_home_prob": 0.04,
            "ev_home": -0.50,
            "recommendation": "观望",
            "llm_review_decision": "abstain",
        }
        first = exact_block_walk_strategy._runtime_row(base, 0)
        second = exact_block_walk_strategy._runtime_row(perturbed, 0)
        self.assertEqual(first, second)

    def test_handicap_strategy_features_ignore_final_decisions(self) -> None:
        base_row = {
            "league": "Test League",
            "home_team": "Alpha",
            "away_team": "Beta",
            "match_time": "2026-07-01 20:00",
            "handicap_line": -0.25,
            "handicap_initial_line": -0.25,
            "handicap_home_cover_prob": 0.58,
            "handicap_away_cover_prob": 0.42,
            "handicap_home_odds": 1.9,
            "handicap_away_odds": 1.98,
            "handicap_confidence": 0.63,
            "quality_score": 0.84,
            "predicted_score_status": "completed",
            "predicted_score_model_name": "score-baseline",
        }
        home_final = {
            **base_row,
            "recommendation": "主推",
            "recommended_outcome": "home",
            "risk_level": "low",
            "algo_recommendation": "主推",
            "algo_recommended_outcome": "home",
            "algo_risk_level": "low",
            "handicap_recommendation": "轻仓",
            "handicap_recommended_side": "home",
        }
        away_final = {
            **base_row,
            "recommendation": "观望",
            "recommended_outcome": "away",
            "risk_level": "very_high",
            "algo_recommendation": "轻仓",
            "algo_recommended_outcome": "away",
            "algo_risk_level": "high",
            "handicap_recommendation": "观望",
            "handicap_recommended_side": "away",
        }

        self.assertEqual(
            handicap_strategy.categorical_feature_vector(home_final),
            handicap_strategy.categorical_feature_vector(away_final),
        )
        self.assertEqual(
            handicap_strategy.categorical_feature_vector(home_final, include_derived=False),
            handicap_strategy.categorical_feature_vector(away_final, include_derived=False),
        )

    def test_exact_block_walk_strategy_strips_wdl_score_and_final_strategy_fields(self) -> None:
        raw_row = {
            "issue": "20260710",
            "match_id": "exact-isolation-1",
            "handicap_line": -0.25,
            "handicap_home_cover_prob": 0.58,
            "handicap_away_cover_prob": 0.42,
            "recommendation": "主推",
            "recommended_outcome": "home",
            "algo_recommendation": "轻仓",
            "algo_recommended_outcome": "away",
            "effective_recommendation": "主推",
            "effective_stake_pct": 3.0,
            "effective_action_source": "target_batch_strategy",
            "handicap_recommendation": "轻仓",
            "handicap_recommended_side": "away",
            "handicap_reason": "final strategy",
            "handicap_actual_result": "home",
            "actual_score": "3-0",
            "predicted_score": "3-0",
            "quant_score_candidates": "[]",
            "predicted_score_status": "completed",
            "score_model_name": "score-baseline",
        }

        sanitized = exact_block_walk_strategy._runtime_row(raw_row, 0)
        altered = exact_block_walk_strategy._runtime_row(
            {
                **raw_row,
                "recommendation": "观望",
                "recommended_outcome": "draw",
                "algo_recommendation": "主推",
                "effective_action_source": "manual_override",
                "handicap_recommended_side": "home",
                "predicted_score": "0-4",
                "score_model_name": "other-score-model",
            },
            0,
        )

        self.assertEqual(sanitized["handicap_line"], -0.25)
        self.assertEqual(sanitized["handicap_home_cover_prob"], 0.58)
        self.assertEqual(sanitized, altered)
        for key in (
            "recommendation",
            "recommended_outcome",
            "algo_recommendation",
            "algo_recommended_outcome",
            "effective_recommendation",
            "effective_stake_pct",
            "effective_action_source",
            "handicap_recommendation",
            "handicap_recommended_side",
            "handicap_reason",
            "handicap_actual_result",
            "actual_score",
            "predicted_score",
            "quant_score_candidates",
            "predicted_score_status",
            "score_model_name",
        ):
            self.assertNotIn(key, sanitized)

    def test_score_history_sample_ignores_final_decisions(self) -> None:
        row = {
            "issue": "20260701",
            "match_id": "score-history-1",
            "actual_score": "2-1",
            "predicted_score": "1-0",
            "quant_score_candidates": "[]",
            "final_home_prob": 0.56,
            "final_draw_prob": 0.25,
            "final_away_prob": 0.19,
            "market_odds_home": 1.9,
            "market_odds_draw": 3.4,
            "market_odds_away": 4.1,
            "recommended_outcome": "home",
            "handicap_recommended_side": "home",
            "handicap_line": 0.25,
        }

        sample = pe._score_strategy_sample_from_run(row)

        self.assertEqual(sample["recommended_outcome"], "")
        self.assertEqual(sample["handicap_side"], "")
        self.assertEqual(sample["handicap_line"], 0.25)
        self.assertEqual(sample["handicap_line_bucket"], "0.25")


class OverUnderModelIsolationTests(unittest.TestCase):
    def test_recent_form_details_do_not_change_other_review_model_inputs(self) -> None:
        from test_over_under_prediction import match_data

        row = match_data()
        altered = {**row, "recent_form_details": '{"home_recent":{"records":[{"score":"8-0"}]}}'}
        original = pe.collection_service.collected_match_data(row)
        added = pe.collection_service.collected_match_data(altered)
        self.assertEqual(original, added)
        self.assertEqual(pe._build_review_model_prediction_prompt(original),
                         pe._build_review_model_prediction_prompt(added))

    def test_recent_form_details_extend_only_handicap_review_request(self) -> None:
        import json
        import os
        from test_over_under_prediction import match_data

        row = match_data()
        details = {
            key: {
                "team": team,
                "records": [{"date": "2026-12-25", "home_team": "Alpha", "away_team": "Beta",
                             "score": "2-1", "half_time": "1-0", "handicap": "-0.25",
                             "result": "胜", "handicap_result": "赢", "over_under": "大"}],
                "summary": {"count": 1, "goals_for": 2, "goals_against": 1},
            }
            for key, team in (("home_recent", "Alpha"), ("away_recent", "Beta"),
                              ("home_home", "Alpha"), ("away_away", "Beta"))
        }
        detailed_row = {**row, "recent_form_details": json.dumps(details, ensure_ascii=False)}
        forbidden = {field: "DO_NOT_SEND" for field in (
            "actual_result", "actual_score", "final_home_prob", "algo_recommended_outcome",
            "recommendation", "recommended_outcome", "handicap_recommended_side",
            "predicted_score", "score_candidates", "lambda_home",
        )}
        messages = []
        with (
            patch.dict(os.environ, {"COLLECTION_BASE_URL": "https://example.test",
                                   "COLLECTION_APIKEY": "test-key", "COLLECTION_MODEL": "test-model",
                                   "LLM_REVIEW_ENABLED": "true"}),
            patch("prediction_engine.run_quant_model", side_effect=AssertionError("outcome leaked")),
            patch("prediction_engine.run_handicap_goal_model", side_effect=AssertionError("handicap leaked")),
            patch("prediction_engine.run_score_quant_model", side_effect=AssertionError("score leaked")),
        ):
            for code, data in zip((3, 1, 0), (row, detailed_row, {**detailed_row, **forbidden})):
                with patch("prediction_engine._request_review_response", side_effect=[
                    {"content": json.dumps({"wdl": code, "reason": f"WDL_OUTPUT_{code}"})},
                    {"content": '{"handicap_side":"away","reason":"客队盘口更优"}'},
                ]) as request:
                    result = pe.run_review_model_prediction(data, prediction_at="2026-12-26 12:00:00")
                self.assertEqual(request.call_count, 2)
                self.assertEqual(result["handicap_recommended_side"], "away")
                messages.append([call.kwargs["messages"] for call in request.call_args_list])

        self.assertEqual(messages[0][0], messages[1][0])
        self.assertEqual(messages[1][0], messages[2][0])
        self.assertNotIn("recent_form_details", json.dumps(messages[1][0]))
        self.assertNotEqual(messages[0][1], messages[1][1])
        self.assertEqual(messages[1][1], messages[2][1])
        for pair in messages:
            for task_messages in pair:
                prompt = json.dumps(task_messages, ensure_ascii=False)
                self.assertNotIn("DO_NOT_SEND", prompt)
                for field in forbidden:
                    self.assertNotIn(f'"{field}"', prompt)
            self.assertNotIn("WDL_OUTPUT", json.dumps(pair[1]))
        for pair in messages[1:]:
            payload = json.loads(pair[1][1]["content"].partition("赛事采集数据：")[2])
            self.assertEqual(payload["recent_form_details"], details)

    def test_over_under_is_unchanged_when_other_predictions_are_perturbed(self) -> None:
        import os
        from test_over_under_prediction import match_data

        row = match_data()
        altered = {**row, "predicted_score": "0-9", "recommended_outcome": "home",
                   "handicap_recommended_side": "away", "final_home_prob": 0.99}
        prompts = []
        with (
            patch.dict(os.environ, {"COLLECTION_BASE_URL": "https://example.com",
                                   "COLLECTION_APIKEY": "test-key", "COLLECTION_MODEL": "test-model",
                                   "LLM_REVIEW_ENABLED": "true"}),
            patch("prediction_engine._request_review_response", return_value={
                "content": '{"over_under":"under","reason":"采集数据依据"}',
            }) as request,
            patch("prediction_engine.run_quant_model", side_effect=AssertionError("outcome leaked")),
            patch("prediction_engine.run_handicap_goal_model", side_effect=AssertionError("handicap leaked")),
            patch("prediction_engine.run_score_quant_model", side_effect=AssertionError("score leaked")),
        ):
            for data in (row, altered):
                result = pe.run_review_model_over_under_prediction(data, prediction_at="2026-12-26 12:00:00")
                self.assertEqual(result["status"], "completed")
                prompts.append(request.call_args.kwargs["messages"])
        self.assertEqual(prompts[0], prompts[1])


if __name__ == "__main__":
    unittest.main()
