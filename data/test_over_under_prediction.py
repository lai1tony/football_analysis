from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import prediction_engine as pe


def match_data() -> dict:
    quote = {
        "source": "500", "bookmaker_id": "2", "bookmaker": "立博",
        "initial_line": 2.5, "initial_over_odds": 0.92, "initial_under_odds": 0.96,
        "current_line": 2.75, "current_over_odds": 0.90, "current_under_odds": 0.98,
        "quotes": [
            {
                "bookmaker": "Bet365",
                "initial_line": 2.5,
                "initial_over_odds": 0.92,
                "initial_under_odds": 0.96,
                "current_line": 2.75,
                "current_over_odds": 0.90,
                "current_under_odds": 0.98,
            },
            {
                "bookmaker": "立博",
                "initial_line": 2.5,
                "initial_over_odds": 0.91,
                "initial_under_odds": 0.97,
                "current_line": 2.75,
                "current_over_odds": 0.89,
                "current_under_odds": 0.99,
            },
        ],
        "captured_at": "2026-12-26 10:00:00", "kickoff_at": "2026-12-26 20:00:00",
        "source_url": "https://odds.500.com/fenxi/daxiao-123.shtml",
    }
    return {
        "match_id": "123", "issue": "20261226", "home_team": "Alpha", "away_team": "Beta",
        "match_time": "2026-12-26 20:00:00", "kickoff_at": "2026-12-26 20:00:00",
        "collected_at": "2026-12-26 10:00:00", "over_under_summary": json.dumps(quote),
        "recent_form_home": "主队近期6场进12球", "recent_form_away": "客队近期6场进8球",
        "betting_heat_summary": "真实采集热度", "collection_quality_summary": "真实质量说明",
        "asian_handicap_summary": "500亚盘单公司 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98",
        "actual_score": "9-9", "actual_result": "away", "predicted_score": "8-0",
        "recommended_outcome": "away", "handicap_recommended_side": "home",
    }


class OverUnderPredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = patch.dict(os.environ, {
            "COLLECTION_BASE_URL": "https://example.com/v1", "COLLECTION_APIKEY": "test-key",
            "COLLECTION_MODEL": "review-test", "LLM_REVIEW_ENABLED": "true",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_independent_request_uses_all_collected_data_and_actual_line(self) -> None:
        with patch("prediction_engine._request_review_response", return_value={
            "content": '{"over_under":"over","reason":"近期进攻活跃，预计超过实际盘口"}',
        }) as request:
            result = pe.run_review_model_over_under_prediction(
                match_data(), prediction_at="2026-12-26 12:00:00",
            )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["prediction"], "over")
        self.assertEqual(result["line"], 2.75)
        self.assertEqual(result["model_name"], "review-test")
        request.assert_called_once()
        prompt = request.call_args.kwargs["messages"][1]["content"]
        for value in ("主队近期6场进12球", "客队近期6场进8球", "真实采集热度", "真实质量说明", "2.75"):
            self.assertIn(value, prompt)
        self.assertIn("Bet365：初盘 2.5 球", prompt)
        self.assertIn("立博：初盘 2.5 球", prompt)
        self.assertIn("大球水位 0.9", prompt)
        for metadata in ("source_url", "captured_at", "media_source_links", "collected_sources"):
            self.assertNotIn(metadata, prompt)
        for field in ("actual_score", "actual_result", "predicted_score", "recommended_outcome", "handicap_recommended_side"):
            self.assertNotIn(field, prompt)

    def test_parser_rejects_invalid_outputs_and_model_supplied_lines(self) -> None:
        for payload in (
            {"over_under": "home", "reason": "依据"}, {"over_under": True, "reason": "依据"},
            {"over_under": "under", "reason": ""}, {"over_under": "over", "reason": 12},
            {"over_under": "over", "reason": "依据", "line": 2.5}, ["over"],
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                pe._parse_review_model_over_under_response(json.dumps(payload))

    def test_missing_invalid_late_and_post_kickoff_quotes_skip_request(self) -> None:
        for summary in ("", "{}", "not-json", "late", "post-kickoff"):
            row = match_data()
            if summary in {"late", "post-kickoff"}:
                quote = json.loads(row["over_under_summary"])
                quote["captured_at"] = "2026-12-26 13:00:00" if summary == "late" else "2026-12-26 20:00:00"
                row["over_under_summary"] = json.dumps(quote)
            else:
                row["over_under_summary"] = summary
            with self.subTest(summary=summary), patch("prediction_engine._request_review_response") as request:
                result = pe.run_review_model_over_under_prediction(row, prediction_at="2026-12-26 12:00:00")
                self.assertEqual(result["status"], "skipped")
                self.assertEqual(result["prediction"], "")
                request.assert_not_called()

    def test_disabled_model_and_wrong_match_quotes_skip_request(self) -> None:
        with patch.dict(os.environ, {"LLM_REVIEW_ENABLED": "false"}), patch("prediction_engine._request_review_response") as request:
            result = pe.run_review_model_over_under_prediction(match_data(), prediction_at="2026-12-26 12:00:00")
        self.assertEqual(result["status"], "skipped")
        request.assert_not_called()
        row = match_data()
        row["match_id"] = "456"
        with patch("prediction_engine._request_review_response") as request:
            result = pe.run_review_model_over_under_prediction(row, prediction_at="2026-12-26 12:00:00")
        self.assertEqual(result["status"], "skipped")
        request.assert_not_called()

    def test_request_and_configuration_failures_have_no_invented_prediction(self) -> None:
        with patch("prediction_engine._request_review_response", side_effect=RuntimeError("network unavailable")):
            result = pe.run_review_model_over_under_prediction(match_data(), prediction_at="2026-12-26 12:00:00")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["prediction"], "")
        self.assertEqual(result["line"], 2.75)
        with patch.dict(os.environ, {"COLLECTION_MODEL": ""}), patch("prediction_engine._request_review_response") as request:
            result = pe.run_review_model_over_under_prediction(match_data(), prediction_at="2026-12-26 12:00:00")
        self.assertEqual(result["status"], "failed")
        request.assert_not_called()

    def test_predict_match_sends_third_isolated_request_and_saves_result(self) -> None:
        with (
            patch("prediction_engine.init_db"), patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=match_data()),
            patch("prediction_engine.get_collection_failure_reason", return_value=""),
            patch("prediction_engine.collection_service.list_odds_snapshots_for_match", return_value=[]),
            patch("prediction_engine.save_prediction_run", return_value=7) as save,
            patch("prediction_engine.supersede_pending_manual_reviews"),
            patch("prediction_engine._request_review_response", side_effect=[
                {"content": '{"wdl":3,"reason":"主队胜平负依据"}'},
                {"content": '{"handicap_side":"away","reason":"独立让球依据"}'},
                {"content": '{"over_under":"under","reason":"独立大小球依据"}'},
            ]) as request,
            patch("prediction_engine.predict_outcome_model", side_effect=AssertionError("outcome model leaked")),
            patch("prediction_engine.predict_handicap_model", side_effect=AssertionError("handicap model leaked")),
            patch("prediction_engine.predict_score_model", side_effect=AssertionError("score model leaked")),
        ):
            result = pe._predict_match_with_review_model(match_data(), created_at="2026-12-26 12:00:00")
        self.assertEqual(request.call_count, 3)
        self.assertEqual(result["over_under_prediction"]["prediction"], "under")
        saved = save.call_args.args[0]
        self.assertEqual(saved["over_under_prediction"], "under")
        self.assertEqual(saved["over_under_line"], 2.75)
        self.assertEqual(saved["over_under_prediction_status"], "completed")
        self.assertEqual(saved["recommended_outcome"], "home")
        self.assertEqual(saved["handicap_recommended_side"], "away")
        self.assertIn("大小球", saved["final_report"])

    def test_third_request_failure_preserves_other_predictions(self) -> None:
        with (
            patch("prediction_engine.collection_service.list_odds_snapshots_for_match", return_value=[]),
            patch("prediction_engine.save_prediction_run", return_value=7) as save,
            patch("prediction_engine.supersede_pending_manual_reviews"),
            patch("prediction_engine._request_review_response", side_effect=[
                {"content": '{"wdl":3,"reason":"主队胜平负依据"}'},
                {"content": '{"handicap_side":"away","reason":"独立让球依据"}'},
                RuntimeError("model unavailable"),
            ]),
        ):
            result = pe._predict_match_with_review_model(match_data(), created_at="2026-12-26 12:00:00")
        saved = save.call_args.args[0]
        self.assertEqual(saved["recommended_outcome"], "home")
        self.assertEqual(saved["handicap_recommended_side"], "away")
        self.assertEqual(saved["over_under_prediction_status"], "failed")
        self.assertEqual(saved["over_under_prediction"], "")
        self.assertEqual(result["status_level"], "warning")


if __name__ == "__main__":
    unittest.main()
