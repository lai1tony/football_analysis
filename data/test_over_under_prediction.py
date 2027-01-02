from __future__ import annotations

import io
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

    def test_recent_form_details_are_sent_as_four_structured_groups(self) -> None:
        row = match_data()
        details = {
            key: {
                "team": "Alpha" if key.startswith("home") else "Beta",
                "venue": venue, "source": "500",
                "records": [{"competition": "TestCup", "date": "2026-12-20",
                             "home_team": "Alpha", "away_team": "Beta", "score": "3-1",
                             "handicap": "-0.5", "half_time": "2-0", "result": "胜",
                             "handicap_result": "赢", "over_under": "大"}],
                "summary": {"count": 1, "wins": 1, "draws": 0, "losses": 0,
                            "goals_for": 3, "goals_against": 1, "goal_difference": 2,
                            "win_rate": 100.0},
            }
            for key, venue in (("home_recent", "all"), ("away_recent", "all"),
                               ("home_home", "home"), ("away_away", "away"))
        }
        row["recent_form_details"] = json.dumps(details, ensure_ascii=False)
        with patch("prediction_engine._request_review_response", return_value={
            "content": '{"over_under":"over","reason":"逐场攻守依据"}',
        }) as request:
            result = pe.run_review_model_over_under_prediction(row, prediction_at="2026-12-26 12:00:00")
        self.assertEqual(result["status"], "completed")
        prompt = request.call_args.kwargs["messages"][1]["content"]
        supplied = json.loads(prompt.split("赛事采集数据：", 1)[1])
        self.assertEqual(supplied["recent_form_details"], details)
        for instruction in ("近5场", "实际有效场次", "半场", "历史大小", "本场即时盘口", "不重复加权",
                            "score/half_time 按该场主客队顺序", "result/handicap_result 按该组 team 视角",
                            "负为主队让球、正为主队受让", "不是大小球门槛", "加时或点球风险",
                            "不能直接当作90分钟总进球依据"):
            self.assertIn(instruction, prompt)

    def test_invalid_or_missing_recent_form_details_keep_legacy_prediction_working(self) -> None:
        for details in (None, "", "not-json", "[]", "null", "123"):
            row = match_data()
            if details is not None:
                row["recent_form_details"] = details
            with self.subTest(details=details), patch("prediction_engine._request_review_response", return_value={
                "content": '{"over_under":"under","reason":"已有摘要依据"}',
            }) as request:
                result = pe.run_review_model_over_under_prediction(row, prediction_at="2026-12-26 12:00:00")
                self.assertEqual(result["status"], "completed")
                prompt = request.call_args.kwargs["messages"][1]["content"]
                supplied = json.loads(prompt.split("赛事采集数据：", 1)[1])
                self.assertNotIn("recent_form_details", supplied)
                self.assertEqual(supplied["recent_form_home"], "主队近期6场进12球")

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

    def test_truncated_over_under_retries_with_more_output_tokens(self) -> None:
        row = match_data()
        quote = json.loads(row["over_under_summary"])
        quote["current_line"] = quote["quotes"][1]["current_line"] = 2.25
        row["over_under_summary"] = json.dumps(quote)
        attempts = []
        complete = '{"over_under":"under","reason":"预计总进球低于立博2.25球"}'

        def urlopen(request, timeout):
            payload = json.loads(request.data)
            attempts.append(payload)
            finished = payload["max_tokens"] > 3000 and "60字以内" in payload["messages"][0]["content"]
            choice = {
                "finish_reason": "stop" if finished else ("length" if len(attempts) == 1 else "max_tokens"),
                "message": {"content": complete if finished else '{"over_under":"over","reason":"未完成'},
            }
            return io.BytesIO(json.dumps({"choices": [choice]}).encode())

        with (
            patch.dict(os.environ, {
                "COLLECTION_REVIEW_MAX_TOKENS": "3000", "COLLECTION_REVIEW_REASONING_EFFORT": "xhigh",
            }),
            patch("config_service.urllib.request.urlopen", side_effect=urlopen),
            patch("config_service.time.sleep"),
        ):
            result = pe.run_review_model_over_under_prediction(
                row, prediction_at="2026-12-26 20:30:00", allow_historical=True,
            )
        self.assertEqual(result["status"], "completed", result["reason"])
        self.assertEqual(result["prediction"], "under")
        self.assertEqual(result["line"], 2.25)
        self.assertEqual(result["raw"], complete)
        self.assertEqual([p["max_tokens"] for p in attempts], [3000, 4096, 4096])
        for payload in attempts:
            self.assertEqual(payload["reasoning_effort"], "xhigh")
            self.assertEqual(payload["messages"][1], attempts[0]["messages"][1])
            self.assertNotIn("未完成", str(payload["messages"]))

    def test_truncated_over_under_never_uses_partial_predictions(self) -> None:
        choice = {"finish_reason": "length", "message": {"content": '{"over_under":"over","reason":"不完整"}'}}
        with (
            patch("config_service.urllib.request.urlopen", side_effect=[
                io.BytesIO(json.dumps({"choices": [choice]}).encode()) for _ in range(3)
            ]) as request,
            patch("config_service.time.sleep"),
        ):
            result = pe.run_review_model_over_under_prediction(match_data(), prediction_at="2026-12-26 12:00:00")
        self.assertEqual(request.call_count, 3)
        self.assertEqual(result["status"], "failed")
        self.assertIn("截断", result["reason"])
        self.assertEqual(result["prediction"], "")
        self.assertEqual(result["raw"], "")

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
