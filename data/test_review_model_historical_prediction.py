from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import prediction_engine


class HistoricalReviewModelPredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        config = patch.dict(os.environ, {
            "COLLECTION_BASE_URL": "https://example.com/v1",
            "COLLECTION_APIKEY": "test-key",
            "COLLECTION_MODEL": "test-model",
        })
        config.start()
        self.addCleanup(config.stop)
        enabled = patch("prediction_engine._llm_review_globally_enabled", return_value=True)
        enabled.start()
        self.addCleanup(enabled.stop)
        self.row = {
            "match_id": "M1", "issue": "26188", "match_no": "1",
            "home_team": "主队", "away_team": "客队",
            "match_time": "12-20 22:00", "kickoff_at": "2026-12-20 22:00:00",
            "collected_at": "2026-12-27 13:23:45",
            "asian_handicap_summary": (
                "500亚盘单公司 初盘 0.90/主队让半球/0.95 -> 即时 "
                "0.88/主队让半球/0.98；盘口公司=立博；有效公司=7；"
                "快照时间=2026-12-27 13:23:45；来源=500.com/yazhi"
            ),
            "actual_result": "away", "actual_score": "0-2",
        }

    def responses(self) -> list[dict[str, str]]:
        return [
            {"content": json.dumps({"wdl": 3, "reason": "主队状态占优"}, ensure_ascii=False)},
            {"content": json.dumps({"handicap_side": "home", "reason": "主隊盘口优势"}, ensure_ascii=False)},
        ]

    def test_default_mode_rejects_post_match_quotes_without_model_call(self) -> None:
        with patch("prediction_engine._request_review_response") as request:
            with self.assertRaisesRegex(RuntimeError, "赛前"):
                prediction_engine.run_review_model_prediction(self.row)
        request.assert_not_called()

    def test_explicit_historical_mode_predicts_without_sending_settlement_labels(self) -> None:
        with patch(
            "prediction_engine._request_review_response", side_effect=self.responses(),
        ) as request:
            result = prediction_engine.run_review_model_prediction(self.row, allow_historical=True)
        self.assertTrue(result["historical_analysis"])
        self.assertEqual(result["recommended_outcome"], "home")
        self.assertEqual(result["handicap_recommended_side"], "home")
        self.assertEqual(request.call_count, 2)
        for call in request.call_args_list:
            prompt = call.kwargs["messages"][1]["content"]
            self.assertNotIn("actual_result", prompt)
            self.assertNotIn("actual_score", prompt)

    def test_historical_mode_still_rejects_missing_or_invalid_times(self) -> None:
        for changes in (
            {"kickoff_at": "", "match_time": ""},
            {"collected_at": "", "asian_handicap_summary": self.row["asian_handicap_summary"].split("；快照时间=")[0]},
            {"kickoff_at": "2026-12-30 22:00:00", "asian_handicap_summary": self.row["asian_handicap_summary"].replace("2026-12-27 13:23:45", "invalid")},
        ):
            with self.subTest(changes=changes), patch("prediction_engine._request_review_response") as request:
                with self.assertRaises(RuntimeError):
                    prediction_engine.run_review_model_prediction({**self.row, **changes}, allow_historical=True)
                request.assert_not_called()

    def test_historical_payload_is_labelled_and_never_executable(self) -> None:
        prediction = {
            "historical_analysis": True, "wdl_code": 3,
            "recommended_outcome": "home", "handicap_recommended_side": "away",
            "handicap_line": -0.5, "handicap_initial_line": -0.5,
            "handicap_home_odds": 0.88, "handicap_away_odds": 0.98,
            "handicap_initial_home_odds": 0.90, "handicap_initial_away_odds": 0.95,
            "reason": "根据采集资料复盘", "model_name": "test-model", "raw": "{}",
        }
        payload = prediction_engine._build_review_model_run_payload(
            self.row, prediction, "2026-12-27 14:00:00",
        )
        self.assertEqual(payload["strategy_version"], "review_model_post_match_v1")
        self.assertEqual(payload["handicap_strategy_version"], "review_model_post_match_v1")
        self.assertEqual(payload["effective_action_source"], "review_model")
        self.assertIn("赛后复盘", payload["final_report"])
        self.assertIn("赛后复盘", payload["risk_level"])
        for field in ("recommendation", "handicap_recommendation", "effective_recommendation"):
            self.assertEqual(payload[field], "观望")
        for field in ("suggested_stake_pct", "handicap_suggested_stake_pct", "effective_stake_pct", "eligible", "handicap_eligible"):
            self.assertEqual(payload[field], 0)

    def test_historical_mode_rejects_future_quotes_and_kickoff(self) -> None:
        for changes in (
            {"asian_handicap_summary": self.row["asian_handicap_summary"].replace("2026-12-27", "2026-12-28")},
            {"kickoff_at": "2026-12-28 22:00:00"},
        ):
            with self.subTest(changes=changes), patch("prediction_engine._request_review_response") as request:
                with self.assertRaisesRegex(RuntimeError, "晚于预测时间"):
                    prediction_engine.run_review_model_prediction(
                        {**self.row, **changes}, allow_historical=True, prediction_at="2026-12-27 14:00:00",
                    )
                request.assert_not_called()

    def test_post_kickoff_prediction_with_prematch_quotes_is_historical(self) -> None:
        summary = self.row["asian_handicap_summary"].replace("2026-12-27 13:23:45", "2026-12-20 12:00:00")
        with (
            patch("prediction_engine.collection_service.list_odds_snapshots_for_match", return_value=[]),
            patch("prediction_engine.collection_service.build_asian_handicap_summary_from_snapshots", return_value=summary),
            patch("prediction_engine._request_review_response", side_effect=self.responses()),
            patch("prediction_engine.run_review_model_over_under_prediction", return_value={"status": "skipped"}),
            patch("prediction_engine.save_prediction_run", return_value=18) as save,
            patch("prediction_engine.supersede_pending_manual_reviews"),
        ):
            result = prediction_engine._predict_match_with_review_model(self.row, created_at="2026-12-27 14:00:00")
        self.assertEqual(save.call_args.args[0]["strategy_version"], "review_model_post_match_v1")
        self.assertEqual(result["execution_status"], "historical_analysis")

    def test_orchestration_rebuilds_historical_snapshot_and_saves_labelled_result(self) -> None:
        snapshots = [{
            "match_id": "M1", "market_type": market, "bookmaker": "立博",
            "captured_at": self.row["collected_at"], "kickoff_at": self.row["kickoff_at"],
            "source_url": "https://odds.500.com/fenxi/yazhi-M1.shtml", "is_executable": 0,
            "handicap_line": -0.5, "handicap_home_odds": home, "handicap_away_odds": away,
        } for market, home, away in (("handicap_opening", 0.90, 0.95), ("handicap", 0.88, 0.98))]
        original_builder = prediction_engine.collection_service.build_asian_handicap_summary_from_snapshots
        with (
            patch("prediction_engine.collection_service.list_odds_snapshots_for_match", return_value=snapshots),
            patch("prediction_engine.collection_service.build_asian_handicap_summary_from_snapshots", wraps=original_builder) as builder,
            patch("prediction_engine._request_review_response", side_effect=self.responses()) as request,
            patch("prediction_engine.run_review_model_over_under_prediction", return_value={"status": "skipped", "reason": "缺少大小球"}),
            patch("prediction_engine.save_prediction_run", return_value=18) as save,
            patch("prediction_engine.supersede_pending_manual_reviews"),
        ):
            result = prediction_engine._predict_match_with_review_model(self.row, created_at="2026-12-27 14:00:00")
        self.assertTrue(any(call.kwargs.get("allow_historical") for call in builder.call_args_list))
        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["run_id"], 18)
        self.assertEqual(save.call_args.args[0]["strategy_version"], "review_model_post_match_v1")
        self.assertIn("赛后复盘", result["status_message"])
        self.assertNotEqual(result["execution_status"], "executable")

    def test_orchestration_rejects_quote_captured_after_prediction_time(self) -> None:
        row = {
            **self.row,
            "collected_at": "2026-12-28 13:23:45",
            "asian_handicap_summary": self.row["asian_handicap_summary"].replace("2026-12-27", "2026-12-28"),
        }
        with (
            patch("prediction_engine.collection_service.list_odds_snapshots_for_match", return_value=[]),
            patch("prediction_engine._request_review_response") as request,
            patch("prediction_engine.save_prediction_run") as save,
        ):
            with self.assertRaisesRegex(RuntimeError, "晚于预测时间"):
                prediction_engine._predict_match_with_review_model(row, created_at="2026-12-27 14:00:00")
        request.assert_not_called()
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
