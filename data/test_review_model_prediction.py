from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collection_repository
import prediction_engine


class ReviewModelPredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        clock = patch("prediction_engine.datetime", wraps=prediction_engine.datetime)
        mocked_clock = clock.start()
        mocked_clock.now.return_value = mocked_clock.fromisoformat("2026-12-20 12:00:00")
        self.addCleanup(clock.stop)
        cleanup = patch("prediction_engine.clear_prediction_runs", create=True)
        self.clear_prediction_runs = cleanup.start()
        self.addCleanup(cleanup.stop)
        self.row = {
            "match_id": "M1",
            "issue": "20261220",
            "league": "测试联赛",
            "match_no": "01",
            "match_time": "2026-12-20 20:00",
            "collected_at": "2026-12-20 10:00:00",
            "home_team": "主队",
            "away_team": "客队",
            "recent_form_home": "主队近期状态",
            "recent_form_away": "客队近期状态",
            "asian_handicap_summary": (
                "500亚盘单公司 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98"
            ),
            "actual_result": "home",
            "final_home_prob": 0.99,
            "algo_recommended_outcome": "away",
            "recommendation": "主推",
            "secret_algorithm_value": "DO_NOT_SEND",
        }

    def test_review_prompt_uses_only_collected_match_data(self) -> None:
        collected = {
            key: value
            for key, value in self.row.items()
            if key in {
                "match_id",
                "issue",
                "league",
                "match_no",
                "match_time",
                "home_team",
                "away_team",
                "recent_form_home",
                "recent_form_away",
            }
        }
        collected["asian_handicap_summary"] = (
            "500亚盘单公司 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98；"
            "盘口公司=立博；有效公司=7；提交公司=Bet365、立博；公司明细="
            "Bet365 初盘 0.91/主队让半球/0.93 -> 即时 0.89/主队让半球/0.95；"
            "立博 初盘 0.90/主队让半球/0.95 -> 即时 0.88/主队让半球/0.98；"
            "快照时间=2026-12-20 10:00:00；来源=500.com/yazhi"
        )
        collected["over_under_summary"] = json.dumps(
            {
                "bookmaker": "Bet365",
                "bookmaker_id": "3",
                "initial_line": 2.5,
                "initial_over_odds": 0.92,
                "initial_under_odds": 0.96,
                "current_line": 2.75,
                "current_over_odds": 0.90,
                "current_under_odds": 0.98,
                "source": "500",
                "source_url": "https://odds.500.com/fenxi/daxiao-123.shtml",
                "captured_at": "2026-12-20 10:00:00",
                "kickoff_at": "2026-12-20 20:00:00",
            },
            ensure_ascii=False,
        )
        with patch(
            "prediction_engine.collection_service.collected_match_data",
            return_value=collected,
        ) as mock_collected:
            with (
                patch.dict(
                    os.environ,
                    {
                        "COLLECTION_BASE_URL": "https://example.com/v1",
                        "COLLECTION_APIKEY": "test-key",
                        "COLLECTION_MODEL": "test-model",
                    },
                    clear=False,
                ),
                patch(
                    "prediction_engine._request_review_response",
                    side_effect=[
                        {"content": json.dumps({"wdl": 3, "reason": "主队胜率更优"}, ensure_ascii=False)},
                        {"content": json.dumps({"handicap_side": "home", "reason": "主队平手盘更优"}, ensure_ascii=False)},
                    ],
                ) as mock_request,
            ):
                result = prediction_engine.run_review_model_prediction(self.row)

        mock_collected.assert_called_once_with(self.row)
        self.assertEqual(mock_request.call_count, 2)
        outcome_prompt = mock_request.call_args_list[0].kwargs["messages"][1]["content"]
        self.assertIn("Bet365：初盘 2.5 球", outcome_prompt)
        self.assertNotIn("公司明细", outcome_prompt)
        self.assertNotIn("快照时间", outcome_prompt)
        self.assertNotIn("source_url", outcome_prompt)
        prompt = mock_request.call_args.kwargs["messages"][1]["content"]
        self.assertIn("主队近期状态", prompt)
        self.assertIn("asian_handicap_summary", prompt)
        self.assertIn("Bet365：初盘", prompt)
        self.assertIn("立博：初盘", prompt)
        self.assertIn("Bet365：初盘 2.5 球", prompt)
        self.assertIn("大球水位 0.9", prompt)
        self.assertIn("立博：初盘 主队让半球", prompt)
        for metadata in ("快照时间", "captured_at", "500.com", "提交公司=", "有效公司="):
            self.assertNotIn(metadata, prompt)
        self.assertNotIn("source_url", prompt)
        self.assertIn("按即时亚洲盘口结算后预测赢盘的一方", prompt)
        self.assertNotIn("DO_NOT_SEND", prompt)
        self.assertNotIn("algo_recommended_outcome", prompt)
        self.assertNotIn("actual_result", prompt)
        self.assertEqual(result["recommended_outcome"], "home")
        self.assertEqual(result["handicap_recommended_side"], "home")
        self.assertEqual(result["handicap_line"], 0.0)
        self.assertEqual(result["handicap_home_odds"], 0.88)
        self.assertEqual(result["handicap_away_odds"], 0.98)

    def test_handicap_prompt_anchors_reason_to_persisted_primary_quote(self) -> None:
        collected = {
            "home_team": "主队",
            "away_team": "客队",
            "asian_handicap_summary": (
                "500亚盘单公司 初盘 0.90/主队让球半/0.95"
                " -> 即时 0.88/主队让球半/0.98；盘口公司=立博；"
                "公司明细=Bet365 初盘 0.91/主队让球半/两球/0.93"
                " -> 即时 0.89/主队让球半/两球/0.95；"
                "立博 初盘 0.90/主队让球半/0.95"
                " -> 即时 0.88/主队让球半/0.98；"
                "快照时间=2026-12-20 10:00:00；来源=500.com/yazhi"
            ),
        }
        prompt = prediction_engine._build_review_model_handicap_prompt(collected)
        prompt_data = json.loads(prompt.split("赛事采集数据：", 1)[1])
        self.assertEqual(
            prompt_data["handicap_settlement_quote"],
            "立博：初盘 主队让球半（主队水位 0.9，客队水位 0.95）"
            " → 即时 主队让球半（主队水位 0.88，客队水位 0.98）",
        )
        self.assertIn("Bet365：初盘 主队让球半/两球", prompt_data["asian_handicap_summary"])
        result = prediction_engine._parse_review_model_prediction_payload(
            '{"wdl":3,"handicap_side":"home"}', collected,
        )
        self.assertEqual(result["handicap_line"], -1.5)
        self.assertEqual(result["handicap_home_odds"], 0.88)
        self.assertEqual(result["handicap_away_odds"], 0.98)

    def test_review_model_maps_only_the_supported_wdl_codes(self) -> None:
        collected = {
            "asian_handicap_summary": self.row["asian_handicap_summary"],
        }
        for code, expected in ((3, "home"), (1, "draw"), (0, "away")):
            with self.subTest(code=code):
                result = prediction_engine._parse_review_model_prediction_payload(
                    json.dumps(
                        {"wdl": code, "handicap_side": "away", "reason": "复核"},
                        ensure_ascii=False,
                    ),
                    collected,
                    model_name="test-model",
                )
                self.assertEqual(result["recommended_outcome"], expected)

    def test_review_model_rejects_invalid_wdl_and_handicap_side(self) -> None:
        collected = {
            "asian_handicap_summary": self.row["asian_handicap_summary"],
        }
        for payload in (
            {"wdl": 2, "handicap_side": "home"},
            {"wdl": True, "handicap_side": "home"},
            {"wdl": 3, "handicap_side": "draw"},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    prediction_engine._parse_review_model_prediction_payload(
                        json.dumps(payload, ensure_ascii=False),
                        collected,
                        model_name="test-model",
                    )

    def test_review_model_requires_parseable_collected_handicap_quotes(self) -> None:
        with self.assertRaisesRegex(ValueError, "亚盘"):
            prediction_engine._parse_review_model_prediction_payload(
                json.dumps({"wdl": 1, "handicap_side": "home"}, ensure_ascii=False),
                {"asian_handicap_summary": "暂无盘口"},
                model_name="test-model",
            )

    def test_review_model_preserves_collected_non_flat_handicap_line(self) -> None:
        summary = (
            "亚盘平均 初盘 0.90/平手/0.95 -> 即时 "
            "0.88/受平手/半球/0.98"
        )
        prediction = prediction_engine._parse_review_model_prediction_payload(
            json.dumps({"wdl": 1, "handicap_side": "away"}, ensure_ascii=False),
            {"asian_handicap_summary": summary},
        )
        self.assertEqual(prediction["handicap_line"], 0.25)

    def test_review_model_disabled_setting_blocks_prediction(self) -> None:
        with patch.dict(os.environ, {"LLM_REVIEW_ENABLED": "false"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "复核模型已关闭"):
                prediction_engine.run_review_model_prediction(self.row)

    def test_missing_model_configuration_fails_without_algorithm_fallback(self) -> None:
        with patch.dict(
            os.environ,
            {
                "COLLECTION_BASE_URL": "",
                "COLLECTION_APIKEY": "",
                "COLLECTION_MODEL": "",
            },
            clear=False,
        ):
            with patch("prediction_engine._request_review_response") as mock_request:
                with self.assertRaisesRegex(RuntimeError, "复核模型"):
                    prediction_engine.run_review_model_prediction(self.row)
        mock_request.assert_not_called()

    def test_complete_unreviewed_collection_can_continue_to_prediction(self) -> None:
        row = {**self.row, "collected_at": "2026-12-20 10:00"}
        expected = {"status_level": "success", "match_id": "M1"}
        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=row),
            patch("prediction_engine.get_collection_failure_reason", return_value=""),
            patch("prediction_engine._predict_match_with_review_model", return_value=expected) as predict,
            patch("prediction_engine.save_prediction_run") as mock_save,
        ):
            result = prediction_engine.predict_match("M1")

        self.assertEqual(result, expected)
        predict.assert_called_once()
        mock_save.assert_not_called()

    def test_review_model_prediction_uses_collected_data_and_skips_all_other_models(self) -> None:
        collected = {
            "match_id": "M1",
            "issue": "20261220",
            "home_team": "主队",
            "away_team": "客队",
            "asian_handicap_summary": self.row["asian_handicap_summary"],
        }
        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=self.row),
            patch("prediction_engine.get_collection_failure_reason", return_value=""),
            patch.dict(
                os.environ,
                {
                    "COLLECTION_BASE_URL": "https://example.com/v1",
                    "COLLECTION_APIKEY": "test-key",
                    "COLLECTION_MODEL": "test-model",
                },
                clear=False,
            ),
            patch(
                "prediction_engine.collection_service.collected_match_data",
                return_value=collected,
            ),
            patch(
                "prediction_engine._request_review_response",
                side_effect=[
                    {"content": json.dumps({"wdl": 1, "reason": "赛果倾向平局"}, ensure_ascii=False)},
                    {"content": json.dumps({"handicap_side": "away", "reason": "客队盘口更优"}, ensure_ascii=False)},
                ],
            ),
            patch("prediction_engine.save_prediction_run", return_value=20) as mock_save,
            patch("prediction_engine.supersede_pending_manual_reviews"),
            patch("prediction_engine.predict_outcome_model") as mock_outcome,
            patch("prediction_engine.predict_handicap_model") as mock_handicap,
            patch("prediction_engine.predict_score_model") as mock_score,
            patch("prediction_engine._apply_issue_production_strategies") as mock_strategy,
        ):
            result = prediction_engine.predict_match("M1")

        payload = mock_save.call_args.args[0]
        self.assertEqual(payload["recommended_outcome"], "draw")
        self.assertEqual(payload["handicap_recommended_side"], "away")
        self.assertEqual(payload["effective_action_source"], "review_model")
        self.assertEqual(payload["suggested_stake_pct"], 0.0)
        self.assertEqual(result["effective_stake_pct"], 0.0)
        mock_outcome.assert_not_called()
        mock_handicap.assert_not_called()
        mock_score.assert_not_called()
        mock_strategy.assert_not_called()

    def test_missing_collected_handicap_data_does_not_save_a_prediction(self) -> None:
        collected = {
            "match_id": "M1",
            "issue": "20261220",
            "home_team": "主队",
            "away_team": "客队",
            "asian_handicap_summary": "暂无盘口",
        }
        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=self.row),
            patch("prediction_engine.get_collection_failure_reason", return_value=""),
            patch.dict(
                os.environ,
                {
                    "COLLECTION_BASE_URL": "https://example.com/v1",
                    "COLLECTION_APIKEY": "test-key",
                    "COLLECTION_MODEL": "test-model",
                },
                clear=False,
            ),
            patch(
                "prediction_engine.collection_service.collected_match_data",
                return_value=collected,
            ),
            patch("prediction_engine._request_review_response") as mock_request,
            patch("prediction_engine.save_prediction_run") as mock_save,
        ):
            with self.assertRaisesRegex(RuntimeError, "亚盘"):
                prediction_engine.predict_match("M1")

        mock_request.assert_not_called()
        mock_save.assert_not_called()

    def test_review_model_prediction_path_persists_predictions_as_watch_only(self) -> None:
        collected = {
            key: value
            for key, value in self.row.items()
            if key in {
                "match_id",
                "issue",
                "league",
                "match_no",
                "match_time",
                "home_team",
                "away_team",
                "recent_form_home",
                "recent_form_away",
                "asian_handicap_summary",
            }
        }
        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=self.row),
            patch("prediction_engine.get_collection_failure_reason", return_value=""),
            patch.dict(
                os.environ,
                {
                    "COLLECTION_BASE_URL": "https://example.com/v1",
                    "COLLECTION_APIKEY": "test-key",
                    "COLLECTION_MODEL": "test-model",
                },
                clear=False,
            ),
            patch(
                "prediction_engine.collection_service.collected_match_data",
                return_value=collected,
            ),
            patch(
                "prediction_engine._request_review_response",
                side_effect=[
                    {"content": json.dumps({"wdl": 0, "reason": "客队赛果方向"}, ensure_ascii=False)},
                    {"content": json.dumps({"handicap_side": "away", "reason": "客队盘口方向"}, ensure_ascii=False)},
                ],
            ),
            patch("prediction_engine.save_prediction_run", return_value=19) as mock_save,
            patch("prediction_engine.supersede_pending_manual_reviews"),
            patch("prediction_engine.predict_outcome_model") as mock_outcome,
            patch("prediction_engine.predict_handicap_model") as mock_handicap,
            patch("prediction_engine.predict_score_model") as mock_score,
            patch("prediction_engine.generate_llm_summary") as mock_summary,
            patch("prediction_engine._ensure_feature_snapshot") as mock_snapshot,
            patch("prediction_engine.build_prediction_context") as mock_context,
            patch("prediction_engine._apply_issue_production_strategies") as mock_strategy,
        ):
            result = prediction_engine.predict_match("M1", apply_issue_strategy=True)

        payload = mock_save.call_args.args[0]
        self.assertEqual(payload["recommended_outcome"], "away")
        self.assertEqual(payload["handicap_recommended_side"], "away")
        self.assertEqual(payload["handicap_line"], 0.0)
        self.assertEqual(payload["handicap_home_odds"], 0.88)
        self.assertEqual(payload["handicap_away_odds"], 0.98)
        self.assertEqual(payload["recommendation"], "观望")
        self.assertEqual(payload["suggested_stake_pct"], 0.0)
        self.assertEqual(payload["handicap_recommendation"], "观望")
        self.assertEqual(payload["handicap_suggested_stake_pct"], 0.0)
        self.assertEqual(payload["effective_action_source"], "review_model")
        self.assertEqual(payload["strategy_version"], "review_model_v1")
        self.assertEqual(payload["handicap_strategy_version"], "review_model_v1")
        self.assertEqual(payload["llm_review_reason"], "客队赛果方向")
        self.assertEqual(payload["handicap_reason"], "客队盘口方向")
        self.assertIn("胜平负依据：客队赛果方向", payload["final_report"])
        self.assertIn("让球依据：客队盘口方向", payload["final_report"])
        self.assertFalse(mock_outcome.called)
        self.assertFalse(mock_handicap.called)
        self.assertFalse(mock_score.called)
        self.assertFalse(mock_summary.called)
        self.assertFalse(mock_snapshot.called)
        self.assertFalse(mock_context.called)
        self.assertFalse(mock_strategy.called)
        self.assertEqual(result["run_id"], 19)
        self.assertEqual(result["status_level"], "success")

    def test_review_model_batch_records_failures_without_running_issue_strategies(self) -> None:
        rows = [
            {
                "match_id": "M1",
                "issue": "20261220",
                "home_team": "主队一",
                "away_team": "客队一",
            },
            {
                "match_id": "M2",
                "issue": "20261220",
                "home_team": "主队二",
                "away_team": "客队二",
            },
        ]
        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.list_matches_by_issue", return_value=rows),
            patch("prediction_engine.get_collection_failure_reason", return_value=""),
            patch(
                "prediction_engine.predict_match",
                side_effect=[
                    RuntimeError("复核模型预测失败：无效 JSON"),
                    {"run_id": 2, "match_id": "M2"},
                ],
            ),
            patch("prediction_engine._apply_issue_production_strategies") as mock_strategies,
            patch("prediction_engine.apply_handicap_independent_shadow_to_issue") as mock_shadow,
        ):
            result = prediction_engine.predict_issue("20261220", use_llm=True)

        self.assertEqual(result["predicted_count"], 1)
        self.assertEqual(result["prediction_failed_count"], 1)
        self.assertEqual(result["prediction_failed_matches"][0]["match_id"], "M1")
        self.assertFalse(mock_strategies.called)
        self.assertFalse(mock_shadow.called)

    def test_issue_strategies_skip_review_model_prediction_rows(self) -> None:
        row = {
            "run_id": 11,
            "match_id": "M1",
            "issue": "20261220",
            "created_at": "2026-12-20 10:00:00",
            "effective_action_source": "review_model",
            "strategy_version": "review_model_v1",
            "handicap_strategy_version": "review_model_v1",
        }
        with (
            patch("prediction_engine._latest_issue_prediction_rows", return_value=[row]),
            patch("prediction_engine.get_feedback_log", return_value=None),
            patch("prediction_engine._wdl_strict_source_selector_action_rows") as mock_wdl,
            patch("prediction_engine.get_latest_executable_handicap_market_quotes") as mock_quotes,
            patch("prediction_engine.update_prediction_run_fields") as mock_update,
            patch("prediction_engine.save_strategy_shadow_run") as mock_shadow,
        ):
            prediction_engine.apply_target_batch_strategy_to_issue("20261220")
            prediction_engine.apply_handicap_transparent_market_rule_to_issue("20261220")

        mock_wdl.assert_called_once_with([], issue="20261220")
        mock_quotes.assert_not_called()
        mock_update.assert_not_called()
        mock_shadow.assert_not_called()


class ReviewModelRunPersistenceTests(unittest.TestCase):
    def test_prediction_payload_saves_with_non_null_learning_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            database_path = Path(tempdir) / "review_model.db"
            previous_active_path = collection_repository._ACTIVE_RW_PATH
            try:
                with (
                    patch.object(collection_repository, "PRIMARY_DB_PATH", database_path),
                    patch.object(
                        collection_repository,
                        "RECOVERY_DB_PATH",
                        database_path.with_name("recovery.db"),
                    ),
                    patch.object(collection_repository, "DB_PATH", database_path),
                    patch.object(
                        collection_repository,
                        "READONLY_PRIMARY_URI",
                        f"file:{database_path.as_posix()}?mode=ro&immutable=1",
                    ),
                ):
                    collection_repository._ACTIVE_RW_PATH = None
                    collection_repository.init_db()
                    collection_repository.upsert_matches(
                        [
                            {
                                "match_id": "M1",
                                "issue": "20261220",
                                "league": "",
                                "match_no": "",
                                "match_time": "",
                                "home_team": "Home",
                                "away_team": "Away",
                                "source_match_url": "",
                                "shuju_url": "",
                                "ouzhi_url": "",
                                "touzhu_url": "",
                                "list_odds_win": "",
                                "list_odds_draw": "",
                                "list_odds_loss": "",
                                "list_heat_win": "",
                                "list_heat_draw": "",
                                "list_heat_loss": "",
                                "sync_time": "",
                            }
                        ]
                    )
                    payload = prediction_engine._build_review_model_run_payload(
                        {
                            "match_id": "M1",
                            "issue": "20261220",
                            "home_team": "Home",
                            "away_team": "Away",
                        },
                        {
                            "wdl_code": 3,
                            "recommended_outcome": "home",
                            "handicap_recommended_side": "away",
                            "handicap_line": -0.25,
                            "handicap_initial_line": 0.0,
                            "handicap_home_odds": 1.90,
                            "handicap_away_odds": 1.95,
                            "handicap_initial_home_odds": 1.92,
                            "handicap_initial_away_odds": 1.92,
                            "reason": "collected data",
                            "model_name": "test-model",
                            "raw": "{}",
                        },
                        "2026-12-20 12:00:00",
                    )
                    run_id = collection_repository.save_prediction_run(payload)
                    saved = collection_repository.get_prediction_run(run_id)
                    self.assertIsNotNone(saved)
                    self.assertEqual(saved["learning_profile_id"], 0)
                    self.assertEqual(saved["recommended_outcome"], "home")
                    self.assertEqual(saved["handicap_recommended_side"], "away")
            finally:
                collection_repository._ACTIVE_RW_PATH = previous_active_path


if __name__ == "__main__":
    unittest.main()
