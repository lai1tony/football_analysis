from __future__ import annotations

from unittest.mock import patch

import collection_repository
import prediction_engine
import test_feedback_backtest as backtest


class HistoricalSettlementPredictionTests(backtest.TemporaryDatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.issue = "20260429"
        self.insert_match("M1", issue=self.issue)
        self.old_run_id = self.insert_run(
            "M1", issue=self.issue, created_at="2026-04-29 18:00:00",
            recommended_outcome="away",
        )
        prediction_engine.record_feedback(
            self.old_run_id, "M1", "away", "0-1", result_status="settled",
        )
        self.result_entries = [{
            "match_id": "M1", "actual_result": "home", "actual_score": "2-0",
            "result_source_url": "https://example.com/result",
        }]
        for item in (
            patch.object(prediction_engine, "fetch_issue_results", return_value=self.result_entries),
            patch.object(prediction_engine, "_fallback_result_from_match_row", return_value=None),
            patch.object(prediction_engine, "get_collection_failure_reason", return_value=""),
            patch("config_service.urllib.request.urlopen", side_effect=AssertionError("Unexpected network request")),
        ):
            item.start()
            self.addCleanup(item.stop)

    def new_prediction(self, data, *, created_at, progress_callback=None):
        self.assertEqual(data["actual_result"], "home")
        self.assertEqual(data["actual_score"], "2-0")
        self.assertEqual(self.feedback_count(), 0)
        payload = self.prediction_payload("M1", issue=self.issue, created_at=created_at)
        payload.update({
            "strategy_version": "review_model_post_match_v1",
            "handicap_strategy_version": "review_model_post_match_v1",
            "effective_action_source": "review_model",
            "handicap_recommended_side": "home", "handicap_line": -0.5,
            "over_under_line": 1.5, "over_under_prediction": "over",
            "over_under_prediction_status": "completed",
        })
        return {"run_id": collection_repository.save_prediction_run(payload)}

    def test_refresh_syncs_then_predicts_once_and_settles_the_new_run(self) -> None:
        events = []
        sync = prediction_engine.upsert_match_results
        feedback = prediction_engine.record_feedback

        def sync_results(results):
            events.append("sync")
            return sync(results)

        def predict(data, **kwargs):
            events.append("predict")
            return self.new_prediction(data, **kwargs)

        def settle(*args, **kwargs):
            events.append("settle")
            return feedback(*args, **kwargs)

        with (
            patch.object(prediction_engine, "upsert_match_results", side_effect=sync_results),
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=predict) as model,
            patch.object(prediction_engine, "record_feedback", side_effect=settle) as recorded,
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        self.assertEqual(events[:3], ["sync", "predict", "settle"])
        self.assertEqual(model.call_count, 1)
        self.assertEqual(result["settled_count"], 1)
        run_id = recorded.call_args.kwargs["prediction_run_id"]
        self.assertNotEqual(run_id, self.old_run_id)
        self.assertIsNone(collection_repository.get_prediction_run(self.old_run_id))
        self.assertEqual(self.feedback_count(), 1)
        self.assertEqual(collection_repository.get_feedback_log(run_id)["hit_recommendation"], 1)
        summary = collection_repository.get_feedback_summary(issues=[self.issue], include_historical_review=True)
        self.assertEqual(summary["review_model_matches"], 1)
        self.assertEqual(summary["review_model_wdl_hits"], 1)
        self.assertEqual(summary["review_model_handicap_hits"], 1)
        self.assertEqual(summary["review_model_over_under_hits"], 1)

    def test_failed_refresh_does_not_settle_or_keep_the_old_prediction(self) -> None:
        with (
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=RuntimeError("model unavailable")) as model,
            patch.object(prediction_engine, "record_feedback") as recorded,
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        self.assertEqual(model.call_count, 1)
        recorded.assert_not_called()
        self.assertEqual(result["result_synced_count"], 1)
        self.assertEqual(result["settled_count"], 0)
        self.assertEqual(result["skipped_count"], 1)
        self.assertEqual(self.feedback_count(), 0)
        self.assertIsNone(collection_repository.get_prediction_run(self.old_run_id))

    def test_missing_finished_result_does_not_predict(self) -> None:
        with (
            patch.object(prediction_engine, "fetch_issue_results", return_value=[]),
            patch.object(prediction_engine, "predict_match") as predict,
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        predict.assert_not_called()
        self.assertEqual(result["settled_count"], 0)
        self.assertEqual(result["skipped_count"], 1)

    def test_default_settlement_keeps_the_existing_prediction_without_predicting(self) -> None:
        with patch.object(prediction_engine, "predict_match") as predict:
            result = prediction_engine.settle_issue_results(self.issue)
        predict.assert_not_called()
        self.assertEqual(result["settled_count"], 1)
        self.assertEqual(self.feedback_count(), 1)
        self.assertEqual(collection_repository.get_feedback_log(self.old_run_id)["hit_recommendation"], 0)
