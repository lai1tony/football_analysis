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
            "result_status": "settled", "result_synced_at": "2026-04-29 22:00:00",
        }]
        collection_repository.upsert_match_results([{
            **self.result_entries[0], "actual_result": "", "actual_score": "", "result_status": "",
        }])
        for item in (
            patch.object(prediction_engine, "fetch_issue_results", return_value=self.result_entries),
            patch.object(prediction_engine, "_fallback_result_from_match_row", return_value=self.result_entries[0]),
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
            patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
            patch.object(prediction_engine, "_fallback_result_from_match_row", return_value=None) as fetch_match,
            patch.object(prediction_engine, "predict_match") as predict,
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        fetch_issue.assert_not_called()
        fetch_match.assert_called_once()
        predict.assert_not_called()
        self.assertEqual(result["settled_count"], 0)
        self.assertEqual(result["skipped_count"], 1)

    def test_default_settlement_keeps_the_existing_prediction_without_predicting(self) -> None:
        with (
            patch.object(prediction_engine, "fetch_issue_results", return_value=self.result_entries) as fetch_issue,
            patch.object(prediction_engine, "predict_match") as predict,
        ):
            result = prediction_engine.settle_issue_results(self.issue)
        fetch_issue.assert_called_once_with(self.issue)
        predict.assert_not_called()
        self.assertEqual(result["settled_count"], 1)
        self.assertEqual(self.feedback_count(), 1)
        self.assertEqual(collection_repository.get_feedback_log(self.old_run_id)["hit_recommendation"], 0)

    def test_refresh_reuses_complete_result_without_fetching(self) -> None:
        collection_repository.upsert_match_results(self.result_entries)
        with (
            patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
            patch.object(prediction_engine, "_fallback_result_from_match_row") as fetch_match,
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=self.new_prediction) as model,
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        fetch_issue.assert_not_called()
        fetch_match.assert_not_called()
        model.assert_called_once()
        self.assertEqual(result["settled_count"], 1)
        self.assertEqual(collection_repository.get_match("M1")["actual_score"], "2-0")

    def test_refresh_fetches_only_the_match_missing_a_result(self) -> None:
        collection_repository.upsert_match_results(self.result_entries)
        self.insert_match("M2", issue=self.issue, match_no="2")
        missing_result = {**self.result_entries[0], "match_id": "M2"}

        def model(data, *, created_at, progress_callback=None):
            payload = self.prediction_payload(data["match_id"], issue=self.issue, created_at=created_at)
            return {"run_id": collection_repository.save_prediction_run(payload)}

        with (
            patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
            patch.object(prediction_engine, "_fallback_result_from_match_row", return_value=missing_result) as fetch_match,
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=model) as predicted,
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        fetch_issue.assert_not_called()
        fetch_match.assert_called_once()
        self.assertEqual(fetch_match.call_args.args[0]["match_id"], "M2")
        self.assertEqual(predicted.call_count, 2)
        self.assertEqual(result["settled_count"], 2)
        self.assertEqual(collection_repository.get_match("M2")["actual_score"], "2-0")

    def test_refresh_fetches_a_missing_score_or_outcome_once(self) -> None:
        for field in ("actual_score", "actual_result"):
            with self.subTest(field=field):
                collection_repository.upsert_match_results([{**self.result_entries[0], field: ""}])
                with (
                    patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
                    patch.object(prediction_engine, "_fallback_result_from_match_row", return_value=self.result_entries[0]) as fetch_match,
                    patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=self.new_prediction),
                ):
                    result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
                fetch_issue.assert_not_called()
                fetch_match.assert_called_once()
                self.assertEqual(result["settled_count"], 1)

    def test_refresh_preserves_complete_manual_result_without_fetching(self) -> None:
        collection_repository.upsert_match_results([{**self.result_entries[0], "result_status": "manual_override"}])
        with (
            patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
            patch.object(prediction_engine, "_fallback_result_from_match_row") as fetch_match,
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=self.new_prediction),
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        fetch_issue.assert_not_called()
        fetch_match.assert_not_called()
        self.assertEqual(result["settled_count"], 1)
        self.assertEqual(collection_repository.get_match("M1")["result_status"], "manual_override")

    def test_refresh_fetches_missing_manual_score_once(self) -> None:
        collection_repository.upsert_match_results([{
            **self.result_entries[0], "actual_score": "", "result_status": "manual_override",
        }])
        with (
            patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
            patch.object(prediction_engine, "_fallback_result_from_match_row", return_value=self.result_entries[0]) as fetch_match,
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=self.new_prediction),
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        fetch_issue.assert_not_called()
        fetch_match.assert_called_once()
        self.assertEqual(result["settled_count"], 1)
        self.assertEqual(collection_repository.get_match("M1")["actual_score"], "2-0")

    def test_refresh_keeps_manual_outcome_when_fetched_result_conflicts(self) -> None:
        collection_repository.upsert_match_results([{
            **self.result_entries[0], "actual_score": "", "result_status": "manual_override",
        }])
        conflicting = {**self.result_entries[0], "actual_result": "away", "actual_score": "0-2"}
        with (
            patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
            patch.object(prediction_engine, "_fallback_result_from_match_row", return_value=conflicting) as fetch_match,
            patch.object(prediction_engine, "predict_match", return_value={"run_id": self.old_run_id}),
            patch.object(prediction_engine, "record_feedback") as recorded,
        ):
            prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        fetch_issue.assert_not_called()
        fetch_match.assert_called_once()
        self.assertEqual(recorded.call_args.kwargs["actual_result"], "home")
        self.assertEqual(recorded.call_args.kwargs["actual_score"], "")
        self.assertEqual(collection_repository.get_match("M1")["result_status"], "manual_override")

    def test_refresh_does_not_fetch_or_predict_unselected_matches(self) -> None:
        collection_repository.upsert_match_results(self.result_entries)
        self.insert_match("M2", issue=self.issue, match_no="2")
        with (
            patch.object(prediction_engine, "fetch_issue_results") as fetch_issue,
            patch.object(prediction_engine, "_fallback_result_from_match_row") as fetch_match,
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=self.new_prediction) as model,
        ):
            result = prediction_engine.settle_issue_results(self.issue, match_ids=["M1"], refresh_prediction=True)
        fetch_issue.assert_not_called()
        fetch_match.assert_not_called()
        model.assert_called_once()
        self.assertEqual(result["settled_count"], 1)
        self.assertEqual(collection_repository.get_match("M2")["actual_result"], "")
