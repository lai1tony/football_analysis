from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import collection_repository
import prediction_engine
import test_feedback_backtest as backtest

fallback_result = prediction_engine._fallback_result_from_match_row


class HistoricalSettlementPerformanceTests(backtest.TemporaryDatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.issue = "20260429"
        self.result_entries = []
        for index in range(6):
            match_id = f"M{index + 1}"
            self.insert_match(match_id, issue=self.issue)
            run_id = self.insert_run(
                match_id, issue=self.issue, created_at="2026-04-29 18:00:00", recommended_outcome="away",
            )
            prediction_engine.record_feedback(run_id, match_id, "away", "0-1", result_status="settled")
            self.result_entries.append({
                "match_id": match_id, "actual_result": "home", "actual_score": "2-0",
                "result_source_url": "https://example.com/result",
                "result_status": "settled", "result_synced_at": "2026-04-29 22:00:00",
            })
        collection_repository.upsert_match_results([
            {**entry, "actual_result": "", "actual_score": "", "result_status": ""}
            for entry in self.result_entries
        ])
        for item in (
            patch.object(prediction_engine, "fetch_issue_results", return_value=self.result_entries),
            patch.object(prediction_engine, "_fallback_result_from_match_row", side_effect=lambda row: next(
                entry for entry in self.result_entries if entry["match_id"] == row["match_id"]
            )),
            patch.object(prediction_engine, "get_collection_failure_reason", return_value=""),
            patch("config_service.urllib.request.urlopen", side_effect=AssertionError("Unexpected network request")),
        ):
            item.start()
            self.addCleanup(item.stop)

    def new_prediction(self, data, *, created_at, progress_callback=None):
        self.assertTrue(collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.get())
        self.assertEqual(data["actual_result"], "home")
        payload = self.prediction_payload(data["match_id"], issue=self.issue, created_at=created_at)
        payload.update({
            "strategy_version": "review_model_post_match_v1",
            "handicap_strategy_version": "review_model_post_match_v1",
            "effective_action_source": "review_model",
            "handicap_recommended_side": "home", "handicap_line": -0.5,
            "over_under_line": 1.5, "over_under_prediction": "over",
            "over_under_prediction_status": "completed",
        })
        return {"run_id": collection_repository.save_prediction_run(payload)}

    def test_history_overlaps_three_matches_and_skips_repeated_db_work(self) -> None:
        barrier = threading.Barrier(3)
        guard = threading.Lock()
        active = 0
        peak = 0

        def model(data, **kwargs):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait(timeout=3)
                return self.new_prediction(data, **kwargs)
            finally:
                with guard:
                    active -= 1

        with (
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=model) as predicted,
            patch.object(prediction_engine, "init_db", wraps=collection_repository.init_db) as initialize,
            patch.object(prediction_engine, "get_feedback_summary", side_effect=AssertionError("Per-match full summary")) as summary,
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        self.assertEqual(result["settled_count"], 6)
        self.assertEqual(result["skipped_count"], 0)
        self.assertEqual(predicted.call_count, 6)
        self.assertEqual(peak, 3)
        self.assertEqual(initialize.call_count, 1)
        summary.assert_not_called()
        self.assertFalse(collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.get())
        self.assertEqual(self.feedback_count(), 6)

    def test_same_match_history_workers_are_serialized(self) -> None:
        guard = threading.Lock()
        active = 0
        peak = 0

        def model(data, **kwargs):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.03)
                return self.new_prediction(data, **kwargs)
            finally:
                with guard:
                    active -= 1

        row = collection_repository.get_match_analysis("M1")
        result_map = {entry["match_id"]: entry for entry in self.result_entries}
        with patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=model) as predicted:
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(
                    prediction_engine._settle_historical_match, "M1", row,
                    issue_text=self.issue, result_map=result_map,
                ) for _ in range(2)]
                outcomes = [future.result(timeout=5) for future in futures]
        self.assertEqual(peak, 1)
        self.assertEqual(predicted.call_count, 2)
        self.assertEqual([outcome["settled_count"] for outcome in outcomes], [1, 1])
        self.assertEqual(self.feedback_count(), 6)

    def test_history_initialization_uses_the_database_guard_and_resets_scope(self) -> None:
        def initialize():
            self.assertTrue(collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.get())
            collection_repository.init_db()

        with (
            patch.object(prediction_engine, "init_db", side_effect=initialize) as initialized,
            patch.object(prediction_engine, "_predict_match_with_review_model", side_effect=self.new_prediction),
        ):
            result = prediction_engine.settle_issue_results(self.issue, refresh_prediction=True)
        self.assertEqual(result["settled_count"], 6)
        self.assertEqual(initialized.call_count, 1)
        self.assertFalse(collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.get())

    def test_failed_worker_resets_scope_and_releases_its_slot(self) -> None:
        def fail(*args, **kwargs):
            self.assertTrue(collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.get())
            raise RuntimeError("sync failed")

        with ThreadPoolExecutor(max_workers=1) as executor:
            with patch.object(prediction_engine, "_settle_match_row", side_effect=fail):
                future = executor.submit(
                    prediction_engine._settle_historical_match, "M1", {},
                    issue_text=self.issue, result_map={},
                )
                with self.assertRaisesRegex(RuntimeError, "sync failed"):
                    future.result(timeout=3)
            self.assertFalse(executor.submit(collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.get).result(timeout=3))
            with patch.object(prediction_engine, "_settle_match_row", return_value={"settled_count": 1}):
                result = executor.submit(
                    prediction_engine._settle_historical_match, "M1", {},
                    issue_text=self.issue, result_map={},
                ).result(timeout=3)
            self.assertEqual(result["settled_count"], 1)

    def test_history_fallback_fetches_stay_serial(self) -> None:
        guard = threading.Lock()
        active = 0
        peak = 0

        def fetch(url):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.03)
                return {"actual_result": "home", "actual_score": "2-0"}
            finally:
                with guard:
                    active -= 1

        def collect():
            token = collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.set(True)
            try:
                return fallback_result({"match_id": "M1", "shuju_url": "https://example.com/match"})
            finally:
                collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.reset(token)

        with patch.object(prediction_engine, "fetch_result_from_match_url", side_effect=fetch):
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(lambda _: collect(), range(2)))
        self.assertEqual(peak, 1)
        self.assertEqual([result["actual_score"] for result in results], ["2-0", "2-0"])

    def test_default_settlement_stays_serial_and_keeps_original_db_work(self) -> None:
        owner = threading.get_ident()
        threads = []
        original = prediction_engine.record_feedback

        def record(*args, **kwargs):
            self.assertFalse(collection_repository.HISTORICAL_SETTLEMENT_ACTIVE.get())
            threads.append(threading.get_ident())
            return original(*args, **kwargs)

        with (
            patch.object(prediction_engine, "predict_match") as predicted,
            patch.object(prediction_engine, "record_feedback", side_effect=record),
            patch.object(prediction_engine, "init_db", wraps=collection_repository.init_db) as initialize,
            patch.object(prediction_engine, "get_feedback_summary", wraps=collection_repository.get_feedback_summary) as summary,
        ):
            result = prediction_engine.settle_issue_results(self.issue)
        predicted.assert_not_called()
        self.assertEqual(result["settled_count"], 6)
        self.assertEqual(threads, [owner] * 6)
        self.assertEqual(initialize.call_count, 7)
        self.assertEqual(summary.call_count, 6)
