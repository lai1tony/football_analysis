import io
import json
import os
import threading
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import app
import collection_repository
import prediction_engine
from test_feedback_backtest import TemporaryDatabaseTestCase
from test_over_under_prediction import match_data


class BatchPredictionConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = [
            {"match_id": key, "issue": "20270102", "home_team": key, "away_team": "Away"}
            for key in ("M1", "M2", "M3", "M4", "M5", "M6")
        ]
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("prediction_engine.init_db"))
        stack.enter_context(patch("prediction_engine.list_matches_by_issue", return_value=rows))
        stack.enter_context(patch(
            "prediction_engine.get_collection_failure_reason",
            side_effect=lambda row: "未采集" if row["match_id"] == "M4" else "",
        ))
        self.clear = stack.enter_context(patch("prediction_engine.clear_prediction_runs"))

    def test_web_batch_refills_three_slots_and_reports_in_order(self) -> None:
        first_three = threading.Barrier(3, timeout=3)
        next_started = threading.Event()
        guard = threading.Lock()
        active = peak = 0
        progress = []

        def predict(match_id, *, progress_callback, **kwargs):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                if match_id in ("M1", "M2", "M3"):
                    first_three.wait()
                if match_id in ("M1", "M2"):
                    self.assertTrue(next_started.wait(3))
                if match_id == "M5":
                    next_started.set()
                    raise RuntimeError("模型失败")
                progress_callback(current_step="单场处理中", message=match_id)
                return {"match_id": match_id}
            finally:
                with guard:
                    active -= 1

        selected = ["M1", "M2", "M3", "M4", "M5"]
        with patch("prediction_engine.predict_match", side_effect=predict) as calls:
            result = app._predict_issue_and_refresh_top_picks(
                "20270102", match_ids=selected, progress_callback=lambda **item: progress.append(item),
            )

        self.assertEqual(peak, 3)
        self.assertCountEqual([call.args[0] for call in calls.call_args_list], ["M1", "M2", "M3", "M5"])
        self.clear.assert_called_once_with("M4")
        self.assertEqual([row["match_id"] for row in result["results"]], selected)
        self.assertEqual(result["predicted_count"], 3)
        self.assertEqual([row["match_id"] for row in result["prediction_failed_matches"]], ["M5"])
        self.assertEqual([row["match_id"] for row in result["skipped_matches"]], ["M4"])
        completed = [event["completed_items"] for event in progress]
        self.assertEqual(completed, sorted(completed))
        self.assertEqual(set(completed), set(range(6)))
        for event in progress:
            if event["current_step"] == "单场处理中":
                self.assertEqual(event["current_item_label"], f"{event['message']} vs Away")

    def test_non_web_batches_stay_serial(self) -> None:
        for use_llm in (True, False):
            threads = []

            def predict(match_id, **kwargs):
                threads.append(threading.get_ident())
                return {"match_id": match_id}

            with (
                self.subTest(use_llm=use_llm),
                patch("prediction_engine.predict_match", side_effect=predict),
                patch("prediction_engine._apply_issue_production_strategies", return_value=({}, {})),
                patch("prediction_engine.apply_handicap_independent_shadow_to_issue"),
                patch("prediction_engine._issue_action_summary_message", return_value=""),
            ):
                prediction_engine.predict_issue("20270102", match_ids=["M1", "M2"], use_llm=use_llm)
                self.assertEqual(threads, [threading.get_ident()] * 2)


class BatchPredictionRequestTests(TemporaryDatabaseTestCase):
    def test_requests_overlap_across_matches_but_each_match_runs_in_order(self) -> None:
        rows = {}
        calls = {"Alpha": [], "Gamma": []}
        for match_id, team in zip(("123", "456"), calls):
            row = match_data()
            row.update(match_id=match_id, home_team=team)
            row["over_under_summary"] = row["over_under_summary"].replace("daxiao-123", f"daxiao-{match_id}")
            rows[match_id] = row
            self.insert_match(match_id, issue=row["issue"], home_team=team)

        both_started = threading.Barrier(2, timeout=3)
        answers = {"胜平负": {"wdl": 3}, "让球": {"handicap_side": "home"}, "大小球": {"over_under": "over"}}

        def urlopen(request, timeout):
            system, prompt = json.loads(request.data)["messages"]
            team = next(name for name in calls if name in prompt["content"])
            stage = next(name for name in answers if name in system["content"])
            calls[team].append(stage)
            if stage == "胜平负":
                both_started.wait()
            content = json.dumps({**answers[stage], "reason": "测试依据"})
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

        with (
            patch.dict(os.environ, {
                "COLLECTION_BASE_URL": "https://batch.example/v1", "COLLECTION_APIKEY": "test",
                "COLLECTION_MODEL": "test", "LLM_REVIEW_ENABLED": "true",
            }),
            patch("prediction_engine.get_match_analysis", side_effect=rows.__getitem__),
            patch("prediction_engine.get_collection_failure_reason", return_value=""),
            patch("prediction_engine.datetime", wraps=prediction_engine.datetime) as clock,
            patch("config_service._wait_for_request_slot") as pace,
            patch("config_service.urllib.request.urlopen", side_effect=urlopen),
        ):
            clock.now.return_value = clock.fromisoformat("2026-12-26 12:00:00")
            result = app._predict_issue_and_refresh_top_picks("20261226")

        self.assertEqual(result["predicted_count"], 2, result["prediction_failed_matches"])
        self.assertEqual([item["execution_status"] for item in result["results"]], ["executable"] * 2)
        self.assertEqual([call.args[1] for call in pace.call_args_list], [2.0] * 6)
        for row in rows.values():
            self.assertEqual(calls[row["home_team"]], ["胜平负", "让球", "大小球"])
            runs = collection_repository.list_prediction_runs(row["match_id"])
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["over_under_prediction"], "over")
