import json
import os
from datetime import datetime
from unittest.mock import patch

from bs4 import BeautifulSoup

import app
import collection_repository as db
import prediction_engine as pe
from test_feedback_backtest import TemporaryDatabaseTestCase
from test_over_under_prediction import match_data


class SingleMarketPredictionTests(TemporaryDatabaseTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(app, "_DB_INITIALIZED", True))
        self.enterContext(patch.dict(os.environ, {
            "LLM_REVIEW_ENABLED": "true", "COLLECTION_BASE_URL": "https://example.test",
            "COLLECTION_APIKEY": "test", "COLLECTION_MODEL": "review-test",
        }))
        self.clock = self.enterContext(patch.object(pe, "datetime", wraps=datetime))
        self.clock.now.return_value = datetime(2026, 12, 26, 12)
        self.request = self.enterContext(patch.object(pe, "_request_review_response"))
        self.client = app.app.test_client()
        self.data = {
            **dict.fromkeys(db.REQUIRED_ANALYSIS_FIELDS, "已采集"), **match_data(),
            "home_away_form": "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            "media_source_links": "", "collected_sources": "", "remarks": "",
        }
        self.insert_match("123", issue="20261226", match_time=self.data["match_time"])
        db.save_analysis(self.data)

    def predict(self, market, response):
        self.request.reset_mock()
        self.request.return_value = {"content": json.dumps(response)}
        result = self.client.post(f"/predict/123/{market}", data={"issue": "20261226"}, follow_redirects=True)
        self.assertEqual(result.status_code, 200)
        self.request.assert_called_once()
        self.assertIn("让球盘独立预测" if market == "handicap" else "大小球独立预测",
                      self.request.call_args.kwargs["messages"][0]["content"])
        return BeautifulSoup(result.data, "html.parser")

    def test_totals_first_then_handicap_keeps_one_run_and_no_wdl(self):
        page = self.predict("over_under", {"over_under": "over", "reason": "独立大球"})
        self.assertIn("独立大球", page.get_text())
        self.assertNotIn("平手", page.select(".prediction-metric-card")[1].get_text())
        original = db.list_prediction_runs("123")[0]
        self.assertEqual(original["handicap_recommended_side"], "")
        self.assertEqual(original["recommended_outcome"], "")
        page = self.predict("handicap", {"handicap_side": "away", "reason": "独立让球"})
        run, = db.list_prediction_runs("123")
        self.assertEqual(run["run_id"], original["run_id"])
        self.assertEqual(run["handicap_recommended_side"], "away")
        self.assertEqual(run["handicap_home_odds"], 0.88)
        self.assertEqual(run["over_under_prediction"], "over")
        self.assertEqual(run["over_under_line"], 2.75)
        self.assertEqual(run["recommended_outcome"], "")
        self.assertIn("独立让球", page.get_text())
        self.assertIn("独立大球", page.get_text())

    def test_repredict_one_market_after_full_run_leaves_other_results_intact(self):
        self.insert_match("456", issue="20261226", match_no="2")
        other_id = self.insert_run("456", issue="20261226", created_at="2026-12-26 12:00:00")
        other = dict(db.get_prediction_run(other_id))
        self.request.side_effect = [
            {"content": '{"wdl":3,"reason":"原赛果"}'},
            {"content": '{"handicap_side":"home","reason":"原让球"}'},
            {"content": '{"over_under":"under","reason":"原大小球"}'},
        ]
        run_id = pe.predict_match("123")["run_id"]
        self.request.side_effect = None
        original = dict(db.get_prediction_run(run_id))
        self.predict("handicap", {"handicap_side": "away", "reason": "改让球"})
        after = dict(db.get_prediction_run(run_id))
        for key, value in original.items():
            if not key.startswith("handicap_") and key not in {"llm_review_raw", "llm_summary", "final_report"}:
                self.assertEqual(after[key], value, key)
        self.assertEqual(json.loads(after["llm_review_raw"])["outcome"], json.loads(original["llm_review_raw"])["outcome"])
        self.assertNotIn("原让球", after["final_report"])
        self.assertEqual(after["handicap_recommended_side"], "away")
        self.predict("over_under", {"over_under": "over", "reason": "改大小球"})
        final = dict(db.get_prediction_run(run_id))
        for key, value in after.items():
            if not key.startswith("over_under_") and key != "final_report":
                self.assertEqual(final[key], value, key)
        self.assertEqual(final["over_under_prediction"], "over")
        self.assertEqual(dict(db.get_prediction_run(other_id)), other)

    def test_totals_only_settles_without_inventing_wdl_or_handicap(self):
        self.predict("over_under", {"over_under": "over", "reason": "独立大球"})
        run, = db.list_prediction_runs("123")
        pe.record_feedback(run["run_id"], "123", "home", "2-1")
        summary = db.get_feedback_summary("20261226")
        self.assertEqual(summary["review_model_matches"], 0)
        self.assertEqual(summary["review_model_handicap_samples"], 0)
        self.assertEqual(summary["review_model_over_under_hits"], 1)
        self.assertEqual(db.get_feedback_log(run["run_id"])["handicap_settlement_state"], "")
        page = self.client.get("/?match_id=123").get_data(as_text=True)
        self.assertNotIn("胜平负未命中", page)

    def test_totals_does_not_require_a_handicap_quote(self):
        db.save_analysis({**self.data, "asian_handicap_summary": ""})
        self.predict("over_under", {"over_under": "under", "reason": "独立小球"})
        self.assertEqual(db.list_prediction_runs("123")[0]["over_under_prediction"], "under")

    def test_recent_failures_list_the_failed_market_after_an_aborted_prediction(self):
        self.insert_match("456", issue="20261226", match_no="2")
        self.insert_match("789", issue="20261225")
        self.request.side_effect = [TimeoutError("timeout")]
        with self.assertRaises(RuntimeError):
            pe.predict_match("123")
        self.assertFalse(db.list_prediction_runs("123"))
        page = self.client.get("/?issue=20261226&match_id=456")
        card = BeautifulSoup(page.data, "html.parser").select_one("#recent-prediction")
        self.assertIn("1. Home vs Away", card.get_text())
        self.assertIn("胜平负预测失败", card.get_text())
        self.assertNotIn("让球", card.get_text())
        self.assertNotIn("大小球", card.get_text())
        self.assertEqual(card.select_one("a")["href"], "/?issue=20261226&match_id=123")
        other = self.client.get("/?issue=20261225")
        self.assertFalse(BeautifulSoup(other.data, "html.parser").select("#recent-prediction li"))

        self.request.side_effect = [{"content": '{"wdl":3,"reason":"主胜"}'}, TimeoutError("timeout")]
        pe.predict_issue("20261226", match_ids=["123"])
        page = self.client.get("/?issue=20261226")
        card = BeautifulSoup(page.data, "html.parser").select_one("#recent-prediction")
        self.assertIn("让球预测失败", card.get_text())
        self.assertNotIn("胜平负", card.get_text())
        self.request.side_effect = None
        page = self.predict("handicap", {"handicap_side": "away", "reason": "客队"})
        self.assertFalse(page.select("#recent-prediction li"))

    def test_recent_failures_group_markets_and_clear_on_individual_retry(self):
        page = self.predict("over_under", {"over_under": "away", "reason": "无效"})
        self.assertIn("大小球预测失败", page.select_one("#recent-prediction").get_text())
        page = self.predict("handicap", {"handicap_side": "draw", "reason": "无效"})
        rows = page.select("#recent-prediction li")
        self.assertEqual(len(rows), 1)
        self.assertIn("让球、大小球预测失败", rows[0].get_text())
        page = self.predict("over_under", {"over_under": "over", "reason": "大球"})
        self.assertEqual(page.select_one("#recent-prediction li span").get_text(), "让球预测失败")
        page = self.predict("handicap", {"handicap_side": "away", "reason": "客队"})
        self.assertFalse(page.select("#recent-prediction li"))
        self.assertIn("2026-12-26 12:00:00", page.select_one("#recent-prediction").get_text())

    def test_handicap_quote_failure_clears_on_recollection(self):
        db.save_analysis({**self.data, "asian_handicap_summary": "亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98"})
        with self.assertRaisesRegex(RuntimeError, "亚盘缺少真实单公司报价"):
            pe.predict_match("123")
        self.request.assert_not_called()
        page = self.client.get("/?issue=20261226")
        self.assertIn("让球预测失败", BeautifulSoup(page.data, "html.parser").select_one("#recent-prediction").get_text())
        db.save_failed_analysis("123", "采集失败：超时", "2026-12-26 12:10:00")
        page = self.client.get("/?issue=20261226")
        self.assertFalse(BeautifulSoup(page.data, "html.parser").select("#recent-prediction li"))

    def test_failed_retries_clear_only_the_selected_direction(self):
        self.predict("handicap", {"handicap_side": "home", "reason": "旧让球"})
        self.predict("over_under", {"over_under": "under", "reason": "原大小球"})
        page = self.predict("handicap", {"handicap_side": "draw", "reason": "错误方向"})
        run, = db.list_prediction_runs("123")
        self.assertEqual(run["handicap_recommended_side"], "")
        self.assertNotIn("旧让球", page.get_text())
        self.assertIn("原大小球", page.get_text())
        self.assertEqual(run["over_under_prediction"], "under")
        self.predict("handicap", {"handicap_side": "away", "reason": "新让球"})
        page = self.predict("over_under", {"over_under": "away", "reason": "错误方向"})
        run, = db.list_prediction_runs("123")
        self.assertEqual(run["handicap_recommended_side"], "away")
        self.assertEqual(run["over_under_prediction_status"], "failed")
        self.assertNotIn("原大小球", page.get_text())

    def test_post_kickoff_reruns_only_move_that_market_to_historical_stats(self):
        self.request.side_effect = [
            {"content": '{"wdl":3,"reason":"赛前主胜"}'},
            {"content": '{"handicap_side":"away","reason":"赛前客队"}'},
            {"content": '{"over_under":"under","reason":"赛前小球"}'},
        ]
        run_id = pe.predict_match("123")["run_id"]
        self.request.side_effect = None
        self.clock.now.return_value = datetime(2026, 12, 26, 23)
        self.predict("over_under", {"over_under": "over", "reason": "复盘大球"})
        pe.record_feedback(run_id, "123", "home", "2-1")
        summary = db.get_feedback_summary("20261226")
        self.assertEqual(summary["review_model_over_under_samples"], 0)
        self.assertEqual(summary["historical_review_over_under_hits"], 1)
        self.assertEqual(summary["review_model_handicap_samples"], 1)
        self.predict("handicap", {"handicap_side": "home", "reason": "复盘主队"})
        pe.record_feedback(run_id, "123", "home", "2-1")
        summary = db.get_feedback_summary("20261226")
        self.assertEqual(summary["review_model_handicap_samples"], 0)
        self.assertEqual(summary["historical_review_handicap_hits"], 1)
        self.assertEqual(summary["review_model_wdl_hits"], 1)
        self.assertEqual(summary["historical_review_matches"], 0)
