from __future__ import annotations

import unittest
from pathlib import Path

from bs4 import BeautifulSoup
from flask import Flask, render_template


class ReviewPredictionReasonDisplayTests(unittest.TestCase):
    def render_prediction(self, *, stale: bool = False) -> BeautifulSoup:
        app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
        app.jinja_env.globals["url_for"] = lambda endpoint, **values: f"/{endpoint}"
        prediction = {
            "run_id": 1,
            "created_at": "2026-12-24 18:00:00",
            "effective_action_source": "review_model",
            "recommended_outcome": "home",
            "handicap_recommended_side": "away",
            "handicap_line_label": "主队让一球半",
            "llm_review_reason": "主隊近期狀態支持主勝",
            "handicap_reason": "主隊讓一球半，客隊更可能贏盤",
            "handicap_prediction_stale": stale,
            "handicap_prediction_notice": "盘口已经更新，需要重新预测" if stale else "",
        }
        context = {
            "current": {
                "match_id": "M1", "home_team": "主队", "away_team": "客队",
                "collection_status": "success", "collection_warning_reason": "",
            },
            "latest_prediction": prediction,
            "canonical_prediction": None,
            "canonical_feedback": None,
            "prediction_runs": [prediction],
            "matches": [], "sections": [], "pending_manual_reviews": [],
            "selected_match_id": "M1", "selected_issue": "20261224",
            "available_match_ids": [], "issues": [], "stats": {},
            "review_model_feedback_summary": {}, "prediction_result_summary": {},
            "db_status": {"read_only": False}, "status_message": "", "status_level": "",
            "active_task_id": "", "show_select_matches": False, "selectable_matches": [],
            "selectable_error": "", "top_picks": [], "top_picks_summary": {},
            "app_version": "test",
        }
        with app.test_request_context("/"):
            html = render_template("index.html", **context)
        return BeautifulSoup(html, "html.parser")

    def test_current_and_history_show_each_reason_under_its_own_label(self) -> None:
        page = self.render_prediction()
        for selector in (".prediction-review-note", ".run-history-item"):
            with self.subTest(selector=selector):
                section = page.select_one(selector)
                for label, reason in (
                    ("胜平负依据", "主隊近期狀態支持主勝"),
                    ("让球依据", "主隊讓一球半，客隊更可能贏盤"),
                ):
                    text = section.find("strong", string=lambda value: value and label in value)
                    self.assertIsNotNone(text, f"缺少 {label}")
                    self.assertEqual(text.parent.get_text(strip=True), f"{label}：{reason}")

    def test_stale_prediction_keeps_notice_and_hides_old_reasons(self) -> None:
        page = self.render_prediction(stale=True)
        section = page.select_one(".prediction-review-note")
        self.assertIn("盘口已经更新，需要重新预测", section.get_text())
        self.assertNotIn("主隊近期狀態支持主勝", section.get_text())
        self.assertNotIn("主隊讓一球半，客隊更可能贏盤", page.select_one(".run-history-item").get_text())


if __name__ == "__main__":
    unittest.main()
