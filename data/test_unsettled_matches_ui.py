import unittest
from contextlib import ExitStack
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

from bs4 import BeautifulSoup

import app


class UnsettledMatchesUITests(unittest.TestCase):
    def render_card(self, matches, predictions=None, feedback=None, *, issue="26190"):
        predictions = predictions or {}
        feedback = feedback or {}
        scoped_matches = [row for row in matches if row["issue"] == issue]
        values = {
            "_ensure_db_initialized": None,
            "get_database_status": {"read_only": True, "message": ""},
            "list_issues": ["26190", "26189"],
            "get_match_analysis": scoped_matches[0],
            "list_prediction_runs": [],
            "get_collection_stats": {},
            "get_feedback_summary": {},
            "build_sections": [],
        }
        with ExitStack() as stack:
            for name, value in values.items():
                stack.enter_context(patch.object(app, name, return_value=value))
            list_matches = stack.enter_context(patch.object(
                app, "list_matches_by_issue",
                side_effect=lambda selected_issue: [
                    row for row in matches if not selected_issue or row["issue"] == selected_issue
                ],
            ))
            stack.enter_context(patch.object(
                app, "get_canonical_prediction_run",
                side_effect=lambda match_id: predictions.get(match_id),
            ))
            stack.enter_context(patch.object(
                app, "get_feedback_log", side_effect=lambda run_id: feedback.get(run_id),
            ))
            stack.enter_context(patch.object(app, "sync_matches"))
            stack.enter_context(patch.object(
                app, "_decorate_prediction_run", side_effect=lambda row, *args: row,
            ))
            response = app.app.test_client().get(
                f"/?issue={issue}&match_id={scoped_matches[0]['match_id']}"
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(all(call.args == (issue,) for call in list_matches.call_args_list))
        soup = BeautifulSoup(response.get_data(as_text=True), "html.parser")
        self.assertIsNotNone(soup.select_one(".summary-grid"))
        self.assertIn("最近预测", soup.get_text(" ", strip=True))
        card = soup.select_one("#unsettled-matches")
        self.assertIsNotNone(card, "最近预测右侧应显示本期未结算赛事卡片")
        return card

    def match(self, match_id, *, issue="26190", actual_result="home", result_status=""):
        return {
            "match_id": match_id, "issue": issue, "match_no": match_id[1:],
            "league": "Test", "home_team": f"Home {match_id}", "away_team": f"Away {match_id}",
            "match_time": "2026-12-30 20:00:00", "actual_result": actual_result,
            "result_status": result_status,
        }

    def prediction(self, match_id, run_id):
        return {
            "run_id": run_id, "match_id": match_id, "created_at": "2026-12-30 19:00:00",
            "recommended_outcome": "home", "handicap_recommended_side": "home",
            "strategy_version": "legacy", "handicap_strategy_version": "legacy",
        }

    def test_lists_missing_reasons_and_links_to_each_match_in_the_same_issue(self):
        matches = [
            self.match("M1", actual_result=""),
            self.match("M2"),
            self.match("M3", result_status="settled"),
            self.match("M4", actual_result=""),
        ]
        predictions = {match_id: self.prediction(match_id, run_id) for match_id, run_id in (
            ("M1", 1), ("M3", 3),
        )}
        card = self.render_card(matches, predictions)
        self.assertIn("本期未结算赛事 · 4 场", card.get_text(" ", strip=True))
        self.assertEqual([parse_qs(urlparse(link["href"]).query) for link in card.select("a")], [
            {"issue": ["26190"], "match_id": [match["match_id"]]} for match in matches
        ])
        text = card.get_text(" ", strip=True)
        self.assertIn("缺少赛果", text)
        self.assertIn("缺少可结算预测", text)
        self.assertIn("缺少结算反馈", text)
        self.assertIn("缺少赛果；缺少可结算预测", text)
        for match in matches:
            self.assertIn(f"{match['match_no']}. {match['home_team']} vs {match['away_team']}", text)

    def test_valid_latest_feedback_excludes_manual_and_old_match_status_rows(self):
        matches = [
            self.match("M1", result_status="manual_override"),
            self.match("M2", actual_result="", result_status=""),
        ]
        predictions = {match_id: self.prediction(match_id, run_id) for match_id, run_id in (
            ("M1", 1), ("M2", 2),
        )}
        feedback = {run_id: {"actual_result": "home", "settled_at": "2026-12-30 22:00:00"}
                    for run_id in (1, 2)}
        card = self.render_card(matches, predictions, feedback)
        self.assertIn("本期全部赛事已结算", card.get_text(" ", strip=True))
        self.assertEqual(card.select("a"), [])

    def test_invalid_feedback_and_feedback_for_old_prediction_do_not_hide_missing_settlement(self):
        matches = [self.match("M1"), self.match("M2")]
        predictions = {"M1": self.prediction("M1", 10), "M2": self.prediction("M2", 20)}
        feedback = {
            1: {"actual_result": "home", "settled_at": "2026-12-30 22:00:00"},
            20: {"actual_result": "", "settled_at": "2026-12-30 22:00:00"},
        }
        card = self.render_card(matches, predictions, feedback)
        self.assertIn("本期未结算赛事 · 2 场", card.get_text(" ", strip=True))
        self.assertEqual(card.get_text(" ", strip=True).count("缺少结算反馈"), 2)

    def test_card_only_contains_the_selected_issue(self):
        matches = [self.match("M1"), self.match("M2", issue="26189")]
        card = self.render_card(matches, issue="26189")
        text = card.get_text(" ", strip=True)
        self.assertIn("本期未结算赛事 · 1 场", text)
        self.assertIn("Home M2", text)
        self.assertNotIn("Home M1", text)
        self.assertEqual(parse_qs(urlparse(card.select_one("a")["href"]).query), {
            "issue": ["26189"], "match_id": ["M2"],
        })

    def test_collection_failures_are_excluded_from_the_list_and_count(self):
        matches = [
            {**self.match("M1"), "collection_status": "failed", "remarks": "采集失败：接口超时"},
            {**self.match("M2"), "collection_status": "success", "remarks": "采集失败：接口超时"},
            self.match("M3"),
        ]
        card = self.render_card(matches)
        self.assertIn("本期未结算赛事 · 1 场", card.get_text(" ", strip=True))
        self.assertEqual([parse_qs(urlparse(link["href"]).query)["match_id"] for link in card.select("a")], [["M3"]])
        self.assertNotIn("Home M1", card.get_text())
        self.assertNotIn("Home M2", card.get_text())

    def test_all_collection_failures_show_no_pending_review_without_claiming_settlement(self):
        matches = [{**self.match("M1"), "collection_status": "failed"}]
        card = self.render_card(matches)
        self.assertIn("本期未结算赛事 · 0 场", card.get_text(" ", strip=True))
        self.assertIn("本期无待复查未结算赛事", card.get_text())
        self.assertNotIn("本期全部赛事已结算", card.get_text())
        self.assertEqual(card.select("a"), [])

    def test_unreviewed_collection_remains_in_the_unsettled_list(self):
        matches = [{**self.match("M1"), "collection_status": "unreviewed"}]
        card = self.render_card(matches)
        self.assertIn("本期未结算赛事 · 1 场", card.get_text(" ", strip=True))
        self.assertEqual(parse_qs(urlparse(card.select_one("a")["href"]).query)["match_id"], ["M1"])


if __name__ == "__main__":
    unittest.main()
