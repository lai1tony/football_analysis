import unittest
from contextlib import ExitStack
from unittest.mock import patch

from bs4 import BeautifulSoup

import app


class MatchSettlementLabelTests(unittest.TestCase):
    def render_label(self, hit, state, *, actual_result="away", side="home", outcome="home", feedback_exists=True, legacy=False, audit_run=False, handicap_actual_result=""):
        match = {
            "match_id": "M1", "issue": "26189", "match_no": "1", "league": "Test",
            "home_team": "Home", "away_team": "Away", "match_time": "2026-12-24 20:00:00",
            "actual_result": actual_result,
        }
        canonical = {
            "run_id": 7, "match_id": "M1", "created_at": "2026-12-24 19:00:00",
            "recommended_outcome": outcome, "handicap_recommended_side": side, "handicap_line": -0.5,
            "effective_action_source": "target_batch_strategy" if legacy else "review_model",
            "strategy_version": "legacy" if legacy else "review_model_v1",
        }
        feedback = {
            "hit_recommendation": hit, "handicap_settlement_state": state,
            "handicap_hit": int(state in {"full_win", "half_win"}),
            "handicap_actual_result": handicap_actual_result,
            "actual_result": actual_result, "settled_at": "2026-12-24 22:00:00",
        } if feedback_exists else None
        values = {
            "_ensure_db_initialized": None,
            "get_database_status": {"read_only": True, "message": ""},
            "list_matches_by_issue": [match], "list_issues": ["26189"],
            "get_match_analysis": None,
            "list_prediction_runs": [{**canonical, "run_id": 20, "recommended_outcome": "away"}] if audit_run else [],
            "get_canonical_prediction_run": canonical, "get_feedback_log": feedback,
            "list_pending_manual_review_runs": [], "get_collection_stats": {},
            "get_feedback_summary": {}, "build_sections": [],
        }
        with ExitStack() as stack:
            for name, value in values.items():
                stack.enter_context(patch.object(app, name, return_value=value))
            response = app.app.test_client().get("/?issue=26189&match_id=M1")
        self.assertEqual(response.status_code, 200)
        soup = BeautifulSoup(response.get_data(as_text=True), "html.parser")
        labels = [item.get_text(strip=True) for item in soup.select(".match-list .match-wdl-miss")]
        self.assertEqual(len(soup.select(".match-list .match-card-shell.wdl-missed")), 0)
        return labels

    def test_marks_each_missed_prediction_and_both_missed(self):
        for hit, state, expected in (
            (0, "full_win", "胜平负未命中"),
            (1, "full_loss", "让球盘未命中"),
            (1, "half_loss", "让球盘未命中"),
            (0, "full_loss", "全输"),
            (0, "half_loss", "全输"),
            (0, "push", "胜平负未命中"),
        ):
            with self.subTest(hit=hit, state=state):
                self.assertEqual(self.render_label(hit, state), [expected])

    def test_wins_and_push_are_not_marked_as_missed(self):
        for state in ("full_win", "half_win", "push", ""):
            with self.subTest(state=state):
                self.assertEqual(self.render_label(1, state), [])

    def test_unsettled_and_missing_feedback_are_not_marked(self):
        self.assertEqual(self.render_label(0, "full_loss", actual_result=""), [])
        self.assertEqual(self.render_label(0, "full_loss", feedback_exists=False), [])

    def test_missing_prediction_does_not_count_as_a_loss(self):
        self.assertEqual(self.render_label(0, "full_loss", side=""), ["胜平负未命中"])
        self.assertEqual(self.render_label(0, "full_loss", outcome=""), ["让球盘未命中"])

    def test_labels_legacy_predictions_too(self):
        self.assertEqual(self.render_label(0, "full_loss", legacy=True), ["全输"])

    def test_uses_canonical_settlement_instead_of_later_audit_run(self):
        self.assertEqual(self.render_label(0, "full_loss", audit_run=True), ["全输"])

    def test_legacy_missing_state_requires_a_known_non_push_result(self):
        self.assertEqual(self.render_label(1, "", handicap_actual_result="away"), ["让球盘未命中"])
        self.assertEqual(self.render_label(1, "", handicap_actual_result="push"), [])


if __name__ == "__main__":
    unittest.main()
