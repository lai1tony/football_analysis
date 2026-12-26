import unittest
from contextlib import ExitStack
from unittest.mock import patch

import app as web_app_module


class HandicapDisplaySourceTests(unittest.TestCase):
    def setUp(self):
        self.run = {
            "run_id": 1,
            "match_id": "M1",
            "created_at": "2026-12-24 10:00:00",
            "handicap_line": 0.5,
            "handicap_initial_line": 0.0,
            "handicap_home_odds": 0.90,
            "handicap_away_odds": 0.95,
            "handicap_recommended_side": "home",
            "handicap_recommendation": "观望",
            "handicap_suggested_stake_pct": 0.0,
            "suggested_stake_pct": 0.0,
            "effective_action_source": "review_model",
            "strategy_version": "review_model_v1",
            "handicap_strategy_version": "review_model_v1",
            "recommended_outcome": "home",
        }
        self.summary = "500亚盘单公司 初盘 0.90/平手/0.95 -> 即时 0.88/主队让半球/0.98；盘口公司=立博"
        self.analysis = {
            "match_id": "M1",
            "issue": "26189",
            "home_team": "主队",
            "away_team": "客队",
            "kickoff_at": "2026-12-24 20:00:00",
            "collected_at": "2026-12-24 11:00:00",
            "asian_handicap_summary": self.summary,
            "actual_result": "",
        }

    def decorate(self, run=None, analysis=None, snapshot_summary=""):
        with (
            patch.object(web_app_module, "list_odds_snapshots_for_match", return_value=[], create=True),
            patch.object(web_app_module, "build_asian_handicap_summary_from_snapshots", return_value=snapshot_summary, create=True),
        ):
            return web_app_module._decorate_prediction_run(run or self.run, self.analysis if analysis is None else analysis)

    def test_changed_quote_marks_old_prediction_stale_without_rewriting_it(self):
        original = dict(self.run)
        displayed = self.decorate()
        self.assertTrue(displayed["handicap_prediction_stale"])
        self.assertEqual(displayed["handicap_display_line_label"], "主队让半球")
        self.assertEqual(displayed["handicap_display_home_odds"], 0.88)
        self.assertEqual(displayed["handicap_display_away_odds"], 0.98)
        self.assertEqual(displayed["handicap_display_side_label"], "待重新预测")
        self.assertEqual(displayed["handicap_display_bookmaker"], "立博")
        for field in ("handicap_line", "handicap_recommended_side", "handicap_home_odds", "handicap_away_odds", "suggested_stake_pct", "handicap_suggested_stake_pct"):
            self.assertEqual(displayed[field], original[field])
        self.assertEqual(self.run, original)

    def test_illegal_old_average_uses_complete_snapshot_quote(self):
        run = {**self.run, "handicap_line": -0.625}
        displayed = self.decorate(run, snapshot_summary=self.summary.replace("主队让半球", "主队受让半球/一球"))
        self.assertTrue(displayed["handicap_prediction_stale"])
        self.assertEqual(displayed["handicap_display_line_label"], "主队受让半球/一球")
        self.assertEqual(displayed["handicap_line"], -0.625)

    def test_matching_quote_and_new_prediction_keep_saved_direction(self):
        run = {**self.run, "created_at": "2026-12-24 12:00:00", "handicap_line": -0.5, "handicap_home_odds": 0.88, "handicap_away_odds": 0.98}
        displayed = self.decorate(run)
        self.assertFalse(displayed["handicap_prediction_stale"])
        self.assertEqual(displayed["handicap_display_line_label"], "主队让半球")
        self.assertEqual(displayed["handicap_display_side_label"], "主队")

    def test_settled_history_keeps_its_prediction_quote(self):
        displayed = self.decorate(analysis={**self.analysis, "actual_result": "home"})
        self.assertFalse(displayed["handicap_prediction_stale"])
        self.assertEqual(displayed["handicap_display_line_label"], "主队受让半球")
        self.assertEqual(displayed["handicap_display_home_odds"], 0.90)

    def test_post_kickoff_collection_without_prematch_snapshots_stays_pending(self):
        analysis = {**self.analysis, "collected_at": "2026-12-24 21:00:00"}
        for line in (-0.625, 0.5):
            with self.subTest(line=line):
                displayed = self.decorate({**self.run, "handicap_line": line}, analysis=analysis)
                self.assertTrue(displayed["handicap_prediction_stale"])
                self.assertEqual(displayed["handicap_display_line_label"], "盘口待补充")
                self.assertIsNone(displayed["handicap_display_home_odds"])
                self.assertIsNone(displayed["handicap_display_away_odds"])
                self.assertEqual(displayed["handicap_display_bookmaker"], "")

    def test_embedded_prematch_capture_survives_later_collection_timestamp(self):
        analysis = {**self.analysis, "collected_at": "2026-12-24 21:00:00", "asian_handicap_summary": self.summary + "；快照时间=2026-12-24 11:00:00"}
        displayed = self.decorate({**self.run, "handicap_line": -0.625}, analysis=analysis)
        self.assertTrue(displayed["handicap_prediction_stale"])
        self.assertEqual(displayed["handicap_display_line_label"], "主队让半球")

    def test_repository_row_without_kickoff_uses_match_time(self):
        analysis = {**self.analysis, "match_time": "2026-12-24 20:00:00"}
        del analysis["kickoff_at"]
        displayed = self.decorate(analysis=analysis, snapshot_summary=self.summary)
        self.assertTrue(displayed["handicap_prediction_stale"])
        self.assertEqual(displayed["handicap_display_line_label"], "主队让半球")

    def test_unknown_and_average_lines_never_display_as_flat_or_decimal(self):
        for line in (None, "", "unknown", -0.625, float("nan")):
            with self.subTest(line=line):
                self.assertEqual(web_app_module._handicap_line_label(line), "盘口待补充")
        displayed = self.decorate({**self.run, "handicap_line": -0.625}, analysis={**self.analysis, "asian_handicap_summary": "亚盘平均 初盘 0.90/-0.625/0.95 -> 即时 0.88/-0.625/0.98"})
        self.assertTrue(displayed["handicap_prediction_stale"])
        self.assertEqual(displayed["handicap_display_line_label"], "盘口待补充")

    def test_deep_lines_use_complete_chinese_labels(self):
        self.assertEqual(web_app_module._handicap_line_label(-4.25), "主队让四球/四球半")
        self.assertEqual(web_app_module._handicap_line_label(5.75), "主队受让五球半/六球")

    def test_index_panel_shows_current_quote_and_requires_new_prediction(self):
        self.run["llm_review_reason"] = "旧盘口主队让0.625球"
        values = {
            "_ensure_db_initialized": None,
            "get_database_status": {"read_only": True, "message": ""},
            "list_matches_by_issue": [self.analysis],
            "list_issues": ["26189"],
            "get_match_analysis": self.analysis,
            "list_prediction_runs": [self.run],
            "get_canonical_prediction_run": self.run,
            "get_feedback_log": None,
            "list_pending_manual_review_runs": [],
            "get_collection_stats": {},
            "get_feedback_summary": {},
            "build_sections": [],
            "list_odds_snapshots_for_match": [],
            "build_asian_handicap_summary_from_snapshots": self.summary,
        }
        with ExitStack() as stack:
            for name, value in values.items():
                stack.enter_context(patch.object(web_app_module, name, return_value=value, create=True))
            response = web_app_module.app.test_client().get("/?match_id=M1&issue=26189")
        body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("待重新预测", body)
        self.assertIn("当前采集盘口", body)
        self.assertIn("主队让半球", body)
        self.assertIn("主队水位 0.880 · 客队水位 0.980", body)
        self.assertIn("盘口公司：立博", body)
        self.assertIn("本场旧预测记录（待重新预测）", body)
        self.assertNotIn("0.625球", body)


if __name__ == "__main__":
    unittest.main()
