import re
import unittest
from contextlib import ExitStack
from unittest.mock import call, patch

import app as web_app_module


class HistoricalReviewUITests(unittest.TestCase):
    def setUp(self):
        self.run = {
            "run_id": 1, "match_id": "M1", "issue": "26188",
            "created_at": "2026-12-27 14:00:00",
            "effective_action_source": "review_model",
            "strategy_version": "review_model_post_match_v1",
            "handicap_strategy_version": "review_model_post_match_v1",
            "recommended_outcome": "home", "recommendation": "观望",
            "handicap_recommended_side": "home", "handicap_recommendation": "观望",
            "handicap_line": -0.5, "handicap_initial_line": -0.5,
            "handicap_home_odds": 0.88, "handicap_away_odds": 0.98,
            "suggested_stake_pct": 0.0, "handicap_suggested_stake_pct": 0.0,
            "llm_review_reason": "复盘主队状态", "handicap_reason": "复盘主队盘口",
            "over_under_line": None, "over_under_prediction_status": "skipped",
        }
        self.analysis = {
            "match_id": "M1", "issue": "26188", "match_no": "1",
            "home_team": "主队", "away_team": "客队", "league": "测试联赛",
            "match_time": "12-20 22:00", "kickoff_at": "2026-12-20 22:00:00",
            "collected_at": "2026-12-27 13:23:45",
            "asian_handicap_summary": (
                "500亚盘单公司 初盘 0.90/主队让半球/0.95 -> 即时 "
                "0.88/主队让半球/0.98；盘口公司=立博；快照时间=2026-12-27 13:23:45"
            ),
            "actual_result": "away", "actual_score": "0-2", "result_status": "settled",
        }

    def page(self, analysis=None, feedback=None, summary=None):
        analysis = self.analysis if analysis is None else analysis
        values = {
            "_ensure_db_initialized": None,
            "get_database_status": {"read_only": True, "message": ""},
            "list_matches_by_issue": [analysis], "list_issues": ["26188"],
            "get_match_analysis": analysis, "list_prediction_runs": [self.run],
            "get_canonical_prediction_run": self.run, "get_feedback_log": feedback,
            "list_pending_manual_review_runs": [], "get_collection_stats": {},
            "get_feedback_summary": summary or {}, "build_sections": [],
            "list_odds_snapshots_for_match": [],
            "build_asian_handicap_summary_from_snapshots": "",
            "sync_matches": None, "expire_pending_manual_reviews": None,
        }
        with ExitStack() as stack:
            for name, value in values.items():
                stack.enter_context(patch.object(web_app_module, name, return_value=value))
            response = web_app_module.app.test_client().get("/?match_id=M1&issue=26188")
        self.assertEqual(response.status_code, 200)
        return response.get_data(as_text=True)

    def test_historical_quote_stays_visible_before_and_after_result_backfill(self):
        for actual_result in ("", "away"):
            analysis = {**self.analysis, "actual_result": actual_result, "result_status": "settled" if actual_result else ""}
            with (
                self.subTest(actual_result=actual_result),
                patch.object(web_app_module, "list_odds_snapshots_for_match") as snapshots,
                patch.object(web_app_module, "build_asian_handicap_summary_from_snapshots") as builder,
            ):
                displayed = web_app_module._decorate_prediction_run(self.run, analysis)
            self.assertTrue(displayed["historical_analysis"])
            self.assertFalse(displayed["handicap_prediction_stale"])
            self.assertEqual(displayed["handicap_display_line_title"], "赛后采集盘口")
            self.assertEqual(displayed["handicap_display_line_label"], "主队让半球")
            self.assertEqual(displayed["handicap_display_home_odds"], 0.88)
            self.assertEqual(displayed["handicap_display_away_odds"], 0.98)
            self.assertEqual(displayed["handicap_display_side_label"], "主队")
            snapshots.assert_not_called()
            builder.assert_not_called()

    def test_detail_labels_historical_analysis_without_stale_warning(self):
        for actual_result in ("", "away"):
            with self.subTest(actual_result=actual_result):
                body = self.page(analysis={**self.analysis, "actual_result": actual_result, "result_status": "settled" if actual_result else ""})
                self.assertIn("赛后复盘分析", body)
                self.assertIn("赛后采集盘口", body)
                self.assertIn("本场赛后复盘记录", body)
                self.assertIn("主队让半球", body)
                self.assertIn("主队水位 0.880 · 客队水位 0.980", body)
                self.assertNotIn("让球盘待重新预测", body)

    def test_list_shows_historical_badge_instead_of_total_loss(self):
        feedback = {
            "actual_result": "away", "actual_score": "0-2", "hit_recommendation": 0,
            "handicap_settlement_state": "full_loss", "settled_at": "2026-12-27 14:05:00",
            "notes": "赛后复盘对照",
        }
        body = self.page(feedback=feedback)
        labels = re.findall(r'<div class="match-wdl-miss">(.*?)</div>', body)
        self.assertEqual(labels, ["赛后复盘"])

    def test_historical_statistics_are_shown_in_their_own_panel(self):
        body = self.page(summary={
            "historical_review_matches": 2, "historical_review_wdl_hits": 1,
            "historical_review_wdl_hit_rate": 0.5, "historical_review_handicap_samples": 2,
            "historical_review_handicap_hits": 2, "historical_review_handicap_hit_rate": 1.0,
            "historical_review_handicap_pushes": 0,
            "review_model_matches": 0,
        })
        self.assertIn("历史复盘结算统计", body)
        self.assertIn("不计入赛前预测统计或学习样本", body)
        historical_panel = body.split("历史复盘结算统计", 1)[1].split("</section>", 1)[0]
        self.assertIn("50.0%", historical_panel)
        self.assertIn("100.0%", historical_panel)

    def test_history_sidebar_requests_combined_stats_without_changing_current_issue(self):
        history = {"review_model_matches": 4, "review_model_wdl_hit_rate": 0.5}
        current = {"historical_review_matches": 3, "historical_review_wdl_hit_rate": 1 / 3}
        with (
            patch.object(web_app_module, "_ensure_db_initialized"),
            patch.object(web_app_module, "get_database_status", return_value={"read_only": True, "message": ""}),
            patch.object(web_app_module, "list_matches_by_issue", return_value=[]),
            patch.object(web_app_module, "list_issues", return_value=["26189", "26188"]),
            patch.object(web_app_module, "list_pending_manual_review_runs", return_value=[]),
            patch.object(web_app_module, "get_collection_stats", return_value={}),
            patch.object(web_app_module, "build_sections", return_value=[]),
            patch.object(web_app_module, "get_feedback_summary", side_effect=[history, current]) as summary,
            patch.object(web_app_module, "render_template", return_value="ok") as render,
        ):
            response = web_app_module.app.test_client().get("/?issue=26189")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(summary.call_args_list, [
            call(issues=["26188"], current_strategy_only=False, include_historical_review=True),
            call("26189"),
        ])
        self.assertEqual(render.call_args.kwargs["review_model_feedback_summary"], history)
        self.assertEqual(render.call_args.kwargs["prediction_result_summary"], current)

    def test_historical_totals_prediction_settlement_and_statistics_are_visible(self):
        self.run.update(over_under_line=2.75, over_under_prediction="over", over_under_prediction_status="completed")
        self.analysis["actual_score"] = "2-1"
        body = self.page(summary={
            "historical_review_matches": 1, "historical_review_over_under_samples": 1,
            "historical_review_over_under_hits": 1, "historical_review_over_under_pushes": 0,
            "historical_review_over_under_hit_rate": 1.0,
        })
        self.assertIn("大小球结算：赢半", body)
        self.assertIn("预测使用大小球盘口：2.75 球", body)
        historical_panel = body.split("历史复盘结算统计", 1)[1].split("</section>", 1)[0]
        for label in ("大小球样本", "大小球命中", "大小球命中率", "大小球走盘", "100.0%"):
            self.assertIn(label, historical_panel)

    def test_history_button_follows_last_stat_and_precedes_unreviewed_notice(self):
        body = self.page(analysis={
            **self.analysis, "collection_status": "unreviewed",
            "remarks": "摘要模型未复核：摘要模型复核未完成：摘要接口不可用",
        })
        panel = body.split("复核模型历史统计", 1)[1].split("对赛列表", 1)[0]
        self.assertIn('data-idle-text="结算历史"', panel)
        self.assertLess(panel.index("大小球走盘"), panel.index('data-idle-text="结算历史"'))
        self.assertLess(panel.index('data-idle-text="结算历史"'), panel.index("本期摘要模型未复核"))
        self.assertEqual(body.count('data-idle-text="结算历史"'), 1)

    def test_healthy_sidebar_hides_empty_review_and_collection_notices(self):
        from collection_repository import REQUIRED_ANALYSIS_FIELDS

        body = self.page(analysis={
            **{field: "ok" for field in REQUIRED_ANALYSIS_FIELDS},
            **self.analysis, "collection_status": "success",
            "home_away_form": "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            "head_to_head_summary": "近3次交锋 1胜1平1负，进4球失4球",
        })
        panel = body.split("复核模型历史统计", 1)[1].split("对赛列表", 1)[0]
        self.assertNotIn("本期摘要模型未复核", panel)
        self.assertNotIn("本期采集异常", panel)
        self.assertNotIn("本期没有未复核场次", body)
        self.assertNotIn("本期没有采集异常场次", body)

    def test_collection_error_sidebar_identifies_match_and_reason(self):
        body = self.page(analysis={
            **self.analysis, "collection_status": "failed",
            "remarks": "采集失败：摘要接口超时",
        })
        panel = body.split("复核模型历史统计", 1)[1].split("对赛列表", 1)[0]
        self.assertIn("本期采集异常：1 场", panel)
        self.assertIn("1. 主队 vs 客队", panel)
        self.assertIn("摘要接口超时", panel)
        self.assertNotIn("本期摘要模型未复核", panel)

    def test_collection_error_summary_keeps_count_without_duplicate_details(self):
        from bs4 import BeautifulSoup

        body = self.page(analysis={
            **self.analysis, "collection_status": "failed",
            "remarks": "采集失败：摘要接口超时",
        })
        soup = BeautifulSoup(body, "html.parser")
        card = next(label.parent for label in soup.select(".summary-label") if label.get_text(strip=True) == "采集异常场次")
        self.assertEqual(card.select_one(".summary-value").get_text(strip=True), "1")
        self.assertIsNone(card.select_one(".source-remark-list"))
        self.assertIn("摘要接口超时", soup.select_one(".sidebar .panel-compact").get_text())

    def test_unreviewed_sidebar_identifies_match_and_reason_without_empty_messages(self):
        body = self.page(analysis={
            **self.analysis, "collection_status": "unreviewed",
            "remarks": "摘要模型未复核：摘要模型复核未完成：摘要接口不可用",
        })
        panel = body.split("复核模型历史统计", 1)[1].split("对赛列表", 1)[0]
        self.assertIn("本期摘要模型未复核：1 场", panel)
        self.assertIn("1. 主队 vs 客队", panel)
        self.assertIn("摘要接口不可用", panel)
        self.assertNotIn("本期采集异常", panel)
        self.assertNotIn("本期没有未复核场次", body)
        self.assertNotIn("本期没有采集异常场次", body)


if __name__ == "__main__":
    unittest.main()
