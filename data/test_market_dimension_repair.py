from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import call, patch

import collection_repository
import collection_service as service


SUMMARY = "亚盘平均 初盘 0.90/半球/0.95 -> 即时 0.88/半球/0.98"
FIELD = "asian_handicap_summary"
QUALITY = "dim3_market.asian_handicap_summary: status=missing; stage=anysearch"


class MarketDimensionRepairTests(unittest.TestCase):
    def setUp(self):
        self.match = {
            "match_id": "M1", "issue": "20261222",
            "home_team": "主队", "away_team": "客队",
            "match_time": (datetime.now() + timedelta(days=1)).isoformat(sep=" ", timespec="seconds"),
            "yazhi_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
        }
        self.analysis = {
            **self.match, "kickoff_at": self.match["match_time"],
            "collected_at": "2026-01-01 10:00:00",
            FIELD: "无效旧文本", "collection_quality_summary": QUALITY,
            "recent_form_home": "主队近期状态", "recent_form_away": "客队近期状态",
            "home_away_form": "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            "head_to_head_summary": "双方暂无交战历史",
            "motivation_or_schedule_notes": "赛程正常",
            "european_odds_movement_summary": "初赔 2.10/3.20/3.80 -> 即时 2.05/3.25/3.90",
            "remarks": "采集失败：摘要模型复核未通过：仍缺少采集维度：维度三：市场数据/让球亚盘变化",
        }

    def test_invalid_http_page_retries_browser_and_clears_missing_quality(self):
        with (
            patch.object(service, "list_odds_snapshots_for_match", return_value=[]),
            patch.object(service, "fetch_html", side_effect=["empty page", "rendered page"]) as fetch,
            patch.object(service, "build_asian_handicap_summary", side_effect=["初盘 // -> 即时 //", SUMMARY]),
            patch.object(service, "extract_company_handicap_quotes", return_value=[]),
        ):
            repaired = service._repair_market_dimension_fields(self.match, self.analysis, [FIELD])
        self.assertTrue(repaired)
        self.assertEqual(self.analysis[FIELD], SUMMARY)
        self.assertEqual(fetch.call_args_list, [
            call(self.match["yazhi_url"], backend="requests"),
            call(self.match["yazhi_url"], backend="playwright-cli"),
        ])
        self.assertIn("dim3_market.asian_handicap_summary: status=success", self.analysis["collection_quality_summary"])
        self.assertNotIn(QUALITY, self.analysis["collection_quality_summary"])
        self.assertIn("自动修复", self.analysis["remarks"])

    def test_new_handicap_quotes_persist_to_odds_snapshot_schema(self):
        quote = {
            "bookmaker": "立博", "initial_line": -0.25, "current_line": -0.5,
            "initial_home_odds": 0.91, "initial_away_odds": 0.88,
            "current_home_odds": 0.82, "current_away_odds": 1.02,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "football_data.db"
            with (
                patch.object(collection_repository, "PRIMARY_DB_PATH", db_path),
                patch.object(collection_repository, "RECOVERY_DB_PATH", db_path.with_name("recovery.db")),
                patch.object(collection_repository, "DB_PATH", db_path),
                patch.object(
                    collection_repository, "READONLY_PRIMARY_URI",
                    f"file:{db_path.as_posix()}?mode=ro&immutable=1",
                ),
            ):
                collection_repository._ACTIVE_RW_PATH = None
                collection_repository.init_db()
                with (
                    patch.object(service, "list_odds_snapshots_for_match", return_value=[]),
                    patch.object(service, "fetch_html", return_value="page"),
                    patch.object(service, "build_asian_handicap_summary", return_value=SUMMARY),
                    patch.object(service, "extract_company_handicap_quotes", return_value=[quote]),
                ):
                    repaired = service._repair_market_dimension_fields(self.match, self.analysis, [FIELD])
                rows = collection_repository.list_odds_snapshots_for_match("M1")
                collection_repository._ACTIVE_RW_PATH = None
        self.assertTrue(repaired)
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["market_type"] for row in rows}, {"handicap", "handicap_opening"})
        self.assertTrue(all(row["bookmaker"] == "立博" for row in rows))

    def test_historical_non_executable_snapshots_restore_summary_without_network(self):
        snapshots = []
        for bookmaker in ("立博", "Bet365"):
            for market_type, line, home, away in (
                ("handicap_opening", -0.25, 0.91, 0.88),
                ("handicap", -0.5, 0.82, 1.02),
            ):
                snapshots.append({
                    "market_type": market_type,
                    "bookmaker": bookmaker,
                    "captured_at": "2026-01-03 10:00:00",
                    "source_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
                    "is_executable": 0,
                    "handicap_line": line,
                    "handicap_home_odds": home,
                    "handicap_away_odds": away,
                })
        self.analysis["kickoff_at"] = "2026-01-02 10:00:00"
        with (
            patch.object(service, "list_odds_snapshots_for_match", return_value=snapshots),
            patch.object(service, "fetch_html") as fetch,
        ):
            repaired = service._repair_market_dimension_fields(self.match, self.analysis, [FIELD])
        self.assertTrue(repaired)
        self.assertTrue(service.has_parseable_asian_handicap_summary(self.analysis[FIELD]))
        self.assertIn("stage=historical", self.analysis["collection_quality_summary"])
        self.assertIn("赛后非执行快照=有效", self.analysis["remarks"])
        fetch.assert_not_called()
        self.assertEqual(
            service.build_asian_handicap_summary_from_snapshots(
                snapshots, kickoff_at=self.analysis["kickoff_at"],
            ),
            "",
        )

    def test_saved_prematch_snapshots_work_without_network(self):
        with (
            patch.object(service, "list_odds_snapshots_for_match", return_value=[{"id": 1}]),
            patch.object(service, "build_asian_handicap_summary_from_snapshots", return_value=SUMMARY),
            patch.object(service, "fetch_html", side_effect=RuntimeError("offline")) as fetch,
        ):
            repaired = service._repair_market_dimension_fields(self.match, self.analysis, [FIELD])
        self.assertTrue(repaired)
        fetch.assert_not_called()

    def test_exhausted_sources_preserve_missing_and_attempt_reasons(self):
        self.analysis[FIELD] = ""
        with (
            patch.object(service, "list_odds_snapshots_for_match", return_value=[]),
            patch.object(service, "fetch_html", side_effect=RuntimeError("offline")) as fetch,
        ):
            repaired = service._repair_market_dimension_fields(self.match, self.analysis, [FIELD])
        self.assertFalse(repaired)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(self.analysis[FIELD], "")
        self.assertIn("requests", self.analysis["remarks"])
        self.assertIn("playwright-cli", self.analysis["remarks"])
        self.assertIn("offline", self.analysis["remarks"])

    def test_postkickoff_history_page_repairs_summary_without_executable_snapshots(self):
        self.analysis["kickoff_at"] = "2026-01-02 10:00:00"
        quote = {
            "bookmaker": "立博", "initial_line": -0.25, "current_line": -0.5,
            "initial_home_odds": 0.91, "initial_away_odds": 0.88,
            "current_home_odds": 0.82, "current_away_odds": 1.02,
        }
        with (
            patch.object(service, "list_odds_snapshots_for_match", return_value=[]),
            patch.object(service, "fetch_html", return_value="historical page") as fetch,
            patch.object(service, "build_asian_handicap_summary", return_value=SUMMARY),
            patch.object(service, "extract_company_handicap_quotes", return_value=[quote]),
            patch.object(service, "save_odds_snapshots") as save,
        ):
            repaired = service._repair_market_dimension_fields(self.match, self.analysis, [FIELD])
        self.assertTrue(repaired)
        self.assertEqual(self.analysis[FIELD], SUMMARY)
        self.assertIn("stage=historical", self.analysis["collection_quality_summary"])
        self.assertIn("历史页面", self.analysis["remarks"])
        fetch.assert_called_once_with(self.match["yazhi_url"], backend="requests")
        save.assert_not_called()

    def test_unrequested_field_does_not_trigger_market_io(self):
        with (
            patch.object(service, "list_odds_snapshots_for_match") as snapshots,
            patch.object(service, "fetch_html") as fetch,
        ):
            self.assertFalse(service._repair_market_dimension_fields(self.match, self.analysis, ["recent_form_home"]))
        fetch.assert_not_called()
        snapshots.assert_not_called()

    def test_rerun_repairs_selected_match_rechecks_and_saves_new_snapshot(self):
        other = {**self.match, "match_id": "M2"}
        with (
            patch.object(service, "list_matches_by_issue", return_value=[self.match, other]),
            patch.object(service, "get_match_analysis", return_value=self.analysis),
            patch.object(service, "review_collected_match_data", side_effect=[
                {"status": "completed", "missing_fields": [FIELD]},
                {"status": "completed", "missing_fields": []},
            ]) as review,
            patch.object(service, "list_odds_snapshots_for_match", return_value=[]),
            patch.object(service, "fetch_html", return_value="page") as fetch,
            patch.object(service, "build_asian_handicap_summary", return_value=SUMMARY),
            patch.object(service, "extract_company_handicap_quotes", return_value=[]),
            patch.object(service, "save_analysis") as save,
            patch.object(service, "build_feature_snapshot", side_effect=lambda row: {FIELD: row[FIELD]}) as build,
            patch.object(service, "save_feature_snapshot") as snapshot,
        ):
            result = service.rerun_summary_review(self.match["issue"], match_ids=["M1"])
        self.assertEqual(result["counts"]["total"], 1)
        self.assertEqual(result["counts"]["success"], 1)
        self.assertEqual(review.call_count, 2)
        self.assertEqual(fetch.call_count, 1)
        saved = save.call_args.args[0]
        self.assertEqual(saved[FIELD], SUMMARY)
        self.assertNotIn("采集失败：", saved["remarks"])
        self.assertIn("summary_review.status=completed; missing_fields=none", saved["collection_quality_summary"])
        self.assertFalse(service.get_collection_failure_reason(saved))
        build.assert_called_once()
        snapshot.assert_called_once_with({FIELD: SUMMARY})

    def test_fast_batch_path_runs_targeted_repair_before_rechecking(self):
        match = {**self.match, "issue": "20990103", "match_time": "2099-01-03 20:00:00"}
        row = {
            field: "有效采集数据"
            for _dimension, field, _label in service.required_dimension_fields()
        }
        row.update({
            **match, "collected_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
            "kickoff_at": match["match_time"], "asian_handicap_summary": "",
            "home_away_form": "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            "head_to_head_summary": "双方暂无交战历史",
            "collection_status": "failed", "collection_quality_summary":
                "summary_review.status=completed; missing_fields=asian_handicap_summary",
            "remarks": "采集失败：摘要模型复核待补采：维度三：市场数据/让球亚盘变化",
        })
        with (
            patch.object(service, "collect_match", return_value=row),
            patch.object(service, "get_match", return_value=match),
            patch.object(service, "list_odds_snapshots_for_match", return_value=[]),
            patch.object(service, "fetch_html", return_value="page") as fetch,
            patch.object(service, "build_asian_handicap_summary", return_value=SUMMARY),
            patch.object(service, "extract_company_handicap_quotes", return_value=[]),
            patch.object(service, "save_odds_snapshots"),
            patch.object(service, "apply_unified_collection_strategy"),
            patch.object(service, "review_collected_match_data", return_value={"status": "completed", "missing_fields": []}),
            patch.object(service, "build_feature_snapshot", return_value={}),
            patch.object(service, "save_analysis"),
            patch.object(service, "save_feature_snapshot"),
        ):
            result = service._collect_match_fast_then_retry_if_incomplete("M1")
        self.assertEqual(result["collection_status"], "success", result["remarks"])
        self.assertEqual(result[FIELD], SUMMARY)
        self.assertEqual(fetch.call_count, 1)
        self.assertFalse(service.get_collection_failure_reason(result))

    def test_dry_run_does_not_repair_or_write(self):
        with (
            patch.object(service, "list_matches_by_issue", return_value=[self.match]),
            patch.object(service, "get_match_analysis", return_value=self.analysis),
            patch.object(service, "review_collected_match_data", return_value={"status": "completed", "missing_fields": [FIELD]}),
            patch.object(service, "fetch_html") as fetch,
            patch.object(service, "save_analysis") as save,
            patch.object(service, "save_feature_snapshot") as snapshot,
        ):
            result = service.rerun_summary_review(self.match["issue"], dry_run=True)
        self.assertEqual(result["counts"]["failed"], 1)
        fetch.assert_not_called()
        save.assert_not_called()
        snapshot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
