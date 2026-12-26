import sqlite3
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

import app as web_app_module
import collection_repository as repository
import prediction_engine


class OverUnderPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        tempdir = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.database_path = Path(tempdir) / "over_under.db"
        for name, value in {
            "PRIMARY_DB_PATH": self.database_path,
            "RECOVERY_DB_PATH": self.database_path.with_name("recovery.db"),
            "DB_PATH": self.database_path,
            "READONLY_PRIMARY_URI": f"file:{self.database_path.as_posix()}?mode=ro&immutable=1",
            "_ACTIVE_RW_PATH": None,
        }.items():
            self.stack.enter_context(patch.object(repository, name, value))
        repository.init_db()
        self.match = {
            "match_id": "OU1", "issue": "20261226", "league": "测试联赛",
            "match_no": "01", "match_time": "2026-12-26 20:00:00",
            "home_team": "主队", "away_team": "客队",
            **{key: "" for key in (
                "source_match_url", "shuju_url", "ouzhi_url", "touzhu_url",
                "list_odds_win", "list_odds_draw", "list_odds_loss",
                "list_heat_win", "list_heat_draw", "list_heat_loss", "sync_time",
            )},
        }
        repository.upsert_matches([self.match])
        self.payload = prediction_engine._build_review_model_run_payload(
            self.match,
            {
                "wdl_code": 3, "recommended_outcome": "home",
                "handicap_recommended_side": "away", "handicap_line": -0.25,
                "handicap_initial_line": -0.25,
                "handicap_home_odds": 0.90, "handicap_away_odds": 0.95,
                "handicap_initial_home_odds": 0.90,
                "handicap_initial_away_odds": 0.95,
                "reason": "独立预测", "model_name": "review-test", "raw": "{}",
            },
            "2026-12-26 10:00:00",
        )

    def test_analysis_and_prediction_fields_round_trip(self):
        analysis = {
            key: "" for key in (
                "elo_home", "elo_away", "recent_form_home", "recent_form_away",
                "home_away_form", "head_to_head_summary", "injury_or_lineup_notes",
                "motivation_or_schedule_notes", "european_odds_movement_summary",
                "betting_heat_summary", "media_source_links", "collected_sources", "remarks",
            )
        }
        analysis.update(match_id="OU1", collected_at="2026-12-26 09:00:00",
                        over_under_summary="500大小球单公司 即时 0.90/2.75/0.95")
        repository.save_analysis(analysis)
        analysis["over_under_summary"] = "500大小球单公司 即时 0.88/3.0/0.98"
        repository.save_analysis(analysis)
        self.assertEqual(repository.get_match_analysis("OU1")["over_under_summary"],
                         analysis["over_under_summary"])
        fields = {
            "over_under_line": 3.0, "over_under_prediction": "under",
            "over_under_prediction_status": "completed",
            "over_under_prediction_reason": "双方近期进球偏少",
            "over_under_prediction_raw": '{"side":"under"}',
            "over_under_prediction_model_name": "review-ou-test",
        }
        run_id = repository.save_prediction_run({**self.payload, **fields})
        saved = repository.get_prediction_run(run_id)
        for name, value in fields.items():
            self.assertEqual(saved[name], value)

    def test_legacy_schema_migration_preserves_predictions_and_is_idempotent(self):
        run_id = repository.save_prediction_run(self.payload)
        fields = (
            "over_under_line", "over_under_prediction", "over_under_prediction_status",
            "over_under_prediction_reason", "over_under_prediction_raw",
            "over_under_prediction_model_name",
        )
        with closing(sqlite3.connect(self.database_path)) as conn:
            for table, names in (("prediction_runs", fields), ("analyses", ("over_under_summary",))):
                columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
                for name in names:
                    if name in columns:
                        conn.execute(f"ALTER TABLE {table} DROP COLUMN {name}")
            conn.commit()
        repository.init_db()
        repository.init_db()
        saved = repository.get_prediction_run(run_id)
        self.assertEqual(saved["recommended_outcome"], "home")
        self.assertIsNone(saved["over_under_line"])
        for name in fields[1:]:
            self.assertEqual(saved[name], "")


class OverUnderDisplayTests(unittest.TestCase):
    def test_index_displays_independent_prediction_and_failure_states(self):
        analysis = {
            "match_id": "OU1", "issue": "20261226", "home_team": "主队",
            "away_team": "客队", "match_time": "2026-12-26 20:00:00",
            "collected_at": "2026-12-26 09:00:00", "actual_result": "",
        }
        run = {
            "run_id": 1, "match_id": "OU1", "created_at": "2026-12-26 10:00:00",
            "effective_action_source": "review_model", "strategy_version": "review_model_v1",
            "recommended_outcome": "home", "handicap_recommendation": "观望",
        }
        for fields, expected in (
            ({"over_under_line": 2.75, "over_under_prediction": "over",
              "over_under_prediction_status": "completed",
              "over_under_prediction_reason": "独立大小球理由",
              "over_under_prediction_model_name": "review-ou-test"},
             ("大球", "2.75", "独立大小球理由", "review-ou-test")),
            ({"over_under_line": 2.25, "over_under_prediction": "under",
              "over_under_prediction_status": "completed"}, ("小球", "2.25")),
            ({"over_under_prediction_status": "failed",
              "over_under_prediction_reason": "复核返回无效方向"},
             ("预测失败", "复核返回无效方向")),
            ({"over_under_prediction_status": "skipped",
              "over_under_prediction_reason": "缺少赛前大小球盘口"},
             ("未预测", "缺少赛前大小球盘口")),
            ({}, ("未生成",)),
        ):
            with self.subTest(fields=fields), ExitStack() as stack:
                values = {
                    "_ensure_db_initialized": None,
                    "get_database_status": {"read_only": True, "message": ""},
                    "list_matches_by_issue": [analysis], "list_issues": ["20261226"],
                    "get_match_analysis": analysis, "list_prediction_runs": [{**run, **fields}],
                    "get_canonical_prediction_run": run, "get_feedback_log": None,
                    "list_pending_manual_review_runs": [], "get_collection_stats": {},
                    "get_feedback_summary": {
                        "review_model_over_under_samples": 8,
                        "review_model_over_under_hits": 5,
                        "review_model_over_under_pushes": 2,
                        "review_model_over_under_hit_rate": 0.625,
                    }, "build_sections": [],
                    "list_odds_snapshots_for_match": [],
                    "build_asian_handicap_summary_from_snapshots": "",
                }
                for name, value in values.items():
                    stack.enter_context(patch.object(web_app_module, name, return_value=value))
                response = web_app_module.app.test_client().get("/?match_id=OU1&issue=20261226")
                body = response.get_data(as_text=True)
                self.assertEqual(response.status_code, 200)
                stats_panel = body.partition('class="prediction-result-topbar"')[2].partition("</section>")[0]
                self.assertIn("复核模型命中统计", stats_panel)
                for label, value in (
                    ("大小球命中率", "62.5%"), ("大小球预测样本", "8"),
                    ("大小球命中", "5"), ("大小球走盘", "2"),
                ):
                    self.assertRegex(stats_panel, f"{label}</span>\\s*<strong>{value}</strong>")
                self.assertTrue("大小球预测" in body, "页面缺少大小球预测")
                for text in expected:
                    self.assertTrue(text in body, f"页面缺少 {text}")


if __name__ == "__main__":
    unittest.main()
