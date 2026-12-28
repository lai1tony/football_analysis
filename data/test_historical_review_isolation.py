from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import collection_repository


class HistoricalReviewIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        database_path = Path(temporary_directory.name) / "football_data.db"
        database_patch = patch.multiple(
            collection_repository,
            PRIMARY_DB_PATH=database_path,
            RECOVERY_DB_PATH=database_path.with_name("football_data_live.db"),
            DB_PATH=database_path,
            READONLY_PRIMARY_URI=f"file:{database_path.as_posix()}?mode=ro&immutable=1",
            _ACTIVE_RW_PATH=None,
        )
        database_patch.start()
        self.addCleanup(database_patch.stop)
        collection_repository.init_db()

        scenarios = (
            ("review", "review_model_v1", "review_model_v1", "review_model", "prediction_only"),
            ("historical-main", "review_model_post_match_v1", "review_model_v1", "review_model", "prediction_only"),
            ("historical-handicap", "review_model_v1", "review_model_post_match_v1", "review_model", "prediction_only"),
            ("historical-push", "review_model_post_match_v1", "review_model_post_match_v1", "review_model", "prediction_only"),
            ("legacy", "legacy", "legacy", "legacy_strategy", "auto"),
        )
        with closing(collection_repository.get_connection()) as conn:
            for match_id, strategy, handicap_strategy, source, roi_source in scenarios:
                conn.execute(
                    "INSERT INTO matches (match_id, issue, home_team, away_team) VALUES (?, '26188', 'Home', 'Away')",
                    (match_id,),
                )
                cursor = conn.execute(
                    """
                    INSERT INTO prediction_runs (
                        match_id, issue, created_at, recommended_outcome,
                        strategy_version, handicap_strategy_version, effective_action_source,
                        handicap_recommended_side, over_under_line, over_under_prediction,
                        over_under_prediction_status
                    ) VALUES (?, '26188', '2026-12-27 13:00:00', 'home', ?, ?, ?,
                              'home', 2.5, 'over', 'completed')
                    """,
                    (match_id, strategy, handicap_strategy, source),
                )
                conn.execute(
                    """
                    INSERT INTO feedback_logs (
                        prediction_run_id, match_id, actual_result, actual_score, settled_at,
                        hit_recommendation, roi_delta, handicap_actual_result,
                        handicap_settlement_state, handicap_hit, roi_source
                    ) VALUES (?, ?, 'home', '3-0', '2026-12-27 14:00:00',
                              1, 0.25, 'home', 'full_win', 1, ?)
                    """,
                    (cursor.lastrowid, match_id, roi_source),
                )
            conn.execute(
                """UPDATE feedback_logs SET actual_result = 'away', actual_score = '0-3',
                   hit_recommendation = 0, handicap_settlement_state = 'full_loss',
                   handicap_hit = 0 WHERE match_id = 'historical-handicap'""",
            )
            conn.execute(
                """UPDATE feedback_logs SET actual_result = 'draw', actual_score = '0-0',
                   hit_recommendation = 0, handicap_actual_result = 'push',
                   handicap_settlement_state = 'push', handicap_hit = 0
                   WHERE match_id = 'historical-push'""",
            )
            conn.commit()

    def test_history_summary_combines_review_and_post_match_settlements(self) -> None:
        for roi_source in ("prediction_only", "replay_backfill"):
            with self.subTest(roi_source=roi_source):
                with closing(collection_repository.get_connection()) as conn:
                    conn.execute(
                        "UPDATE feedback_logs SET roi_source = ? WHERE match_id LIKE 'historical-%'",
                        (roi_source,),
                    )
                    conn.commit()
                summary = collection_repository.get_feedback_summary(
                    issues=["26188"], include_historical_review=True,
                )
                self.assertEqual(summary["review_model_matches"], 4)
                self.assertEqual(summary["review_model_wdl_hits"], 2)
                self.assertEqual(summary["review_model_wdl_hit_rate"], 0.5)
                self.assertEqual(summary["review_model_handicap_samples"], 3)
                self.assertEqual(summary["review_model_handicap_hits"], 2)
                self.assertAlmostEqual(summary["review_model_handicap_hit_rate"], 2 / 3)
                self.assertEqual(summary["review_model_handicap_pushes"], 1)
                self.assertEqual(summary["review_model_over_under_samples"], 4)
                self.assertEqual(summary["review_model_over_under_hits"], 3)
                self.assertEqual(summary["review_model_over_under_hit_rate"], 0.75)
                self.assertEqual(summary["historical_review_matches"], 3)
                self.assertEqual(summary["total_predictions"], 1)

    def test_history_summary_keeps_post_match_settlements_within_issue_scope(self) -> None:
        with closing(collection_repository.get_connection()) as conn:
            conn.execute("UPDATE matches SET issue = '26189' WHERE match_id = 'historical-push'")
            conn.execute("UPDATE prediction_runs SET issue = '26189' WHERE match_id = 'historical-push'")
            conn.commit()
        summary = collection_repository.get_feedback_summary(
            issues=["26188"], include_historical_review=True,
        )
        self.assertEqual(summary["review_model_matches"], 3)
        self.assertEqual(summary["review_model_wdl_hits"], 2)
        self.assertEqual(summary["review_model_handicap_pushes"], 0)
        self.assertEqual(summary["review_model_over_under_samples"], 3)
        empty = collection_repository.get_feedback_summary(issues=[], include_historical_review=True)
        self.assertEqual(empty["review_model_matches"], 0)
        self.assertEqual(empty["review_model_handicap_samples"], 0)
        self.assertEqual(empty["review_model_over_under_samples"], 0)

    def test_historical_analysis_stays_out_of_statistics_and_learning_after_replay_marking(self) -> None:
        for historical_roi_source in ("prediction_only", "replay_backfill"):
            with self.subTest(roi_source=historical_roi_source):
                with closing(collection_repository.get_connection()) as conn:
                    conn.execute(
                        "UPDATE feedback_logs SET roi_source = ? WHERE match_id LIKE 'historical-%'",
                        (historical_roi_source,),
                    )
                    conn.commit()

                for scope in ({"issue": "26188"}, {"issues": ["26188"]}, {}):
                    summary = collection_repository.get_feedback_summary(**scope)
                    self.assertEqual(summary["total_predictions"], 1)
                    self.assertAlmostEqual(summary["total_roi"], 0.25)
                    self.assertEqual(summary["review_model_matches"], 1)
                    self.assertEqual(summary["review_model_wdl_hits"], 1)
                    self.assertEqual(summary["review_model_handicap_samples"], 1)
                    self.assertEqual(summary["review_model_handicap_hits"], 1)
                    self.assertEqual(summary["review_model_over_under_samples"], 1)
                    self.assertEqual(summary["review_model_over_under_hits"], 1)
                    self.assertEqual(summary["historical_review_matches"], 3)
                    self.assertEqual(summary["historical_review_wdl_hits"], 1)
                    self.assertAlmostEqual(summary["historical_review_wdl_hit_rate"], 1 / 3)
                    self.assertEqual(summary["historical_review_handicap_samples"], 2)
                    self.assertEqual(summary["historical_review_handicap_hits"], 1)
                    self.assertEqual(summary["historical_review_handicap_pushes"], 1)
                    self.assertAlmostEqual(summary["historical_review_handicap_hit_rate"], 0.5)

                rows = collection_repository.list_backtest_rows(limit=None)
                self.assertEqual([row["match_id"] for row in rows], ["legacy"])


if __name__ == "__main__":
    unittest.main()
