from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import collection_repository as repository


class HistoricalOverUnderStatisticsTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        database = Path(temporary.name) / "football_data.db"
        database_patch = patch.multiple(
            repository, PRIMARY_DB_PATH=database, RECOVERY_DB_PATH=database.with_name("recovery.db"),
            DB_PATH=database, READONLY_PRIMARY_URI=f"file:{database.as_posix()}?mode=ro&immutable=1",
            _ACTIVE_RW_PATH=None,
        )
        database_patch.start()
        self.addCleanup(database_patch.stop)
        repository.init_db()
        scenarios = (
            ("integer-push", "26188", 2.0, "over", "2-0", "completed", True),
            ("half-win", "26188", 2.5, "over", "3-0", "completed", True),
            ("quarter-half-win", "26188", 2.75, "over", "3-0", "completed", True),
            ("quarter-half-loss", "26188", 2.25, "over", "2-0", "completed", True),
            ("under-win", "26188", 2.5, "under", "1-0", "completed", True),
            ("under-loss", "26188", 2.5, "under", "3-0", "completed", True),
            ("bad-line", "26188", 2.6, "over", "3-0", "completed", True),
            ("no-line", "26188", None, "over", "3-0", "completed", True),
            ("bad-score", "26188", 2.5, "over", "unknown", "completed", True),
            ("not-completed", "26188", 2.5, "over", "3-0", "skipped", True),
            ("bad-side", "26188", 2.5, "unknown", "3-0", "completed", True),
            ("ordinary-win", "26188", 1.5, "over", "2-0", "completed", False),
            ("ordinary-push", "26188", 2.0, "under", "2-0", "completed", False),
            ("another-issue", "26189", 2.5, "under", "0-0", "completed", True),
        )
        with closing(repository.get_connection()) as conn:
            for match_id, issue, line, side, score, status, historical in scenarios:
                version = "review_model_post_match_v1" if historical else "review_model_v1"
                conn.execute("INSERT INTO matches (match_id,issue) VALUES (?,?)", (match_id, issue))
                cursor = conn.execute(
                    """INSERT INTO prediction_runs (match_id,issue,strategy_version,
                       effective_action_source,over_under_line,over_under_prediction,over_under_prediction_status)
                       VALUES (?,?,?,'review_model',?,?,?)""",
                    (match_id, issue, version, line, side, status),
                )
                conn.execute(
                    """INSERT INTO feedback_logs (prediction_run_id,match_id,actual_result,actual_score,roi_source)
                       VALUES (?,?,'home',?,'prediction_only')""", (cursor.lastrowid, match_id, score),
                )
            conn.commit()

    def test_history_totals_combine_valid_samples_and_keep_pushes_separate(self) -> None:
        for roi_source in ("prediction_only", "replay_backfill"):
            with self.subTest(roi_source=roi_source), closing(repository.get_connection()) as conn:
                conn.execute("UPDATE feedback_logs SET roi_source=? WHERE match_id NOT LIKE 'ordinary-%'", (roi_source,))
                conn.commit()
                summary = repository.get_feedback_summary(issues=["26188"], include_historical_review=True)
                self.assertEqual(summary["review_model_over_under_samples"], 6)
                self.assertEqual(summary["review_model_over_under_hits"], 4)
                self.assertEqual(summary["review_model_over_under_pushes"], 2)
                self.assertAlmostEqual(summary["review_model_over_under_hit_rate"], 2 / 3)
                self.assertEqual(summary["historical_review_over_under_samples"], 5)
                self.assertEqual(summary["historical_review_over_under_hits"], 3)

    def test_historical_totals_settle_and_stay_separate_from_prematch_statistics(self) -> None:
        for roi_source in ("prediction_only", "replay_backfill"):
            with self.subTest(roi_source=roi_source), closing(repository.get_connection()) as conn:
                conn.execute("UPDATE feedback_logs SET roi_source=? WHERE match_id NOT LIKE 'ordinary-%'", (roi_source,))
                conn.commit()
                for scope in ({"issue": "26188"}, {"issues": ["26188"]}):
                    summary = repository.get_feedback_summary(**scope)
                    self.assertEqual(summary["historical_review_over_under_samples"], 5)
                    self.assertEqual(summary["historical_review_over_under_hits"], 3)
                    self.assertEqual(summary["historical_review_over_under_pushes"], 1)
                    self.assertEqual(summary["historical_review_over_under_hit_rate"], 0.6)
                    self.assertEqual(summary["review_model_over_under_samples"], 1)
                    self.assertEqual(summary["review_model_over_under_hits"], 1)
                    self.assertEqual(summary["review_model_over_under_pushes"], 1)
                    self.assertEqual(summary["total_predictions"], 0)
        all_issues = repository.get_feedback_summary()
        self.assertEqual(all_issues["historical_review_over_under_samples"], 6)
        self.assertEqual(all_issues["historical_review_over_under_hits"], 4)
        self.assertEqual(repository.get_feedback_summary(issues=[])["historical_review_over_under_samples"], 0)


if __name__ == "__main__":
    unittest.main()
