from contextlib import closing
from unittest.mock import patch

import collection_repository as repository
import collection_service
from test_feedback_backtest import TemporaryDatabaseTestCase


class LatestCollectionAttemptTests(TemporaryDatabaseTestCase):
    def test_failed_recollection_replaces_old_results_and_keeps_other_match(self) -> None:
        tables = ("analyses", "feature_snapshots", "prediction_runs", "feedback_logs", "odds_snapshots")
        for match_id in ("M1", "M2"):
            self.insert_match(match_id, issue="20260429")
            run_id = self.insert_run(match_id, issue="20260429", created_at="2026-04-29 18:00:00")
            snapshot_id = self.save_snapshot(match_id, issue="20260429")
            with closing(repository.get_connection()) as conn:
                conn.execute(
                    "INSERT INTO analyses (match_id, collected_at, elo_home, market_value_summary) VALUES (?, ?, ?, ?)",
                    (match_id, "2026-04-29 17:00:00", "old rating", "old values"),
                )
                conn.execute("UPDATE prediction_runs SET feature_snapshot_id = ? WHERE run_id = ?", (snapshot_id, run_id))
                conn.execute(
                    "INSERT INTO feedback_logs (prediction_run_id, match_id, actual_result, actual_score) VALUES (?, ?, 'home', '2-0')",
                    (run_id, match_id),
                )
                conn.execute(
                    "INSERT INTO odds_snapshots (match_id, market_type, bookmaker, captured_at) VALUES (?, 'handicap', '立博', '2026-04-29 17:00:00')",
                    (match_id,),
                )
                conn.execute("UPDATE matches SET actual_result = 'home', actual_score = '2-0' WHERE match_id = ?", (match_id,))
                conn.commit()

        with closing(repository.get_connection()) as conn:
            untouched = {
                table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table} WHERE match_id = 'M2'")]
                for table in tables
            }

        def fail_fetch(_urls, **_kwargs):
            current = repository.get_match_analysis("M1")
            self.assertEqual(current["elo_home"], "")
            self.assertEqual(current["market_value_summary"], "")
            self.assertEqual(repository.list_prediction_runs("M1", limit=None), [])
            raise RuntimeError("latest fetch failed")

        with patch("collection_service.fetch_html_batch", side_effect=fail_fetch) as fetch:
            with self.assertRaisesRegex(RuntimeError, "latest fetch failed"):
                collection_service.collect_match("M1")
        fetch.assert_called_once()

        current = repository.get_match_analysis("M1")
        self.assertEqual(current["collection_status"], "failed")
        self.assertEqual(current["remarks"], "采集失败：latest fetch failed")
        self.assertEqual(current["elo_home"], "")
        self.assertEqual(current["market_value_summary"], "")
        self.assertEqual(current["actual_result"], "home")
        self.assertEqual(current["actual_score"], "2-0")
        with closing(repository.get_connection()) as conn:
            for table in tables[1:]:
                self.assertEqual(conn.execute(f"SELECT COUNT(*) FROM {table} WHERE match_id = 'M1'").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM analyses WHERE match_id = 'M1'").fetchone()[0], 1)
            for table in tables:
                self.assertEqual(
                    [tuple(row) for row in conn.execute(f"SELECT * FROM {table} WHERE match_id = 'M2'")],
                    untouched[table],
                )
