import sqlite3
import unittest
from unittest.mock import patch

import collection_repository as repository


class DeleteMatchDependencyTests(unittest.TestCase):
    def test_deleting_match_removes_every_dependency_and_preserves_unselected_match(self):
        with sqlite3.connect(':memory:') as conn:
            with patch.object(repository, '_run_write', side_effect=lambda operation: operation(conn)):
                repository.init_db()
            for match_id, issue in (('old', '26184'), ('keep', '26185')):
                conn.execute('INSERT INTO matches(match_id, issue) VALUES (?, ?)', (match_id, issue))
                run_id = conn.execute(
                    'INSERT INTO prediction_runs(match_id, issue) VALUES (?, ?)', (match_id, issue),
                ).lastrowid
                conn.execute('INSERT INTO analyses(match_id) VALUES (?)', (match_id,))
                conn.execute('INSERT INTO feature_snapshots(match_id) VALUES (?)', (match_id,))
                conn.execute(
                    'INSERT INTO feedback_logs(match_id, prediction_run_id) VALUES (?, ?)', (match_id, run_id),
                )
                conn.execute(
                    'INSERT INTO issue_top_picks(issue, rank, match_id, run_id) VALUES (?, 1, ?, ?)',
                    (issue, match_id, run_id),
                )
                conn.execute(
                    "INSERT INTO odds_snapshots(match_id, market_type) VALUES (?, 'over_under')", (match_id,),
                )
                conn.execute(
                    "INSERT INTO strategy_shadow_runs(match_id, model_type, strategy_version) VALUES (?, 'handicap', 'test')",
                    (match_id,),
                )

            self.assertEqual(repository._delete_matches_by_ids(conn, ['old']), 1)
            for table in (
                'matches', 'analyses', 'feature_snapshots', 'feedback_logs',
                'issue_top_picks', 'prediction_runs', 'odds_snapshots', 'strategy_shadow_runs',
            ):
                with self.subTest(table=table):
                    self.assertEqual(conn.execute(f'SELECT match_id FROM {table}').fetchall(), [('keep',)])


if __name__ == '__main__':
    unittest.main()
