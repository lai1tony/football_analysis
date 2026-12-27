from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import collection_repository as repository


class HistoricalTotalsPersistenceTests(unittest.TestCase):
    def test_totals_updates_preserve_other_predictions_and_feedback_and_keep_null_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "football_data.db"
            with patch.multiple(
                repository, PRIMARY_DB_PATH=database, RECOVERY_DB_PATH=database.with_name("recovery.db"),
                DB_PATH=database, READONLY_PRIMARY_URI=f"file:{database.as_posix()}?mode=ro&immutable=1",
                _ACTIVE_RW_PATH=None,
            ):
                repository.init_db()
                with closing(repository.get_connection()) as conn:
                    conn.execute("INSERT INTO matches (match_id, issue) VALUES ('M1','26188')")
                    cursor = conn.execute(
                        """INSERT INTO prediction_runs (match_id,issue,created_at,recommended_outcome,
                           handicap_recommended_side,handicap_line,handicap_home_odds,handicap_away_odds,
                           strategy_version,handicap_strategy_version,effective_action_source,
                           final_home_prob,final_draw_prob,final_away_prob)
                           VALUES ('M1','26188','2026-12-27 12:00:00','home','away',-0.5,0.88,0.98,
                           'review_model_post_match_v1','review_model_post_match_v1','review_model',0.5,0.3,0.2)""",
                    )
                    run_id = cursor.lastrowid
                    conn.execute(
                        """INSERT INTO feedback_logs (prediction_run_id,match_id,actual_result,actual_score,
                           settled_at,hit_recommendation,handicap_settlement_state,roi_source,notes)
                           VALUES (?,'M1','home','2-0','2026-12-27 12:10:00',1,'full_loss','prediction_only','existing')""",
                        (run_id,),
                    )
                    before_run = dict(conn.execute("SELECT * FROM prediction_runs WHERE run_id=?", (run_id,)).fetchone())
                    before_feedback = dict(conn.execute("SELECT * FROM feedback_logs WHERE prediction_run_id=?", (run_id,)).fetchone())
                    conn.commit()
                updates = {
                    "over_under_line": 2.75,
                    "over_under_prediction": "under",
                    "over_under_prediction_status": "completed",
                    "over_under_prediction_reason": "追加历史大小球分析：2026-12-27 14:00:00",
                    "over_under_prediction_raw": '{"over_under":"under","reason":"真实盘口"}',
                    "over_under_prediction_model_name": "test-model",
                }
                repository.update_prediction_run_fields(run_id, updates)
                with closing(repository.get_connection()) as conn:
                    saved = dict(conn.execute("SELECT * FROM prediction_runs WHERE run_id=?", (run_id,)).fetchone())
                    feedback = dict(conn.execute("SELECT * FROM feedback_logs WHERE prediction_run_id=?", (run_id,)).fetchone())
                for field, value in updates.items():
                    self.assertEqual(saved[field], value)
                for field in before_run.keys() - updates.keys():
                    self.assertEqual(saved[field], before_run[field])
                self.assertEqual(feedback, before_feedback)
                repository.update_prediction_run_fields(run_id, {"over_under_line": None})
                with closing(repository.get_connection()) as conn:
                    cleared = dict(conn.execute("SELECT * FROM prediction_runs WHERE run_id=?", (run_id,)).fetchone())
                    feedback = dict(conn.execute("SELECT * FROM feedback_logs WHERE prediction_run_id=?", (run_id,)).fetchone())
                self.assertIsNone(cleared["over_under_line"])
                self.assertEqual({key: value for key, value in cleared.items() if key != "over_under_line"},
                                 {key: value for key, value in saved.items() if key != "over_under_line"})
                self.assertEqual(feedback, before_feedback)


if __name__ == "__main__":
    unittest.main()
