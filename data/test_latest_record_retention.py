from __future__ import annotations

import sqlite3
import threading
import unittest
from contextlib import closing

import collection_repository as repository
from test_feedback_backtest import TemporaryDatabaseTestCase
from test_feature_snapshot_retention import snapshot


def quote(match_id: str, market_type: str, bookmaker: str, price: float = 2.0) -> dict:
    return {
        "match_id": match_id, "market_type": market_type, "bookmaker": bookmaker,
        "captured_at": "2026-04-29 18:00:00", "kickoff_at": "2026-04-29 20:00:00",
        "home_odds": price, "draw_odds": 3.2, "away_odds": 3.8,
        "handicap_line": 0.0, "handicap_home_odds": price, "handicap_away_odds": 2.0,
        "source_url": "https://example.com/quotes", "is_executable": 1,
    }


class LatestRecordRetentionTests(TemporaryDatabaseTestCase):
    def test_reprediction_replaces_old_run_and_its_feedback_only_for_that_match(self) -> None:
        for match_id in ("M1", "M2"):
            self.insert_match(match_id, issue="26088")
        old_id = repository.save_prediction_run(self.prediction_payload(
            "M1", issue="26088", created_at="2026-04-29 18:00:00",
        ))
        other_id = repository.save_prediction_run(self.prediction_payload(
            "M2", issue="26088", created_at="2026-04-29 18:00:00",
        ))
        with closing(repository.get_connection()) as conn:
            conn.executemany(
                "INSERT INTO feedback_logs (prediction_run_id, match_id, actual_result, hit_recommendation) VALUES (?, ?, 'home', 1)",
                [(old_id, "M1"), (other_id, "M2")],
            )
            conn.execute("UPDATE matches SET actual_result = 'home', actual_score = '2-1' WHERE match_id = 'M1'")
            conn.execute("INSERT INTO issue_top_picks (issue, rank, match_id, run_id) VALUES ('26088', 1, 'M1', ?)", (old_id,))
            conn.executemany(
                "INSERT INTO strategy_shadow_runs (model_type, match_id, strategy_version) VALUES ('outcome', ?, 'old')",
                [("M1",), ("M2",)],
            )
            conn.commit()

        latest_id = repository.save_prediction_run(self.prediction_payload(
            "M1", issue="26088", created_at="2026-04-29 23:00:00", recommended_outcome="away",
        ))

        self.assertEqual([run["run_id"] for run in repository.list_prediction_runs("M1", limit=None)], [latest_id])
        self.assertIsNone(repository.get_prediction_run(old_id))
        self.assertIsNone(repository.get_feedback_log(old_id))
        self.assertEqual(repository.get_prediction_run(latest_id)["recommended_outcome"], "away")
        self.assertEqual([run["run_id"] for run in repository.list_prediction_runs("M2", limit=None)], [other_id])
        self.assertIsNotNone(repository.get_feedback_log(other_id))
        self.assertEqual(repository.get_feedback_summary()["total_predictions"], 1)
        match = repository.get_match("M1")
        self.assertEqual((match["actual_result"], match["actual_score"]), ("home", "2-1"))
        with closing(repository.get_connection()) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM issue_top_picks WHERE match_id = 'M1'").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT match_id FROM strategy_shadow_runs").fetchall()[0][0], "M2")

    def test_new_feature_snapshot_replaces_old_snapshot_and_invalidates_prediction(self) -> None:
        for match_id in ("M1", "M2"):
            self.insert_match(match_id, issue="26097")
        old_snapshot = repository.save_feature_snapshot(snapshot("M1", "2026-04-29 17:00:00"))
        other_snapshot = repository.save_feature_snapshot(snapshot("M2", "2026-04-29 17:00:00"))
        run_id = repository.save_prediction_run({
            **self.prediction_payload("M1", issue="26097", created_at="2026-04-29 17:30:00"),
            "feature_snapshot_id": old_snapshot,
        })
        repository.save_feedback_log({
            "prediction_run_id": run_id, "match_id": "M1", "actual_result": "home",
            "actual_score": "2-1", "settled_at": "2026-04-29 22:00:00",
            "hit_recommendation": 1, "roi_delta": 0.0, "roi_source": "auto", "notes": "",
        })

        latest_id = repository.save_feature_snapshot(snapshot("M1", "2026-04-29 18:00:00"))

        self.assertEqual([row["snapshot_id"] for row in repository.list_feature_snapshots("M1", limit=10)], [latest_id])
        self.assertIsNone(repository.get_prediction_run(run_id))
        self.assertIsNone(repository.get_feedback_log(run_id))
        self.assertEqual(repository.get_latest_feature_snapshot("M2")["snapshot_id"], other_snapshot)

    def test_prediction_attempt_clear_removes_old_success_but_preserves_collection(self) -> None:
        for match_id in ("M1", "M2"):
            self.insert_match(match_id, issue="26097")
        snapshot_id = repository.save_feature_snapshot(snapshot("M1", "2026-04-29 17:00:00"))
        old_id = repository.save_prediction_run(self.prediction_payload("M1", issue="26097", created_at="2026-04-29 18:00:00"))
        other_id = repository.save_prediction_run(self.prediction_payload("M2", issue="26097", created_at="2026-04-29 18:00:00"))
        with closing(repository.get_connection()) as conn:
            conn.execute("INSERT INTO feedback_logs (prediction_run_id, match_id) VALUES (?, 'M1')", (old_id,))
            conn.commit()

        repository.clear_prediction_runs("M1")

        self.assertIsNone(repository.get_prediction_run(old_id))
        self.assertIsNone(repository.get_feedback_log(old_id))
        self.assertEqual(repository.get_latest_feature_snapshot("M1")["snapshot_id"], snapshot_id)
        self.assertIsNotNone(repository.get_match("M1"))
        self.assertIsNotNone(repository.get_prediction_run(other_id))

    def test_failed_latest_collection_clears_old_results_without_touching_other_matches(self) -> None:
        for match_id in ("M1", "M2"):
            self.insert_match(match_id, issue="26088")
            repository.save_feature_snapshot({**snapshot(match_id, "2026-04-29 17:00:00"), "issue": "26088"})
        with closing(repository.get_connection()) as conn:
            conn.executemany(
                "INSERT INTO analyses (match_id, collected_at, recent_form_home, asian_handicap_summary, over_under_summary) VALUES (?, 'old', 'old form', 'old handicap', 'old totals')",
                [("M1",), ("M2",)],
            )
            conn.commit()
        old_id = repository.save_prediction_run(self.prediction_payload("M1", issue="26088", created_at="2026-04-29 18:00:00"))
        other_id = repository.save_prediction_run(self.prediction_payload("M2", issue="26088", created_at="2026-04-29 18:00:00"))
        repository.save_odds_snapshots([quote("M1", "handicap", "A"), quote("M2", "handicap", "A")])
        with closing(repository.get_connection()) as conn:
            conn.execute("INSERT INTO feedback_logs (prediction_run_id, match_id) VALUES (?, 'M1')", (old_id,))
            conn.commit()

        repository.save_failed_analysis("M1", "采集失败：latest failed", "2026-04-29 19:00:00")

        analysis = repository.get_match_analysis("M1")
        self.assertEqual(analysis["collected_at"], "2026-04-29 19:00:00")
        self.assertEqual(analysis["remarks"], "采集失败：latest failed")
        for field in ("recent_form_home", "asian_handicap_summary", "over_under_summary"):
            self.assertEqual(analysis[field], "")
        self.assertEqual(repository.list_prediction_runs("M1", limit=None), [])
        self.assertIsNone(repository.get_feedback_log(old_id))
        self.assertIsNone(repository.get_latest_feature_snapshot("M1"))
        self.assertEqual(repository.list_odds_snapshots_for_match("M1"), [])
        self.assertEqual(repository.get_prediction_run(other_id)["match_id"], "M2")
        self.assertEqual(repository.get_match_analysis("M2")["recent_form_home"], "old form")
        self.assertIsNotNone(repository.get_latest_feature_snapshot("M2"))
        self.assertEqual(len(repository.list_odds_snapshots_for_match("M2")), 1)

    def test_quote_replacement_keeps_entire_new_batch_and_unrelated_groups(self) -> None:
        for match_id in ("M1", "M2"):
            self.insert_match(match_id, issue="26088")
        repository.save_odds_snapshots([
            quote("M1", "handicap", "A"), quote("M1", "handicap", "B"),
            quote("M1", "outcome", "A"), quote("M2", "handicap", "A"),
        ])
        other = repository.list_odds_snapshots_for_match("M2")[0]["odds_snapshot_id"]

        repository.save_odds_snapshots([quote("M1", "handicap", "A", 1.8), quote("M1", "handicap", "C", 2.2)])

        rows = repository.list_odds_snapshots_for_match("M1")
        self.assertEqual({row["bookmaker"]: row["home_odds"] for row in rows if row["market_type"] == "handicap"}, {"A": 1.8, "C": 2.2})
        self.assertEqual(len([row for row in rows if row["market_type"] == "outcome"]), 1)
        self.assertEqual(repository.list_odds_snapshots_for_match("M2")[0]["odds_snapshot_id"], other)

    def test_init_keeps_latest_rows_children_and_repairs_deleted_snapshot_reference(self) -> None:
        for match_id in ("M1", "M2"):
            self.insert_match(match_id, issue="26088")
        with closing(repository.get_connection()) as conn:
            for name in ("idx_prediction_runs_match_id_unique", "idx_feature_snapshots_match_id_unique", "idx_feedback_logs_match_id_unique"):
                conn.execute(f"DROP INDEX IF EXISTS {name}")
            snapshot_ids = [conn.execute(
                "INSERT INTO feature_snapshots (match_id, issue, snapshot_at) VALUES (?, '26088', ?)",
                values,
            ).lastrowid for values in (("M1", "old"), ("M1", "new"), ("M2", "other"))]
            run_ids = [conn.execute(
                "INSERT INTO prediction_runs (match_id, issue, created_at, feature_snapshot_id) VALUES (?, '26088', ?, ?)",
                values,
            ).lastrowid for values in (("M1", "old", snapshot_ids[0]), ("M1", "new", snapshot_ids[0]), ("M2", "other", snapshot_ids[2]))]
            for rank, (match_id, run_id) in enumerate(zip(("M1", "M1", "M2"), run_ids), 1):
                conn.execute("INSERT INTO feedback_logs (prediction_run_id, match_id) VALUES (?, ?)", (run_id, match_id))
                conn.execute("INSERT INTO issue_top_picks (issue, rank, match_id, run_id) VALUES ('26088', ?, ?, ?)", (rank, match_id, run_id))
            conn.commit()

        repository.init_db()
        repository.init_db()

        self.assertEqual([row["run_id"] for row in repository.list_prediction_runs("M1", limit=None)], [run_ids[1]])
        self.assertEqual([row["snapshot_id"] for row in repository.list_feature_snapshots("M1", limit=10)], [snapshot_ids[1]])
        self.assertEqual(repository.get_prediction_run(run_ids[1])["feature_snapshot_id"], 0)
        self.assertEqual(repository.get_prediction_run(run_ids[2])["feature_snapshot_id"], snapshot_ids[2])
        self.assertIsNone(repository.get_feedback_log(run_ids[0]))
        self.assertIsNotNone(repository.get_feedback_log(run_ids[1]))
        self.assertIsNotNone(repository.get_feedback_log(run_ids[2]))
        with closing(repository.get_connection()) as conn:
            self.assertEqual({row[0] for row in conn.execute("SELECT run_id FROM issue_top_picks")}, set(run_ids[1:]))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO prediction_runs (match_id, issue, created_at) VALUES ('M1', '26088', 'duplicate')")
            conn.rollback()
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO feature_snapshots (match_id, snapshot_at) VALUES ('M1', 'duplicate')")

    def test_same_match_operations_are_serialized_and_other_matches_can_run(self) -> None:
        first_entered, release_first = threading.Event(), threading.Event()
        second_attempted, second_entered, other_entered = threading.Event(), threading.Event(), threading.Event()
        errors = []

        @repository.serialized_match_operation
        def operation(match_id: str, hold: bool) -> None:
            if hold:
                first_entered.set()
                if not release_first.wait(10):
                    raise AssertionError("first operation was not released")
            elif match_id == "M1":
                second_entered.set()
            else:
                other_entered.set()

        def run(match_id: str, hold: bool) -> None:
            if match_id == "M1" and not hold:
                second_attempted.set()
            try:
                operation(match_id, hold)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=run, args=values) for values in (("M1", True), ("M1", False), ("M2", False))]
        try:
            threads[0].start()
            self.assertTrue(first_entered.wait(3))
            for thread in threads[1:]:
                thread.start()
            self.assertTrue(second_attempted.wait(3))
            self.assertTrue(other_entered.wait(3))
            self.assertFalse(second_entered.wait(0.1))
        finally:
            release_first.set()
            for thread in threads:
                if thread.ident is not None:
                    thread.join(3)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertTrue(second_entered.is_set())
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
