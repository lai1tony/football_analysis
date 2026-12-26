from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import collection_repository
import prediction_engine


class ReviewModelSettlementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.tempdir.name) / "football_data.db"
        self.patches = [
            patch.object(collection_repository, "PRIMARY_DB_PATH", self.database_path),
            patch.object(collection_repository, "RECOVERY_DB_PATH", self.database_path.with_name("football_data_live.db")),
            patch.object(collection_repository, "DB_PATH", self.database_path),
            patch.object(
                collection_repository,
                "READONLY_PRIMARY_URI",
                f"file:{self.database_path.as_posix()}?mode=ro&immutable=1",
            ),
        ]
        for item in self.patches:
            item.start()
        collection_repository._ACTIVE_RW_PATH = None
        collection_repository.init_db()

    def tearDown(self) -> None:
        collection_repository._ACTIVE_RW_PATH = None
        for item in reversed(self.patches):
            item.stop()
        self.tempdir.cleanup()

    def insert_match(self, match_id: str, issue: str = "20261220") -> None:
        with closing(collection_repository.get_connection()) as conn:
            conn.execute(
                """
                INSERT INTO matches (match_id, issue, match_time, home_team, away_team)
                VALUES (?, ?, '2026-12-20 20:00:00', '主队', '客队')
                """,
                (match_id, issue),
            )
            conn.commit()

    def insert_run(
        self,
        match_id: str,
        *,
        recommended_outcome: str,
        handicap_side: str,
        handicap_line: float,
        created_at: str = "2026-12-20 18:00:00",
        review_model: bool = True,
    ) -> int:
        self.insert_match(match_id)
        is_review = int(review_model)
        with closing(collection_repository.get_connection()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_runs (
                    match_id, issue, created_at,
                    recommendation, recommended_outcome, suggested_stake_pct,
                    strategy_version, effective_recommendation,
                    effective_stake_pct, effective_action_source,
                    handicap_recommendation, handicap_recommended_side,
                    handicap_line, handicap_home_odds, handicap_away_odds,
                    handicap_suggested_stake_pct, handicap_strategy_version
                ) VALUES (?, '20261220', ?, '观望', ?, 0, ?, '观望', 0, ?,
                          '观望', ?, ?, 1.9, 1.9, 0, ?)
                """,
                (
                    match_id,
                    created_at,
                    recommended_outcome,
                    "review_model_v1" if is_review else "legacy",
                    "review_model" if is_review else "legacy_strategy",
                    handicap_side,
                    handicap_line,
                    "review_model_v1" if is_review else "legacy",
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def test_review_model_summary_counts_wdl_and_asian_handicap_separately(self) -> None:
        scenarios = (
            ("half-win", "draw", "home", 0.25, "draw", "1-1"),
            ("half-loss", "away", "home", -0.25, "home", "1-1"),
            ("push", "draw", "home", 0.0, "draw", "0-0"),
            ("missing-score", "home", "away", 0.0, "away", ""),
        )
        for match_id, prediction, side, line, actual_result, actual_score in scenarios:
            run_id = self.insert_run(
                match_id,
                recommended_outcome=prediction,
                handicap_side=side,
                handicap_line=line,
            )
            prediction_engine.record_feedback(
                run_id,
                match_id,
                actual_result,
                actual_score=actual_score,
                result_status="settled",
            )

        legacy_run_id = self.insert_run(
            "legacy",
            recommended_outcome="home",
            handicap_side="",
            handicap_line=0.0,
            review_model=False,
        )
        prediction_engine.record_feedback(
            legacy_run_id,
            "legacy",
            "home",
            actual_score="1-0",
            roi_delta=0.12,
            result_status="settled",
        )

        summary = collection_repository.get_feedback_summary("20261220")

        self.assertEqual(summary["total_predictions"], 1)
        self.assertEqual(summary["hit_predictions"], 1)
        self.assertAlmostEqual(summary["total_roi"], 0.12)
        self.assertEqual(summary["review_model_matches"], 4)
        self.assertEqual(summary["review_model_wdl_hits"], 2)
        self.assertAlmostEqual(summary["review_model_wdl_hit_rate"], 0.5)
        self.assertEqual(summary["review_model_handicap_samples"], 2)
        self.assertEqual(summary["review_model_handicap_hits"], 1)
        self.assertAlmostEqual(summary["review_model_handicap_hit_rate"], 0.5)
        self.assertEqual(summary["review_model_handicap_pushes"], 1)

    def test_review_model_summary_counts_only_valid_settled_over_under_predictions(self) -> None:
        scenarios = (
            ("over-full-win", "over", 2.5, "2-1", "completed"),
            ("over-half-win", "over", 2.75, "2-1", "completed"),
            ("over-half-loss", "over", 3.25, "2-1", "completed"),
            ("over-full-loss", "over", 3.5, "2-1", "completed"),
            ("over-push", "over", 3.0, "2-1", "completed"),
            ("under-full-win", "under", 3.5, "2-1", "completed"),
            ("under-half-win", "under", 3.25, "2-1", "completed"),
            ("under-half-loss", "under", 2.75, "2-1", "completed"),
            ("under-full-loss", "under", 2.5, "2-1", "completed"),
            ("under-push", "under", 3.0, "2-1", "completed"),
            ("zero-line", "over", 0.0, "1-0", "completed"),
            ("failed", "over", 2.5, "2-1", "failed"),
            ("skipped", "over", 2.5, "2-1", "skipped"),
            ("invalid-side", "home", 2.5, "2-1", "completed"),
            ("missing-line", "over", None, "2-1", "completed"),
            ("invalid-line", "over", "invalid", "2-1", "completed"),
            ("non-quarter-line", "over", 2.6, "2-1", "completed"),
            ("non-finite-line", "over", float("inf"), "2-1", "completed"),
            ("negative-line", "over", -0.5, "2-1", "completed"),
            ("missing-score", "over", 2.5, "", "completed"),
            ("bad-score", "over", 2.5, "2-1-0", "completed"),
            ("negative-score", "over", 2.5, "-1-2", "completed"),
            ("no-feedback", "over", 2.5, "2-1", "completed"),
            ("legacy", "over", 2.5, "2-1", "completed"),
            ("other-issue", "under", 4.5, "2-1", "completed"),
        )
        for match_id, side, line, score, status in scenarios:
            run_id = self.insert_run(
                match_id, recommended_outcome="home", handicap_side="home",
                handicap_line=0.0, review_model=match_id != "legacy",
            )
            with closing(collection_repository.get_connection()) as conn:
                conn.execute(
                    """UPDATE prediction_runs SET over_under_prediction = ?,
                       over_under_line = ?, over_under_prediction_status = ?, issue = ?
                       WHERE run_id = ?""",
                    (side, line, status, "20261219" if match_id == "other-issue" else "20261220", run_id),
                )
                conn.commit()
            if match_id != "no-feedback":
                prediction_engine.record_feedback(
                    run_id, match_id, "home", actual_score=score, result_status="settled",
                )

        for kwargs, samples, hits, pushes in (
            ({"issue": "20261220"}, 9, 5, 2),
            ({"issues": ["20261220"]}, 9, 5, 2),
            ({}, 10, 6, 2),
            ({"issue": "20261219"}, 1, 1, 0),
            ({"issue": "missing"}, 0, 0, 0),
            ({"issues": []}, 0, 0, 0),
        ):
            with self.subTest(scope=kwargs):
                summary = collection_repository.get_feedback_summary(**kwargs)
                self.assertEqual(summary["review_model_over_under_samples"], samples)
                self.assertEqual(summary["review_model_over_under_hits"], hits)
                self.assertEqual(summary["review_model_over_under_pushes"], pushes)
                self.assertAlmostEqual(
                    summary["review_model_over_under_hit_rate"], hits / samples if samples else 0.0,
                )

    def test_review_model_feedback_is_prediction_only_and_excluded_from_backtest(self) -> None:
        match_id = "review-only"
        run_id = self.insert_run(
            match_id,
            recommended_outcome="home",
            handicap_side="home",
            handicap_line=0.0,
        )

        result = prediction_engine.record_feedback(
            run_id,
            match_id,
            "home",
            actual_score="2-0",
            roi_delta=0.75,
            result_status="settled",
        )
        feedback = collection_repository.get_feedback_log(run_id)

        self.assertEqual(feedback["roi_source"], "prediction_only")
        self.assertEqual(feedback["roi_delta"], 0.0)
        self.assertEqual(feedback["handicap_roi_delta"], 0.0)
        self.assertEqual(result["roi_delta"], 0.0)
        self.assertEqual(result["summary"]["total_predictions"], 0)
        self.assertEqual(collection_repository.list_backtest_rows(limit=None), [])

    def test_review_model_settlement_skips_strategy_shadow_and_refresh_keeps_hits(self) -> None:
        match_id = "review-refresh"
        run_id = self.insert_run(
            match_id,
            recommended_outcome="home",
            handicap_side="home",
            handicap_line=0.0,
        )

        with patch.object(prediction_engine, "settle_strategy_shadow_runs") as mock_shadow:
            prediction_engine.record_feedback(
                run_id,
                match_id,
                "home",
                actual_score="2-0",
                result_status="settled",
            )
        mock_shadow.assert_not_called()

        collection_repository.save_feedback_log(
            {
                "prediction_run_id": run_id,
                "match_id": match_id,
                "actual_result": "home",
                "actual_score": "2-0",
                "settled_at": "2026-12-20 21:00:00",
                "hit_recommendation": 1,
                "roi_delta": 0.0,
                "handicap_actual_result": "home",
                "handicap_settlement_state": "full_win",
                "handicap_hit": 0,
                "handicap_roi_delta": 0.25,
                "roi_source": "auto",
                "notes": "",
            }
        )

        prediction_engine._refresh_auto_handicap_feedback(run_id)
        feedback = collection_repository.get_feedback_log(run_id)

        self.assertEqual(feedback["handicap_hit"], 1)
        self.assertEqual(feedback["handicap_roi_delta"], 0.0)
        self.assertEqual(feedback["roi_source"], "prediction_only")

    def test_review_model_handicap_lines_settle_from_home_goal_difference(self) -> None:
        scenarios = (
            (
                "home-gives-half",
                "亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/半球/0.98",
                "home",
                "full_loss",
                0,
            ),
            (
                "home-receives-quarter",
                "亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/受平手/半球/0.98",
                "home",
                "half_win",
                1,
            ),
        )
        for match_id, summary, side, expected_state, expected_hit in scenarios:
            prediction = prediction_engine._parse_review_model_prediction_payload(
                '{"wdl":1,"handicap_side":"home"}',
                {"asian_handicap_summary": summary},
            )
            run_id = self.insert_run(
                match_id,
                recommended_outcome="draw",
                handicap_side=side,
                handicap_line=prediction["handicap_line"],
            )

            prediction_engine.record_feedback(
                run_id,
                match_id,
                "draw",
                actual_score="1-1",
                result_status="settled",
            )
            feedback = collection_repository.get_feedback_log(run_id)

            self.assertEqual(feedback["handicap_settlement_state"], expected_state)
            self.assertEqual(feedback["handicap_hit"], expected_hit)


if __name__ == "__main__":
    unittest.main()
