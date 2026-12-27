from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collection_repository as repository


def snapshot(match_id: str, snapshot_at: str) -> dict:
    return {
        "match_id": match_id,
        "issue": "26097",
        "snapshot_at": snapshot_at,
        "home_rating": 0.0,
        "away_rating": 0.0,
        "recent_home_ppg": 0.0,
        "recent_away_ppg": 0.0,
        "recent_home_gf_pg": 0.0,
        "recent_away_gf_pg": 0.0,
        "recent_home_ga_pg": 0.0,
        "recent_away_ga_pg": 0.0,
        "home_split_ppg": 0.0,
        "away_split_ppg": 0.0,
        "home_absent_count": 0,
        "away_absent_count": 0,
        "home_doubtful_count": 0,
        "away_doubtful_count": 0,
        "home_absence_impact": 0.0,
        "away_absence_impact": 0.0,
        "lineup_home_availability": 0.0,
        "lineup_away_availability": 0.0,
        "rest_days_home": 0.0,
        "rest_days_away": 0.0,
        "schedule_load_home": 0,
        "schedule_load_away": 0,
        "h2h_edge": 0.0,
        "market_home_prob": 0.0,
        "market_draw_prob": 0.0,
        "market_away_prob": 0.0,
        "feature_payload": "{}",
    }


class FeatureSnapshotRetentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "football_data.db"
        self.patches = [
            patch.object(repository, "PRIMARY_DB_PATH", self.db_path),
            patch.object(repository, "RECOVERY_DB_PATH", self.db_path.with_name("recovery.db")),
            patch.object(repository, "DB_PATH", self.db_path),
            patch.object(
                repository,
                "READONLY_PRIMARY_URI",
                f"file:{self.db_path.as_posix()}?mode=ro&immutable=1",
            ),
        ]
        for item in self.patches:
            item.start()
        repository._ACTIVE_RW_PATH = None
        repository.init_db()
        repository.upsert_matches(
            [
                {
                    "match_id": "M1",
                    "issue": "26097",
                    "league": "Test League",
                    "match_no": "1",
                    "match_time": "2026-07-28 23:00:00",
                    "home_team": "Home",
                    "away_team": "Away",
                    "source_match_url": "https://trade.500.com/sfc/",
                    "shuju_url": "https://odds.500.com/fenxi/shuju-M1.shtml",
                    "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-M1.shtml",
                    "touzhu_url": "https://odds.500.com/fenxi/touzhu-M1.shtml",
                    "yazhi_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
                    "list_odds_win": "2.00",
                    "list_odds_draw": "3.00",
                    "list_odds_loss": "4.00",
                    "list_heat_win": "40%",
                    "list_heat_draw": "30%",
                    "list_heat_loss": "30%",
                    "sync_time": "2026-07-27 00:00:00",
                }
            ]
        )

    def tearDown(self) -> None:
        repository._ACTIVE_RW_PATH = None
        for item in reversed(self.patches):
            item.stop()
        self.tempdir.cleanup()

    def test_unreferenced_snapshot_is_replaced(self):
        first_id = repository.save_feature_snapshot(snapshot("M1", "2026-07-27 01:00:00"))
        second_id = repository.save_feature_snapshot(snapshot("M1", "2026-07-27 02:00:00"))
        rows = repository.list_feature_snapshots("M1", limit=10)
        self.assertEqual([row["snapshot_id"] for row in rows], [second_id])
        self.assertNotEqual(first_id, second_id)

    def test_prediction_referenced_snapshot_survives_recollect_and_init(self):
        first_id = repository.save_feature_snapshot(snapshot("M1", "2026-07-27 01:00:00"))

        def insert_prediction(conn):
            conn.execute(
                """
                INSERT INTO prediction_runs (match_id, issue, created_at, feature_snapshot_id)
                VALUES (?, ?, ?, ?)
                """,
                ("M1", "26097", "2026-07-27 01:05:00", first_id),
            )

        repository._run_write(insert_prediction)
        run_id = repository.list_prediction_runs("M1", limit=1)[0]["run_id"]
        repository.save_feedback_log({
            "prediction_run_id": run_id, "match_id": "M1", "actual_result": "home",
            "actual_score": "2-1", "settled_at": "2026-07-27 03:00:00",
            "hit_recommendation": 1, "roi_delta": 0.15, "roi_source": "auto", "notes": "",
        })
        second_id = repository.save_feature_snapshot(snapshot("M1", "2026-07-27 02:00:00"))
        self.assertEqual(
            {row["snapshot_id"] for row in repository.list_feature_snapshots("M1", limit=10)},
            {second_id},
        )
        self.assertIsNone(repository.get_prediction_run(run_id))
        self.assertIsNone(repository.get_feedback_log(run_id))

        repository.init_db()
        self.assertEqual(
            {row["snapshot_id"] for row in repository.list_feature_snapshots("M1", limit=10)},
            {second_id},
        )


if __name__ == "__main__":
    unittest.main()
