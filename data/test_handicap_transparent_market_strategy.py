from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import collection_repository
import prediction_engine
from handicap_transparent_market_strategy import (
    STRATEGY_KEY,
    select_transparent_market_side,
)


def quote(
    bookmaker: str,
    home_odds: float,
    away_odds: float,
    *,
    line: float = -0.5,
    captured_at: str = "2026-07-25 19:00:00",
) -> dict:
    return {
        "bookmaker": bookmaker,
        "captured_at": captured_at,
        "handicap_line": line,
        "handicap_home_odds": home_odds,
        "handicap_away_odds": away_odds,
        "is_executable": 1,
    }


class TransparentMarketRuleTests(unittest.TestCase):
    def test_selects_bid2_lower_water_when_gate_passes(self) -> None:
        decision = select_transparent_market_side(
            [
                quote("立博", 0.84, 1.02),
                quote("Bet365", 0.86, 1.00),
                quote("澳门", 0.88, 0.98),
                quote("皇冠", 0.90, 0.96),
                quote("威廉希尔", 1.01, 0.85),
                quote("易胜博", 0.99, 0.87),
            ]
        )

        self.assertEqual(decision["side"], "home")
        self.assertEqual(decision["recommendation"], "主推")
        self.assertEqual(decision["quote_count"], 6)
        self.assertAlmostEqual(decision["agreement"], 4 / 6)
        self.assertTrue(decision["core_data_ready"])

    def test_watches_when_core_market_data_is_missing(self) -> None:
        insufficient = select_transparent_market_side(
            [quote("立博", 0.84, 1.02)] * 5
        )
        missing_bid2 = select_transparent_market_side(
            [
                quote("Bet365", 0.86, 1.00),
                quote("澳门", 0.88, 0.98),
                quote("皇冠", 0.90, 0.96),
                quote("威廉希尔", 0.92, 0.94),
                quote("易胜博", 0.89, 0.97),
                quote("伟德", 0.91, 0.95),
            ]
        )

        self.assertEqual(insufficient["side"], "")
        self.assertEqual(insufficient["reason_code"], "insufficient_quote_count")
        self.assertEqual(missing_bid2["side"], "")
        self.assertEqual(missing_bid2["reason_code"], "missing_bid2_quote")

    def test_watches_when_market_agreement_is_below_gate(self) -> None:
        decision = select_transparent_market_side(
            [
                quote("立博", 0.84, 1.02),
                quote("Bet365", 0.86, 1.00),
                quote("澳门", 0.88, 0.98),
                quote("皇冠", 1.02, 0.84),
                quote("威廉希尔", 1.01, 0.85),
                quote("易胜博", 0.99, 0.87),
            ]
        )

        self.assertEqual(decision["side"], "")
        self.assertEqual(decision["reason_code"], "insufficient_market_agreement")
        self.assertTrue(decision["core_data_ready"])


class LatestHandicapMarketQuotesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.primary_db = Path(self.tempdir.name) / "football_data.db"
        self.recovery_db = Path(self.tempdir.name) / "football_data_live.db"
        self.patches = [
            patch.object(collection_repository, "PRIMARY_DB_PATH", self.primary_db),
            patch.object(collection_repository, "RECOVERY_DB_PATH", self.recovery_db),
            patch.object(collection_repository, "DB_PATH", self.primary_db),
            patch.object(
                collection_repository,
                "READONLY_PRIMARY_URI",
                f"file:{self.primary_db.as_posix()}?mode=ro&immutable=1",
            ),
        ]
        for item in self.patches:
            item.start()
        collection_repository._ACTIVE_RW_PATH = None
        collection_repository.init_db()
        collection_repository.upsert_matches(
            [
                {
                    "match_id": "M1",
                    "issue": "20260725",
                    "league": "Test",
                    "match_no": "1",
                    "match_time": "2026-07-25 20:00:00",
                    "home_team": "Home",
                    "away_team": "Away",
                    "source_match_url": "",
                    "shuju_url": "",
                    "ouzhi_url": "",
                    "touzhu_url": "",
                    "yazhi_url": "",
                    "list_odds_win": "",
                    "list_odds_draw": "",
                    "list_odds_loss": "",
                    "list_heat_win": "",
                    "list_heat_draw": "",
                    "list_heat_loss": "",
                    "sync_time": "",
                }
            ]
        )

    def tearDown(self) -> None:
        collection_repository._ACTIVE_RW_PATH = None
        for item in reversed(self.patches):
            item.stop()
        self.tempdir.cleanup()

    def test_returns_only_latest_capture_available_at_prediction_time(self) -> None:
        snapshots = []
        for captured_at, bookmaker in (
            ("2026-07-25 18:00:00", "立博"),
            ("2026-07-25 19:00:00", "立博"),
            ("2026-07-25 19:00:00", "Bet365"),
            ("2026-07-25 19:40:00", "立博"),
        ):
            snapshots.append(
                {
                    "match_id": "M1",
                    "market_type": "handicap",
                    "bookmaker": bookmaker,
                    "captured_at": captured_at,
                    "kickoff_at": "2026-07-25 20:00:00",
                    "home_odds": 0.0,
                    "draw_odds": 0.0,
                    "away_odds": 0.0,
                    "handicap_line": -0.5,
                    "handicap_home_odds": 0.88,
                    "handicap_away_odds": 0.98,
                    "source_url": "https://odds.500.com/",
                    "is_executable": 1,
                }
            )
        collection_repository.save_odds_snapshots(snapshots)

        rows = collection_repository.get_latest_executable_handicap_market_quotes(
            "M1",
            "2026-07-25 19:30:00",
        )

        self.assertEqual(len(rows), 2)
        self.assertEqual({row["bookmaker"] for row in rows}, {"立博", "Bet365"})
        self.assertTrue(all(row["captured_at"] == "2026-07-25 19:00:00" for row in rows))
        self.assertEqual(
            collection_repository.get_latest_executable_handicap_market_quotes(
                "M1",
                "2026-07-25 20:01:00",
            ),
            [],
        )

    def test_prediction_run_update_persists_transparent_market_quote_fields(self) -> None:
        with closing(collection_repository.get_connection()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_runs (
                    match_id, issue, created_at,
                    handicap_line, handicap_home_odds, handicap_away_odds,
                    handicap_expected_value, handicap_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "M1",
                    "20260725",
                    "2026-07-25 19:30:00",
                    -0.25,
                    0.95,
                    0.85,
                    0.12,
                    0.55,
                ),
            )
            run_id = int(cursor.lastrowid)
            conn.commit()

        collection_repository.update_prediction_run_fields(
            run_id,
            {
                "handicap_line": -0.75,
                "handicap_home_odds": 0.84,
                "handicap_away_odds": 1.02,
                "handicap_expected_value": 0.0,
                "handicap_confidence": 2 / 3,
            },
        )

        row = collection_repository.get_prediction_run(run_id)
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["handicap_line"], -0.75)
        self.assertAlmostEqual(row["handicap_home_odds"], 0.84)
        self.assertAlmostEqual(row["handicap_away_odds"], 1.02)
        self.assertAlmostEqual(row["handicap_expected_value"], 0.0)
        self.assertAlmostEqual(row["handicap_confidence"], 2 / 3)


class TransparentMarketProductionApplicationTests(unittest.TestCase):
    def test_rewrites_only_selected_match_with_transparent_market_decision(self) -> None:
        rows = [
            {"run_id": 11, "match_id": "M1", "created_at": "2026-07-25 19:30:00"},
            {"run_id": 12, "match_id": "M2", "created_at": "2026-07-25 19:30:00"},
        ]
        quotes = [
            quote("立博", 0.84, 1.02),
            quote("Bet365", 0.86, 1.00),
            quote("澳门", 0.88, 0.98),
            quote("皇冠", 0.90, 0.96),
            quote("威廉希尔", 1.01, 0.85),
            quote("易胜博", 0.99, 0.87),
        ]

        with (
            patch.object(prediction_engine, "_latest_issue_prediction_rows", return_value=rows),
            patch.object(prediction_engine, "get_feedback_log", return_value=None),
            patch.object(
                prediction_engine,
                "get_latest_executable_handicap_market_quotes",
                return_value=quotes,
            ),
            patch.object(prediction_engine, "save_strategy_shadow_run") as save_shadow,
            patch.object(prediction_engine, "update_prediction_run_fields") as update_fields,
            patch.object(prediction_engine, "_refresh_auto_handicap_feedback"),
        ):
            result = prediction_engine.apply_handicap_transparent_market_rule_to_issue(
                "20260725",
                match_ids=["M1"],
            )

        self.assertEqual(result["sample_count"], 1)
        self.assertEqual(result["action_count"], 1)
        self.assertEqual(result["strategy_key"], STRATEGY_KEY)
        self.assertEqual(update_fields.call_count, 1)
        run_id, fields = update_fields.call_args.args
        self.assertEqual(run_id, 11)
        self.assertEqual(fields["handicap_recommendation"], "主推")
        self.assertEqual(fields["handicap_recommended_side"], "home")
        self.assertEqual(fields["handicap_strategy_version"], STRATEGY_KEY)
        self.assertEqual(fields["handicap_line"], -0.5)
        self.assertIn("透明市场逐场策略", fields["handicap_reason"])
        self.assertEqual(save_shadow.call_args.args[0]["strategy_version"], STRATEGY_KEY)

    def test_missing_market_inputs_force_watch_without_model_fallback(self) -> None:
        row = {"run_id": 21, "match_id": "M3", "created_at": "2026-07-25 19:30:00"}
        with (
            patch.object(prediction_engine, "_latest_issue_prediction_rows", return_value=[row]),
            patch.object(prediction_engine, "get_feedback_log", return_value=None),
            patch.object(
                prediction_engine,
                "get_latest_executable_handicap_market_quotes",
                return_value=[],
            ),
            patch.object(prediction_engine, "save_strategy_shadow_run"),
            patch.object(prediction_engine, "update_prediction_run_fields") as update_fields,
            patch.object(prediction_engine, "_refresh_auto_handicap_feedback"),
        ):
            result = prediction_engine.apply_handicap_transparent_market_rule_to_issue(
                "20260725"
            )

        self.assertEqual(result["action_count"], 0)
        self.assertEqual(result["missing_data_count"], 1)
        fields = update_fields.call_args.args[1]
        self.assertEqual(fields["handicap_recommendation"], "观望")
        self.assertEqual(fields["handicap_recommended_side"], "")
        self.assertEqual(fields["handicap_eligible"], 0)
        self.assertNotIn("handicap_line", fields)
        self.assertIn("不使用其它模型或赛果降级补选", fields["handicap_reason"])


if __name__ == "__main__":
    unittest.main()
