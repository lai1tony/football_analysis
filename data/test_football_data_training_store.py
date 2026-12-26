from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from football_data_training_config import TrainingPaths, complete_season_codes, season_code
from football_data_training_store import (
    _export_query_to_parquet,
    build_store,
    build_training_example,
    extract_market_quotes,
    inspect_csv_bytes,
    select_quote,
)


class FootballDataTrainingStoreTests(unittest.TestCase):
    def test_season_codes_cover_cross_century_ranges(self) -> None:
        self.assertEqual(season_code(1999), "9900")
        self.assertEqual(season_code(2025), "2526")
        self.assertEqual(complete_season_codes(2024, 2025), ("2425", "2526"))

    def test_csv_inspection_accepts_required_columns(self) -> None:
        payload = b"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,01/01/25,A,B,1,0\n"
        columns, rows = inspect_csv_bytes(payload, "2425")
        self.assertEqual(rows, 1)
        self.assertIn("HomeTeam", columns)

    def test_csv_inspection_accepts_early_utf8_bom_and_legacy_team_columns(self) -> None:
        bom_payload = "Div,Date,HomeTeam,AwayTeam\nE0,01/01/22,A,B\n".encode("utf-8-sig")
        self.assertEqual(inspect_csv_bytes(bom_payload, "2122")[1], 1)
        legacy_payload = b"Div,Date,HT,AT,FTHG,FTAG\nG1,01/01/01,A,B,1,0\n"
        self.assertEqual(inspect_csv_bytes(legacy_payload, "0001")[1], 1)

    def test_extracts_early_and_close_quotes_from_modern_columns(self) -> None:
        row = {
            "B365H": 2.2,
            "B365D": 3.3,
            "B365A": 3.1,
            "B365CH": 2.1,
            "B365CD": 3.4,
            "B365CA": 3.3,
            "B365>2.5": 1.9,
            "B365<2.5": 1.95,
            "B365C>2.5": 1.85,
            "B365C<2.5": 2.0,
            "AHh": -0.25,
            "B365AHH": 1.93,
            "B365AHA": 1.97,
            "AHCh": -0.5,
            "B365CAHH": 2.01,
            "B365CAHA": 1.89,
        }
        quotes = extract_market_quotes(row)
        self.assertEqual(select_quote(quotes, "wdl", "early")["home_odds"], 2.2)
        self.assertEqual(select_quote(quotes, "wdl", "close")["away_odds"], 3.3)
        self.assertEqual(select_quote(quotes, "totals", "close")["over_odds"], 1.85)
        self.assertEqual(select_quote(quotes, "asian_handicap", "early")["line"], -0.25)
        self.assertEqual(select_quote(quotes, "asian_handicap", "close")["line"], -0.5)

    def test_extracts_old_betbrain_handicap_and_builds_five_state_label(self) -> None:
        row = {
            "BbAHh": -0.75,
            "BbAvAHH": 2.01,
            "BbAvAHA": 1.84,
            "BbAvH": 1.8,
            "BbAvD": 3.4,
            "BbAvA": 4.2,
            "BbAv>2.5": 1.91,
            "BbAv<2.5": 1.89,
        }
        quotes = extract_market_quotes(row)
        match = {
            "match_id": "m1",
            "division": "E0",
            "league": "ENG-Premier League",
            "is_core": 1,
            "season": "0506",
            "match_date": "2005-08-13",
            "kickoff_at_local": "2005-08-13 12:00:00",
            "home_team": "Home",
            "away_team": "Away",
            "home_goals": 1,
            "away_goals": 0,
        }
        example = build_training_example(match, quotes, "early")
        self.assertIsNotNone(example)
        self.assertEqual(example["handicap_bookmaker"], "BbAv")
        self.assertEqual(example["home_settlement_state"], "half_win")
        self.assertEqual(example["away_settlement_state"], "half_loss")

    def test_builds_isolated_sqlite_and_parquet_store(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = TrainingPaths.from_root(Path(temporary))
            paths.ensure()
            raw = paths.raw / "E0_2526.csv"
            raw.write_text(
                "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,AvgH,AvgD,AvgA,"
                "Avg>2.5,Avg<2.5,AHh,AvgAHH,AvgAHA,AvgCH,AvgCD,AvgCA,"
                "AvgC>2.5,AvgC<2.5,AHCh,AvgCAHH,AvgCAHA\n"
                "E0,15/08/2025,20:00,Home,Away,1,0,H,2.0,3.4,3.8,1.9,1.9,"
                "-0.5,1.95,1.95,1.9,3.5,4.0,1.85,2.0,-0.75,2.0,1.9\n",
                encoding="utf-8",
            )
            payload = raw.read_bytes()
            columns = raw.read_text(encoding="utf-8").splitlines()[0].split(",")
            manifest = {
                "generated_at": "2026-07-27T00:00:00+00:00",
                "requested_seasons": ["2526"],
                "results": [
                    {
                        "division": "E0",
                        "season": "2526",
                        "url": "https://example.test/E0.csv",
                        "relative_path": raw.relative_to(paths.root).as_posix(),
                        "status": "downloaded",
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                        "row_count": 1,
                        "columns": columns,
                    }
                ],
            }
            paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
            frame = pd.DataFrame(
                [
                    {
                        "league": "ENG-Premier League",
                        "season": "2526",
                        "game": "game-1",
                        "date": pd.Timestamp("2025-08-15 20:00:00"),
                        "home_team": "Home",
                        "away_team": "Away",
                        "FTHG": 1,
                        "FTAG": 0,
                        "FTR": "H",
                        "AvgH": 2.0,
                        "AvgD": 3.4,
                        "AvgA": 3.8,
                        "Avg>2.5": 1.9,
                        "Avg<2.5": 1.9,
                        "AHh": -0.5,
                        "AvgAHH": 1.95,
                        "AvgAHA": 1.95,
                        "AvgCH": 1.9,
                        "AvgCD": 3.5,
                        "AvgCA": 4.0,
                        "AvgC>2.5": 1.85,
                        "AvgC<2.5": 2.0,
                        "AHCh": -0.75,
                        "AvgCAHH": 2.0,
                        "AvgCAHA": 1.9,
                    }
                ]
            )
            validation = {
                "soccerdata_version": "test",
                "generated_at": "2026-07-27T00:00:00+00:00",
                "divisions": {
                    "E0": {
                        "seasons": ["2526"],
                        "expected_rows": {"2526": 1},
                        "soccerdata_rows": {"2526": 1},
                        "row_counts_match": True,
                    }
                },
                "all_row_counts_match": True,
            }
            with patch(
                "football_data_training_store.load_source_frames",
                return_value=([("E0", frame)], validation),
            ):
                report = build_store(paths, ["E0"], ["2526"])
            self.assertEqual(report["inserted"]["matches"], 1)
            self.assertEqual(report["inserted"]["handicap_training_examples"], 2)
            conn = sqlite3.connect(paths.store)
            try:
                states = conn.execute(
                    "SELECT phase, home_settlement_state FROM handicap_training_examples ORDER BY phase"
                ).fetchall()
            finally:
                conn.close()
            self.assertEqual(states, [("close", "half_win"), ("early", "full_win")])
            self.assertTrue((paths.parquet / "handicap_training_examples.parquet").exists())

    def test_parquet_export_keeps_nullable_integer_schema_across_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            conn = sqlite3.connect(":memory:")
            try:
                conn.execute("CREATE TABLE sample (id INTEGER NOT NULL, score INTEGER)")
                conn.executemany("INSERT INTO sample VALUES (?, ?)", [(1, 2), (2, None)])
                output = Path(temporary) / "sample.parquet"
                _export_query_to_parquet(
                    conn,
                    "SELECT * FROM sample ORDER BY id",
                    output,
                    chunksize=1,
                )
                frame = pd.read_parquet(output)
            finally:
                conn.close()
            self.assertEqual(len(frame), 2)
            self.assertTrue(pd.isna(frame.loc[1, "score"]))


if __name__ == "__main__":
    unittest.main()
