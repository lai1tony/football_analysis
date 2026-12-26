import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import collection_repository
from feature_engine import extract_asian_handicap
from collection_service import (
    _is_executable_bookmaker,
    _normalized_kickoff_at,
    _is_pre_match_capture,
    extract_company_handicap_quotes,
    extract_company_odds_quotes,
    select_bookmaker_allowlist,
)


class ExecutableOddsTests(unittest.TestCase):
    def test_extracts_bookmaker_wdl_quote(self) -> None:
        html = """
        <table id="datatb">
          <tr class="tr1" id="3"><td>1</td><td>B***** B***** (英国)</td><td>2.00 3.20 4.00 2.10 3.10 3.90</td></tr>
        </table>
        """
        quotes = extract_company_odds_quotes(html)
        self.assertEqual(quotes[0]["bookmaker"], "Bet365")
        self.assertEqual(quotes[0]["bookmaker_id"], "3")
        self.assertEqual(quotes[0]["home_odds"], 2.10)

    def test_extracts_bookmaker_handicap_quote(self) -> None:
        html = """
        <table><tr class="tr1" xls="row" id="3"><td>1</td><td>B*****</td><td>
          <table class="pl_table_data">
            <tr><td>0.92</td><td>受平手/半球</td><td>0.96</td></tr>
            <tr><td>0.90</td><td>平手</td><td>0.98</td></tr>
          </table>
        </td></tr></table>
        """
        quotes = extract_company_handicap_quotes(html)
        self.assertEqual(quotes[0]["bookmaker"], "Bet365")
        self.assertEqual(quotes[0]["bookmaker_id"], "3")
        self.assertEqual(quotes[0]["current_line"], 0.25)

    def test_handicap_parser_excludes_summary_rows(self) -> None:
        html = """
        <table>
          <tr><td>最低值</td><td><table class="pl_table_data">
            <tr><td>0.80</td><td>平手</td><td>1.00</td></tr>
            <tr><td>0.90</td><td>平手</td><td>0.90</td></tr>
          </table></td></tr>
          <tr class="tr2" xls="row" id="2"><td>1</td><td>立* 立*</td><td>
            <table class="pl_table_data">
              <tr><td>0.92</td><td>半球</td><td>0.96</td></tr>
              <tr><td>0.90</td><td>平手</td><td>0.98</td></tr>
            </table>
          </td></tr>
        </table>
        """
        quotes = extract_company_handicap_quotes(html)
        self.assertEqual(len(quotes), 1)
        self.assertEqual(quotes[0]["bookmaker"], "立博")
        self.assertEqual(quotes[0]["current_line"], -0.5)

    def test_full_chinese_quarter_line_is_parsed(self) -> None:
        parsed = extract_asian_handicap(
            "亚盘平均 初盘 0.90/平手/0.98 -> 即时 0.92/受平手/半球/0.96"
        )
        self.assertEqual(parsed["current_line"], 0.25)

    def test_allowlist_is_smallest_greedy_cover(self) -> None:
        selected = select_bookmaker_allowlist([{"A", "B"}, {"A"}, {"B"}], coverage_target=0.95)
        self.assertEqual(set(selected), {"A", "B"})

    def test_masked_bookmaker_name_is_not_executable(self) -> None:
        self.assertTrue(_is_executable_bookmaker("澳门"))
        self.assertFalse(_is_executable_bookmaker("*门 *门 (中国澳门)"))

    def test_kickoff_is_normalized(self) -> None:
        self.assertEqual(_normalized_kickoff_at("2026-07-20 20:30"), "2026-07-20 20:30:00")

    def test_short_kickoff_uses_issue_year(self) -> None:
        self.assertEqual(
            _normalized_kickoff_at(
                "07-21 01:00",
                issue="26093",
                reference_time="2026-07-20 23:10:21",
            ),
            "2026-07-21 01:00:00",
        )

    def test_short_kickoff_handles_new_year_rollover(self) -> None:
        self.assertEqual(
            _normalized_kickoff_at(
                "01-01 00:30",
                issue="20261231",
                reference_time="2026-12-31 23:30:00",
            ),
            "2027-01-01 00:30:00",
        )

    def test_post_kickoff_capture_is_not_executable(self) -> None:
        self.assertTrue(_is_pre_match_capture("2026-07-20 23:10:21", "2026-07-21 01:00:00"))
        self.assertFalse(_is_pre_match_capture("2026-07-21 01:00:01", "2026-07-21 01:00:00"))

    def test_odds_snapshots_are_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            db_path = Path(tempdir) / "football_data.db"
            recovery_path = Path(tempdir) / "football_data_live.db"
            patches = (
                patch.object(collection_repository, "PRIMARY_DB_PATH", db_path),
                patch.object(collection_repository, "RECOVERY_DB_PATH", recovery_path),
                patch.object(collection_repository, "DB_PATH", db_path),
                patch.object(
                    collection_repository,
                    "READONLY_PRIMARY_URI",
                    f"file:{db_path.as_posix()}?mode=ro&immutable=1",
                ),
            )
            for item in patches:
                item.start()
            try:
                collection_repository._ACTIVE_RW_PATH = None
                collection_repository.init_db()
                snapshot = {
                    "match_id": "M1",
                    "market_type": "handicap",
                    "bookmaker": "Bet365",
                    "captured_at": "2026-07-20 23:10:21",
                    "kickoff_at": "2026-07-21 01:00:00",
                    "home_odds": 0.0,
                    "draw_odds": 0.0,
                    "away_odds": 0.0,
                    "handicap_line": -0.25,
                    "handicap_home_odds": 0.92,
                    "handicap_away_odds": 0.96,
                    "source_url": "https://example.test/yazhi",
                    "is_executable": 1,
                }
                collection_repository.save_odds_snapshots([snapshot])
                collection_repository.save_odds_snapshots(
                    [{**snapshot, "handicap_home_odds": 9.99, "is_executable": 0}]
                )
                with closing(sqlite3.connect(db_path)) as conn:
                    row = conn.execute(
                        "SELECT handicap_home_odds, is_executable FROM odds_snapshots"
                    ).fetchone()
                self.assertEqual(row, (0.92, 1))
                collection_repository.save_odds_snapshots(
                    [
                        {
                            **snapshot,
                            "bookmaker": "皇冠",
                            "handicap_line": -0.5,
                            "handicap_home_odds": 0.88,
                            "handicap_away_odds": 1.02,
                        }
                    ]
                )
                exact = collection_repository.get_best_executable_handicap_odds(
                    "M1",
                    "2026-07-20 23:20:00",
                    handicap_line=-0.5,
                )
                self.assertIsNotNone(exact)
                self.assertEqual(exact["line"], -0.5)
                self.assertEqual(exact["home_bookmaker"], "皇冠")
                with closing(sqlite3.connect(db_path)) as conn:
                    conn.execute("INSERT INTO matches (match_id) VALUES ('M1')")
                    conn.commit()
                self.assertTrue(
                    collection_repository.update_match_kickoff_at(
                        "M1", "2026-07-21 01:00:00"
                    )
                )
                rows = collection_repository.list_odds_snapshots_for_match("M1")
                self.assertEqual(len(rows), 2)
            finally:
                collection_repository._ACTIVE_RW_PATH = None
                for item in reversed(patches):
                    item.stop()


if __name__ == "__main__":
    unittest.main()
