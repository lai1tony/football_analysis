import unittest

from collection_service import (
    ASIAN_HANDICAP_SUMMARY_PATTERN,
    build_asian_handicap_summary,
    build_asian_handicap_summary_from_quotes,
    build_asian_handicap_summary_from_snapshots,
    has_parseable_asian_handicap_summary,
)
from feature_engine import extract_asian_handicap


class HandicapQuoteSourceTests(unittest.TestCase):
    def _summary(self, quotes):
        return build_asian_handicap_summary_from_quotes(
            quotes,
            captured_at="2026-12-24 22:00:00",
            kickoff_at="2026-12-24 23:30:00",
        )

    def _quote(self, bookmaker, initial_line=-0.25, current_line=0.75):
        return {
            "bookmaker": bookmaker,
            "initial_home_odds": 0.91,
            "initial_line": initial_line,
            "initial_away_odds": 0.98,
            "current_home_odds": 0.83,
            "current_line": current_line,
            "current_away_odds": 0.99,
        }

    def test_one_complete_company_is_a_valid_source(self):
        summary = self._summary([self._quote("Bet365")])
        self.assertTrue(has_parseable_asian_handicap_summary(summary))
        self.assertIn("主队让平手/半球", summary)
        self.assertIn("主队受让半球/一球", summary)
        self.assertIn("盘口公司=Bet365", summary)
        self.assertIn("快照时间=2026-12-24 22:00:00", summary)
        parsed = extract_asian_handicap(summary)
        self.assertEqual(parsed["initial_line"], -0.25)
        self.assertEqual(parsed["current_line"], 0.75)

    def test_ladbrokes_line_and_water_stay_together(self):
        ladbrokes = {
            **self._quote("立博", -0.5, -0.75),
            "initial_home_odds": 0.801,
            "initial_away_odds": 1.109,
            "current_home_odds": 0.923,
            "current_away_odds": 1.047,
        }
        quotes = [
            self._quote("Bet365", -0.25, 0.5),
            ladbrokes,
            self._quote("威廉希尔", 0.25, 1.0),
        ]
        summary = self._summary(quotes)
        self.assertIn("盘口公司=立博", summary)
        self.assertIn("提交公司=Bet365、立博", summary)
        self.assertIn("公司明细=Bet365", summary)
        self.assertNotIn("公司明细=威廉希尔", summary)
        parsed = extract_asian_handicap(summary)
        self.assertEqual(parsed["initial_line"], -0.5)
        self.assertEqual(parsed["current_line"], -0.75)
        for prefix in ("initial", "current"):
            for side in ("home", "away"):
                key = f"{prefix}_{side}_odds"
                self.assertEqual(parsed[key], ladbrokes[key])

    def test_fallback_company_order_is_stable(self):
        quotes = [self._quote("威廉希尔", 0.25, 0.5), self._quote("Bet365", -0.5, -0.75)]
        self.assertEqual(self._summary(quotes), self._summary(list(reversed(quotes))))

    def test_yazhi_uses_first_complete_page_company_without_whitelisted_quotes(self):
        html = """
        <table>
          <tr class="tr1" xls="row" id="1484"><td>1</td><td>o***</td><td>
            <table class="pl_table_data">
              <tr><td>0.770↑</td><td ref="0.75">受半球/一球 升</td><td>0.850↓</td></tr>
              <tr><td>0.480</td><td ref="1">受一球</td><td>1.400</td></tr>
            </table>
          </td></tr>
          <tr class="tr2" xls="row" id="863"><td>2</td><td>1****</td><td>
            <table class="pl_table_data">
              <tr><td>0.77</td><td>受半球/一球</td><td>0.87</td></tr>
              <tr><td>0.77</td><td>受半球/一球</td><td>0.87</td></tr>
            </table>
          </td></tr>
        </table>
        """
        summary = build_asian_handicap_summary(html)
        self.assertTrue(has_parseable_asian_handicap_summary(summary))
        self.assertIn("盘口公司=o***", summary)
        self.assertIn("1484", summary)
        self.assertIn("初盘 0.48/主队受让一球/1.4 -> 即时 0.77/主队受让半球/一球/0.85", summary)

    def test_page_fallback_never_displaces_a_valid_whitelisted_company(self):
        other = {**self._quote("o***"), "bookmaker_id": "1484"}
        allowed = self._quote("澳门")
        self.assertEqual(self._summary([other, allowed]), self._summary([allowed]))
        incomplete = {**allowed, "initial_home_odds": 0}
        self.assertIn("盘口公司=o***", self._summary([incomplete, other]))
        self.assertEqual(self._summary([incomplete, {**other, "current_away_odds": 0}]), "")

    def test_nonquarter_and_unknown_summary_lines_are_rejected(self):
        for line in ("0.625", "-3.85", "未知球", "主队让未知盘口"):
            with self.subTest(line=line):
                summary = f"亚盘平均 初盘 0.9/{line}/0.95 -> 即时 0.88/{line}/0.99"
                self.assertFalse(has_parseable_asian_handicap_summary(summary))

    def test_numeric_split_line_accepts_direction_and_reads_the_whole_line(self):
        for line, expected in (("受让 0.5 / 1", 0.75), ("主队受让0.5/1", 0.75), ("主队让0.5/1", -0.75)):
            with self.subTest(line=line):
                summary = f"亚盘摘要 初盘 0.9/{line}/0.95 -> 即时 0.88/{line}/0.99"
                self.assertTrue(has_parseable_asian_handicap_summary(summary))
                self.assertEqual(extract_asian_handicap(summary)["current_line"], expected)
                self.assertEqual(ASIAN_HANDICAP_SUMMARY_PATTERN.search(summary).group(5), line)

    def test_invalid_company_line_is_skipped(self):
        quotes = [self._quote("立博", -0.5, 0.625), self._quote("Bet365", 0.25, 0.75)]
        summary = self._summary(quotes)
        self.assertIn("盘口公司=Bet365", summary)
        self.assertEqual(extract_asian_handicap(summary)["current_line"], 0.75)
        self.assertEqual(self._summary([quotes[0]]), "")

    def test_raw_average_row_does_not_override_a_company(self):
        html = """
        <table>
          <tr><td>平均值</td><td><table class="pl_table_data">
            <tr><td>0.88</td><td>-0.625</td><td>0.99</td></tr>
            <tr><td>0.9</td><td>-0.375</td><td>0.95</td></tr>
          </table></td></tr>
          <tr class="tr1" xls="row" id="2"><td>1</td><td>立博</td><td>
            <table class="pl_table_data">
              <tr><td>0.92</td><td>半球</td><td>0.98</td></tr>
              <tr><td>0.87</td><td>半球/一球</td><td>1.03</td></tr>
            </table>
          </td></tr>
        </table>
        """
        summary = build_asian_handicap_summary(html)
        self.assertIn("盘口公司=立博", summary)
        self.assertNotIn("0.625", summary)
        parsed = extract_asian_handicap(summary)
        self.assertEqual(parsed["initial_line"], -0.75)
        self.assertEqual(parsed["current_line"], -0.5)
        self.assertEqual(parsed["current_home_odds"], 0.92)
        self.assertEqual(parsed["current_away_odds"], 0.98)

    def test_average_without_company_is_not_a_source(self):
        html = """
        <table><tr><td>平均值</td><td><table class="pl_table_data">
          <tr><td>0.9</td><td>-0.5</td><td>0.95</td></tr>
          <tr><td>0.88</td><td>-0.5</td><td>0.99</td></tr>
        </table></td></tr></table>
        """
        self.assertEqual(build_asian_handicap_summary(html), "")

    def test_snapshot_timestamp_belongs_to_selected_company(self):
        snapshots = []
        for bookmaker, captured_at in (("立博", "2026-12-24 22:00:00"), ("Bet365", "2026-12-24 22:10:00")):
            for market_type in ("handicap_opening", "handicap"):
                snapshots.append({
                    "bookmaker": bookmaker,
                    "captured_at": captured_at,
                    "market_type": market_type,
                    "handicap_line": -0.5,
                    "handicap_home_odds": 0.92,
                    "handicap_away_odds": 0.98,
                    "source_url": "https://odds.500.com/fenxi/yazhi-2157867.shtml",
                    "is_executable": 1,
                })
        summary = build_asian_handicap_summary_from_snapshots(snapshots, kickoff_at="2026-12-24 23:30:00")
        self.assertIn("盘口公司=立博", summary)
        self.assertIn("快照时间=2026-12-24 22:00:00", summary)
        self.assertNotIn("22:10:00", summary)


if __name__ == "__main__":
    unittest.main()
