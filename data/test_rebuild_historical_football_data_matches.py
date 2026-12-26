from __future__ import annotations

import unittest

from rebuild_historical_football_data_matches import parse_match, parse_source_times


class HistoricalFootballDataBuilderTests(unittest.TestCase):
    def test_london_kickoff_is_converted_and_delayed(self) -> None:
        utc, available, precision = parse_source_times(
            {"Date": "16/08/2025", "Time": "15:00"}, "E0"
        )
        self.assertEqual(utc, "2025-08-16 14:00:00")
        self.assertEqual(available, "2025-08-17 01:00:00")
        self.assertEqual(precision, "minute")

    def test_date_only_match_is_not_available_until_next_day(self) -> None:
        _utc, available, precision = parse_source_times(
            {"Date": "16/08/2025", "Time": ""}, "E0"
        )
        self.assertEqual(available, "2025-08-17 07:00:00")
        self.assertEqual(precision, "day")

    def test_unsettled_csv_row_is_excluded(self) -> None:
        row = parse_match(
            {"Date": "16/08/2025", "Time": "15:00", "HomeTeam": "A", "AwayTeam": "B"},
            season="2526",
            division="E0",
            source_url="source",
        )
        self.assertIsNone(row)


if __name__ == "__main__":
    unittest.main()
