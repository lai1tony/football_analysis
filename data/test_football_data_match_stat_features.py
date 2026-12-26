from __future__ import annotations

import unittest

import pandas as pd

from football_data_match_stat_features import (
    RAW_STAT_COLUMNS,
    _parse_match_dates,
    build_rolling_match_stat_features,
)


def _stats(match_id: str, home_shots: float, away_shots: float) -> dict[str, float | str]:
    row: dict[str, float | str] = {"match_id": match_id}
    values = {
        "HS": home_shots,
        "AS": away_shots,
        "HST": home_shots / 2,
        "AST": away_shots / 2,
        "HF": 10,
        "AF": 11,
        "HC": 5,
        "AC": 4,
        "HY": 2,
        "AY": 3,
        "HR": 0,
        "AR": 0,
    }
    row.update(values)
    return row


class FootballDataMatchStatFeatureTests(unittest.TestCase):
    def test_supported_date_formats_are_parsed(self) -> None:
        parsed = _parse_match_dates(
            pd.Series(["01/02/24", "01/02/2024", "2024-02-01", "01-02-24"])
        )

        self.assertTrue(parsed.notna().all())
        self.assertTrue(all(value.date().isoformat() == "2024-02-01" for value in parsed))

    def test_same_day_match_statistics_are_not_visible(self) -> None:
        matches = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-01",
                    "home_team": "A",
                    "away_team": "B",
                },
                {
                    "match_id": "m2",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-01",
                    "home_team": "A",
                    "away_team": "C",
                },
                {
                    "match_id": "m3",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-02",
                    "home_team": "A",
                    "away_team": "D",
                },
            ]
        )
        stats = pd.DataFrame(
            [_stats("m1", 10, 4), _stats("m2", 6, 8), _stats("m3", 20, 2)]
        )

        features = build_rolling_match_stat_features(matches, stats).set_index("match_id")

        self.assertTrue(pd.isna(features.loc["m2", "stat_home_shots_for_5"]))
        self.assertEqual(features.loc["m2", "stat_home_history_games"], 0.0)
        self.assertEqual(features.loc["m3", "stat_home_history_games"], 2.0)
        self.assertEqual(features.loc["m3", "stat_home_shots_for_5"], 8.0)

    def test_incomplete_stat_rows_do_not_update_history(self) -> None:
        matches = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-01",
                    "home_team": "A",
                    "away_team": "B",
                },
                {
                    "match_id": "m2",
                    "league": "ENG-Premier League",
                    "match_date": "2024-01-02",
                    "home_team": "A",
                    "away_team": "C",
                },
            ]
        )
        first = _stats("m1", 10, 4)
        first[RAW_STAT_COLUMNS[0]] = float("nan")
        stats = pd.DataFrame([first, _stats("m2", 6, 8)])

        features = build_rolling_match_stat_features(matches, stats).set_index("match_id")

        self.assertEqual(features.loc["m2", "stat_home_history_games"], 0.0)


if __name__ == "__main__":
    unittest.main()
