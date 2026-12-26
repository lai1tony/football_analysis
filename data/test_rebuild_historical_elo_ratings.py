from __future__ import annotations

import unittest

from rebuild_historical_elo_ratings import (
    build_national_histories,
    national_rating_before,
    parse_national_results,
    rating_date_for_cutoff,
    resolve_club_title,
)


class HistoricalEloRatingsTests(unittest.TestCase):
    def test_rating_date_uses_utc_and_steps_back_one_day(self) -> None:
        self.assertEqual(rating_date_for_cutoff("2025-07-03 07:00:00"), "2025-07-01")

    def test_national_result_ratings_are_available_only_on_later_dates(self) -> None:
        rows = parse_national_results("2025\t01\t02\tVN\tTH\t2\t1\tSEA\t\t21\t1327\t1409\t+5\t-7\t130\t102")
        histories = build_national_histories(rows)
        self.assertIsNone(national_rating_before(histories, "VN", "2025-01-02"))
        self.assertEqual(national_rating_before(histories, "VN", "2025-01-03")["rating"], 1327.0)

    def test_inter_turku_override_does_not_resolve_to_inter(self) -> None:
        title, source = resolve_club_title("图尔库国际", {"Inter", "Inter Turku"}, {})
        self.assertEqual(title, "Inter Turku")
        self.assertEqual(source, "manual_identity_review")


if __name__ == "__main__":
    unittest.main()
