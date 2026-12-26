from __future__ import annotations

import unittest

from football_data_project_links import (
    assign_one_to_one,
    odds_log_rmse,
    parse_local_kickoff,
    parse_score,
)


class FootballDataProjectLinkTests(unittest.TestCase):
    def test_parses_full_and_issue_relative_kickoffs(self) -> None:
        self.assertEqual(
            parse_local_kickoff("20260719", "2026-07-19 09:00").isoformat(sep=" "),
            "2026-07-19 09:00:00",
        )
        self.assertEqual(
            parse_local_kickoff("26094", "07-24 02:00").isoformat(sep=" "),
            "2026-07-24 02:00:00",
        )
        self.assertIsNone(parse_local_kickoff("bad", "07-24 02:00"))

    def test_parses_only_settled_scores(self) -> None:
        self.assertEqual(parse_score("2-1"), (2, 1))
        self.assertIsNone(parse_score("postponed"))

    def test_odds_distance_is_zero_for_equal_three_way_prices(self) -> None:
        self.assertEqual(odds_log_rmse([2.0, 3.5, 4.0], [2.0, 3.5, 4.0]), 0.0)

    def test_global_assignment_preserves_two_links_when_best_edges_conflict(self) -> None:
        edges = [
            {
                "local_match_id": "l1",
                "training_match_id": "t1",
                "odds_log_rmse": 0.010,
                "kickoff_diff_minutes": 0.0,
            },
            {
                "local_match_id": "l1",
                "training_match_id": "t2",
                "odds_log_rmse": 0.020,
                "kickoff_diff_minutes": 0.0,
            },
            {
                "local_match_id": "l2",
                "training_match_id": "t1",
                "odds_log_rmse": 0.011,
                "kickoff_diff_minutes": 0.0,
            },
        ]

        assignments = assign_one_to_one(["l1", "l2"], edges)

        self.assertEqual(assignments["l1"]["training_match_id"], "t2")
        self.assertEqual(assignments["l2"]["training_match_id"], "t1")


if __name__ == "__main__":
    unittest.main()
