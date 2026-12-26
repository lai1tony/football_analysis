from __future__ import annotations

import unittest

from strict_independent_espn_lineup_strategy_search import build_lineup_feature_rows, lineup_side_features


def lineup(ids: list[str], formation: str = "4-3-3") -> dict[str, object]:
    return {
        "formation": formation,
        "starters": [
            {"athlete_id": player_id, "name": player_id, "position": "M", "formation_place": ""}
            for player_id in ids
        ],
    }


class StrictIndependentEspnLineupTests(unittest.TestCase):
    def test_missing_lineup_keeps_fixed_feature_width(self) -> None:
        values, meta = lineup_side_features(None, "A", {})
        self.assertEqual(len(values), 14)
        self.assertFalse(meta["available"])

    def test_issue_state_updates_after_batch_not_between_rows(self) -> None:
        ids = [str(i) for i in range(11)]
        rows = [
            {"match_id": "1", "issue": "2", "home_team": "A", "away_team": "B", "decision_cutoff": "2025-01-02 00:00:00", "market_vector": []},
            {"match_id": "2", "issue": "2", "home_team": "A", "away_team": "C", "decision_cutoff": "2025-01-02 00:00:00", "market_vector": []},
            {"match_id": "3", "issue": "3", "home_team": "A", "away_team": "D", "decision_cutoff": "2025-01-03 00:00:00", "market_vector": []},
        ]
        artifact = {"entries": [
            {"match_id": "1", "lineup": {"home": lineup(ids), "away": lineup([f"b{i}" for i in range(11)])}},
            {"match_id": "2", "lineup": {"home": lineup(ids), "away": lineup([f"c{i}" for i in range(11)])}},
            {"match_id": "3", "lineup": {"home": lineup(ids), "away": lineup([f"d{i}" for i in range(11)])}},
        ]}
        out, audit = build_lineup_feature_rows(rows, artifact)
        self.assertEqual(out[0]["lineup_feature_meta"]["home"]["continuity"], 0.0)
        self.assertEqual(out[1]["lineup_feature_meta"]["home"]["continuity"], 0.0)
        self.assertEqual(out[2]["lineup_feature_meta"]["home"]["continuity"], 1.0)
        self.assertEqual(audit["issues_with_single_frozen_cutoff"], 2)


if __name__ == "__main__":
    unittest.main()
