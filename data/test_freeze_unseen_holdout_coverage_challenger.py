from __future__ import annotations

import unittest
from unittest.mock import patch

import freeze_unseen_holdout_coverage_challenger as challenger


def market_row(match_id: str, split_votes: int) -> dict:
    asian = {}
    for index, bookmaker_id in enumerate(("2", "3", "4", "5", "6", "9", "14")):
        home_lower = index < split_votes
        asian[bookmaker_id] = {
            "history": [
                {
                    "changed_at": "2026-01-01 11:59:00",
                    "line_value": -0.5,
                    "home_odds": 0.90 if home_lower else 0.99,
                    "away_odds": 0.99 if home_lower else 0.90,
                }
            ]
        }
    return {
        "issue": "26094",
        "match_id": match_id,
        "match_no": match_id,
        "league": "L",
        "home_team": "H",
        "away_team": "A",
        "authoritative_kickoff": "2026-01-01 12:00:00",
        "decision_cutoff": "2026-01-01 11:59:00",
        "asian": asian,
    }


class FreezeUnseenHoldoutCoverageChallengerTests(unittest.TestCase):
    def test_selects_highest_threshold_reaching_coverage(self) -> None:
        manifest = {
            "candidate_agreement_thresholds": [0.60, 0.55, 0.50],
            "target_coverage": 0.65,
            "selection_rule": "highest qualifying threshold",
        }
        rows = [market_row(f"M{index}", 4 if index < 7 else 3) for index in range(10)]
        with patch.object(challenger, "sha256_file", return_value="abc"):
            artifact = challenger.build_challenger(manifest, {"rows": rows})
        self.assertEqual(artifact["selected_agreement_threshold"], 0.55)
        self.assertEqual(artifact["action_count"], 10)
        self.assertEqual(artifact["forbidden_decision_fields"], [])


if __name__ == "__main__":
    unittest.main()
