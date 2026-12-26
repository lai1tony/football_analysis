from __future__ import annotations

import unittest

import freeze_unseen_holdout_decisions as freeze


def market_row() -> dict:
    asian = {}
    for bookmaker_id in ("2", "3", "4", "5", "6", "9"):
        asian[bookmaker_id] = {
            "history": [
                {
                    "changed_at": "2026-01-01 11:59:00",
                    "line_value": -0.5,
                    "home_odds": 0.90,
                    "away_odds": 0.98,
                }
            ]
        }
    return {
        "issue": "26094",
        "match_id": "M1",
        "match_no": "1",
        "league": "L",
        "home_team": "H",
        "away_team": "A",
        "authoritative_kickoff": "2026-01-01 12:00:00",
        "decision_cutoff": "2026-01-01 11:59:00",
        "asian": asian,
    }


class FreezeUnseenHoldoutDecisionsTests(unittest.TestCase):
    def test_latest_quotes_map_bookmaker_2_to_ladbrokes(self) -> None:
        quotes = freeze.latest_asian_quotes(market_row())
        target = next(quote for quote in quotes if quote["bookmaker_id"] == "2")
        self.assertEqual(target["bookmaker"], "立博")
        self.assertEqual(target["handicap_line"], -0.5)

    def test_decision_artifact_is_label_free_and_independent(self) -> None:
        artifact = freeze.build_decision_artifact(
            {
                "contains_settlement_labels": False,
                "rows": [market_row()],
            },
            market_sha256="abc",
        )
        self.assertFalse(artifact["contains_settlement_labels"])
        self.assertEqual(artifact["decision_count"], 1)
        self.assertEqual(artifact["action_count"], 1)
        self.assertEqual(artifact["forbidden_decision_fields"], [])
        self.assertEqual(artifact["decisions"][0]["side"], "home")


if __name__ == "__main__":
    unittest.main()
