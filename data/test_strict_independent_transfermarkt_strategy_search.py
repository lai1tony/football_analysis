from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from historical_transfermarkt_value_coverage import find_forbidden_field
from strict_independent_transfermarkt_strategy_search import (
    ELO_PATH,
    build_specs,
    elo_probability,
    form_feature_vector,
    form_probability,
    load_rows,
)


class StrictIndependentTransfermarktStrategyTests(unittest.TestCase):
    def test_form_probability_favors_stronger_prior_side(self) -> None:
        home = {"match_count": 10, "win_rate": 0.8, "margin_avg": 1.2}
        away = {"match_count": 10, "win_rate": 0.2, "margin_avg": -0.6}
        self.assertGreater(form_probability(home, away, 0.5), 0.5)
        self.assertLess(form_probability(away, home, 0.5), 0.5)

    def test_missing_form_falls_back_to_market(self) -> None:
        self.assertEqual(form_probability({}, {}, 0.61), 0.61)

    def test_elo_probability_requires_both_ratings(self) -> None:
        entry = {
            "home": {"rating": 1700},
            "away": {"rating": 1500},
        }
        self.assertGreater(elo_probability(entry, 0.5), 0.5)
        self.assertEqual(elo_probability({"home": entry["home"]}, 0.61), 0.61)

    def test_specs_predeclare_elo_probability_families(self) -> None:
        names = {str(spec["name"]) for spec in build_specs()}
        self.assertEqual(len(names), 114)
        self.assertIn("transfermarkt|elo|all|share0.65", names)
        self.assertIn("transfermarkt|market_elo50|all|share0.70", names)
        self.assertIn("transfermarkt|market_value_form_elo|all|share1.00", names)

    def test_combined_rows_attach_known_at_elo_without_changing_the_universe(self) -> None:
        rows = load_rows()
        self.assertEqual(len(rows), 1344)
        self.assertEqual(sum(bool(row["elo_available"]) for row in rows), 1035)
        self.assertEqual(len({len(row["features"]) for row in rows}), 1)

    def test_feature_vector_contains_home_away_and_difference_terms(self) -> None:
        side = {
            "form": {
                name: {
                    "match_count": int(name.removeprefix("last")),
                    "win_rate": 0.6,
                    "draw_rate": 0.2,
                    "loss_rate": 0.2,
                    "for_avg": 1.5,
                    "against_avg": 1.0,
                    "margin_avg": 0.5,
                    "own_position_avg": 4.0,
                    "opponent_position_avg": 7.0,
                    "home_share": 0.5,
                    "latest_manager_streak_share": 0.8,
                }
                for name in ("last5", "last10", "last20")
            },
            "continuity": {
                "game_count": 5,
                "unique_player_count": 20,
                "average_players_per_game": 11.0,
                "stable_core_count": 8,
                "mean_consecutive_overlap": 0.7,
                "latest_pair_overlap": 0.75,
                "latest_roster_size": 11,
            },
        }
        vector = form_feature_vector({"home": side, "away": side})
        self.assertGreater(len(vector), 30)
        self.assertTrue(all(value == value for value in vector))

    def test_real_combined_search_artifacts_are_label_free(self) -> None:
        root = Path(__file__).resolve().parent
        decision = json.loads(
            (root / "strict_independent_transfermarkt_decisions_latest.json").read_text(encoding="utf-8")
        )
        report = json.loads(
            (root / "strict_independent_transfermarkt_strategy_search_latest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(decision["rows"]), 1344)
        self.assertFalse(find_forbidden_field(decision))
        self.assertEqual(report["candidate_count"], 114)
        self.assertEqual(report["qualified_counts"]["full_history"], 0)
        self.assertEqual(
            decision["input_artifact_sha256s"]["elo"],
            hashlib.sha256(ELO_PATH.read_bytes()).hexdigest(),
        )
        self.assertEqual(report["input_artifact_sha256s"]["elo"], decision["input_artifact_sha256s"]["elo"])
        self.assertEqual(report["elo_feature_audit"]["both_ratings_available"], 1035)
        self.assertEqual(
            hashlib.sha256(
                (root / "strict_independent_transfermarkt_decisions_latest.json").read_bytes()
            ).hexdigest(),
            report["decision_artifact_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
