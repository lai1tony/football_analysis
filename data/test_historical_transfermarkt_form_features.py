from __future__ import annotations

import unittest
from datetime import date
import hashlib
import json
from pathlib import Path

from historical_transfermarkt_form_features import (
    find_forbidden_field,
    safe_history_cutoff,
    summarize_active_value,
    summarize_continuity,
    summarize_form,
)


class HistoricalTransfermarktFormFeatureTests(unittest.TestCase):
    def test_safe_cutoff_excludes_target_local_previous_date(self) -> None:
        cutoff = safe_history_cutoff("2025-10-14 02:44:00")
        self.assertEqual(cutoff, date(2025, 10, 13))
        self.assertFalse(date(2025, 10, 13) < cutoff)
        self.assertTrue(date(2025, 10, 12) < cutoff)

    def test_form_summary_uses_only_supplied_prior_rows(self) -> None:
        summary = summarize_form(
            [
                {"for_value": 2, "against_value": 0, "own_position": 2, "opponent_position": 8, "hosting": "Home"},
                {"for_value": 1, "against_value": 1, "own_position": 3, "opponent_position": 5, "hosting": "Away"},
                {"for_value": 0, "against_value": 1, "own_position": 4, "opponent_position": 1, "hosting": "Home"},
            ]
        )
        self.assertEqual(summary["match_count"], 3)
        self.assertEqual(summary["win_rate"], 1 / 3)
        self.assertEqual(summary["draw_rate"], 1 / 3)
        self.assertEqual(summary["loss_rate"], 1 / 3)
        self.assertEqual(summary["margin_avg"], 1 / 3)

    def test_continuity_summary_uses_prior_player_sets(self) -> None:
        summary = summarize_continuity(
            [
                (date(2025, 1, 1), "g1", {"a", "b", "c"}),
                (date(2025, 1, 8), "g2", {"b", "c", "d"}),
                (date(2025, 1, 15), "g3", {"b", "c", "e"}),
            ]
        )
        self.assertEqual(summary["game_count"], 3)
        self.assertEqual(summary["unique_player_count"], 5)
        self.assertEqual(summary["stable_core_count"], 2)
        self.assertEqual(summary["latest_pair_overlap"], 0.5)

    def test_active_value_uses_players_from_prior_appearances_only(self) -> None:
        summary = summarize_active_value(
            [(date(2025, 1, 1), "g1", {"p1", "p2"})],
            {
                "p1": [(date(2024, 12, 1), 5_000_000, "c1")],
                "p2": [(date(2025, 1, 2), 9_000_000, "c1")],
            },
            date(2025, 1, 2),
            max_age_days=730,
        )
        self.assertEqual(summary["player_count"], 1)
        self.assertEqual(summary["top18_value_eur"], 5_000_000)

    def test_output_audit_rejects_target_settlement_fields(self) -> None:
        self.assertEqual(find_forbidden_field({"rows": [{"match_id": "1"}]}), "")
        self.assertEqual(find_forbidden_field({"rows": [{"actual_result": "home"}]}), "actual_result")

    def test_real_form_artifact_is_complete_and_label_free(self) -> None:
        path = Path(__file__).resolve().parent / "historical_transfermarkt_form_features_v1.json"
        artifact = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["target_audit"]["matches"], 1344)
        self.assertEqual(artifact["target_audit"]["unique_match_ids"], 1344)
        self.assertEqual(artifact["target_audit"]["both_form_min5"], 931)
        self.assertEqual(artifact["target_audit"]["both_continuity_min1"], 877)
        self.assertEqual(find_forbidden_field(artifact), "")
        expected = artifact.pop("sha256_without_sha_field")
        self.assertEqual(
            hashlib.sha256(json.dumps(artifact, ensure_ascii=False, indent=2).encode("utf-8")).hexdigest(),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
