from __future__ import annotations

import hashlib
import json
import unittest
from datetime import date
from pathlib import Path

from historical_transfermarkt_value_coverage import (
    FORBIDDEN_OUTPUT_FIELDS,
    apply_reviewed_club_mappings,
    build_club_snapshots,
    build_national_summary,
    find_forbidden_field,
    normalized_name,
    resolve_unique_identity,
)


class HistoricalTransfermarktValueCoverageTests(unittest.TestCase):
    def test_reviewed_mapping_requires_exact_source_name_and_preserves_existing(self) -> None:
        mappings = {"已映射": "1"}
        sources = {"已映射": "schedule_pair_date"}
        apply_reviewed_club_mappings(
            mappings,
            sources,
            {"1": ("Existing FC",), "2": ("Rapid Vienna",)},
            {"已映射": "Rapid Vienna", "维也纳快速": "Rapid Vienna", "错误": "Missing FC"},
        )
        self.assertEqual(mappings["已映射"], "1")
        self.assertEqual(mappings["维也纳快速"], "2")
        self.assertNotIn("错误", mappings)
        self.assertEqual(sources["维也纳快速"], "manual_identity_review")

    def test_unique_containment_requires_one_identity(self) -> None:
        identities = {
            "1": ("SSC Napoli",),
            "2": ("Inter Milan",),
            "3": ("Inter Turku",),
            "4": ("Локомотив Москва",),
        }
        self.assertEqual(
            resolve_unique_identity(["Napoli"], identities),
            ("1", "unique_containment_alias"),
        )
        self.assertEqual(resolve_unique_identity(["Inter"], identities), ("", "unmapped"))
        self.assertEqual(normalized_name("Atlético de Madrid"), "atleticodemadrid")

    def test_club_snapshot_uses_latest_strictly_earlier_historical_club(self) -> None:
        valuations = {
            "p1": [
                (date(2025, 1, 1), 10_000_000, "old"),
                (date(2025, 6, 1), 20_000_000, "new"),
            ],
            "p2": [(date(2025, 6, 2), 5_000_000, "new")],
        }
        snapshots = build_club_snapshots(
            valuations,
            [date(2025, 6, 1), date(2025, 6, 3)],
            max_age_days=(None,),
        )
        self.assertEqual(snapshots[(date(2025, 6, 1), None)]["old"]["player_count"], 1)
        self.assertNotIn("new", snapshots[(date(2025, 6, 1), None)])
        self.assertEqual(snapshots[(date(2025, 6, 3), None)]["new"]["player_count"], 2)
        self.assertEqual(snapshots[(date(2025, 6, 3), None)]["new"]["top18_value_eur"], 25_000_000)
        self.assertEqual(snapshots[(date(2025, 6, 3), None)]["new"]["top3_value_eur"], 25_000_000)
        self.assertEqual(snapshots[(date(2025, 6, 3), None)]["new"]["median_value_eur"], 12_500_000)

    def test_national_pool_uses_only_earlier_games_and_valuations(self) -> None:
        games = {
            "N": [
                (date(2025, 5, 1), "g1", {"p1", "p2"}),
                (date(2025, 6, 1), "target", {"p3"}),
            ]
        }
        valuations = {
            "p1": [(date(2025, 4, 1), 4_000_000, "c1")],
            "p2": [(date(2025, 4, 2), 3_000_000, "c2")],
            "p3": [(date(2025, 4, 3), 99_000_000, "c3")],
        }
        summary = build_national_summary(
            "N",
            date(2025, 6, 1),
            games,
            valuations,
            max_age_days=730,
            max_games=10,
        )
        self.assertEqual(summary["player_count"], 2)
        self.assertEqual(summary["top18_value_eur"], 7_000_000)
        self.assertEqual(summary["prior_game_count"], 1)

    def test_club_snapshot_momentum_follows_current_player_not_old_club(self) -> None:
        valuations = {
            "p1": [
                (date(2024, 12, 1), 10_000_000, "old"),
                (date(2025, 6, 1), 20_000_000, "new"),
            ]
        }
        summary = build_club_snapshots(
            valuations,
            [date(2025, 6, 3)],
            max_age_days=(1095,),
        )[(date(2025, 6, 3), 1095)]["new"]
        self.assertEqual(summary["prior180_player_count"], 1)
        self.assertEqual(summary["value_change_180d"], 1.0)
        self.assertEqual(summary["rising_player_share_180d"], 1.0)
        self.assertNotIn("old", build_club_snapshots(
            valuations,
            [date(2025, 6, 3)],
            max_age_days=(1095,),
        )[(date(2025, 6, 3), 1095)])

    def test_output_field_audit_rejects_settlement_data(self) -> None:
        self.assertEqual(find_forbidden_field({"rows": [{"match_id": "1"}]}), "")
        self.assertEqual(find_forbidden_field({"rows": [{"actual_score": "2-1"}]}), "actual_score")
        self.assertIn("hit", FORBIDDEN_OUTPUT_FIELDS)

    def test_real_artifact_is_unique_label_free_and_passes_coverage_gate(self) -> None:
        path = Path(__file__).resolve().parent / "historical_transfermarkt_value_coverage_v1.json"
        artifact = json.loads(path.read_text(encoding="utf-8"))
        rows = artifact["rows"]
        self.assertEqual(len(rows), 1344)
        self.assertEqual(len({row["match_id"] for row in rows}), 1344)
        self.assertEqual(sum(row["value_features"]["available"] for row in rows), 889)
        self.assertTrue(artifact["coverage_audit"]["modeling_allowed"])
        self.assertEqual(find_forbidden_field(artifact), "")
        expected = artifact.pop("sha256_without_sha_field")
        serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
        self.assertEqual(hashlib.sha256(serialized.encode("utf-8")).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
