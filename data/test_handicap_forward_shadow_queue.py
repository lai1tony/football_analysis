import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import handicap_forward_shadow_queue as queue


def shadow_row(match_id: str, issue: str = "26097") -> dict:
    return {
        "model_type": "handicap_independent",
        "match_id": match_id,
        "issue": issue,
        "strategy_version": queue.STRATEGY_VERSION,
        "created_at": "2026-07-22 20:00:00",
        "selection": "home",
        "recommendation": "轻仓",
        "action_tier": "independent",
        "coverage_fill": 0,
        "stake_pct": 1.0,
        "probability": 0.61,
        "odds": 1.92,
        "expected_value": 0.04,
        "eligible": 1,
        "eligibility_reason": "",
        "settlement_state": "",
        "is_production": 0,
        "metadata_json": '{"handicap_line":-0.5}',
    }


def match_row(match_id: str, match_no: str, match_time: str = "2026-07-24 20:00:00") -> dict:
    return {
        "match_id": match_id,
        "issue": "26097",
        "match_no": match_no,
        "match_time": match_time,
        "league": "Test",
        "home_team": f"H{match_id}",
        "away_team": f"A{match_id}",
    }


class ForwardShadowQueueTests(unittest.TestCase):
    def test_rerun_keeps_manifest_and_existing_decisions_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            matches = [match_row("M1", "1"), match_row("M2", "2")]
            shadows = [shadow_row("M1")]

            def fake_apply(issue: str, match_ids: list[str]) -> dict:
                self.assertEqual(issue, "26097")
                self.assertEqual(len(match_ids), 1)
                shadows.append(shadow_row(match_ids[0]))
                return {"status": "shadow_saved"}

            with (
                patch.object(queue.repository, "init_db"),
                patch.object(queue.collection_service, "sync_issue_matches") as sync_mock,
                patch.object(queue.repository, "list_matches_by_issue", side_effect=lambda _issue: matches),
                patch.object(queue.repository, "list_strategy_shadow_runs", side_effect=lambda *_args, **_kwargs: shadows),
                patch.object(queue.collection_service, "collect_match") as collect_mock,
                patch.object(queue.prediction_engine, "predict_match") as predict_mock,
                patch.object(
                    queue.prediction_engine,
                    "apply_handicap_independent_shadow_to_issue",
                    side_effect=fake_apply,
                ) as shadow_mock,
                patch.object(
                    queue.prediction_engine,
                    "apply_handicap_exact_block_walk_to_issue",
                ) as exact_mock,
            ):
                first = queue.run_forward_shadow_issue(
                    "26097",
                    sync=True,
                    manifest_dir=Path(tempdir),
                    now_fn=lambda: datetime(2026, 7, 22, 12, 0, 0),
                )
                self.assertEqual(first["denominator_count"], 2)
                self.assertEqual(first["locked_before_count"], 1)
                self.assertEqual(first["new_shadow_count"], 1)
                self.assertEqual(first["remaining_count"], 0)
                collect_mock.assert_called_once_with("M2", fast_mode=True)
                predict_mock.assert_called_once_with(
                    "M2",
                    ensure_collected=False,
                    apply_issue_strategy=False,
                    use_llm=False,
                )
                shadow_mock.assert_called_once_with("26097", match_ids=["M2"])
                exact_mock.assert_not_called()
                sync_mock.assert_called_once_with("26097")

                first_hash = first["decision_hash"]
                matches.append(match_row("M3", "3"))
                collect_mock.reset_mock()
                predict_mock.reset_mock()
                shadow_mock.reset_mock()
                second = queue.run_forward_shadow_issue(
                    "26097",
                    sync=True,
                    manifest_dir=Path(tempdir),
                    now_fn=lambda: datetime(2026, 7, 22, 12, 5, 0),
                )

            self.assertFalse(second["manifest_created"])
            self.assertEqual(second["denominator_count"], 2)
            self.assertEqual(second["locked_before_count"], 2)
            self.assertEqual(second["new_shadow_count"], 0)
            self.assertEqual(second["decision_hash"], first_hash)
            self.assertTrue(second["locked_decisions_unchanged"])
            collect_mock.assert_not_called()
            predict_mock.assert_not_called()
            shadow_mock.assert_not_called()
            exact_mock.assert_not_called()

    def test_post_kickoff_match_is_never_collected_or_predicted(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            matches = [match_row("M1", "1", "2026-07-21 20:00:00")]
            with (
                patch.object(queue.repository, "init_db"),
                patch.object(queue.repository, "list_matches_by_issue", return_value=matches),
                patch.object(queue.repository, "list_strategy_shadow_runs", return_value=[]),
                patch.object(queue.collection_service, "collect_match") as collect_mock,
                patch.object(queue.prediction_engine, "predict_match") as predict_mock,
                patch.object(
                    queue.prediction_engine,
                    "apply_handicap_independent_shadow_to_issue",
                ) as shadow_mock,
            ):
                result = queue.run_forward_shadow_issue(
                    "26097",
                    manifest_dir=Path(tempdir),
                    now_fn=lambda: datetime(2026, 7, 22, 12, 0, 0),
                )

            self.assertEqual(result["remaining_count"], 1)
            self.assertEqual(
                result["failures"],
                [{"match_id": "M1", "reason": "post_kickoff_prediction_forbidden"}],
            )
            collect_mock.assert_not_called()
            predict_mock.assert_not_called()
            shadow_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
