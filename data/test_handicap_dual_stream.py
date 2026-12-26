from __future__ import annotations

import unittest

import handicap_dual_stream as ds


class HandicapDualStreamTests(unittest.TestCase):
    def test_streams_agree_executes_without_history(self) -> None:
        choice = ds.choose_dual_stream_side(
            backup_side="home",
            current_side="home",
            backup_perf=ds.StreamPerformance(),
            current_perf=ds.StreamPerformance(),
        )

        self.assertEqual(choice["selected_side"], "home")
        self.assertEqual(choice["selection_source"], "streams_agree")

    def test_backup_perf_lead_after_min_actions(self) -> None:
        choice = ds.choose_dual_stream_side(
            backup_side="home",
            current_side="away",
            backup_perf=ds.StreamPerformance(actions=120, hits=96),
            current_perf=ds.StreamPerformance(actions=120, hits=70),
            min_actions=120,
            gap=0.005,
        )

        self.assertEqual(choice["selected_side"], "home")
        self.assertEqual(choice["selection_source"], "backup_perf_lead")

    def test_current_perf_lead_after_min_actions(self) -> None:
        choice = ds.choose_dual_stream_side(
            backup_side="home",
            current_side="away",
            backup_perf=ds.StreamPerformance(actions=120, hits=70),
            current_perf=ds.StreamPerformance(actions=120, hits=96),
            min_actions=120,
            gap=0.005,
        )

        self.assertEqual(choice["selected_side"], "away")
        self.assertEqual(choice["selection_source"], "current_perf_lead")

    def test_disagreement_with_insufficient_history_watches(self) -> None:
        choice = ds.choose_dual_stream_side(
            backup_side="home",
            current_side="away",
            backup_perf=ds.StreamPerformance(actions=119, hits=100),
            current_perf=ds.StreamPerformance(actions=119, hits=100),
            min_actions=120,
        )

        self.assertEqual(choice["selected_side"], "")
        self.assertEqual(choice["selection_source"], "disagree_missing_or_late_watch")

    def test_missing_backup_stream_watches_by_default(self) -> None:
        choice = ds.choose_dual_stream_side(
            backup_side="",
            current_side="away",
            backup_perf=ds.StreamPerformance(actions=870, hits=650),
            current_perf=ds.StreamPerformance(actions=870, hits=650),
        )

        self.assertEqual(choice["selected_side"], "")
        self.assertEqual(choice["selection_source"], "disagree_missing_or_late_watch")

    def test_missing_backup_stream_can_fall_back_to_current(self) -> None:
        choice = ds.choose_dual_stream_side(
            backup_side="",
            current_side="away",
            backup_perf=ds.StreamPerformance(actions=870, hits=650),
            current_perf=ds.StreamPerformance(actions=870, hits=650),
            missing_stream_default="current",
        )

        self.assertEqual(choice["selected_side"], "away")
        self.assertEqual(choice["selection_source"], "current_missing_stream_default")

    def test_late_prediction_excluded_from_replay(self) -> None:
        replay = ds.replay_dual_stream_rows(
            [
                {
                    "backup_side": "home",
                    "current_side": "home",
                    "actual_handicap_result": "home",
                    "backup_pred_at": "2026-01-01 12:00:00",
                    "backup_settled_at": "2026-01-01 11:00:00",
                }
            ]
        )

        self.assertEqual(replay["action_count"], 0)
        self.assertEqual(replay["stream_final_metrics"]["backup"]["actions"], 0)
        self.assertEqual(replay["stream_final_metrics"]["current"]["actions"], 1)

    def test_replay_uses_actual_only_after_prediction_choice(self) -> None:
        rows = [
            {"backup_side": "home", "current_side": "away", "actual_handicap_result": "home"},
            {"backup_side": "home", "current_side": "home", "actual_handicap_result": "away"},
        ]

        replay = ds.replay_dual_stream_rows(rows, min_actions=10)

        self.assertEqual(replay["match_predictions"][0]["selected_side"], "")
        self.assertEqual(replay["match_predictions"][1]["selected_side"], "home")
        self.assertEqual(replay["hit_count"], 0)


if __name__ == "__main__":
    unittest.main()
