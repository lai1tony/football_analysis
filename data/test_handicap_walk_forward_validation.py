from __future__ import annotations

import unittest

import handicap_walk_forward_validation as wf


def make_row(issue: str, match_no: int, actual: str, line: float = -0.25) -> dict[str, object]:
    home_prob = 0.62 if actual == "home" else 0.38
    away_prob = 1.0 - home_prob
    return {
        "issue": issue,
        "match_id": f"{issue}-{match_no}",
        "league": "Test",
        "home_team": "Home",
        "away_team": "Away",
        "handicap_actual_result": actual,
        "handicap_line": line,
        "handicap_initial_line": line,
        "handicap_home_odds": 1.85,
        "handicap_away_odds": 1.95,
        "handicap_home_cover_prob": home_prob,
        "handicap_away_cover_prob": away_prob,
        "handicap_expected_value": 0.0,
        "handicap_confidence": 0.65,
        "quality_score": 0.82,
    }


class HandicapWalkForwardValidationTests(unittest.TestCase):
    def test_walk_forward_uses_only_previous_issues_and_records_roi_ci(self) -> None:
        rows: list[dict[str, object]] = []
        for issue in ("26001", "26002", "26003", "26004", "26005"):
            rows.extend(make_row(issue, idx, "home") for idx in range(1, 15))

        report = wf.evaluate_walk_forward(
            rows,
            min_train_samples=28,
            target_hit_rate=0.70,
            min_action_share=0.60,
            include_match_details=True,
        )

        first_issue = report["best_issue_summaries"][0]
        self.assertEqual(first_issue["issue"], "26003")
        self.assertEqual(first_issue["train_samples"], 28)
        self.assertEqual(first_issue["validation_samples"], 14)
        self.assertGreater(report["best_metrics"]["action_count"], 0)
        self.assertGreater(report["best_metrics"]["total_roi"], 0)
        self.assertIn("hit_rate_wilson_95", report["best_metrics"])
        self.assertGreater(report["best_metrics"]["hit_rate_wilson_95"]["low"], 0)
        self.assertEqual(report["best_match_predictions"][0]["issue"], "26003")
        self.assertIn("handicap_home_odds", report["best_match_predictions"][0])
        self.assertIn("online_selection", report)
        self.assertEqual(report["online_selection"]["issue_summaries"][0]["issue"], "26005")
        self.assertEqual(
            report["online_selection"]["issue_summaries"][0]["selected_template"],
            report["best_template"]["name"],
        )

    def test_handicap_roi_uses_selected_side_odds(self) -> None:
        hit_row = make_row("26001", 1, "away")
        miss_row = make_row("26001", 2, "home")

        self.assertEqual(wf.handicap_roi(hit_row, "away", 1.0), 0.0095)
        self.assertEqual(wf.handicap_roi(miss_row, "away", 1.0), -0.01)

    def test_quality_filter_excludes_blocking_rows_only_by_default(self) -> None:
        clean = make_row("26001", 1, "home")
        clean.update(
            {
                "created_at": "2026-06-30 02:00:00",
                "analysis_head_to_head_summary": "近6次交锋 主队2胜2平2负",
                "european_odds_movement_summary": "初赔 2.00/3.20/3.40 -> 即时 1.95/3.25/3.50；变化 -0.05/+0.05/+0.10",
                "asian_handicap_summary": "亚盘平均 初盘 0.90/半球/0.92 -> 即时 0.88/半球/0.94",
                "betting_ratio_summary": "投注比 胜40% 平30% 负30%",
                "betting_heat_summary": "投注比 胜40% 平30% 负30%",
                "collection_quality_summary": "",
            }
        )
        warning = dict(clean)
        warning["match_id"] = "26001-2"
        warning["betting_ratio_summary"] = ""
        warning["betting_heat_summary"] = ""
        blocking = dict(clean)
        blocking["match_id"] = "26001-3"
        blocking["asian_handicap_summary"] = "亚盘平均 初盘 // -> 即时 //"

        kept, report = wf.filter_quality_anomalies([clean, warning, blocking], include_warnings=False)

        self.assertEqual([row["match_id"] for row in kept], ["26001-1", "26001-2"])
        self.assertEqual(report["excluded_count"], 1)
        self.assertEqual(report["excluded_field_counts"]["asian_handicap_summary"], 1)

    def test_quality_filter_can_exclude_warnings(self) -> None:
        row = make_row("26001", 1, "home")
        row.update(
            {
                "created_at": "2026-06-30 02:00:00",
                "analysis_head_to_head_summary": "近6次交锋 主队2胜2平2负",
                "european_odds_movement_summary": "初赔 2.00/3.20/3.40 -> 即时 1.95/3.25/3.50；变化 -0.05/+0.05/+0.10",
                "asian_handicap_summary": "亚盘平均 初盘 0.90/半球/0.92 -> 即时 0.88/半球/0.94",
                "betting_ratio_summary": "",
                "betting_heat_summary": "",
                "collection_quality_summary": "",
            }
        )

        kept, report = wf.filter_quality_anomalies([row], include_warnings=True)

        self.assertEqual(kept, [])
        self.assertEqual(report["excluded_field_counts"]["betting_ratio_summary"], 1)


if __name__ == "__main__":
    unittest.main()
