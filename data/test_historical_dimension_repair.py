import unittest

import historical_dimension_repair as repair


class HistoricalDimensionRepairTests(unittest.TestCase):
    def base_row(self):
        return {
            "collected_at": "2026-06-30 01:00:00",
            "head_to_head_summary": "近6次交锋 主队2胜2平2负",
            "european_odds_movement_summary": "初赔 2.00/3.20/3.40 -> 即时 1.95/3.25/3.50；变化 -0.05/+0.05/+0.10",
            "asian_handicap_summary": "亚盘平均 初盘 0.90/半球/0.92 -> 即时 0.88/半球/0.94",
            "betting_ratio_summary": "投注比 胜40% 平30% 负30%",
            "betting_heat_summary": "投注比 胜40% 平30% 负30%",
            "collection_quality_summary": "",
        }

    def test_unparseable_handicap_is_blocking(self):
        row = self.base_row()
        row["asian_handicap_summary"] = "亚盘平均 暂无"

        reasons = repair.analyze_row(row)

        self.assertIn(
            {
                "field": "asian_handicap_summary",
                "severity": "blocking",
                "code": "unparseable_handicap",
                "detail": "让球亚盘字段无法解析为初盘/即时盘结构。",
            },
            reasons,
        )

    def test_betting_heat_mismatch_is_warning_only(self):
        row = self.base_row()
        row["betting_heat_summary"] = "旧投注热度文本"

        reasons = repair.analyze_row(row)

        self.assertEqual(
            [
                {
                    "field": "betting_heat_summary",
                    "severity": "warning",
                    "code": "heat_ratio_mismatch",
                    "detail": "投注热度未与投注比保持一致。",
                }
            ],
            reasons,
        )

    def test_missing_betting_ratio_is_warning(self):
        row = self.base_row()
        row["betting_ratio_summary"] = ""
        row["betting_heat_summary"] = ""

        reasons = repair.analyze_row(row)

        self.assertEqual("betting_ratio_summary", reasons[0]["field"])
        self.assertEqual("warning", reasons[0]["severity"])

    def test_normalize_empty_handicap_line_to_zero_when_odds_exist(self):
        summary = "亚盘平均 初盘 0.963//0.868 -> 即时 0.925//0.954"

        self.assertEqual(
            "亚盘平均 初盘 0.963/0/0.868 -> 即时 0.925/0/0.954",
            repair.normalize_asian_handicap_summary(summary),
        )

    def test_normalize_handicap_keeps_empty_odds_unmodified(self):
        summary = "亚盘平均 初盘 // -> 即时 //"

        self.assertEqual(summary, repair.normalize_asian_handicap_summary(summary))

    def test_extract_probability_betting_ratio_from_500_table(self):
        html = """
        <table>
          <tr><th></th><th>赔率</th><th>概率</th></tr>
          <tr><td>主队</td><td>1.50</td><td>59.9%</td></tr>
          <tr><td>平局</td><td>3.53</td><td>25.4%</td></tr>
          <tr><td>客队</td><td>6.12</td><td>14.7%</td></tr>
        </table>
        """

        self.assertEqual(
            "投注比 胜59.9% 平25.4% 负14.7%",
            repair.extract_probability_betting_ratio(html),
        )

    def test_quality_missing_line_rewritten_after_betting_ratio_repair(self):
        row = self.base_row()
        row["collection_quality_summary"] = (
            "dim3_market.betting_ratio_summary: status=missing; stage=primary; source=existing; quality=0.00"
        )

        updated, changes = repair.normalize_historical_analysis(row)

        self.assertIn("cleared_betting_ratio_missing_quality", changes)
        self.assertIn("betting_ratio_summary: status=success", updated["collection_quality_summary"])


if __name__ == "__main__":
    unittest.main()
