import unittest
from pathlib import Path

from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader, select_autoescape


class RecentFormUITests(unittest.TestCase):
    def render(self, details, items=None):
        env = Environment(
            loader=FileSystemLoader(str(Path(__file__).parent / "templates")),
            autoescape=select_autoescape(["html"]),
        )
        html = env.get_template("recent_form_tables.html").render(
            section={"recent_form_details": details, "items": items or []},
        )
        return BeautifulSoup(html, "html.parser")

    def test_four_tables_keep_match_columns_and_summary(self):
        record = {
            "competition": "英甲", "date": "2026-12-30",
            "home_team": "主队", "away_team": "对手", "score": "1-3",
            "handicap": "1.25", "half_time": "0-2", "result": "负",
            "handicap_result": "输", "over_under": "大",
        }
        summary = {
            "count": 10, "wins": 2, "draws": 1, "losses": 7,
            "goals_for": 10, "goals_against": 19, "goal_difference": -9,
            "win_rate": 20,
        }
        details = {
            key: {"team": "主队" if key.startswith("home") else "客队",
                  "records": [record], "summary": summary}
            for key in ("home_recent", "away_recent", "home_home", "away_away")
        }
        soup = self.render(details)
        self.assertEqual(len(soup.select(".recent-form-grid")), 2)
        self.assertEqual(len(soup.select(".recent-form-card")), 4)
        table = soup.select_one("table")
        self.assertEqual(
            [cell.get_text(" ", strip=True) for cell in table.select("thead th")],
            ["赛事", "比赛日期", "主队 比分 客队", "盘口", "半场", "赛果", "盘路", "大小"],
        )
        self.assertEqual(
            [cell.get_text(" ", strip=True) for cell in table.select("tbody tr td")],
            ["英甲", "2026-12-30", "主队 1-3 对手", "1.25", "0-2", "负", "输", "大"],
        )
        text = soup.get_text(" ", strip=True)
        for expected in ("主队近期状态", "客队近期状态", "主队主场", "客队客场",
                         "2胜", "1平", "7负", "进球 10", "失球 19", "净胜 -9", "20.0%"):
            self.assertIn(expected, text)

    def test_missing_records_keep_saved_summary_without_invented_statistics(self):
        items = [
            {"field": "recent_form_home", "value": "近5场 2胜1平2负，进6球失7球"},
            {"field": "home_away_form", "value": "主场 3勝 | 客场 2勝"},
        ]
        soup = self.render({"home_recent": {"team": "主队", "records": []}}, items)
        self.assertEqual(len(soup.select(".recent-form-card")), 4)
        text = soup.get_text(" ", strip=True)
        self.assertIn("近5场 2胜1平2负，进6球失7球", text)
        self.assertIn("暂无逐场明细", text)
        self.assertNotIn("0.0%", text)
        self.assertFalse(soup.select(".recent-form-summary"))

    def test_record_text_is_escaped_and_missing_fields_are_visible(self):
        soup = self.render({"home_recent": {
            "team": "<script>bad()</script>",
            "records": [{"competition": "<img src=x onerror=bad()>", "score": "0-0"}],
        }})
        self.assertFalse(soup.find("script"))
        self.assertFalse(soup.find("img"))
        self.assertIn("<script>bad()</script>", soup.get_text())
        row = soup.select_one("tbody tr")
        self.assertEqual(row.select("td")[4].get_text(strip=True), "-")
        self.assertEqual(row.select("td")[7].get_text(strip=True), "-")

    def test_homepage_includes_details_and_preserves_legacy_summary(self):
        env = Environment(
            loader=FileSystemLoader(str(Path(__file__).parent / "templates")),
            autoescape=select_autoescape(["html"]),
        )
        env.globals["url_for"] = lambda endpoint, **kwargs: "/"
        section = {
            "title": "维度一：基础实力", "variant": "comparison",
            "items": [{"field": "recent_form_home", "label": "主队近期状态", "value": "原主队近况"}],
        }
        for details in ({}, {"home_recent": {"team": "主队", "records": []}}):
            with self.subTest(has_details=bool(details)):
                html = env.get_template("index.html").render(
                    current={"match_id": "M1", "home_team": "主队", "away_team": "客队"},
                    sections=[{**section, "recent_form_details": details}],
                    db_status={"read_only": False}, stats={},
                    prediction_result_summary={}, review_model_feedback_summary={},
                    canonical_prediction=None, latest_prediction=None,
                )
                soup = BeautifulSoup(html, "html.parser")
                self.assertIn("原主队近况", soup.get_text())
                self.assertEqual(len(soup.select(".recent-form-card")), 4 if details else 0)
                self.assertEqual(len(soup.select(".section-card-comparison .kv-row")), 0 if details else 1)


if __name__ == "__main__":
    unittest.main()
