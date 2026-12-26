import json
import unittest
from datetime import datetime

from asian_handicap_math import settlement_state
from handicap_prematch_walk_forward_search import (
    _settled_state,
    augment_prior_history_features,
)
from historical_handicap_market_availability_probe import (
    evenly_spaced_sample,
    parse_authoritative_kickoff,
    parse_history_rows,
    parse_static_quotes,
)


class HistoricalHandicapMarketTests(unittest.TestCase):
    def test_kickoff_uses_authoritative_game_time_not_row_dt(self) -> None:
        html = (
            '<p class="game_time">\u6bd4\u8d5b\u65f6\u95f42025-10-15 02:45</p>'
            '<tr xls="row" dt="2025-10-16 02:45:14"></tr>'
        )
        self.assertEqual(
            parse_authoritative_kickoff(html), datetime(2025, 10, 15, 2, 45)
        )

    def test_static_quote_uses_signed_ref_line(self) -> None:
        html = (
            '<p class="game_time">2025-10-14 02:45</p>'
            '<tr xls="row" id="3">'
            '<td>1</td><td>book</td><td><table class="pl_table_data">'
            '<tr><td>0.90</td><td ref="1.500">\u53d7\u7403\u534a</td><td>0.90</td></tr>'
            '<tr><td>0.80</td><td ref="2.000">\u53d7\u4e24\u7403</td><td>1.00</td></tr>'
            '</table></td><td><time>10-14 02:20</time></td>'
            '<td></td><td><time>10-10 10:00</time></td></tr>'
        )
        quote = parse_static_quotes(html, datetime(2025, 10, 14, 2, 45))["3"]
        self.assertEqual(quote["current"]["line_value"], 1.5)
        self.assertEqual(quote["initial"]["line_value"], 2.0)

    def test_history_rows_parse_and_sort(self) -> None:
        payload = [
            '<tr><td>0.90</td><td>\u534a\u7403</td><td>0.90</td><td>10-14 02:40</td></tr>',
            '<tr><td>0.80</td><td>\u5e73\u624b</td><td>1.00</td><td>10-13 10:00</td></tr>',
        ]
        rows = parse_history_rows(json.dumps(payload), datetime(2025, 10, 14, 2, 45))
        self.assertEqual(len(rows), 2)
        self.assertLess(rows[0]["changed_at"], rows[1]["changed_at"])
        self.assertEqual(rows[-1]["line_value"], -0.5)

    def test_sample_is_deterministic_and_handles_one(self) -> None:
        rows = [{"match_id": str(index)} for index in range(10)]
        self.assertEqual(evenly_spaced_sample(rows, 1), [rows[5]])
        self.assertEqual(
            [row["match_id"] for row in evenly_spaced_sample(rows, 3)], ["0", "4", "9"]
        )

    def test_settlement_uses_prediction_line(self) -> None:
        label = {"actual_score": "1-0"}
        self.assertEqual(_settled_state(label, -0.5, "home"), "full_win")
        self.assertEqual(_settled_state(label, -0.5, "away"), "full_loss")
        self.assertEqual(settlement_state(0, 0, 0.0, "home"), "push")

    def test_prior_history_features_exclude_current_issue(self) -> None:
        rows = [
            {
                "match_id": "1",
                "issue": "1",
                "home_team": "A",
                "away_team": "B",
                "league": "L",
                "strict_pre_match": True,
                "market_features": {"line_median": 0.0},
            },
            {
                "match_id": "2",
                "issue": "2",
                "home_team": "A",
                "away_team": "C",
                "league": "L",
                "strict_pre_match": True,
                "market_features": {"line_median": 0.0},
            },
        ]
        labels = {
            "1": {"actual_score": "1-0"},
            "2": {"actual_score": "0-1"},
        }
        augmented = augment_prior_history_features(rows, labels)
        self.assertEqual(augmented[0]["_prior_features"]["home_team_sample_log"], 0.0)
        self.assertGreater(augmented[1]["_prior_features"]["home_team_sample_log"], 0.0)
        self.assertEqual(augmented[1]["_prior_features"]["home_team_cover_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
