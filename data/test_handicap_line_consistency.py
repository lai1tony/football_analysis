import json
import unittest

import app
import prediction_engine
from asian_handicap_math import settlement_state
from collection_service import (
    build_asian_handicap_summary_from_quotes,
    extract_company_handicap_quotes,
)
from feature_engine import _handicap_line_to_float, extract_asian_handicap


class HandicapLineConsistencyTests(unittest.TestCase):
    def test_raw_line_keeps_receiving_direction_and_complete_magnitude(self) -> None:
        for text, expected in (
            ("受让0.5", -0.5),
            ("0.5/1", 0.75),
            ("受让0.5/1", -0.75),
            ("受让 0.5 / 1", -0.75),
            ("-0.5/1", -0.75),
            ("0/-0.5", -0.25),
            ("两球半/三球", 2.75),
            ("三球/三球半", 3.25),
            ("三球半", 3.5),
            ("受三球半/四球", -3.75),
            ("四球", 4.0),
            ("四球半", 4.5),
            ("受四球半", -4.5),
            ("四球/四球半", 4.25),
            ("五球半/六球", 5.75),
        ):
            with self.subTest(text=text):
                self.assertEqual(_handicap_line_to_float(text), expected)

    def test_raw_summary_uses_home_settlement_line_and_preserves_water(self) -> None:
        for text, expected in (
            ("半球", -0.5),
            ("受半球", 0.5),
            ("0.5/1", 0.75),
            ("-0.5/1", -0.75),
            ("0/-0.5", -0.25),
            ("受让0.5/1", 0.75),
            ("半球/一球", -0.75),
            ("受一球/球半", 1.25),
        ):
            with self.subTest(text=text):
                summary = f"亚盘平均 初盘 0.90/{text}/0.95 -> 即时 0.88/{text}/0.98"
                parsed = extract_asian_handicap(summary)
                self.assertEqual(parsed["initial_line"], expected)
                self.assertEqual(parsed["current_line"], expected)
                self.assertEqual(parsed["current_away_odds"], 0.98)
                prediction = prediction_engine._parse_review_model_prediction_payload(
                    json.dumps({"wdl": 3, "handicap_side": "home"}),
                    {"asian_handicap_summary": summary},
                )
                self.assertEqual(prediction["handicap_line"], expected)
                self.assertEqual(prediction["handicap_initial_line"], expected)

    def test_numeric_average_summary_keeps_source_sign_and_exact_magnitude(self) -> None:
        for line in (-3.85, -2.483, 2.483, -0.625, 0.625):
            with self.subTest(line=line):
                summary = f"亚盘平均 初盘 0.90/{line}/0.95 -> 即时 0.88/{line}/0.98"
                parsed = extract_asian_handicap(summary)
                self.assertEqual(parsed["current_line"], line)
                with self.assertRaises(ValueError):
                    prediction_engine._parse_review_model_prediction_payload(
                        json.dumps({"wdl": 3, "handicap_side": "home"}),
                        {"asian_handicap_summary": summary},
                    )
                displayed = app._decorate_prediction_run({"handicap_line": line})
                self.assertEqual(displayed["handicap_line_label"], "盘口待补充")

    def test_company_quote_prefers_signed_source_ref_and_falls_back_to_text(self) -> None:
        for ref, text, expected in (
            ("-0.75", "0.5", -0.75),
            ("0.75", "受让0.5", 0.75),
            ("0", "平手", 0.0),
            ("", "三球半", -3.5),
            ("invalid", "受三球半", 3.5),
            ("", "-0.5/1", -0.75),
        ):
            with self.subTest(ref=ref, text=text):
                html = f'''<table><tr class="tr1" xls="row" id="2">
                  <td>1</td><td>立博</td><td><table class="pl_table_data">
                    <tr><td>0.88</td><td ref="{ref}">{text}</td><td>0.98</td></tr>
                    <tr><td>0.90</td><td ref="{ref}">{text}</td><td>0.95</td></tr>
                  </table></td></tr></table>'''
                quote = extract_company_handicap_quotes(html)[0]
                self.assertEqual(quote["initial_line"], expected)
                self.assertEqual(quote["current_line"], expected)

    def test_company_summary_prediction_display_and_settlement_keep_same_line(self) -> None:
        for line, text, label in (
            (-0.75, "半球/一球", "主队让半球/一球"),
            (0.75, "受半球/一球", "主队受让半球/一球"),
            (-3.25, "三球/三球半", "主队让三球/三球半"),
            (3.5, "受三球半", "主队受让三球半"),
            (0.0, "平手", "平手"),
        ):
            with self.subTest(line=line):
                html = "<table>" + "".join(
                    f'''<tr class="tr1" xls="row" id="{bookmaker_id}">
                      <td>1</td><td>book</td><td><table class="pl_table_data">
                        <tr><td>0.88</td><td ref="{line}">{text}</td><td>0.98</td></tr>
                        <tr><td>0.90</td><td ref="0">平手</td><td>0.95</td></tr>
                      </table></td></tr>'''
                    for bookmaker_id in ("2", "3")
                ) + "</table>"
                summary = build_asian_handicap_summary_from_quotes(
                    extract_company_handicap_quotes(html),
                    captured_at="2026-12-24 18:00:00",
                    kickoff_at="2026-12-24 20:00:00",
                )
                prediction = prediction_engine._parse_review_model_prediction_payload(
                    json.dumps({"wdl": 3, "handicap_side": "home"}),
                    {"asian_handicap_summary": summary},
                )
                displayed = app._decorate_prediction_run(prediction)
                self.assertEqual(prediction["handicap_line"], line)
                self.assertEqual(prediction["handicap_initial_line"], 0.0)
                self.assertEqual(prediction["handicap_home_odds"], 0.88)
                self.assertEqual(prediction["handicap_away_odds"], 0.98)
                self.assertEqual(displayed["handicap_line_label"], label)
                self.assertEqual(
                    settlement_state(0, 0, prediction["handicap_line"], "home"),
                    "full_loss" if line < 0 else "full_win" if line > 0 else "push",
                )


if __name__ == "__main__":
    unittest.main()
