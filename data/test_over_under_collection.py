from __future__ import annotations

import json
import unittest
from contextlib import ExitStack
from datetime import datetime
from unittest.mock import patch

import collection_service as cs


SOURCE_URL = "https://odds.500.com/fenxi/daxiao-1427744.shtml"
CAPTURE = "2026-12-26 18:00:00"
KICKOFF = "2026-12-26 20:00:00"


def market_row(bookmaker_id: str = "2", current_line: str = "2.5/3", reference: str = "-2.75") -> str:
    return f"""
    <tr class="tr1" id="{bookmaker_id}" xls="row">
      <td>1</td><td>立*</td>
      <td><table class="pl_table_data"><tr>
        <td>0.83↑</td><td ref="{reference}">{current_line}↓</td><td>1.05↓</td><td>4</td>
      </tr></table></td><td><time>12-26 17:55</time></td>
      <td><table class="pl_table_data"><tr>
        <td>0.91</td><td ref="-2.50">2.5</td><td>0.95</td>
      </tr></table></td><td><time>12-25 10:00</time></td>
    </tr>
    """


HTML = '<table id="datatb">' + market_row() + "</table>"


class OverUnderCollectionTests(unittest.TestCase):
    def summary(self, html: str = HTML, captured_at: str = CAPTURE) -> str:
        return cs.build_over_under_summary(
            html, captured_at=captured_at, kickoff_at=KICKOFF, source_url=SOURCE_URL,
        )

    def test_reads_current_and_opening_from_same_company_without_averaging(self) -> None:
        bet365 = market_row("3", "3.5", "-3.5").replace("0.83↑", "0.88↑").replace("0.91", "0.93")
        for rows in (bet365 + market_row(), market_row() + bet365):
            with self.subTest(bet365_first=rows.startswith(bet365)):
                quote = cs.parse_over_under_summary(self.summary('<table id="datatb">' + rows + "</table>"))
                self.assertEqual(quote["bookmaker"], "Bet365")
                self.assertEqual(quote["bookmaker_id"], "3")
                self.assertEqual(quote["current_line"], 3.5)
                self.assertEqual(quote["initial_line"], 2.5)
                self.assertEqual((quote["current_over_odds"], quote["current_under_odds"]), (0.88, 1.05))
                self.assertEqual((quote["initial_over_odds"], quote["initial_under_odds"]), (0.93, 0.95))
                self.assertEqual(quote["captured_at"], CAPTURE)

    def test_summary_submits_bet365_and_ladbrokes_quotes(self) -> None:
        bet365 = market_row("3", "3.5", "-3.5").replace("0.83↑", "0.88↑").replace("0.91", "0.93")
        summary = self.summary('<table id="datatb">' + market_row() + bet365 + "</table>")

        quote = cs.parse_over_under_summary(summary)

        self.assertEqual(quote["bookmaker"], "Bet365")
        self.assertEqual(
            [item["bookmaker"] for item in quote["quotes"]],
            ["Bet365", "立博"],
        )
        self.assertEqual(quote["quotes"][0]["current_line"], 3.5)
        self.assertEqual(quote["quotes"][1]["current_line"], 2.75)

    def test_missing_or_invalid_bet365_falls_back_to_ladbrokes(self) -> None:
        bet365 = market_row("3", "3.5", "-3.5")
        for preferred in ("", bet365.replace("0.83↑", "--"), bet365.replace("0.91", "0")):
            with self.subTest(preferred=preferred):
                html = '<table id="datatb">' + market_row("5", "3", "-3") + preferred + market_row() + "</table>"
                quote = cs.parse_over_under_summary(self.summary(html))
                self.assertEqual(quote["bookmaker"], "立博")
                self.assertEqual(quote["current_line"], 2.75)

    def test_other_bookmakers_keep_existing_fallback_order(self) -> None:
        html = '<table id="datatb">' + market_row("4", "3.5", "-3.5") + market_row("5", "3", "-3") + "</table>"
        quote = cs.parse_over_under_summary(self.summary(html))
        self.assertEqual(quote["bookmaker"], "澳门")
        self.assertEqual(quote["current_line"], 3.0)

    def test_rejects_incomplete_invalid_and_mismatched_quotes(self) -> None:
        invalid_html = (
            HTML.replace("0.83↑", "--"),
            HTML.replace("0.91", "0"),
            HTML.replace("2.5/3", "2.5/3.5"),
            HTML.replace('ref="-2.75"', 'ref="-3.00"'),
            HTML.replace('id="2"', 'id="999"'),
            HTML.replace("1.05↓", "-0.05"),
            "<html>安全验证</html>",
        )
        for html in invalid_html:
            with self.subTest(html=html):
                self.assertEqual(self.summary(html), "")

    def test_only_pre_match_captures_produce_a_usable_summary(self) -> None:
        for captured_at in (KICKOFF, "2026-12-26 20:00:01", "", "invalid"):
            with self.subTest(captured_at=captured_at):
                self.assertEqual(self.summary(captured_at=captured_at), "")

    def test_summary_parser_rejects_bad_provenance_and_nonfinite_values(self) -> None:
        quote = json.loads(self.summary())
        invalid_fields = (
            {"source": "estimated"}, {"bookmaker": "平均值"},
            {"source_url": "https://example.test/fenxi/daxiao-1427744.shtml"},
            {"source_url": "https://odds.500.com/fenxi/yazhi-1427744.shtml"},
            {"current_line": 2.6}, {"current_line": float("inf")},
            {"current_over_odds": float("nan")}, {"current_under_odds": True},
            {"captured_at": KICKOFF},
        )
        for changes in invalid_fields:
            with self.subTest(changes=changes):
                self.assertEqual(cs.parse_over_under_summary(json.dumps({**quote, **changes})), {})
        self.assertEqual(cs.parse_over_under_summary("not json"), {})

    def test_collected_input_includes_quote_and_excludes_saved_predictions(self) -> None:
        collected = cs.collected_match_data({
            "over_under_summary": self.summary(), "actual_score": "4-1",
            "over_under_prediction": "over", "predicted_score": "3-1",
        })
        self.assertTrue(cs.parse_over_under_summary(collected["over_under_summary"]))
        self.assertNotIn("actual_score", collected)
        self.assertNotIn("over_under_prediction", collected)
        self.assertNotIn("predicted_score", collected)

    def collect(self, fetch_result=HTML, previous_summary: str = ""):
        match = {
            "match_id": "1427744", "issue": "20261226", "home_team": "Alpha", "away_team": "Beta",
            "match_time": KICKOFF, "shuju_url": "https://odds.500.com/fenxi/shuju-1427744.shtml",
            "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-1427744.shtml",
            "touzhu_url": "https://odds.500.com/fenxi/touzhu-1427744.shtml",
        }
        return_values = {
            "get_match": match, "get_match_analysis": {"over_under_summary": previous_summary},
            "extract_recent_forms": ("recent home", "recent away"), "extract_h2h": "h2h",
            "extract_lineup_notes": "lineup", "extract_home_away_form": "home/away",
            "extract_strength_snapshots": {"elo_home": "", "elo_away": "", "source_url": "", "source_label": "", "note": ""},
            "build_odds_summary": "european", "extract_motivation": "schedule",
            "build_betting_ratio_summary": "betting", "extract_company_handicap_quotes": [],
            "build_asian_handicap_summary_from_quotes": "asian", "extract_company_odds_quotes": [],
            "get_missing_required_dimensions": [], "review_collected_match_data": {"status": "completed", "missing_fields": [], "reason": "complete"},
            "build_feature_snapshot": None,
        }
        with ExitStack() as stack:
            for name, value in return_values.items():
                stack.enter_context(patch.object(cs, name, return_value=value))
            for name in ("save_failed_analysis", "update_match_kickoff_at", "save_odds_snapshots", "apply_unified_collection_strategy", "save_feature_snapshot"):
                stack.enter_context(patch.object(cs, name))
            stack.enter_context(patch.object(cs, "serialize_match", return_value=match))
            clock = stack.enter_context(patch.object(cs, "datetime", wraps=datetime))
            clock.now.side_effect = [datetime.fromisoformat(CAPTURE), datetime.fromisoformat(CAPTURE), datetime(2026, 12, 26, 20, 1)]
            def fetch_pages(urls, *, optional_errors, **_kwargs):
                pages = {key: "" for key in urls}
                if isinstance(fetch_result, Exception):
                    optional_errors["over_under"] = str(fetch_result)
                else:
                    pages["over_under"] = fetch_result
                return pages
            fetch = stack.enter_context(patch.object(cs, "fetch_html_batch", side_effect=fetch_pages))
            save = stack.enter_context(patch.object(cs, "save_analysis"))
            result = cs.collect_match("1427744", fast_mode=True)
            saved = dict(save.call_args.args[0])
        return result, saved, fetch

    def test_collection_batches_optional_quote_with_base_pages(self) -> None:
        result, saved, fetch = self.collect()
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[0]["over_under"], SOURCE_URL)
        self.assertEqual(fetch.call_args.kwargs["optional_keys"], {"over_under"})
        self.assertEqual(fetch.call_args.kwargs["max_workers"], 5)
        quote = cs.parse_over_under_summary(saved["over_under_summary"])
        self.assertEqual(quote["captured_at"], CAPTURE)
        self.assertEqual(saved["collected_at"], "2026-12-26 20:01:00")
        self.assertEqual(result["collection_status"], "success")
        self.assertIn("over_under_summary: status=success", saved["collection_quality_summary"])

    def test_optional_quote_failure_does_not_block_other_collection(self) -> None:
        result, saved, _ = self.collect(RuntimeError("source unavailable"))
        self.assertEqual(result["collection_status"], "success")
        self.assertEqual(saved["over_under_summary"], "")
        self.assertIn("大小球盘口采集未完成", saved["remarks"])
        self.assertIn("over_under_summary: status=missing", saved["collection_quality_summary"])

    def test_failed_refresh_preserves_previous_valid_pre_match_quote(self) -> None:
        previous_summary = self.summary()
        result, saved, _ = self.collect(RuntimeError("source unavailable"), previous_summary)
        self.assertEqual(result["collection_status"], "success")
        self.assertEqual(saved["over_under_summary"], previous_summary)


if __name__ == "__main__":
    unittest.main()
