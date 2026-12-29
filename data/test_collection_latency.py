from __future__ import annotations

import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import collection_service as cs
import collection_strategy as strategy
from test_collection_quality import TemporaryDatabaseTestCase, VALID_ASIAN_HANDICAP_SUMMARY


class CollectionLatencyTests(unittest.TestCase):
    def test_missing_field_does_not_launch_unusable_searches(self) -> None:
        analysis = {"recent_form_home": ""}
        with (
            patch.object(strategy, "_apply_playwright_supplement", return_value=([], [])),
            patch.object(strategy, "_playwright_search_field", return_value=("", [], "")) as browser_search,
            patch.object(strategy, "_anysearch_field", return_value=("", [], "")) as anysearch,
            patch.object(strategy, "PlaywrightCliBrowser") as browser,
            patch.object(strategy.PlaywrightCliSettings, "from_env", return_value=object()),
        ):
            strategy.apply_unified_collection_strategy({}, analysis, required_fields=["recent_form_home"])
        browser_search.assert_not_called()
        anysearch.assert_not_called()
        browser.assert_not_called()
        self.assertEqual(analysis["recent_form_home"], "")
        self.assertIn("status=missing", analysis["collection_quality_summary"])

    def test_same_field_is_attempted_once_within_collection(self) -> None:
        attempts: set[str] = set()
        analysis = {"recent_form_home": ""}
        with patch.object(strategy, "_apply_playwright_supplement", return_value=([], [])) as supplement:
            for _ in range(2):
                strategy.apply_unified_collection_strategy(
                    {}, analysis, required_fields=["recent_form_home"], attempted_fields=attempts,
                )
        supplement.assert_called_once()
        self.assertEqual(attempts, {"recent_form_home"})
        self.assertEqual(analysis["recent_form_home"], "")

    def test_newly_invalid_field_can_still_be_supplemented(self) -> None:
        attempts: set[str] = set()
        analysis = {"recent_form_home": "", "recent_form_away": "existing away form"}
        with patch.object(strategy, "_apply_playwright_supplement", return_value=([], [])) as supplement:
            strategy.apply_unified_collection_strategy(
                {}, analysis, required_fields=list(analysis), attempted_fields=attempts,
            )
            analysis["recent_form_away"] = ""
            strategy.apply_unified_collection_strategy(
                {}, analysis, required_fields=["recent_form_home", "recent_form_away"], attempted_fields=attempts,
            )
        self.assertEqual(supplement.call_count, 2)
        self.assertEqual(supplement.call_args.args[2], ["recent_form_away"])

    def test_page_and_failed_fetch_are_reused_within_collection(self) -> None:
        for fetched in ("<html>data</html>", RuntimeError("unavailable")):
            cache = {}
            with self.subTest(fetched=fetched), patch.object(cs, "fetch_html") as fetch:
                if isinstance(fetched, Exception):
                    fetch.side_effect = fetched
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError, "unavailable"):
                            cs._fetch_collection_html("https://example.test/page", "requests", cache)
                else:
                    fetch.return_value = fetched
                    for _ in range(2):
                        self.assertEqual(cs._fetch_collection_html("https://example.test/page", "requests", cache), fetched)
                fetch.assert_called_once()

    def test_cached_page_keeps_original_capture_time(self) -> None:
        cache = {}
        with patch.object(cs, "datetime", wraps=datetime) as clock, patch.object(cs, "fetch_html", return_value="<html>quote</html>") as fetch:
            clock.now.return_value = datetime(2026, 12, 27, 18, 0)
            cs._fetch_collection_html("https://example.test/page", "requests", cache)
            clock.now.return_value = datetime(2026, 12, 27, 18, 2)
            cs._fetch_collection_html("https://example.test/page", "requests", cache)
        self.assertEqual(cache[("https://example.test/page", "requests")], ("<html>quote</html>", "2026-12-27 18:00:00"))
        fetch.assert_called_once()

    def test_cached_handicap_repair_saves_original_quote_time(self) -> None:
        url = "https://odds.500.com/fenxi/yazhi-M1.shtml"
        cache = {(url, "requests"): ("<html>quote</html>", "2026-12-27 18:00:00")}
        match = {"match_id": "M1", "yazhi_url": url, "kickoff_at": "2026-12-27 20:00:00"}
        quote = {"bookmaker": "立博", "bookmaker_id": "2", "initial_line": 0.0, "current_line": 0.0,
                 "initial_home_odds": 0.9, "initial_away_odds": 0.95, "current_home_odds": 0.88, "current_away_odds": 0.98}
        for observed in (datetime(2026, 12, 27, 18, 2), datetime(2026, 12, 27, 20, 1)):
            with (
                self.subTest(observed=observed),
                patch.object(cs, "datetime", wraps=datetime) as clock,
                patch.object(cs, "list_odds_snapshots_for_match", return_value=[]),
                patch.object(cs, "build_asian_handicap_summary_from_snapshots", return_value=""),
                patch.object(cs, "build_asian_handicap_summary", return_value=VALID_ASIAN_HANDICAP_SUMMARY),
                patch.object(cs, "extract_company_handicap_quotes", return_value=[quote]),
                patch.object(cs, "save_odds_snapshots") as save,
                patch.object(cs, "fetch_html") as fetch,
            ):
                clock.now.return_value = observed
                self.assertTrue(cs._repair_market_dimension_fields(match, {}, ["asian_handicap_summary"], page_cache=cache))
                if observed.hour == 18:
                    self.assertTrue(all(row["captured_at"] == "2026-12-27 18:00:00" for row in save.call_args.args[0]))
                else:
                    save.assert_not_called()
                fetch.assert_not_called()

    def test_fast_targeted_collection_builds_one_final_snapshot(self) -> None:
        match = {"match_id": "M1", "home_team": "Home", "away_team": "Away", "league": "Test", "shuju_url": "https://example.test/shuju"}
        fast_result = {
            **match, "collection_status": "success", "remarks": "",
            "elo_home": "home rank", "elo_away": "away rank", "market_value_summary": "",
        }
        snapshot = Mock(return_value={"match_id": "M1"})

        def first_collect(_match_id, *, fast_mode=False, defer_feature_snapshot=False, page_cache=None, progress_callback=None):
            self.assertTrue(fast_mode)
            if page_cache is not None:
                page_cache[(match["shuju_url"], "requests")] = "<html>schedule</html>"
            if not defer_feature_snapshot:
                snapshot(fast_result)
            return dict(fast_result)

        def supplement(_match, analysis, **kwargs):
            analysis["market_value_summary"] = "Home EUR 10m | Away EUR 8m"

        with (
            patch.object(cs, "collect_match", side_effect=first_collect),
            patch.object(cs, "get_match", return_value=match),
            patch.object(cs, "serialize_match", side_effect=dict),
            patch.object(cs, "get_missing_required_dimensions", return_value=[]),
            patch.object(cs, "get_collection_failure_reason", return_value=""),
            patch.object(cs, "apply_unified_collection_strategy", side_effect=supplement),
            patch.object(cs, "_repair_prematch_500_dimension_fields", return_value=False),
            patch.object(cs, "_repair_market_dimension_fields", return_value=False),
            patch.object(cs, "review_collected_match_data", return_value={"status": "completed", "missing_fields": []}),
            patch.object(cs, "save_analysis"), patch.object(cs, "save_feature_snapshot"),
            patch.object(cs, "build_feature_snapshot", snapshot),
        ):
            result = cs._collect_match_fast_then_retry_if_incomplete("M1")
        snapshot.assert_called_once()
        self.assertEqual(snapshot.call_args.kwargs["shuju_html"], "<html>schedule</html>")
        self.assertIn("EUR 10m", result["market_value_summary"])


class CollectionExecutionLatencyTests(TemporaryDatabaseTestCase):
    def test_normal_collection_does_not_repeat_failed_field_supplement(self) -> None:
        self.insert_match()
        with (
            patch.object(cs, "fetch_html_batch", return_value={name: "<html></html>" for name in ("shuju", "ouzhi", "touzhu", "yazhi", "over_under")}) as page_fetch,
            patch.object(cs, "extract_recent_forms", return_value=("主队近6场2胜2平2负", "")),
            patch.object(cs, "extract_h2h", return_value="双方暂无交战历史"),
            patch.object(cs, "extract_strength_snapshots", return_value={"elo_home": "home rank", "elo_away": "away rank", "source_url": "", "source_label": "", "note": ""}),
            patch.object(cs, "extract_home_away_form", return_value="主场7场4胜1平2负，进10球失6球 | 客场8场3胜2平3负，进9球失8球"),
            patch.object(cs, "build_odds_summary", return_value="初赔2/3/4 -> 即时2/3/4"),
            patch.object(cs, "build_asian_handicap_summary_from_quotes", return_value=VALID_ASIAN_HANDICAP_SUMMARY),
            patch.object(cs, "build_betting_ratio_summary", return_value="投注比 胜40% 平30% 负30%"),
            patch.object(cs, "supplement_injury_or_lineup_notes", return_value=SimpleNamespace(notes="暂无具体伤停", structured_data={}, source_links=[], source_labels=[], remarks=[])),
            patch.object(cs, "_repair_prematch_500_dimension_fields", return_value=False),
            patch.object(cs, "_repair_market_dimension_fields", return_value=False),
            patch.object(cs, "_supplement_missing_dimensions") as duplicate,
            patch.object(cs, "review_collected_match_data", return_value={"status": "completed", "missing_fields": ["recent_form_away"]}),
            patch.object(cs, "build_feature_snapshot", return_value=None),
            patch.object(strategy, "_apply_market_value", return_value=([], [])),
            patch.object(strategy, "_apply_playwright_supplement", return_value=([], [])) as supplement,
            patch.object(strategy, "_playwright_search_field") as search,
            patch.object(strategy, "_anysearch_field") as anysearch,
        ):
            result = cs.collect_match("M1")
        self.assertEqual(page_fetch.call_args.kwargs["max_workers"], 5)
        self.assertEqual(page_fetch.call_args.kwargs["optional_keys"], {"over_under"})
        supplement.assert_called_once()
        duplicate.assert_not_called()
        search.assert_not_called()
        anysearch.assert_not_called()
        self.assertEqual(result["recent_form_away"], "")
        self.assertEqual(result["collection_status"], "failed")
        self.assertIn("维度一：基础实力/客队近期状态", result["missing_required_dimensions"])


if __name__ == "__main__":
    unittest.main()
