import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app as web_app_module
import backfill_collection_quality
import backfill_market_values
import collection_repository
import collection_strategy
import playwright_cli_client
from feature_engine import build_match_features, extract_market_value_metrics
import collection_service
import prediction_engine
import repair_failed_collections
import source_500_client
import source_lineup_client
import source_market_value_client
import source_supplement_client
import team_name_aliases


VALID_ASIAN_HANDICAP_SUMMARY = "亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98"


def valid_required_analysis_fields() -> dict[str, str]:
    values = {field: "ok" for field in collection_repository.REQUIRED_ANALYSIS_FIELDS}
    values["asian_handicap_summary"] = VALID_ASIAN_HANDICAP_SUMMARY
    values["home_away_form"] = "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球"
    values["head_to_head_summary"] = "近3次交锋 1胜1平1负，进4球失4球"
    return values


class TemporaryDatabaseTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.primary_db = Path(self.tempdir.name) / "football_data.db"
        self.recovery_db = Path(self.tempdir.name) / "football_data_live.db"
        self.patches = [
            patch.object(collection_repository, "PRIMARY_DB_PATH", self.primary_db),
            patch.object(collection_repository, "RECOVERY_DB_PATH", self.recovery_db),
            patch.object(collection_repository, "DB_PATH", self.primary_db),
            patch.object(
                collection_repository,
                "READONLY_PRIMARY_URI",
                f"file:{self.primary_db.as_posix()}?mode=ro&immutable=1",
            ),
        ]
        for item in self.patches:
            item.start()
        collection_repository._ACTIVE_RW_PATH = None
        collection_repository.init_db()

    def tearDown(self) -> None:
        collection_repository._ACTIVE_RW_PATH = None
        for item in reversed(self.patches):
            item.stop()
        self.tempdir.cleanup()

    def insert_match(self, match_id: str = "M1", issue: str = "20260429") -> None:
        collection_repository.upsert_matches(
            [
                {
                    "match_id": match_id,
                    "issue": issue,
                    "league": "Test League",
                    "match_no": "1",
                    "match_time": "2026-04-29 20:00:00",
                    "home_team": "Home",
                    "away_team": "Away",
                    "source_match_url": "https://trade.500.com/sfc/",
                    "shuju_url": "https://odds.500.com/fenxi/shuju-M1.shtml",
                    "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-M1.shtml",
                    "touzhu_url": "https://odds.500.com/fenxi/touzhu-M1.shtml",
                    "list_odds_win": "2.10",
                    "list_odds_draw": "3.20",
                    "list_odds_loss": "3.80",
                    "list_heat_win": "40",
                    "list_heat_draw": "30",
                    "list_heat_loss": "30",
                    "sync_time": "2026-04-29 10:00:00",
                }
            ]
        )


class CollectionQualityTests(TemporaryDatabaseTestCase):
    def test_sfc_issue_sequence_parser_keeps_real_cross_year_order(self):
        html = """
        <a href="/shtml/sfc/25195.shtml">25195</a>
        <a href="/shtml/sfc/26001.shtml">26001</a>
        <a href="/shtml/sfc/25196.shtml">25196</a>
        """

        self.assertEqual(
            source_500_client.parse_sfc_issue_sequence_html(html),
            ["25195", "25196", "26001"],
        )

    def test_search_summary_rejects_accessibility_noise(self) -> None:
        summary, sources = collection_strategy._format_search_summary(
            [
                {
                    "title": "跳至内容",
                    "snippet": "辅助功能反馈",
                    "url": "https://www.bing.com/search?q=noise",
                },
            ],
            "AnySearch",
        )

        self.assertEqual(summary, "")
        self.assertEqual(sources, [])

    def test_search_summary_rejects_search_navigation_noise(self) -> None:
        summary, sources = collection_strategy._format_search_summary(
            [
                {"title": "隐私政策", "snippet": "", "url": "https://www.bing.com/privacy"},
                {"title": "使用条款", "snippet": "", "url": "https://www.bing.com/terms"},
                {"title": "English", "snippet": "", "url": "https://www.bing.com/setlang"},
                {"title": "Rewards", "snippet": "", "url": "https://www.bing.com/rewards"},
            ],
            "PlaywrightSearch",
        )

        self.assertEqual(summary, "")
        self.assertEqual(sources, [])

    def test_search_summary_skips_noise_and_keeps_meaningful_result(self) -> None:
        summary, sources = collection_strategy._format_search_summary(
            [
                {
                    "title": "跳至内容",
                    "snippet": "辅助功能反馈",
                    "url": "https://www.bing.com/search?q=noise",
                },
                {
                    "title": "Home FC vs Away FC odds movement",
                    "snippet": "Opening price moved from 2.10 to 1.95 before kickoff.",
                    "url": "https://example.test/odds",
                },
            ],
            "AnySearch",
        )

        self.assertIn("Home FC vs Away FC odds movement", summary)
        self.assertNotIn("跳至内容", summary)
        self.assertEqual(sources, ["AnySearch: https://example.test/odds"])

    def test_european_odds_anysearch_rejects_unstructured_prediction_snippets(self) -> None:
        output = [
            {
                "title": "San Francisco Glens vs Almaden FC Betting Tips & Match Predictions",
                "snippet": "San Francisco Glens- Almaden FC USL League prediction preview.",
                "url": "https://example.test/predictions",
            },
            {
                "title": "阿尔马登vs 旧金山格伦斯SC_网易彩票",
                "snippet": "2胜0平2负进4球失5球赢盘率50%胜率50%大球率0。",
                "url": "https://example.test/history",
            },
        ]

        with patch.object(collection_strategy, "_run_anysearch_search", return_value=json.dumps(output)):
            summary, sources, query = collection_strategy._anysearch_field(
                "european_odds_movement_summary",
                {"home_team": "San Francisco Glens", "away_team": "Almaden FC"},
            )

        self.assertEqual(summary, "")
        self.assertEqual(sources, [])
        self.assertEqual(query, "")

    def test_asian_handicap_summary_fills_missing_current_line_from_initial_line(self) -> None:
        html = """
        <table>
          <tr>
            <td>平均值</td>
            <td>
              <table class="pl_table_data">
                <tr><td>0.868</td><td></td><td>0.859</td></tr>
                <tr><td>0.909</td><td>-0.208</td><td>0.786</td></tr>
              </table>
            </td>
          </tr>
        </table>
        """

        summary = collection_service.build_asian_handicap_summary(html)

        self.assertEqual(summary, "")
        self.assertFalse(collection_service.has_parseable_asian_handicap_summary(summary))

    def test_asian_handicap_summary_uses_company_line_when_average_line_is_blank(self) -> None:
        html = """
        <table>
          <tr xls="row">
            <td>1</td>
            <td>on**</td>
            <td>
              <table class="pl_table_data">
                <tr><td>1.360</td><td>平手</td><td>0.490</td><td></td></tr>
              </table>
            </td>
            <td>07-08 01:20</td>
            <td>
              <table class="pl_table_data">
                <tr><td>1.360</td><td>平手</td><td>0.490</td></tr>
              </table>
            </td>
          </tr>
          <tr xls="footer">
            <td>平均值</td>
            <td>
              <table class="pl_table_data">
                <tr><td>1.360</td><td></td><td>0.490</td><td></td></tr>
              </table>
            </td>
            <td></td>
            <td>
              <table class="pl_table_data">
                <tr><td>1.360</td><td></td><td>0.490</td></tr>
              </table>
            </td>
          </tr>
        </table>
        """

        summary = collection_service.build_asian_handicap_summary(html)

        self.assertEqual(summary, "")
        self.assertFalse(collection_service.has_parseable_asian_handicap_summary(summary))

    def test_home_away_form_reads_structured_standings_rows(self) -> None:
        html = """
        <div id="shuju-standings">
          <div class="team_a">
            <table class="pub_table">
              <tr><td>主场</td><td>7</td><td>2</td><td>2</td><td>3</td>
                <td>6</td><td>6</td><td>0</td><td>8</td><td>15</td><td>29%</td></tr>
            </table>
          </div>
          <div class="team_b">
            <table class="pub_table">
              <tr><td>客场</td><td>8</td><td>1</td><td>3</td><td>4</td>
                <td>6</td><td>13</td><td>-7</td><td>6</td><td>15</td><td>13%</td></tr>
            </table>
          </div>
        </div>
        """

        summary = collection_service.extract_home_away_form(html)

        self.assertEqual(
            summary,
            "主场 7场 2胜2平3负，进6球失6球，胜率29% | "
            "客场 8场 1胜3平4负，进6球失13球，胜率13%",
        )
        self.assertTrue(collection_service.has_parseable_home_away_form(summary))

    def test_home_away_form_rejects_search_result_noise_as_missing(self) -> None:
        analysis = valid_required_analysis_fields()
        analysis["home_away_form"] = "搜狐https://www.sohu.com 某场比赛前瞻_主场_客场"
        analysis["head_to_head_summary"] = "双方暂无交战历史"

        missing = collection_service.get_missing_required_dimensions(analysis)

        self.assertTrue(any("主客场表现" in item for item in missing))

    def test_asian_handicap_quality_event_uses_market_dimension(self) -> None:
        analysis = {
            "asian_handicap_summary": "",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": "",
            "remarks": "",
        }

        with (
            patch.dict("os.environ", {"FOOTBALL_SKIP_EXTERNAL_SUPPLEMENT": "1"}),
            patch.object(collection_strategy, "_apply_market_value") as mock_market,
            patch.object(collection_strategy, "_apply_playwright_supplement") as mock_supplement,
            patch.object(collection_strategy, "_playwright_search_field") as mock_playwright,
            patch.object(collection_strategy, "_anysearch_field") as mock_anysearch,
        ):
            collection_strategy.apply_unified_collection_strategy(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "",
                },
                analysis,
                required_fields=["asian_handicap_summary"],
            )

        mock_market.assert_not_called()
        mock_supplement.assert_not_called()
        mock_playwright.assert_not_called()
        mock_anysearch.assert_not_called()
        self.assertIn("dim3_market.asian_handicap_summary: status=missing", analysis["collection_quality_summary"])

    def test_market_value_parser_accepts_squad_worth_language(self):
        value = source_market_value_client.extract_market_value_eur_m(
            "Leeds United are heading back to the Premier League - "
            "with a squad worth an estimated €175.5m in the eyes of Transfermarkt."
        )
        self.assertAlmostEqual(value, 175.5)

    def test_market_value_parser_accepts_squad_value_stands_at_language(self):
        value = source_market_value_client.extract_market_value_eur_m(
            "Chelsea's current squad value stands at €1.16 billion - "
            "the sixth most valuable squad in the world."
        )
        self.assertAlmostEqual(value, 1160.0)

    def test_market_value_parser_accepts_transfermarkt_value_before_total_label(self):
        value = source_market_value_client.extract_market_value_eur_m(
            "Chelsea FC Premier League € 1.11 bn Total market value Squad size: 30 "
            "Average age: 23.7 ø-Market value: €37.00m"
        )
        self.assertAlmostEqual(value, 1110.0)

    def test_market_value_parser_accepts_portuguese_mil_total_value(self):
        guarani = source_market_value_client.extract_market_value_eur_m(
            "Guarani Futebol Clube (SP) 500mil € Valor de mercado total"
        )
        figueirense = source_market_value_client.extract_market_value_eur_m(
            "Figueirense FC 550mil € Valor de mercado total"
        )

        self.assertAlmostEqual(guarani, 0.5)
        self.assertAlmostEqual(figueirense, 0.55)

    def test_market_value_parser_keeps_existing_k_and_m_formats(self):
        self.assertAlmostEqual(
            source_market_value_client.extract_market_value_eur_m("Total market value: €500k"),
            0.5,
        )
        self.assertAlmostEqual(
            source_market_value_client.extract_market_value_eur_m("Total market value: €0.50m"),
            0.5,
        )

    def test_market_value_parser_does_not_treat_player_list_as_team_total(self):
        value = source_market_value_client.extract_market_value_eur_m(
            "# Player Market value 25 Moises Caicedo Defensive Midfield "
            "€100.00m 45 Romeo Lavia Defensive Midfield €22.00m"
        )
        self.assertEqual(value, 0.0)

    def test_market_value_parser_does_not_treat_average_value_as_team_total(self):
        value = source_market_value_client.extract_market_value_eur_m(
            "Squad size: 37 Average age: 24.2 ø-Market value: €30.00m"
        )
        self.assertEqual(value, 0.0)

    def test_transfermarkt_page_parser_requires_total_or_squad_value_context(self):
        player_list_html = (
            "<html><body># Player Market value 25 Moises Caicedo Defensive Midfield "
            "€100.00m 45 Romeo Lavia Defensive Midfield €22.00m</body></html>"
        )
        value, snippet = source_market_value_client._parse_transfermarkt_team_page(player_list_html, "Chelsea")
        self.assertEqual(value, 0.0)
        self.assertEqual(snippet, "")

    def test_market_value_name_candidates_include_finnish_transfermarkt_aliases(self):
        tps_candidates = source_market_value_client._name_candidates("TPS土尔库")
        jaro_candidates = source_market_value_client._name_candidates("查路")

        self.assertIn("Turun Palloseura", tps_candidates)
        self.assertIn("TPS Turku", tps_candidates)
        self.assertIn("FF Jaro", jaro_candidates)

    def test_market_value_name_candidates_include_brazilian_transfermarkt_aliases(self):
        guarani_candidates = team_name_aliases.resolve_team_aliases("巴西瓜拉尼")

        self.assertIn("Guarani Futebol Clube (SP)", guarani_candidates)

    def test_market_value_name_candidates_include_high_frequency_transfermarkt_aliases(self):
        expected = {
            "科隆": "1.FC Köln",
            "马竞": "Atlético de Madrid",
            "门兴": "Borussia Mönchengladbach",
            "勒沃库森": "Bayer 04 Leverkusen",
            "巴西瓜拉尼": "Guarani Futebol Clube (SP)",
            "特罗姆瑟": "Tromsø IL",
            "布兰": "SK Brann",
            "莫尔德": "Molde FK",
            "图尔库国际": "FC Inter Turku",
            "赫尔辛基": "HJK Helsinki",
            "国际图": "FC Inter Turku",
            "萨堡": "Sarpsborg 08 FF",
            "桑纳菲": "Sandefjord Fotball",
            "博德": "FK Bodø/Glimt",
            "库普斯": "Kuopion Palloseura",
            "塞那乔其": "SJK Seinäjoki",
            "罗森博格": "Rosenborg BK",
            "瓦斯特拉斯": "Västerås SK",
            "罗萨里奥中央": "Rosario Central",
            "科林蒂安": "Corinthians",
            "普拉滕斯": "Club Atletico Platense",
            "本克斯拓城狮队": "Bankstown City Lions FC",
        }

        for team_name, alias in expected.items():
            with self.subTest(team_name=team_name):
                self.assertIn(alias, source_market_value_client._name_candidates(team_name))

    def test_anysearch_market_value_extracts_transfermarkt_total_from_url(self):
        search_output = """
## Search Results (1 results, 10ms)

### 1. Leeds United - Detailed squad 25/26 | Transfermarkt
- **URL**: https://www.transfermarkt.com/leeds-united/kader/verein/399/saison_id/2025
- This page displays a detailed overview of the club's current squad.
"""

        with (
            patch.object(source_market_value_client, "_run_anysearch_search", return_value=search_output),
            patch.object(
                source_market_value_client,
                "_run_anysearch_extract",
                return_value="Squad Leeds United Total market value: €175.50m Average age 25.7",
            ),
        ):
            value = source_market_value_client.fetch_team_market_value_via_anysearch("Leeds United", "英超")

        self.assertAlmostEqual(value.value_eur_m, 175.5)
        self.assertEqual(value.source_label, "AnySearch")
        self.assertIn("squad market value EUR 175.50m", value.summary)
        self.assertNotIn("snippet:", value.summary)

    def test_anysearch_market_value_accepts_total_from_confirmed_transfermarkt_page(self):
        search_output = """
## Search Results (1 results, 10ms)

### 1. FF Jaro - Detailed squad 2026 | Transfermarkt
- **URL**: https://www.transfermarkt.com/ff-jaro/kader/verein/3650
- FF Jaro - Detailed squad 2026 | Transfermarkt
"""
        extracted = (
            "## Squad FF Jaro This page displays a detailed overview of the club's current squad. "
            + ("Player Market value €50k " * 20)
            + "| Total: | 23.4 | €2.10m | €78k |"
        )
        cache_path = Path(self.tempdir.name) / "market_value_failures.json"

        with (
            patch.object(source_market_value_client, "MARKET_VALUE_FAILURE_CACHE_PATH", cache_path),
            patch.object(source_market_value_client, "_run_anysearch_search", return_value=search_output),
            patch.object(source_market_value_client, "_run_anysearch_extract", return_value=extracted),
        ):
            value = source_market_value_client.fetch_team_market_value_via_anysearch("查路", "芬超")

        self.assertAlmostEqual(value.value_eur_m, 2.1)
        self.assertEqual(value.source_url, "https://www.transfermarkt.com/ff-jaro/kader/verein/3650")

    def test_anysearch_market_value_falls_back_to_next_transfermarkt_query(self):
        empty_output = "## Search Results (0 results, 10ms)"
        search_output = """
## Search Results (1 results, 10ms)

### 1. Fallback FC - Detailed squad 2026 | Transfermarkt
- **URL**: https://www.transfermarkt.com/fallback-fc/kader/verein/12345
- Fallback FC - Detailed squad 2026 | Transfermarkt
"""
        extracted = "Squad Fallback FC Total market value: €12.30m Average age 25.7"
        cache_path = Path(self.tempdir.name) / "market_value_failures.json"

        with (
            patch.object(source_market_value_client, "MARKET_VALUE_FAILURE_CACHE_PATH", cache_path),
            patch.object(source_market_value_client, "_name_candidates", return_value=["测试队", "Fallback FC"]),
            patch.object(
                source_market_value_client,
                "_run_anysearch_search",
                side_effect=[empty_output, search_output],
            ) as search_mock,
            patch.object(source_market_value_client, "_run_anysearch_extract", return_value=extracted),
        ):
            value = source_market_value_client.fetch_team_market_value_via_anysearch("测试队", "测试联赛")

        self.assertAlmostEqual(value.value_eur_m, 12.3)
        self.assertEqual(search_mock.call_count, 2)

    def test_anysearch_market_value_uses_partial_transfermarkt_sum_when_total_missing(self):
        search_output = """
## Search Results (1 results, 10ms)

### 1. Chelsea FC - Club profile - Transfermarkt
- **URL**: https://www.transfermarkt.us/fc-chelsea/startseite/verein/631
- # Player Market value 25 Moises Caicedo Defensive Midfield €100.00m 45 Romeo Lavia €22.00m
"""

        extracted = (
            "Chelsea FC current squad with market values "
            "Moises Caicedo €100.00m Enzo Fernandez €90.00m Romeo Lavia €22.00m "
            "Dario Essugo €15.00m Marc Cucurella €40.00m"
        )
        with (
            patch.object(source_market_value_client, "_run_anysearch_search", return_value=search_output),
            patch.object(source_market_value_client, "_run_anysearch_extract", return_value=extracted),
        ):
            value = source_market_value_client.fetch_team_market_value_via_anysearch("Chelsea", "英超")

        self.assertEqual(value.value_eur_m, 0.0)
        self.assertEqual(value.summary, "")
        self.assertIn("AnySearch value not parsed", value.error)

    def test_anysearch_market_value_rejects_amount_not_near_team_name(self):
        search_output = """
## Search Results (1 results, 10ms)

### 1. Capalaba Bulldogs - Club profile | Transfermarkt
- **URL**: https://www.transfermarkt.com/capalaba-bulldogs/startseite/verein/8805
- Curaçao's squad is here with a squad value of €28.7m.
"""
        extracted = "Squad Capalaba Bulldogs | Player | Market value | Matt McKay | -"
        cache_path = Path(self.tempdir.name) / "market_value_failures.json"

        with (
            patch.object(source_market_value_client, "MARKET_VALUE_FAILURE_CACHE_PATH", cache_path),
            patch.object(source_market_value_client, "_run_anysearch_search", return_value=search_output),
            patch.object(source_market_value_client, "_run_anysearch_extract", return_value=extracted),
        ):
            value = source_market_value_client.fetch_team_market_value_via_anysearch(
                "Capalaba Bulldogs",
                "Australia Queensland Premier League",
            )

        self.assertEqual(value.value_eur_m, 0.0)
        self.assertIn("AnySearch value not parsed", value.error)
        self.assertTrue(cache_path.exists())

    def test_anysearch_market_value_uses_cached_failure_to_skip_retry(self):
        cache_path = Path(self.tempdir.name) / "market_value_failures.json"
        provider = source_market_value_client.ANYSEARCH_MARKET_VALUE_CACHE_PROVIDER
        cache_path.write_text(
            f'{{"{provider}|capalaba bulldogs|australia": '
            '{"reason": "AnySearch value not parsed", "expires_at": 9999999999}}',
            encoding="utf-8",
        )

        with (
            patch.object(source_market_value_client, "MARKET_VALUE_FAILURE_CACHE_PATH", cache_path),
            patch.object(source_market_value_client, "_run_anysearch_search") as search_mock,
        ):
            value = source_market_value_client.fetch_team_market_value_via_anysearch(
                "Capalaba Bulldogs",
                "Australia",
            )

        search_mock.assert_not_called()
        self.assertEqual(value.value_eur_m, 0.0)
        self.assertIn("cached failure", value.error)

    def test_anysearch_market_value_ignores_legacy_cached_failure_version(self):
        search_output = """
## Search Results (1 results, 10ms)

### 1. Capalaba Bulldogs - Club profile | Transfermarkt
- **URL**: https://www.transfermarkt.com/capalaba-bulldogs/startseite/verein/8805
- Capalaba Bulldogs - Club profile | Transfermarkt
"""
        cache_path = Path(self.tempdir.name) / "market_value_failures.json"
        cache_path.write_text(
            '{"anysearch|capalaba bulldogs|australia": {"reason": "AnySearch value not parsed", "expires_at": 9999999999}}',
            encoding="utf-8",
        )

        with (
            patch.object(source_market_value_client, "MARKET_VALUE_FAILURE_CACHE_PATH", cache_path),
            patch.object(source_market_value_client, "_run_anysearch_search", return_value=search_output) as search_mock,
            patch.object(
                source_market_value_client,
                "_run_anysearch_extract",
                return_value="Squad Capalaba Bulldogs Total market value: €4.40m",
            ),
        ):
            value = source_market_value_client.fetch_team_market_value_via_anysearch(
                "Capalaba Bulldogs",
                "Australia",
            )

        search_mock.assert_called()
        self.assertAlmostEqual(value.value_eur_m, 4.4)

    def test_market_value_metrics_parse_and_feed_strength_gap(self):
        summary = (
            "Home FC: squad market value EUR 120.50m (source: Transfermarkt)\n"
            "Away FC: squad market value EUR 80.00m (source: Transfermarkt)\n"
            "market value gap: home-away EUR +40.50m; ratio 1.51x"
        )
        metrics = extract_market_value_metrics(summary)
        self.assertEqual(metrics["coverage"], 1)
        self.assertAlmostEqual(metrics["home_value_eur_m"], 120.5)
        self.assertAlmostEqual(metrics["away_value_eur_m"], 80.0)
        row = {
            "match_id": "mv-1",
            "issue": "1",
            "league": "Test League",
            "match_time": "2026-06-12 20:00",
            "home_team": "Home FC",
            "away_team": "Away FC",
            "list_odds_win": "2.10",
            "list_odds_draw": "3.20",
            "list_odds_loss": "3.40",
            "elo_home": "联赛 第5/20，30分，9胜3平6负，进28，失20，净胜8",
            "elo_away": "联赛 第5/20，30分，9胜3平6负，进28，失20，净胜8",
            "market_value_summary": summary,
            "recent_form_home": "近6场 3胜2平1负，进9球失5球，胜率50%，赢盘率50%，大球率33%",
            "recent_form_away": "近6场 3胜2平1负，进9球失5球，胜率50%，赢盘率50%，大球率33%",
            "home_away_form": "主场 6场 3胜2平1负，进9球失5球 | 客场 6场 3胜2平1负，进9球失5球",
            "head_to_head_summary": "",
            "injury_or_lineup_notes": "",
            "motivation_or_schedule_notes": "",
            "european_odds_movement_summary": "",
            "betting_heat_summary": "",
        }
        features = build_match_features(row)
        self.assertGreater(features["market_value_rating_gap"], 0)
        self.assertGreater(features["strength_gap"], 0)

    def test_unified_strategy_rejects_unstructured_search_results(self):
        calls = []

        def fake_market_value(match, analysis):
            return [], []

        def fake_supplement(match, analysis, missing_fields):
            return [], []

        def fake_playwright(field, match, browser=None):
            calls.append(("playwright", field))
            return "", [], ""

        def fake_anysearch(field, match):
            calls.append(("anysearch", field))
            return "AnySearch fallback form summary", ["AnySearch: https://example.test/form"], "query"

        with (
            patch.object(
                collection_strategy,
                "_apply_market_value",
                side_effect=fake_market_value,
            ) as mock_market_value,
            patch.object(collection_strategy, "_apply_playwright_supplement", side_effect=fake_supplement),
            patch.object(collection_strategy, "_playwright_search_field", side_effect=fake_playwright),
            patch.object(collection_strategy, "_anysearch_field", side_effect=fake_anysearch),
        ):
            analysis = {
                "recent_form_home": "",
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": "",
                "remarks": "",
            }
            collection_strategy.apply_unified_collection_strategy(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "",
                },
                analysis,
                required_fields=["recent_form_home", "market_value_summary"],
                missing_fields=["recent_form_home"],
            )

        self.assertEqual(analysis["recent_form_home"], "")
        self.assertFalse(analysis.get("market_value_summary"))
        mock_market_value.assert_not_called()
        self.assertEqual(calls.count(("playwright", "recent_form_home")), 0)
        self.assertNotIn(("playwright", "market_value_summary"), calls)
        self.assertNotIn(("anysearch", "market_value_summary"), calls)
        self.assertNotIn(("playwright", "recent_form_home"), calls)
        self.assertNotIn(("anysearch", "recent_form_home"), calls)
        self.assertIn("recent_form_home: status=missing", analysis["collection_quality_summary"])
        self.assertNotIn("https://example.test/form", analysis["media_source_links"])

    def test_playwright_supplement_receives_only_missing_dimensions(self):
        analysis = {
            "recent_form_home": "",
            "head_to_head_summary": "Existing H2H",
            "recent_form_away": "Existing away form",
            "injury_or_lineup_notes": "Existing injury notes",
            "media_source_links": "",
            "collected_sources": "",
            "remarks": "",
        }
        with patch.object(
            collection_strategy,
            "supplement_match_data",
            return_value={
                "recent_form_home": "Home recent form",
                "head_to_head_summary": "Unrequested H2H",
                "recent_form_away": "Unrequested away form",
                "injury_or_lineup_notes": "Unrequested injury notes",
                "sources": [],
                "errors": [],
            },
        ) as mock_supplement:
            collection_strategy._apply_playwright_supplement(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "",
                },
                analysis,
                ["recent_form_home"],
            )

        self.assertEqual(analysis["recent_form_home"], "Home recent form")
        self.assertEqual(analysis["head_to_head_summary"], "Existing H2H")
        self.assertEqual(analysis["recent_form_away"], "Existing away form")
        self.assertEqual(analysis["injury_or_lineup_notes"], "Existing injury notes")
        self.assertEqual(
            mock_supplement.call_args.kwargs["missing_dimensions"],
            ["维度一：基础实力"],
        )
        self.assertEqual(
            mock_supplement.call_args.kwargs["missing_fields"],
            ["recent_form_home"],
        )

    def test_unified_strategy_reuses_one_playwright_browser_per_match(self):
        browser = Mock()
        with (
            patch.object(
                collection_strategy,
                "_apply_playwright_supplement",
                return_value=([], []),
            ),
            patch.object(
                collection_strategy,
                "_playwright_search_field",
                return_value=("", [], ""),
            ) as playwright_search,
            patch.object(
                collection_strategy,
                "_anysearch_field",
                return_value=("", [], ""),
            ),
            patch.object(
                collection_strategy,
                "PlaywrightCliBrowser",
                return_value=browser,
            ) as browser_factory,
        ):
            collection_strategy.apply_unified_collection_strategy(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "",
                },
                {
                    "recent_form_home": "",
                    "recent_form_away": "",
                    "media_source_links": "",
                    "collected_sources": "",
                    "collection_quality_summary": "",
                    "remarks": "",
                },
                required_fields=["recent_form_home", "recent_form_away"],
            )

        browser_factory.assert_not_called()
        browser.close.assert_not_called()
        playwright_search.assert_not_called()

    def test_supplement_match_data_queries_only_requested_field_sources(self):
        flashscore = {
            "success": True,
            "head_to_head_summary": "Unrequested head-to-head result",
            "recent_form_home": "Home recent form",
            "recent_form_away": "Unrequested away form",
            "injury_or_lineup_notes": "Unrequested injury notes",
            "source_url": "https://example.test/match",
            "error": "",
        }
        with (
            patch.object(
                source_supplement_client,
                "fetch_match_market_values",
            ) as market_values,
            patch.object(
                source_supplement_client,
                "supplement_xg_from_understat",
            ) as understat,
            patch.object(
                source_supplement_client,
                "supplement_from_flashscore",
                return_value=flashscore,
            ) as flashscore_call,
            patch.object(
                source_supplement_client,
                "supplement_from_soccerway",
            ) as soccerway,
            patch.object(
                source_supplement_client,
                "supplement_from_web_search",
            ) as web_search,
        ):
            result = source_supplement_client.supplement_match_data(
                "Home FC",
                "Away FC",
                "Test League",
                "2026-06-12 20:00",
                missing_dimensions=["维度一：基础实力"],
                missing_fields=["recent_form_home"],
            )

        self.assertEqual(result["recent_form_home"], "Home recent form")
        self.assertEqual(result["head_to_head_summary"], "")
        self.assertEqual(result["recent_form_away"], "")
        self.assertEqual(result["injury_or_lineup_notes"], "")
        market_values.assert_not_called()
        understat.assert_not_called()
        flashscore_call.assert_called_once()
        soccerway.assert_not_called()
        web_search.assert_not_called()

    def test_missing_dimension_repair_passes_only_missing_fields(self):
        with patch(
            "collection_service.supplement_match_data",
            return_value={
                "recent_form_home": "Unrequested home form",
                "recent_form_away": "Requested away form",
                "head_to_head_summary": "Unrequested H2H",
                "injury_or_lineup_notes": "Unrequested injury notes",
                "motivation_or_schedule_notes": "Unrequested motivation",
                "sources": [],
                "errors": [],
            },
        ) as supplement:
            analysis = {
                "recent_form_home": "Existing home form",
                "recent_form_away": "",
                "head_to_head_summary": "Existing H2H",
                "injury_or_lineup_notes": "Existing injury notes",
                "motivation_or_schedule_notes": "Existing motivation",
            }
            collection_service._supplement_missing_dimensions(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "2026-06-12 20:00",
                },
                analysis,
                ["维度一：基础实力/客队近期状态"],
            )

        self.assertEqual(
            supplement.call_args.kwargs["missing_fields"],
            ["recent_form_away"],
        )
        self.assertEqual(analysis["recent_form_away"], "Requested away form")
        self.assertEqual(analysis["recent_form_home"], "Existing home form")
        self.assertEqual(analysis["head_to_head_summary"], "Existing H2H")
        self.assertEqual(analysis["injury_or_lineup_notes"], "Existing injury notes")
        self.assertEqual(analysis["motivation_or_schedule_notes"], "Existing motivation")

    def test_supplement_match_data_does_not_store_unstructured_web_fallback(self):
        web_result = {
            "success": True,
            "elo_home": "Home league ranking",
            "elo_away": "",
            "injury_or_lineup_notes": "Away defender unavailable",
        }
        with (
            patch.object(
                source_supplement_client,
                "fetch_match_market_values",
            ) as market_values,
            patch.object(
                source_supplement_client,
                "supplement_xg_from_understat",
                return_value={"success": False, "error": "league unavailable"},
            ),
            patch.object(
                source_supplement_client,
                "supplement_from_flashscore",
                return_value={"success": False, "error": "match unavailable"},
            ),
            patch.object(
                source_supplement_client,
                "supplement_from_soccerway",
                return_value={"success": False, "error": "match unavailable"},
            ),
            patch.object(
                source_supplement_client,
                "supplement_from_web_search",
                return_value=web_result,
            ) as web_search,
        ):
            result = source_supplement_client.supplement_match_data(
                "Home FC",
                "Away FC",
                "Test League",
                "2026-06-12 20:00",
                missing_dimensions=[
                    "维度一：基础实力",
                    "维度二：近期动态/伤停/阵容",
                ],
                missing_fields=["elo_home", "injury_or_lineup_notes"],
            )

        self.assertEqual(result["elo_home"], "")
        self.assertEqual(result["injury_or_lineup_notes"], "")
        market_values.assert_not_called()
        web_search.assert_not_called()

    def test_unified_strategy_does_not_search_for_missing_betting_ratio(self):
        with (
            patch.object(collection_strategy, "_apply_market_value", return_value=([], [])),
            patch.object(collection_strategy, "_apply_playwright_supplement", return_value=([], [])),
            patch.object(collection_strategy, "_playwright_search_field", return_value=("generic", [], "")) as mock_playwright,
            patch.object(collection_strategy, "_anysearch_field", return_value=("anysearch", [], "")) as mock_anysearch,
        ):
            analysis = {
                "betting_ratio_summary": "",
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": "",
                "remarks": "",
            }
            collection_strategy.apply_unified_collection_strategy(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "",
                },
                analysis,
                required_fields=["betting_ratio_summary"],
            )

        mock_playwright.assert_not_called()
        mock_anysearch.assert_not_called()
        self.assertEqual(analysis["betting_ratio_summary"], "")
        self.assertIn("betting_ratio_summary: status=missing; stage=primary; source=500.com", analysis["collection_quality_summary"])

    def test_unified_strategy_retries_market_value_after_failure_note(self):
        analysis = {
            "market_value_summary": "market value collection note: AnySearch value not parsed",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": "",
            "remarks": "",
        }
        with (
            patch.object(
                collection_strategy,
                "fetch_match_market_values",
                return_value={
                    "market_value_summary": "Home: squad market value EUR 10.00m (source: Transfermarkt)",
                    "sources": ["Transfermarkt: https://example.test/team"],
                    "errors": [],
                },
            ) as mock_fetch,
            patch.object(collection_strategy, "_apply_playwright_supplement", return_value=([], [])),
            patch.object(collection_strategy, "_playwright_search_field", return_value=("", [], "")),
            patch.object(collection_strategy, "_anysearch_field", return_value=("", [], "")),
        ):
            collection_strategy.apply_unified_collection_strategy(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "",
                },
                analysis,
                required_fields=["market_value_summary"],
            )

        mock_fetch.assert_called_once()
        self.assertEqual(
            analysis["market_value_summary"],
            "Home: squad market value EUR 10.00m (source: Transfermarkt)",
        )
        self.assertIn("status=success", analysis["collection_quality_summary"])

    def test_backfill_market_values_overwrites_partial_summary_and_clears_missing_quality(self):
        self.insert_match()
        collection_repository.save_analysis(
            {
                "match_id": "M1",
                "collected_at": "2026-04-29 10:00:00",
                **valid_required_analysis_fields(),
                "market_value_summary": (
                    "Home: squad market value EUR 10.00m (source: Transfermarkt)\n"
                    "market value collection note: away missing"
                ),
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": "\n".join(
                    [
                        "strategy: primary -> playwright-cli -> anysearch",
                        "dim1_strength.market_value_summary: status=missing; stage=anysearch; source=search; quality=0.00",
                        "dim2_dynamics.injury_or_lineup_notes: status=success; stage=primary; source=500.com/existing; quality=0.82",
                    ]
                ),
                "remarks": "",
            }
        )

        def fake_fetch(_browser, team_name):
            if team_name == "Home":
                return source_market_value_client.TeamMarketValue(
                    team_name=team_name,
                    value_eur_m=10.0,
                    summary="Home: squad market value EUR 10.00m (source: Transfermarkt)",
                    source_url="https://example.test/home",
                    source_label="Transfermarkt",
                )
            return source_market_value_client.TeamMarketValue(
                team_name=team_name,
                value_eur_m=8.0,
                summary="Away: squad market value EUR 8.00m (source: Transfermarkt)",
                source_url="https://example.test/away",
                source_label="Transfermarkt",
            )

        with (
            patch.object(backfill_market_values, "PlaywrightCliBrowser", return_value=SimpleNamespace(close=lambda: None)),
            patch.object(backfill_market_values, "fetch_team_market_value_with_browser", side_effect=fake_fetch),
            patch.object(backfill_market_values, "_clear_failure"),
        ):
            result = backfill_market_values.backfill_market_values(
                match_id="M1",
                overwrite_partial=True,
            )

        self.assertEqual(result["updated"], 1)
        row = collection_repository.get_match_analysis("M1")
        self.assertIn("Home: squad market value EUR 10.00m", row["market_value_summary"])
        self.assertIn("Away: squad market value EUR 8.00m", row["market_value_summary"])
        self.assertNotIn("market value collection note", row["market_value_summary"])
        self.assertNotIn("market_value_summary: status=missing", row["collection_quality_summary"])
        self.assertIn("market_value_summary: status=success", row["collection_quality_summary"])
        self.assertIn("dim2_dynamics.injury_or_lineup_notes", row["collection_quality_summary"])

    def test_market_value_audit_classifies_historical_anomalies(self):
        for match_id in ("M1", "M2", "M3", "M4"):
            self.insert_match(match_id=match_id)
        base = {
            "collected_at": "2026-04-29 10:00:00",
            **valid_required_analysis_fields(),
            "media_source_links": "",
            "collected_sources": "",
            "remarks": "",
        }
        collection_repository.save_analysis(
            {
                **base,
                "match_id": "M1",
                "market_value_summary": "Home: squad market value EUR 10.00m (source: Transfermarkt)",
                "collection_quality_summary": (
                    "dim1_strength.market_value_summary: status=missing; "
                    "stage=anysearch; source=search; quality=0.00"
                ),
            }
        )
        collection_repository.save_analysis(
            {
                **base,
                "match_id": "M2",
                "market_value_summary": "market value collection note: anysearch market value failed",
                "collection_quality_summary": (
                    "dim1_strength.market_value_summary: status=missing; "
                    "stage=anysearch; source=search; quality=0.00"
                ),
            }
        )
        collection_repository.save_analysis(
            {
                **base,
                "match_id": "M3",
                "market_value_summary": "",
                "collection_quality_summary": "",
            }
        )
        collection_repository.save_analysis(
            {
                **base,
                "match_id": "M4",
                "market_value_summary": (
                    "Home: squad market value EUR 10.00m (source: Transfermarkt)\n"
                    "Away: squad market value EUR 8.00m (source: Transfermarkt)\n"
                    "market value gap: home-away EUR +2.00m; ratio 1.25x"
                ),
                "collection_quality_summary": "",
            }
        )

        audit = backfill_market_values.audit_market_values()
        classes_by_match = {row["match_id"]: row["failure_class"] for row in audit}

        self.assertEqual(classes_by_match["M1"], "partial_one_side")
        self.assertEqual(classes_by_match["M2"], "both_failed")
        self.assertEqual(classes_by_match["M3"], "legacy_not_attempted")
        self.assertNotIn("M4", classes_by_match)

    def test_backfill_market_values_keeps_missing_when_sources_unavailable(self):
        self.insert_match()
        collection_repository.save_analysis(
            {
                "match_id": "M1",
                "collected_at": "2026-04-29 10:00:00",
                **valid_required_analysis_fields(),
                "market_value_summary": "market value collection note: anysearch market value failed",
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": (
                    "dim1_strength.market_value_summary: status=missing; "
                    "stage=anysearch; source=search; quality=0.00"
                ),
                "remarks": "",
            }
        )

        def missing_playwright(_browser, team_name):
            return source_market_value_client.TeamMarketValue(
                team_name=team_name,
                error=f"playwright market value failed: {team_name}",
            )

        def missing_anysearch(team_name, _league):
            return source_market_value_client.TeamMarketValue(
                team_name=team_name,
                error=f"anysearch market value failed: {team_name}",
            )

        with (
            patch.object(backfill_market_values, "PlaywrightCliBrowser", return_value=SimpleNamespace(close=lambda: None)),
            patch.object(backfill_market_values, "fetch_team_market_value_with_browser", side_effect=missing_playwright),
            patch.object(backfill_market_values, "fetch_team_market_value_via_anysearch", side_effect=missing_anysearch),
            patch.object(backfill_market_values, "_clear_failure"),
        ):
            result = backfill_market_values.backfill_market_values(
                match_id="M1",
                classes=("both_failed",),
            )

        self.assertEqual(result["failed"], 1)
        row = collection_repository.get_match_analysis("M1")
        self.assertNotIn("squad market value EUR", row["market_value_summary"])
        self.assertIn("market_value_summary: status=missing", row["collection_quality_summary"])
        self.assertIn("MarketValue backfill failed", row["remarks"])

    def test_backfill_market_values_reuses_local_baseline_before_search(self):
        self.insert_match(match_id="OLD1")
        self.insert_match(match_id="M1")
        collection_repository.upsert_matches([
            {
                "match_id": "OLD1",
                "issue": "20260429",
                "league": "Test League",
                "match_no": "1",
                "match_time": "2026-04-29 20:00:00",
                "home_team": "狼队",
                "away_team": "West Ham",
                "source_match_url": "https://trade.500.com/sfc/",
                "shuju_url": "https://odds.500.com/fenxi/shuju-OLD1.shtml",
                "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-OLD1.shtml",
                "touzhu_url": "https://odds.500.com/fenxi/touzhu-OLD1.shtml",
                "list_odds_win": "2.10",
                "list_odds_draw": "3.20",
                "list_odds_loss": "3.80",
                "list_heat_win": "40",
                "list_heat_draw": "30",
                "list_heat_loss": "30",
                "sync_time": "2026-04-29 10:00:00",
            },
            {
                "match_id": "M1",
                "issue": "20260429",
                "league": "Test League",
                "match_no": "2",
                "match_time": "2026-04-29 20:00:00",
                "home_team": "曼联",
                "away_team": "狼队",
                "source_match_url": "https://trade.500.com/sfc/",
                "shuju_url": "https://odds.500.com/fenxi/shuju-M1.shtml",
                "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-M1.shtml",
                "touzhu_url": "https://odds.500.com/fenxi/touzhu-M1.shtml",
                "list_odds_win": "2.10",
                "list_odds_draw": "3.20",
                "list_odds_loss": "3.80",
                "list_heat_win": "40",
                "list_heat_draw": "30",
                "list_heat_loss": "30",
                "sync_time": "2026-04-29 10:00:00",
            },
        ])
        collection_repository.save_analysis(
            {
                "match_id": "OLD1",
                "collected_at": "2026-04-29 10:00:00",
                **valid_required_analysis_fields(),
                "market_value_summary": (
                    "狼队: squad market value EUR 283.35m (source: Transfermarkt)\n"
                    "West Ham: squad market value EUR 362.35m (source: Transfermarkt)\n"
                    "market value gap: home-away EUR -79.00m; ratio 0.78x"
                ),
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": "",
                "remarks": "",
            }
        )
        collection_repository.save_analysis(
            {
                "match_id": "M1",
                "collected_at": "2026-04-29 10:00:00",
                **valid_required_analysis_fields(),
                "market_value_summary": "",
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": (
                    "dim1_strength.market_value_summary: status=missing; "
                    "stage=primary; source=existing; quality=0.00"
                ),
                "remarks": "",
            }
        )

        def anysearch_value(team_name, _league):
            value = 752.1 if team_name == "曼联" else 27.0
            return source_market_value_client.TeamMarketValue(
                team_name=team_name,
                value_eur_m=value,
                summary=f"{team_name}: squad market value EUR {value:.2f}m (source: AnySearch)",
                source_label="AnySearch",
                source_url="anysearch",
            )

        with (
            patch.object(backfill_market_values, "fetch_team_market_value_via_anysearch", side_effect=anysearch_value),
            patch.object(backfill_market_values, "_clear_failure"),
        ):
            result = backfill_market_values.backfill_market_values(
                match_id="M1",
                classes=("legacy_not_attempted",),
                use_browser=False,
            )

        self.assertEqual(result["updated"], 1)
        row = collection_repository.get_match_analysis("M1")
        self.assertIn("曼联: squad market value EUR 752.10m", row["market_value_summary"])
        self.assertIn("狼队: squad market value EUR 283.35m (source: LocalBaseline)", row["market_value_summary"])
        self.assertNotIn("狼队: squad market value EUR 27.00m", row["market_value_summary"])

    def test_market_value_local_baseline_ignores_high_outlier(self):
        self.assertEqual(
            backfill_market_values._stable_local_baseline_value([27.95, 28.30, 1270.0]),
            28.30,
        )
        self.assertEqual(
            backfill_market_values._stable_local_baseline_value([38.23, 139.05]),
            38.23,
        )
    def test_backfill_market_values_overwrites_summary_below_local_baseline(self):
        for match_id in ("OLD1", "OLD2", "M1"):
            self.insert_match(match_id=match_id)
        collection_repository.upsert_matches([
            {
                "match_id": "OLD1",
                "issue": "20260429",
                "league": "Test League",
                "match_no": "1",
                "match_time": "2026-04-29 20:00:00",
                "home_team": "拜仁",
                "away_team": "Home",
                "source_match_url": "https://trade.500.com/sfc/",
                "shuju_url": "https://odds.500.com/fenxi/shuju-OLD1.shtml",
                "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-OLD1.shtml",
                "touzhu_url": "https://odds.500.com/fenxi/touzhu-OLD1.shtml",
                "list_odds_win": "2.10",
                "list_odds_draw": "3.20",
                "list_odds_loss": "3.80",
                "list_heat_win": "40",
                "list_heat_draw": "30",
                "list_heat_loss": "30",
                "sync_time": "2026-04-29 10:00:00",
            },
            {
                "match_id": "OLD2",
                "issue": "20260429",
                "league": "Test League",
                "match_no": "2",
                "match_time": "2026-04-29 20:00:00",
                "home_team": "Home2",
                "away_team": "拜仁",
                "source_match_url": "https://trade.500.com/sfc/",
                "shuju_url": "https://odds.500.com/fenxi/shuju-OLD2.shtml",
                "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-OLD2.shtml",
                "touzhu_url": "https://odds.500.com/fenxi/touzhu-OLD2.shtml",
                "list_odds_win": "2.10",
                "list_odds_draw": "3.20",
                "list_odds_loss": "3.80",
                "list_heat_win": "40",
                "list_heat_draw": "30",
                "list_heat_loss": "30",
                "sync_time": "2026-04-29 10:00:00",
            },
            {
                "match_id": "M1",
                "issue": "20260429",
                "league": "Test League",
                "match_no": "3",
                "match_time": "2026-04-29 20:00:00",
                "home_team": "拜仁",
                "away_team": "Away",
                "source_match_url": "https://trade.500.com/sfc/",
                "shuju_url": "https://odds.500.com/fenxi/shuju-M1.shtml",
                "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-M1.shtml",
                "touzhu_url": "https://odds.500.com/fenxi/touzhu-M1.shtml",
                "list_odds_win": "2.10",
                "list_odds_draw": "3.20",
                "list_odds_loss": "3.80",
                "list_heat_win": "40",
                "list_heat_draw": "30",
                "list_heat_loss": "30",
                "sync_time": "2026-04-29 10:00:00",
            },
        ])
        base = {
            "collected_at": "2026-04-29 10:00:00",
            **valid_required_analysis_fields(),
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": "",
            "remarks": "",
        }
        collection_repository.save_analysis(
            {
                **base,
                "match_id": "OLD1",
                "market_value_summary": (
                    "拜仁: squad market value EUR 957.65m (source: Transfermarkt)\n"
                    "Home: squad market value EUR 80.00m (source: Transfermarkt)\n"
                    "market value gap: home-away EUR +877.65m; ratio 11.97x"
                ),
            }
        )
        collection_repository.save_analysis(
            {
                **base,
                "match_id": "OLD2",
                "market_value_summary": (
                    "Home2: squad market value EUR 82.00m (source: Transfermarkt)\n"
                    "拜仁: squad market value EUR 957.65m (source: Transfermarkt)\n"
                    "market value gap: home-away EUR -875.65m; ratio 0.09x"
                ),
            }
        )
        collection_repository.save_analysis(
            {
                **base,
                "match_id": "M1",
                "market_value_summary": (
                    "拜仁: squad market value EUR 16.53m (source: Transfermarkt)\n"
                    "Away: squad market value EUR 90.00m (source: Transfermarkt)\n"
                    "market value gap: home-away EUR -73.47m; ratio 0.18x"
                ),
            }
        )

        audit = backfill_market_values.audit_market_values(match_id="M1")
        self.assertEqual(audit[0]["failure_class"], "below_local_baseline")

        def anysearch_value(team_name, _league):
            value = 90.0 if team_name == "Away" else 16.53
            return source_market_value_client.TeamMarketValue(
                team_name=team_name,
                value_eur_m=value,
                summary=f"{team_name}: squad market value EUR {value:.2f}m (source: AnySearch)",
                source_label="AnySearch",
                source_url="anysearch",
            )

        with (
            patch.object(backfill_market_values, "fetch_team_market_value_via_anysearch", side_effect=anysearch_value),
            patch.object(backfill_market_values, "_clear_failure"),
        ):
            result = backfill_market_values.backfill_market_values(
                match_id="M1",
                classes=("below_local_baseline",),
                use_browser=False,
            )

        self.assertEqual(result["updated"], 1)
        row = collection_repository.get_match_analysis("M1")
        self.assertIn("拜仁: squad market value EUR 957.65m (source: LocalBaseline)", row["market_value_summary"])
        self.assertNotIn("拜仁: squad market value EUR 16.53m", row["market_value_summary"])
    def test_national_team_market_value_rejects_suspicious_low_value(self):
        self.assertIn("France", source_market_value_client._name_candidates("法国"))
        self.assertIn(
            "below sanity floor",
            source_market_value_client._market_value_quality_error("法国", 26.0),
        )
        self.assertEqual(source_market_value_client._market_value_quality_error("法国", 900.0), "")
        self.assertIn(
            "above sanity ceiling",
            source_market_value_client._market_value_quality_error("约旦", 15737.0),
        )
        self.assertEqual(source_market_value_client._market_value_quality_error("布鲁日", 26.0), "")
        self.assertEqual(source_market_value_client._market_value_quality_error("埃门", 5.30), "")
    def test_backfill_market_values_can_skip_browser_probe(self):
        self.insert_match()
        collection_repository.save_analysis(
            {
                "match_id": "M1",
                "collected_at": "2026-04-29 10:00:00",
                **valid_required_analysis_fields(),
                "market_value_summary": "",
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": (
                    "dim1_strength.market_value_summary: status=missing; "
                    "stage=primary; source=existing; quality=0.00"
                ),
                "remarks": "",
            }
        )

        def anysearch_value(team_name, _league):
            value = 10.0 if team_name == "Home" else 8.0
            return source_market_value_client.TeamMarketValue(
                team_name=team_name,
                value_eur_m=value,
                summary=f"{team_name}: squad market value EUR {value:.2f}m (source: AnySearch)",
                source_url=f"https://example.test/{team_name.lower()}",
                source_label="AnySearch",
            )

        with (
            patch.object(backfill_market_values, "fetch_team_market_value_with_browser") as mock_browser_fetch,
            patch.object(backfill_market_values, "fetch_team_market_value_via_anysearch", side_effect=anysearch_value),
            patch.object(backfill_market_values, "_clear_failure"),
        ):
            result = backfill_market_values.backfill_market_values(
                match_id="M1",
                classes=("legacy_not_attempted",),
                use_browser=False,
            )

        mock_browser_fetch.assert_not_called()
        self.assertEqual(result["updated"], 1)
        row = collection_repository.get_match_analysis("M1")
        self.assertIn("Home: squad market value EUR 10.00m", row["market_value_summary"])
        self.assertNotIn("market_value_summary: status=missing", row["collection_quality_summary"])

    def test_backfill_market_values_clears_stale_partial_summary_when_sources_unavailable(self):
        self.insert_match()
        collection_repository.save_analysis(
            {
                "match_id": "M1",
                "collected_at": "2026-04-29 10:00:00",
                **valid_required_analysis_fields(),
                "market_value_summary": (
                    "Home: squad market value EUR 1322.80m (source: AnySearch partial Transfermarkt); "
                    "snippet: Manchester City\n"
                    "market value collection note: away missing"
                ),
                "media_source_links": "",
                "collected_sources": "",
                "collection_quality_summary": (
                    "dim1_strength.market_value_summary: status=missing; "
                    "stage=anysearch; source=search; quality=0.00"
                ),
                "remarks": "",
            }
        )

        missing = source_market_value_client.TeamMarketValue(team_name="Home", error="source unavailable")

        with (
            patch.object(backfill_market_values, "PlaywrightCliBrowser", return_value=SimpleNamespace(close=lambda: None)),
            patch.object(backfill_market_values, "fetch_team_market_value_with_browser", return_value=missing),
            patch.object(backfill_market_values, "fetch_team_market_value_via_anysearch", return_value=missing),
            patch.object(backfill_market_values, "_clear_failure"),
        ):
            result = backfill_market_values.backfill_market_values(
                match_id="M1",
                overwrite_partial=True,
            )

        self.assertEqual(result["failed"], 1)
        row = collection_repository.get_match_analysis("M1")
        self.assertEqual(row["market_value_summary"], "")
        self.assertIn("market_value_summary: status=missing", row["collection_quality_summary"])

    def test_unified_strategy_can_skip_external_fallbacks_for_batch_replay(self):
        analysis = {
            "recent_form_home": "",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": "",
            "remarks": "",
        }
        with (
            patch.dict(
                "os.environ",
                {"FOOTBALL_SKIP_EXTERNAL_SUPPLEMENT": "1"},
            ),
            patch.object(collection_strategy, "_apply_market_value") as mock_market,
            patch.object(collection_strategy, "_apply_playwright_supplement") as mock_supplement,
            patch.object(collection_strategy, "_playwright_search_field") as mock_playwright,
            patch.object(collection_strategy, "_anysearch_field") as mock_anysearch,
        ):
            collection_strategy.apply_unified_collection_strategy(
                {
                    "home_team": "Home FC",
                    "away_team": "Away FC",
                    "league": "Test League",
                    "match_time": "",
                },
                analysis,
                required_fields=["recent_form_home"],
            )

        mock_market.assert_not_called()
        mock_supplement.assert_not_called()
        mock_playwright.assert_not_called()
        mock_anysearch.assert_not_called()
        self.assertIn("status=missing", analysis["collection_quality_summary"])

    def test_quality_backfill_rewrites_field_rows_without_duplicates(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "https://odds.500.com/fenxi/shuju-M1.shtml",
            "collected_sources": "500数据分析页",
            "collection_quality_summary": "\n".join(
                [
                    "strategy: stale",
                    "dim1_strength.recent_form_home: status=missing; stage=old; source=old; quality=0.00",
                ]
            ),
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        analysis["market_value_summary"] = "market ok"
        collection_repository.save_analysis(analysis)

        stats = backfill_collection_quality.backfill_issue("20260429", force=True)
        row = collection_repository.get_match_analysis("M1")
        summary = str(row["collection_quality_summary"])

        self.assertEqual(stats["updated"], 1)
        self.assertIn("strategy: primary -> playwright-cli -> anysearch", summary)
        self.assertNotIn("stage=old", summary)
        self.assertEqual(summary.count("dim1_strength.recent_form_home:"), 1)

    def test_lineup_supplement_records_flashscore_failure_before_transfermarkt_fallback(self) -> None:
        class FakeBrowser:
            def close(self):
                pass

        transfermarkt_result = source_lineup_client.LineupSupplementResult(
            notes="Transfermarkt notes",
            source_links=["https://www.transfermarkt.test/home"],
            source_labels=["Transfermarkt"],
            remarks=["伤停/阵容替补源命中：Transfermarkt（搜索引擎 bing）"],
            structured_data={"home_missing": [{"player": "A", "reason": "伤病", "status": "out"}]},
            injury_found=True,
        )

        with (
            patch.object(source_lineup_client, "extract_team_ids", return_value=[]),
            patch.object(source_lineup_client, "PlaywrightCliBrowser", return_value=FakeBrowser()),
            patch.object(source_lineup_client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(
                source_lineup_client,
                "discover_flashscore_match_url",
                side_effect=RuntimeError("flashscore timeout"),
            ),
            patch.object(
                source_lineup_client,
                "supplement_injury_or_lineup_notes_from_transfermarkt",
                return_value=transfermarkt_result,
            ),
        ):
            result = source_lineup_client.supplement_injury_or_lineup_notes(
                {
                    "match_time": "2026-04-29 20:00:00",
                    "home_team": "Home",
                    "away_team": "Away",
                },
                "<html></html>",
            )

        self.assertEqual(result.source_labels, ["Transfermarkt"])
        self.assertTrue(
            any("Flashscore lineup source failed: flashscore timeout" in item for item in result.remarks)
        )
        self.assertTrue(any("Transfermarkt" in item for item in result.remarks))

    def test_transfermarkt_lineup_fallback_parses_injuries_and_suspensions(self) -> None:
        structured = source_lineup_client.build_transfermarkt_structured_data(
            "Player\nReece James\nHamstring injury\nRomeo Lavia\nMuscle injury",
            "Player\nKai Havertz\nYellow card suspension",
            "https://www.transfermarkt.com/home/sperrenundverletzungen/verein/1",
            "https://www.transfermarkt.com/away/sperrenundverletzungen/verein/2",
        )
        notes = source_lineup_client.build_notes(structured, ["Transfermarkt"])

        self.assertEqual(structured["provider"], "Transfermarkt")
        self.assertEqual(structured["home_absent_count"], 2)
        self.assertEqual(structured["away_absent_count"], 1)
        self.assertIn("Transfermarkt 伤停/停赛兜底源", notes)
        self.assertIn("Reece James", notes)
        self.assertIn("Kai Havertz", notes)

    def test_lineup_supplement_uses_rotowire_after_transfermarkt_miss(self) -> None:
        self.assertEqual(
            source_lineup_client.score_transfermarkt_candidate(
                "https://www.transfermarkt.co.uk/fc-chelsea/sperrenundverletzungen/verein/631",
                "Chelsea FC injuries and suspensions",
                "Fremantle City",
            ),
            0,
        )

        class FakeBrowser:
            def close(self):
                pass

        transfermarkt_miss = source_lineup_client.LineupSupplementResult(
            notes=source_lineup_client.build_failure_notes(),
            remarks=["伤停/阵容替补源 Transfermarkt 未命中：home=Home; away=Away"],
        )
        rotowire_hit = source_lineup_client.LineupSupplementResult(
            notes="rotowire notes",
            source_links=["https://rotowire.test/match"],
            source_labels=["RotoWire"],
            remarks=["伤停/阵容替补源命中：RotoWire（搜索引擎 bing）"],
            structured_data={"raw_summary": "team news"},
            lineup_found=True,
            injury_found=True,
        )

        with (
            patch.object(source_lineup_client, "extract_team_ids", return_value=[]),
            patch.object(source_lineup_client, "PlaywrightCliBrowser", return_value=FakeBrowser()),
            patch.object(source_lineup_client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(source_lineup_client, "discover_flashscore_match_url", return_value=("", "bing")),
            patch.object(
                source_lineup_client,
                "supplement_injury_or_lineup_notes_from_transfermarkt",
                return_value=transfermarkt_miss,
            ),
            patch.object(
                source_lineup_client,
                "supplement_injury_or_lineup_notes_from_rotowire",
                return_value=rotowire_hit,
            ),
        ):
            result = source_lineup_client.supplement_injury_or_lineup_notes(
                {
                    "match_time": "2026-04-29 20:00:00",
                    "home_team": "Home",
                    "away_team": "Away",
                },
                "<html></html>",
            )

        self.assertEqual(result.source_labels, ["RotoWire"])
        self.assertTrue(result.injury_found)
        self.assertTrue(any("Transfermarkt 未命中" in item for item in result.remarks))
        self.assertTrue(any("RotoWire" in item for item in result.remarks))

    def test_lineup_supplement_falls_back_when_flashscore_has_no_concrete_items(self) -> None:
        class FakeBrowser:
            def close(self):
                pass

        transfermarkt_hit = source_lineup_client.LineupSupplementResult(
            notes="Transfermarkt notes",
            source_links=["https://www.transfermarkt.test/home"],
            source_labels=["Transfermarkt"],
            remarks=["伤停/阵容替补源命中：Transfermarkt（搜索引擎 bing）"],
            structured_data={"home_missing": [{"player": "A", "reason": "伤病", "status": "out"}]},
            injury_found=True,
        )

        with (
            patch.object(source_lineup_client, "extract_team_ids", return_value=[]),
            patch.object(source_lineup_client, "PlaywrightCliBrowser", return_value=FakeBrowser()),
            patch.object(source_lineup_client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(source_lineup_client, "discover_flashscore_match_url", return_value=("https://flashscore.test/match", "bing")),
            patch.object(
                source_lineup_client,
                "fetch_flashscore_structured_data",
                return_value=({"home_lineup": [], "away_lineup": [], "home_missing": [], "away_missing": []}, "https://flashscore.test/lineups"),
            ),
            patch.object(
                source_lineup_client,
                "supplement_injury_or_lineup_notes_from_transfermarkt",
                return_value=transfermarkt_hit,
            ),
            patch.object(
                source_lineup_client,
                "supplement_injury_or_lineup_notes_from_rotowire",
                return_value=source_lineup_client.LineupSupplementResult(
                    notes=source_lineup_client.build_failure_notes(),
                    remarks=["伤停/阵容替补源 RotoWire 未命中：查询=Home vs Away"],
                ),
            ),
        ):
            result = source_lineup_client.supplement_injury_or_lineup_notes(
                {
                    "match_time": "2026-04-29 20:00:00",
                    "home_team": "Home",
                    "away_team": "Away",
                },
                "<html></html>",
            )

        self.assertEqual(result.source_labels, ["Transfermarkt"])
        self.assertTrue(any("no concrete lineup/injury" in item for item in result.remarks))

    def test_rotowire_ad_text_does_not_count_as_lineup_signal(self) -> None:
        self.assertEqual(
            source_lineup_client.score_rotowire_candidate(
                "https://www.rotowire.com/soccer/lineups.php",
                "Premier League Predicted & Confirmed Lineups Arsenal Coventry City",
                "Fremantle City",
                "Bayswater City",
            ),
            0,
        )

        structured = source_lineup_client.build_rotowire_structured_data(
            "Click to Copy Code PLAY NOW promotion win draw loss odds team status final",
            "https://www.rotowire.com/soccer/match/test",
            "AFC Bournemouth vs Manchester City",
        )

        self.assertEqual(structured["raw_summary"], "")
        self.assertFalse(structured["home_lineup"])
        self.assertFalse(structured["home_missing"])

    def test_stats_treat_placeholder_in_any_required_field_as_failed(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "",
            "collected_sources": "",
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        analysis["recent_form_home"] = collection_repository.ANALYSIS_PLACEHOLDER_PATTERNS[0]
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(row["collection_status"], "failed")
        self.assertEqual(stats["success_analyses"], 0)
        self.assertEqual(stats["failed_analyses"], 1)

    def test_missing_injury_or_lineup_does_not_fail_collection(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "",
            "collected_sources": "",
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        analysis["injury_or_lineup_notes"] = ""
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(row["collection_status"], "success")
        self.assertEqual(collection_service.get_missing_required_dimensions(row), [])
        self.assertEqual(stats["success_analyses"], 1)
        self.assertEqual(stats["failed_analyses"], 0)

    def test_injury_placeholder_does_not_fail_collection(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "",
            "collected_sources": "",
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        analysis["injury_or_lineup_notes"] = collection_repository.ANALYSIS_PLACEHOLDER_PATTERNS[-1]
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(row["collection_status"], "success")
        self.assertEqual(collection_service.get_missing_required_dimensions(row), [])
        self.assertEqual(stats["success_analyses"], 1)
        self.assertEqual(stats["failed_analyses"], 0)

    def test_one_side_without_public_injury_hit_does_not_fail_collection(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "https://example.com/lineups",
            "collected_sources": "Flashscore",
            "remarks": "采集失败：缺少采集维度：维度二：近期动态/伤停/阵容",
        }
        analysis.update(valid_required_analysis_fields())
        analysis["injury_or_lineup_notes"] = "\n".join(
            [
                "预计首发",
                "主队：A / B / C / D / E / F / G / H / I / J / K",
                "客队：L / M / N / O / P / Q / R / S / T / U / V",
                "关键伤停：主队未在公开来源中命中明确伤停；客队Player X(膝部伤)",
                "来源：Flashscore",
            ]
        )
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(row["collection_status"], "success")
        self.assertEqual(collection_service.get_missing_required_dimensions(row), [])
        self.assertEqual(collection_service.get_collection_failure_reason(row), "")
        self.assertEqual(stats["success_analyses"], 1)
        self.assertEqual(stats["failed_analyses"], 0)

    def test_stale_summary_review_failure_does_not_override_completed_dimensions(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-12-23 02:35:05",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": "\n".join(
                [
                    "dim1_strength.market_value_summary: status=missing; "
                    "stage=anysearch; source=search; quality=0.00",
                    "summary_review.status=completed; missing_fields=none; "
                    "reason=必需字段均有有效内容",
                ]
            ),
            "remarks": (
                "采集失败：摘要模型复核未通过："
                "仍缺少采集维度：维度三：市场数据/让球亚盘变化"
            ),
        }
        analysis.update(valid_required_analysis_fields())
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        list_row = collection_repository.list_matches_by_issue("20260429")[0]
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(collection_service.get_missing_required_dimensions(row), [])
        self.assertEqual(collection_service.get_collection_failure_reason(row), "")
        self.assertFalse(repair_failed_collections.is_failed_analysis(row))
        self.assertEqual(
            collection_service.get_collection_warning_reason(row),
            "补充项未命中：维度一：基础实力/球队球员身价",
        )
        self.assertEqual(row["collection_status"], "success")
        self.assertEqual(list_row["collection_status"], "success")
        self.assertEqual(stats["success_analyses"], 1)
        self.assertEqual(stats["failed_analyses"], 0)

    def test_stale_summary_review_failure_reports_current_missing_dimension(self) -> None:
        row = valid_required_analysis_fields()
        row.update(
            {
                "collected_at": "2026-12-23 02:35:05",
                "home_away_form": "",
                "head_to_head_summary": "双方暂无交战历史",
                "collection_quality_summary": (
                    "summary_review.status=completed; "
                    "missing_fields=home_away_form; reason=主客场表现为空"
                ),
                "remarks": (
                    "采集失败：摘要模型复核未通过："
                    "仍缺少采集维度：维度一：基础实力/主客场表现"
                ),
            }
        )

        self.assertEqual(
            collection_service.get_collection_failure_reason(row),
            "缺少采集维度：维度一：基础实力/主客场表现",
        )
        self.assertEqual(collection_service.get_collection_warning_reason(row), "")
        self.assertTrue(repair_failed_collections.is_failed_analysis(row))

    def test_head_to_head_history_exempts_missing_home_away_form(self) -> None:
        self.insert_match()
        for history in (
            "近3次交锋 1胜1平1负，进4球失4球",
            "交锋记录：2026-04-20 Home 2-1 Away",
            "2026-04-20 Home 2-1 Away",
        ):
            for home_away_form in ("", "主场_客场 比赛前瞻", "外部公开来源补采未命中"):
                with self.subTest(history=history, home_away_form=home_away_form):
                    analysis = valid_required_analysis_fields()
                    analysis.update({
                        "match_id": "M1",
                        "collected_at": "2026-04-29 10:00:00",
                        "media_source_links": "",
                        "collected_sources": "",
                        "home_away_form": home_away_form,
                        "head_to_head_summary": history,
                        "collection_quality_summary": (
                            "dim1_strength.home_away_form: status=missing; stage=anysearch\n"
                            "summary_review.status=completed; missing_fields=home_away_form"
                        ),
                        "remarks": "采集失败：缺少采集维度：维度一：基础实力/主客场表现",
                    })
                    collection_repository.save_analysis(analysis)
                    row = collection_repository.get_match_analysis("M1")

                    self.assertEqual(collection_service.get_missing_required_dimensions(row), [])
                    self.assertEqual(collection_service.get_collection_failure_reason(row), "")
                    self.assertFalse(repair_failed_collections.is_failed_analysis(row))
                    self.assertEqual(row["collection_status"], "success")
                    self.assertEqual(collection_repository.list_matches_by_issue("20260429")[0]["collection_status"], "success")
                    for issue in ("20260429", None):
                        stats = collection_repository.get_collection_stats(issue)
                        self.assertEqual(stats["success_analyses"], 1)
                        self.assertEqual(stats["failed_analyses"], 0)

        match = dict(collection_repository.get_match("M1"))
        match["match_time"] = "04-29 20:00"
        collection_repository.upsert_matches([match])
        collection_repository.update_match_kickoff_at("M1", "2026-04-29 20:00:00")
        analysis["home_away_form"] = ""
        analysis["head_to_head_summary"] = "2026-04-20 Home 2-1 Away"
        collection_repository.save_analysis(analysis)
        row = collection_repository.get_match_analysis("M1")

        self.assertEqual(collection_service.get_missing_required_dimensions(row), [])
        self.assertEqual(row["collection_status"], "success")
        self.assertEqual(collection_repository.list_matches_by_issue("20260429")[0]["collection_status"], "success")
        for issue in ("20260429", None):
            stats = collection_repository.get_collection_stats(issue)
            self.assertEqual(stats["success_analyses"], 1)
            self.assertEqual(stats["failed_analyses"], 0)

    def test_missing_home_away_form_requires_real_prematch_head_to_head_history(self) -> None:
        self.insert_match()
        for history in (
            "", "双方暂无交战历史", "交锋页面加载失败",
            "近0次交锋 0胜0平0负，进0球失0球",
            "交锋记录：2026-04-29 Home 2-1 Away",
            "交锋记录：2026-04-30 Home 2-1 Away",
            "交锋页面加载失败，最后更新 2026-04-20 20:00",
        ):
            with self.subTest(history=history):
                analysis = valid_required_analysis_fields()
                analysis.update({
                    "match_id": "M1",
                    "collected_at": "2026-04-29 10:00:00",
                    "media_source_links": "",
                    "collected_sources": "",
                    "collection_quality_summary": "",
                    "home_away_form": "",
                    "head_to_head_summary": history,
                    "remarks": "",
                })
                collection_repository.save_analysis(analysis)
                row = collection_repository.get_match_analysis("M1")

                self.assertEqual(collection_service.get_missing_required_dimensions(row), ["维度一：基础实力/主客场表现"])
                self.assertIn("主客场表现", collection_service.get_collection_failure_reason(row))
                self.assertEqual(row["collection_status"], "failed")

    def test_head_to_head_history_does_not_exempt_other_missing_dimensions(self) -> None:
        self.insert_match()
        analysis = valid_required_analysis_fields()
        analysis.update({
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": "",
            "home_away_form": "",
            "european_odds_movement_summary": "",
            "remarks": "",
        })
        collection_repository.save_analysis(analysis)
        row = collection_repository.get_match_analysis("M1")

        self.assertEqual(collection_service.get_missing_required_dimensions(row), ["维度三：市场数据/欧赔变化"])
        self.assertEqual(collection_service.get_collection_failure_reason(row), "缺少采集维度：维度三：市场数据/欧赔变化")
        self.assertEqual(row["collection_status"], "failed")

    def test_summary_review_exempts_only_home_away_form_with_head_to_head_history(self) -> None:
        analysis = valid_required_analysis_fields()
        analysis["home_away_form"] = ""
        with patch.dict("os.environ", {
            "OPENAI_BASE_URL": "https://example.test/v1",
            "OPENAI_API_KEY": "test-key",
            "OPENAI_MODEL_RESEARCH": "test-model",
        }), patch("collection_service.request_openai_compatible_chat", return_value={
            "content": json.dumps({"missing_fields": ["home_away_form", "european_odds_movement_summary"], "reason": "缺少主客场及欧赔"}),
        }):
            for history, expected in (
                (analysis["head_to_head_summary"], ["european_odds_movement_summary"]),
                ("双方暂无交战历史", ["home_away_form", "european_odds_movement_summary"]),
            ):
                with self.subTest(history=history):
                    analysis["head_to_head_summary"] = history
                    review = collection_service.review_collected_match_data({"match_time": "2026-04-29 20:00:00"}, analysis)

                    self.assertEqual(review["status"], "completed")
                    self.assertEqual(review["missing_fields"], expected)

    def test_missing_head_to_head_does_not_fail_collection(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-12-23 03:10:00",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": (
                "dim2_dynamics.head_to_head_summary: status=missing; "
                "stage=anysearch; source=search; quality=0.00\n"
                "summary_review.status=completed; missing_fields=none; reason=复核通过"
            ),
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        analysis["head_to_head_summary"] = ""
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        list_row = collection_repository.list_matches_by_issue("20260429")[0]
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(collection_service.get_missing_required_dimensions(row), [])
        self.assertEqual(collection_service.get_collection_failure_reason(row), "")
        self.assertEqual(
            collection_service.get_collection_warning_reason(row),
            "补充项未命中：维度二：近期动态/交锋记录",
        )
        self.assertEqual(row["collection_status"], "success")
        self.assertEqual(list_row["collection_status"], "success")
        self.assertEqual(stats["success_analyses"], 1)
        self.assertEqual(stats["failed_analyses"], 0)

    def test_quality_summary_missing_rows_keep_collection_incomplete(self) -> None:
        row = {
            "collected_at": "2026-04-29 10:00:00",
            "elo_home": "ok",
            "elo_away": "ok",
            "market_value_summary": "market value collection note: AnySearch value not parsed",
            "recent_form_home": "ok",
            "recent_form_away": "ok",
            "home_away_form": "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            "head_to_head_summary": "近3次交锋 1胜1平1负，进4球失4球",
            "injury_or_lineup_notes": "ok",
            "motivation_or_schedule_notes": "ok",
            "european_odds_movement_summary": "ok",
            "asian_handicap_summary": VALID_ASIAN_HANDICAP_SUMMARY,
            "betting_ratio_summary": "",
            "betting_heat_summary": "user_daily_quota_exhausted: quota_limit: 0",
            "collection_quality_summary": "\n".join(
                [
                    "strategy: primary -> playwright-cli -> anysearch",
                    "dim1_strength.market_value_summary: status=missing; stage=anysearch; source=search; quality=0.00",
                ]
            ),
        }

        missing = collection_service.get_missing_required_dimensions(row)

        self.assertNotIn("维度一：基础实力/球队球员身价", missing)
        self.assertNotIn("维度三：市场数据/投注比", missing)
        self.assertNotIn("维度三：市场数据/投注热度摘要", missing)

    def test_head_to_head_is_optional_and_valid_results_are_accepted(self) -> None:
        row = valid_required_analysis_fields()
        row["head_to_head_summary"] = "交锋页面加载失败"

        missing = collection_service.get_missing_required_dimensions(row)
        self.assertNotIn("维度二：近期动态/交锋记录", missing)

        row["head_to_head_summary"] = "近3次交锋 1胜1平1负，进4球失4球"
        self.assertNotIn(
            "维度二：近期动态/交锋记录",
            collection_service.get_missing_required_dimensions(row),
        )
        row["head_to_head_summary"] = "双方暂无交战历史"
        self.assertNotIn(
            "维度二：近期动态/交锋记录",
            collection_service.get_missing_required_dimensions(row),
        )
        row["head_to_head_summary"] = ""
        self.assertNotIn(
            "维度二：近期动态/交锋记录",
            collection_service.get_missing_required_dimensions(row),
        )

    def test_stats_treat_unparseable_algorithm_market_data_as_failed(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": "",
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        analysis["asian_handicap_summary"] = "亚盘主让平半"
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        list_row = collection_repository.list_matches_by_issue("20260429")[0]
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(row["collection_status"], "failed")
        self.assertEqual(list_row["collection_status"], "failed")
        self.assertIn("让球亚盘变化", collection_service.get_collection_failure_reason(list_row))
        self.assertIn("维度三：市场数据/让球亚盘变化", collection_service.get_missing_required_dimensions(row))
        self.assertIn("让球亚盘变化", collection_service.get_collection_failure_reason(row))
        self.assertEqual(stats["success_analyses"], 0)
        self.assertEqual(stats["failed_analyses"], 1)

    def test_stats_treat_quality_summary_required_missing_as_failed(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "",
            "collected_sources": "",
            "collection_quality_summary": (
                "dim3_market.asian_handicap_summary: status=missing; "
                "stage=anysearch; source=search; quality=0.00"
            ),
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        collection_repository.save_analysis(analysis)

        row = collection_repository.get_match_analysis("M1")
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(row["collection_status"], "failed")
        self.assertIn("维度三：市场数据/让球亚盘变化", collection_service.get_missing_required_dimensions(row))
        self.assertEqual(stats["success_analyses"], 0)
        self.assertEqual(stats["failed_analyses"], 1)

    def test_playwright_cli_resolution_falls_back_when_env_path_is_stale(self) -> None:
        with (
            patch.dict(
                "os.environ",
                {
                    "PLAYWRIGHT_CLI_BIN": "C:/missing/runtime/playwright-cli.cmd",
                },
            ),
            patch.object(
                playwright_cli_client.shutil,
                "which",
                side_effect=lambda name: (
                    "C:/npm/playwright-cli.cmd"
                    if name == "playwright-cli.cmd"
                    else None
                ),
            ),
        ):
            self.assertEqual(
                playwright_cli_client._resolve_cli_bin(),
                "C:/npm/playwright-cli.cmd",
            )

    def test_build_heat_summary_uses_betting_ratio_data(self) -> None:
        match = {
            "list_heat_win": "",
            "list_heat_draw": "",
            "list_heat_loss": "",
        }
        html = """
        <html><body>
        <section>数据提点 本场比赛必发交易规模 超千万，成交量倾向于 主胜。</section>
        <section>必发交易 18,114,482 总交易[港币]</section>
        </body></html>
        """

        summary = collection_service.build_heat_summary(match, html)

        self.assertEqual(summary, "")

    def test_build_sections_hides_betting_heat_summary(self) -> None:
        sections = collection_service.build_sections(
            {
                "european_odds_movement_summary": "欧赔",
                "asian_handicap_summary": VALID_ASIAN_HANDICAP_SUMMARY,
                "betting_ratio_summary": "投注比 胜33.20% 平29.34% 负37.47%",
                "betting_heat_summary": "投注比 胜33.20% 平29.34% 负37.47%",
            }
        )

        fields = [
            item["field"]
            for section in sections
            for item in section["items"]
        ]
        self.assertIn("betting_ratio_summary", fields)
        self.assertNotIn("betting_heat_summary", fields)

    def test_build_sections_shows_one_structured_market_row_per_handicap_type(self) -> None:
        summary = json.dumps(
            {
                "source": "500",
                "bookmaker_id": "3",
                "bookmaker": "Bet365",
                "initial_line": 3.25,
                "initial_over_odds": 0.93,
                "initial_under_odds": 0.93,
                "current_line": 3.5,
                "current_over_odds": 0.91,
                "current_under_odds": 0.80,
                "source_url": "https://odds.500.com/fenxi/daxiao-123.shtml",
                "captured_at": "2026-12-20 20:00:00",
                "kickoff_at": "2026-12-20 21:00:00",
                "quotes": [
                    {
                        "bookmaker": "Bet365",
                        "initial_line": 3.25,
                        "initial_over_odds": 0.93,
                        "initial_under_odds": 0.93,
                        "current_line": 3.5,
                        "current_over_odds": 0.91,
                        "current_under_odds": 0.80,
                    },
                    {
                        "bookmaker": "立博",
                        "initial_line": 3.0,
                        "initial_over_odds": 0.90,
                        "initial_under_odds": 0.98,
                        "current_line": 3.25,
                        "current_over_odds": 0.88,
                        "current_under_odds": 1.00,
                    },
                ],
            },
            ensure_ascii=False,
        )

        market = next(
            section for section in collection_service.build_sections(
                {
                    "european_odds_movement_summary": "欧赔",
                    "asian_handicap_summary": (
                        "500亚盘单公司 初盘 0.91/主队让两球半/0.83 -> 即时 "
                        "0.85/主队让两球半/0.83；盘口公司=立博；有效公司=7；"
                        "提交公司=Bet365、立博；公司明细=Bet365 初盘 "
                        "0.90/主队让两球半/0.92 -> 即时 0.88/主队让两球半/0.94；"
                        "立博 初盘 0.91/主队让两球半/0.83 -> 即时 "
                        "0.85/主队让两球半/0.83；快照时间=2026-12-20 20:00:00；"
                        "来源=500.com/yazhi"
                    ),
                    "betting_ratio_summary": "投注比",
                    "over_under_summary": summary,
                }
            )
            if section["title"] == "维度三：市场数据"
        )
        items = {item["label"]: item["value"] for item in market["items"]}

        self.assertIn("让球盘口变化", items)
        self.assertIn("大小球盘口变化", items)
        self.assertEqual(
            sum(item["field"] == "over_under_summary" for item in market["items"]),
            1,
        )
        self.assertIn("Bet365：初盘 3.25 球", items["大小球盘口变化"])
        self.assertIn("大球水位 0.93", items["大小球盘口变化"])
        self.assertIn("→ 即时 3.5 球", items["大小球盘口变化"])
        self.assertIn("立博：初盘 主队让两球半", items["让球盘口变化"])
        self.assertIn("→ 即时 主队让两球半", items["让球盘口变化"])
        for metadata in ("快照时间", "500.com", "来源=", "有效公司"):
            self.assertNotIn(metadata, items["让球盘口变化"])
            self.assertNotIn(metadata, items["大小球盘口变化"])
        self.assertNotIn(
            "来源=",
            collection_service.format_asian_handicap_quote_summary(
                "无效亚盘文本；快照时间=2026-12-20 20:00:00；来源=500.com/yazhi"
            ),
        )
        self.assertEqual(
            collection_service.format_over_under_quote_summary(
                '{"broken": true, "source_url": "https://example.test", "captured_at": "now"}'
            ),
            "大小球盘口报价暂不可解析",
        )

    def test_build_betting_ratio_summary_uses_500_list_ratio_first(self) -> None:
        match = {
            "list_heat_win": "40",
            "list_heat_draw": "30",
            "list_heat_loss": "30",
        }

        summary = collection_service.build_betting_ratio_summary(match, "")

        self.assertEqual(summary, "投注比 胜40% 平30% 负30%")

    def test_build_betting_ratio_summary_parses_500_probability_table(self) -> None:
        match = {
            "list_heat_win": "",
            "list_heat_draw": "",
            "list_heat_loss": "",
        }
        html = """
        <table>
          <tr><td>费雷曼特尔市</td><td>3.49</td><td>25.9%</td><td>-</td></tr>
          <tr><td>平局</td><td>3.81</td><td>23.8%</td><td>-</td></tr>
          <tr><td>湾水市</td><td>1.80</td><td>50.3%</td><td>-</td></tr>
        </table>
        """

        summary = collection_service.build_betting_ratio_summary(match, html)

        self.assertEqual(summary, "投注比 胜25.9% 平23.8% 负50.3%")

    def test_build_betting_ratio_summary_rejects_noisy_probability_table(self) -> None:
        match = {
            "list_heat_win": "",
            "list_heat_draw": "",
            "list_heat_loss": "",
        }
        html = """
        <table>
          <tr><td>Public Betting Splits</td><td>3.49</td><td>25.9%</td></tr>
          <tr><td>Handle</td><td>3.81</td><td>23.8%</td></tr>
          <tr><td>Moneyline</td><td>1.80</td><td>40.3%</td></tr>
        </table>
        """

        summary = collection_service.build_betting_ratio_summary(match, html)

        self.assertEqual(summary, "")

    def test_build_betting_ratio_summary_falls_back_to_betfair_trade_ratio(self) -> None:
        match = {
            "list_heat_win": "",
            "list_heat_draw": "",
            "list_heat_loss": "",
        }
        html = """
        <table>
          <tr><td>主队</td><td>1.33</td><td>69.2%</td><td>-</td><td>76.0%</td><td>1.36</td><td>120,108</td><td>-5,359</td><td>-</td><td>9</td><td>-4</td></tr>
          <tr><td>平局</td><td>4.50</td><td>20.5%</td><td>-</td><td>9.0%</td><td>5.4</td><td>14,285</td><td>80,849</td><td>-</td><td>-57</td><td>51</td></tr>
          <tr><td>客队</td><td>9.00</td><td>10.3%</td><td>-</td><td>14.9%</td><td>12.0</td><td>23,595</td><td>-125,152</td><td>-</td><td>44</td><td>-80</td></tr>
        </table>
        """

        summary = collection_service.build_betting_ratio_summary(match, html)

        self.assertIn("必发交易比 胜76.0% 平9.0% 负14.9%", summary)
        self.assertIn("成交量 120108/14285/23595", summary)
        self.assertIn("成交价 1.36/5.4/12.0", summary)

    def test_collect_all_retries_transient_failure_once(self) -> None:
        self.insert_match()
        success = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:02:00",
            "collection_status": "success",
            "remarks": "",
        }
        success.update(valid_required_analysis_fields())

        with (
            patch(
                "collection_service.collect_match",
                side_effect=[RuntimeError("网络暂时失败"), success],
            ) as mock_collect,
        ):
            result = collection_service.collect_all_matches("20260429", return_details=True)

        self.assertEqual(mock_collect.call_count, 2)
        self.assertTrue(mock_collect.call_args_list[0].kwargs["fast_mode"])
        self.assertNotIn("fast_mode", mock_collect.call_args_list[1].kwargs)
        self.assertEqual(result["collected_count"], 1)
        self.assertEqual(result["failed_count"], 0)
        self.assertEqual(result["results"][0]["auto_retry_count"], 1)

    def test_collect_all_targets_fast_mode_optional_dimension_gaps(self) -> None:
        self.insert_match()
        fast_success = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "collection_status": "success",
            "remarks": "",
            "market_value_summary": "",
        }
        fast_success.update(valid_required_analysis_fields())

        def fake_strategy(_match, analysis, **kwargs):
            self.assertEqual(kwargs["missing_fields"], ["market_value_summary"])
            analysis["market_value_summary"] = "Home €10.0m | Away €8.0m"

        with patch(
            "collection_service.collect_match",
            return_value=fast_success,
        ) as mock_collect, patch(
            "collection_service.apply_unified_collection_strategy",
            side_effect=fake_strategy,
        ) as mock_strategy, patch(
            "collection_service.save_analysis"
        ) as mock_save_analysis, patch(
            "collection_service.build_feature_snapshot",
            return_value={"match_id": "M1"},
        ) as mock_snapshot, patch(
            "collection_service.save_feature_snapshot"
        ) as mock_save_snapshot, patch(
            "collection_service.review_collected_match_data",
            return_value={"status": "completed", "missing_fields": [], "reason": "完整"},
        ):
            result = collection_service.collect_all_matches("20260429", return_details=True)

        self.assertEqual(mock_collect.call_count, 1)
        self.assertTrue(mock_collect.call_args_list[0].kwargs["fast_mode"])
        mock_strategy.assert_called_once()
        mock_save_analysis.assert_called_once()
        mock_snapshot.assert_called_once()
        mock_save_snapshot.assert_called_once_with({"match_id": "M1"})
        self.assertEqual(result["failed_count"], 0)
        self.assertEqual(result["results"][0]["auto_retry_count"], 0)
        self.assertEqual(
            result["results"][0]["market_value_summary"],
            "Home €10.0m | Away €8.0m",
        )
        self.assertIn("快速采集已补齐缺失维度", result["results"][0]["status_message"])

    def test_collect_all_does_not_repeat_targeted_dimension_repair(self) -> None:
        self.insert_match()
        failure = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "collection_status": "failed",
            "remarks": "采集失败：缺少采集维度：维度二：近期动态/伤停/阵容",
        }
        failure.update({field: "" for field in collection_repository.REQUIRED_ANALYSIS_FIELDS})

        with (
            patch("collection_service.collect_match", return_value=failure) as mock_collect,
            patch("collection_service.apply_unified_collection_strategy"),
            patch(
                "collection_service.review_collected_match_data",
                return_value={"status": "completed", "missing_fields": [], "reason": "仍有缺项"},
            ),
            patch("collection_service.save_analysis"),
            patch("collection_service.build_feature_snapshot", return_value=None),
            patch("collection_service.save_feature_snapshot"),
        ):
            result = collection_service.collect_all_matches("20260429", return_details=True)

        self.assertEqual(mock_collect.call_count, 1)
        self.assertTrue(mock_collect.call_args_list[0].kwargs["fast_mode"])
        self.assertEqual(result["failed_count"], 1)
        self.assertEqual(result["failed_matches"][0]["auto_retry_count"], 0)
        self.assertIn("仍缺少采集维度", result["results"][0]["status_message"])

    def test_generic_failure_remark_after_previous_success_stays_failed(self) -> None:
        self.insert_match()
        analysis = {
            "match_id": "M1",
            "collected_at": "2026-04-29 10:00:00",
            "media_source_links": "https://example.com/lineups",
            "collected_sources": "Flashscore",
            "remarks": "",
        }
        analysis.update(valid_required_analysis_fields())
        collection_repository.save_analysis(analysis)
        collection_repository.save_failed_analysis(
            "M1",
            "采集失败：网络异常",
            "2026-04-29 10:05:00",
        )

        row = collection_repository.get_match_analysis("M1")
        stats = collection_repository.get_collection_stats("20260429")

        self.assertEqual(row["collection_status"], "failed")
        self.assertEqual(collection_service.get_collection_failure_reason(row), "采集失败：网络异常")
        self.assertEqual(stats["success_analyses"], 0)
        self.assertEqual(stats["failed_analyses"], 1)

    def test_collect_match_fetch_failure_does_not_save_partial_analysis(self) -> None:
        self.insert_match()

        with (
            patch("collection_service.fetch_html_batch", side_effect=RuntimeError("网络异常")),
            patch("collection_service.save_analysis") as mock_save_analysis,
            patch("collection_service.save_feature_snapshot") as mock_save_snapshot,
        ):
            with self.assertRaisesRegex(RuntimeError, "网络异常"):
                collection_service.collect_match("M1")

        mock_save_analysis.assert_not_called()
        mock_save_snapshot.assert_not_called()
        row = collection_repository.get_match_analysis("M1")
        self.assertEqual(row["collection_status"], "failed")
        self.assertTrue(row["collected_at"])
        self.assertEqual(row["remarks"], "采集失败：网络异常")

    def test_collect_match_marks_missing_required_dimension_and_stats_failed(self) -> None:
        self.insert_match()
        lineup_result = SimpleNamespace(
            notes="\n".join(
                [
                    "预计首发",
                    "主队：A / B",
                    "客队：C / D",
                    "关键伤停：主队无；客队无",
                    "来源：Flashscore",
                ]
            ),
            source_links=["https://example.com/lineups"],
            source_labels=["Flashscore"],
            remarks=["伤停/阵容外部补采命中：Flashscore"],
            structured_data={"home_lineup": ["A"], "away_lineup": ["C"]},
        )

        with (
            patch("collection_service.fetch_html_batch", return_value={
                "shuju": "<html></html>",
                "ouzhi": "<html></html>",
                "touzhu": "<html></html>",
                "yazhi": "<html></html>",
            }),
            patch("collection_service.extract_recent_forms", return_value=("主队近况", "")),
            patch("collection_service.extract_h2h", return_value="双方近 3 次交锋主队 2 胜 1 平"),
            patch("collection_service.extract_strength_snapshots", return_value={
                "elo_home": "Test League 第3/16 20分",
                "elo_away": "Test League 第8/16 14分",
                "source_url": "https://liansai.500.com/zuqiu-1/jifen-1/",
                "source_label": "联赛积分",
                "note": "",
            }),
            patch("collection_service.extract_home_away_form", return_value="主场 10场 6胜2平2负，进18球失8球 | 客场 10场 3胜3平4负，进12球失15球"),
            patch("collection_service.build_odds_summary", return_value="初赔 2.10/3.20/3.80 -> 即时 2.05/3.25/3.90"),
            patch("collection_service.build_betting_ratio_summary", return_value="投注比 胜40% 平30% 负30%"),
            patch("collection_service.supplement_injury_or_lineup_notes", return_value=lineup_result),
            patch("collection_service.apply_unified_collection_strategy", return_value=None),
            patch("collection_service._supplement_missing_dimensions"),
            patch("collection_service.build_feature_snapshot", return_value=None),
        ):
            result = collection_service.collect_match("M1")

        self.assertEqual(result["status_level"], "warning")
        self.assertIn("维度一：基础实力/客队近期状态", result["missing_required_dimensions"])
        row = collection_repository.get_match_analysis("M1")
        self.assertEqual(row["collection_status"], "unreviewed")
        self.assertTrue(str(row["remarks"]).startswith("摘要模型未复核：摘要模型复核未完成："))
        stats = collection_repository.get_collection_stats("20260429")
        self.assertEqual(stats["success_analyses"], 0)
        self.assertEqual(stats["failed_analyses"], 0)
        self.assertEqual(stats["unreviewed_analyses"], 1)

    def test_collect_match_fast_mode_skips_slow_external_supplements(self) -> None:
        self.insert_match()

        with (
            patch("collection_service.fetch_html_batch", return_value={
                "shuju": "<html></html>",
                "ouzhi": "<html></html>",
                "touzhu": "<html></html>",
                "yazhi": "<html></html>",
            }),
            patch("collection_service.extract_recent_forms", return_value=("主队近况", "")),
            patch("collection_service.extract_h2h", return_value="双方近 3 次交锋主队 2 胜 1 平"),
            patch("collection_service.extract_lineup_notes", return_value="预计首发已从 500 页面提取"),
            patch("collection_service.extract_strength_snapshots", return_value={
                "elo_home": "Test League 第3/16 20分",
                "elo_away": "Test League 第8/16 14分",
                "source_url": "https://liansai.500.com/zuqiu-1/jifen-1/",
                "source_label": "联赛积分",
                "note": "",
            }),
            patch("collection_service.extract_home_away_form", return_value="主场 10场 6胜2平2负，进18球失8球 | 客场 10场 3胜3平4负，进12球失15球"),
            patch("collection_service.build_odds_summary", return_value="初赔 2.10/3.20/3.80 -> 即时 2.05/3.25/3.90"),
            patch("collection_service.build_asian_handicap_summary", return_value=VALID_ASIAN_HANDICAP_SUMMARY),
            patch("collection_service.build_betting_ratio_summary", return_value="投注比 胜40% 平30% 负30%"),
            patch("collection_service.supplement_injury_or_lineup_notes") as mock_lineup,
            patch("collection_service.apply_unified_collection_strategy", return_value=None) as mock_strategy,
            patch("collection_service._supplement_missing_dimensions") as mock_missing_supplement,
            patch("collection_service.build_feature_snapshot", return_value=None),
        ):
            result = collection_service.collect_match("M1", fast_mode=True)

        mock_lineup.assert_not_called()
        mock_missing_supplement.assert_not_called()
        self.assertFalse(mock_strategy.call_args.kwargs["allow_fallback"])
        self.assertEqual(result["collection_status"], "unreviewed")
        self.assertIn("快速采集仍缺少维度", result["status_message"])
        self.assertIn("摘要模型未复核", result["status_message"])

    def test_collect_match_retries_default_ouzhi_when_saved_ctype_page_has_no_odds(self) -> None:
        collection_repository.upsert_matches(
            [
                {
                    "match_id": "M2",
                    "issue": "20260429",
                    "league": "Test League",
                    "match_no": "2",
                    "match_time": "2026-04-29 20:00:00",
                    "home_team": "Home",
                    "away_team": "Away",
                    "source_match_url": "https://trade.500.com/sfc/",
                    "shuju_url": "https://odds.500.com/fenxi/shuju-M2.shtml",
                    "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-M2.shtml?ctype=2",
                    "touzhu_url": "https://odds.500.com/fenxi/touzhu-M2.shtml",
                    "yazhi_url": "https://odds.500.com/fenxi/yazhi-M2.shtml",
                    "list_odds_win": "",
                    "list_odds_draw": "",
                    "list_odds_loss": "",
                    "list_heat_win": "40",
                    "list_heat_draw": "30",
                    "list_heat_loss": "30",
                    "sync_time": "2026-04-29 10:00:00",
                }
            ]
        )
        empty_ctype_ouzhi = "<table id='datatb'></table>"
        default_ouzhi = "平均欧赔 2.10 3.20 3.80 2.05 3.25 3.90"

        with (
            patch("collection_service.fetch_html_batch", return_value={
                "shuju": "<html></html>",
                "ouzhi": empty_ctype_ouzhi,
                "touzhu": "<html></html>",
                "yazhi": "<html></html>",
            }),
            patch("collection_service.fetch_html", return_value=default_ouzhi) as mock_fetch_html,
            patch("collection_service.extract_recent_forms", return_value=("主队近况", "客队近况")),
            patch("collection_service.extract_h2h", return_value="双方近 3 次交锋主队 2 胜 1 平"),
            patch("collection_service.extract_strength_snapshots", return_value={
                "elo_home": "Test League 第3/16 20分",
                "elo_away": "Test League 第8/16 14分",
                "source_url": "https://liansai.500.com/zuqiu-1/jifen-1/",
                "source_label": "联赛积分",
                "note": "",
            }),
            patch("collection_service.extract_home_away_form", return_value="主场 10场 6胜2平2负，进18球失8球 | 客场 10场 3胜3平4负，进12球失15球"),
            patch("collection_service.build_asian_handicap_summary", return_value=VALID_ASIAN_HANDICAP_SUMMARY),
            patch("collection_service.build_betting_ratio_summary", return_value="投注比 胜40% 平30% 负30%"),
            patch("collection_service.build_feature_snapshot", return_value=None),
        ):
            result = collection_service.collect_match("M2", fast_mode=True)

        mock_fetch_html.assert_called_once_with("https://odds.500.com/fenxi/ouzhi-M2.shtml")
        self.assertEqual(
            result["european_odds_movement_summary"],
            "初赔 2.10/3.20/3.80 -> 即时 2.05/3.25/3.90；变化 -0.05/+0.05/+0.10",
        )
        self.assertIn("https://odds.500.com/fenxi/ouzhi-M2.shtml", result["media_source_links"])

    def test_build_odds_summary_uses_company_row_medians_when_average_missing(self) -> None:
        match_row = {
            "list_odds_win": "2.90",
            "list_odds_draw": "3.20",
            "list_odds_loss": "2.40",
        }
        ouzhi_html = """
        <table id="datatb">
            <tr class="tr1">
                <td>1</td><td>Alpha</td>
                <td>2.80 3.05 2.25 3.35 3.15 1.95</td>
            </tr>
            <tr class="tr2">
                <td>2</td><td>Beta</td>
                <td>3.20 3.20 2.20 3.30 3.10 2.20</td>
            </tr>
            <tr><td>3.35</td><td>3.15</td><td>1.95</td></tr>
        </table>
        """

        summary = collection_service.build_odds_summary(match_row, ouzhi_html)

        self.assertEqual(
            summary,
            "初赔 3.00/3.12/2.23 -> 即时 3.33/3.12/2.08；变化 +0.33/+0.00/-0.15",
        )

    def test_predict_match_rejects_incomplete_collection(self) -> None:
        match_row = {
            "match_id": "M1",
            "issue": "20260429",
            "home_team": "Home",
            "away_team": "Away",
            "collected_at": "2026-04-29 10:00:00",
            "collection_status": "failed",
            "remarks": "采集失败：缺少采集维度：维度三：市场数据/投注热度摘要",
        }
        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=match_row),
        ):
            with self.assertRaisesRegex(RuntimeError, "缺少采集维度"):
                prediction_engine.predict_match("M1")

    def test_predict_match_accepts_complete_collection_with_stale_review_failure(self) -> None:
        match_row = {
            "match_id": "M1",
            "issue": "20260429",
            "home_team": "Home",
            "away_team": "Away",
            "collected_at": "2026-12-23 02:35:05",
            "collection_status": "success",
            "media_source_links": "",
            "collected_sources": "",
            "remarks": (
                "采集失败：摘要模型复核未通过："
                "仍缺少采集维度：维度三：市场数据/让球亚盘变化"
            ),
        }
        match_row.update(valid_required_analysis_fields())

        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=match_row),
            patch(
                "prediction_engine._predict_match_with_review_model",
                return_value={"match_id": "M1", "status_level": "success"},
            ) as predict,
        ):
            result = prediction_engine.predict_match("M1")

        self.assertEqual(result["match_id"], "M1")
        predict.assert_called_once()

    def test_predict_match_accepts_missing_optional_head_to_head(self) -> None:
        match_row = {
            "match_id": "M1",
            "issue": "20260429",
            "home_team": "Home",
            "away_team": "Away",
            "collected_at": "2026-12-23 03:10:00",
            "collection_status": "success",
            "media_source_links": "",
            "collected_sources": "",
            "remarks": "",
        }
        match_row.update(valid_required_analysis_fields())
        match_row["head_to_head_summary"] = ""

        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=match_row),
            patch(
                "prediction_engine._predict_match_with_review_model",
                return_value={"match_id": "M1", "status_level": "success"},
            ) as predict,
        ):
            result = prediction_engine.predict_match("M1")

        self.assertEqual(result["match_id"], "M1")
        predict.assert_called_once()

    def test_predict_match_rejects_unparseable_algorithm_market_data(self) -> None:
        match_row = {
            "match_id": "M1",
            "issue": "20260429",
            "home_team": "Home",
            "away_team": "Away",
            "collected_at": "2026-04-29 10:00:00",
            "collection_status": "success",
            "remarks": "",
        }
        match_row.update(valid_required_analysis_fields())
        match_row["asian_handicap_summary"] = "亚盘主让平半"
        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.expire_pending_manual_reviews"),
            patch("prediction_engine.get_match_analysis", return_value=match_row),
        ):
            with self.assertRaisesRegex(RuntimeError, "让球亚盘变化"):
                prediction_engine.predict_match("M1")

    def test_predict_issue_continues_after_skips_and_prediction_failures(self) -> None:
        rows = [
            {
                "match_id": "M1",
                "issue": "20260429",
                "home_team": "主队1",
                "away_team": "客队1",
                "collected_at": "2026-04-29 10:00:00",
                "collection_status": "success",
            },
            {
                "match_id": "M2",
                "issue": "20260429",
                "home_team": "主队2",
                "away_team": "客队2",
                "collected_at": "2026-04-29 10:01:00",
                "collection_status": "success",
            },
            {
                "match_id": "M3",
                "issue": "20260429",
                "home_team": "主队3",
                "away_team": "客队3",
                "collected_at": "",
                "collection_status": "uncollected",
            },
            {
                "match_id": "M4",
                "issue": "20260429",
                "home_team": "主队4",
                "away_team": "客队4",
                "collected_at": "2026-04-29 10:03:00",
                "collection_status": "failed",
                "remarks": "采集失败：缺少采集维度：维度一：基础实力/主队 Elo/实力代理",
            },
            {
                **valid_required_analysis_fields(),
                "match_id": "M5",
                "issue": "20260429",
                "home_team": "主队5",
                "away_team": "客队5",
                "collected_at": "2026-04-29 10:04:00",
                "collection_status": "unreviewed",
                "collection_quality_summary": (
                    "summary_review.status=failed; missing_fields=none; reason=摘要接口不可用"
                ),
                "remarks": "摘要模型未复核：摘要模型复核未完成：接口暂时不可用",
            },
        ]

        def _fake_predict_match(match_id: str, ensure_collected: bool = False, progress_callback=None, **kwargs):
            if match_id == "M2":
                raise RuntimeError("模型计算失败")
            return {
                "match_id": match_id,
                "review_failed": False,
                "expert_review_failed": False,
                "manual_review_required": False,
                "status_level": "success",
                "status_message": "ok",
                "task_message": "ok",
            }

        with (
            patch("prediction_engine.init_db"),
            patch("prediction_engine.list_matches_by_issue", return_value=rows),
            patch("prediction_engine.predict_match", side_effect=_fake_predict_match),
        ):
            result = prediction_engine.predict_issue("20260429")

        self.assertEqual(result["predicted_count"], 2)
        self.assertEqual(result["skipped_count"], 2)
        self.assertEqual(result["prediction_failed_count"], 1)
        self.assertEqual(result["status_level"], "warning")
        self.assertIn("异常场次", result["task_message"])
        self.assertIn("缺少采集维度", result["skipped_matches"][1]["reason"])
        self.assertIn("M5", [item["match_id"] for item in result["results"]])


class CollectionQualityWebTests(unittest.TestCase):
    def test_collection_row_keeps_summary_review_as_a_separate_status(self) -> None:
        row = web_app_module._decorate_collection_row(
            {
                "match_id": "M1",
                "collected_at": "2026-04-29 10:00:00",
                "collection_status": "unreviewed",
                "collection_quality_summary": (
                    "summary_review.status=skipped; missing_fields=none; reason=摘要模型未配置"
                ),
                "remarks": "摘要模型未复核：摘要模型未配置",
            }
        )

        self.assertEqual(row["collection_status"], "unreviewed")
        self.assertIn("摘要模型未复核", row["collection_failure_reason"])

    def test_index_lists_summary_unreviewed_matches_separately(self) -> None:
        client = web_app_module.app.test_client()
        row = {
            "match_id": "M1",
            "issue": "20260429",
            "league": "Test League",
            "match_no": "1",
            "match_time": "2026-04-29 20:00:00",
            "home_team": "Home",
            "away_team": "Away",
            "collected_at": "2026-04-29 10:00:00",
            "collection_status": "unreviewed",
            "collection_quality_summary": (
                "summary_review.status=failed; missing_fields=none; reason=摘要接口不可用"
            ),
            "remarks": "摘要模型未复核：摘要模型复核未完成：摘要接口不可用",
            "actual_result": "",
            "actual_score": "",
            "result_status": "",
            "result_source_url": "",
            "result_synced_at": "",
        }
        with (
            patch.object(web_app_module, "_ensure_db_initialized"),
            patch.object(web_app_module, "get_database_status", return_value={"read_only": False, "message": "", "level": "info"}),
            patch.object(web_app_module, "expire_pending_manual_reviews"),
            patch.object(web_app_module, "list_matches_by_issue", return_value=[row]),
            patch.object(web_app_module, "list_issues", return_value=["20260429"]),
            patch.object(web_app_module, "get_match_analysis", return_value=row),
            patch.object(web_app_module, "list_prediction_runs", return_value=[]),
            patch.object(web_app_module, "list_pending_manual_review_runs", return_value=[]),
            patch.object(web_app_module, "get_canonical_prediction_run", return_value=None),
            patch.object(web_app_module, "get_collection_stats", return_value={"total_matches": 1, "success_analyses": 0, "failed_analyses": 0, "unreviewed_analyses": 1}),
            patch.object(web_app_module, "get_feedback_summary", return_value={}),
            patch.object(web_app_module, "build_sections", return_value=[]),
        ):
            response = client.get("/?match_id=M1&issue=20260429")

        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("本期摘要模型未复核：1 场", html)
        self.assertIn("1. Home vs Away", html)
        self.assertIn("摘要接口不可用", html)
        self.assertIn("摘要未复核", html)
        self.assertLess(
            html.index('data-idle-text="结算历史"'),
            html.index("本期摘要模型未复核"),
        )

    def test_index_renders_collection_failure_badge(self) -> None:
        client = web_app_module.app.test_client()
        current_row = {
            "match_id": "M1",
            "issue": "20260429",
            "league": "Test League",
            "match_no": "1",
            "match_time": "2026-04-29 20:00:00",
            "home_team": "Home",
            "away_team": "Away",
            "collected_at": "2026-04-29 10:00:00",
            "collection_status": "failed",
            "remarks": "采集失败：缺少采集维度：维度三：市场数据/投注热度摘要",
            "actual_result": "",
            "actual_score": "",
            "result_status": "",
            "result_source_url": "",
            "result_synced_at": "",
        }
        with (
            patch.object(web_app_module, "_ensure_db_initialized"),
            patch.object(web_app_module, "get_database_status", return_value={"read_only": False, "message": "", "level": "info"}),
            patch.object(web_app_module, "expire_pending_manual_reviews"),
            patch.object(web_app_module, "list_matches_by_issue", return_value=[current_row]),
            patch.object(web_app_module, "list_issues", return_value=["20260429"]),
            patch.object(web_app_module, "get_match_analysis", return_value=current_row),
            patch.object(web_app_module, "list_prediction_runs", return_value=[]),
            patch.object(web_app_module, "list_pending_manual_review_runs", return_value=[]),
            patch.object(web_app_module, "get_canonical_prediction_run", return_value=None),
            patch.object(web_app_module, "get_collection_stats", return_value={"total_matches": 1, "success_analyses": 0, "failed_analyses": 1}),
            patch.object(web_app_module, "get_feedback_summary", return_value={"total_predictions": 0, "hit_predictions": 0, "miss_predictions": 0, "hit_rate": 0.0, "total_roi": 0.0, "avg_roi": 0.0}),
            patch.object(web_app_module, "build_sections", return_value=[]),
        ):
            response = client.get("/?match_id=M1&issue=20260429")

        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("采集异常", html)
        self.assertIn("缺少采集维度", html)
        self.assertIn("采集异常场次", html)
        self.assertIn("1. Home vs Away", html)
        self.assertIn("缺少采集维度：维度三：市场数据/投注热度摘要", html)

    def test_index_labels_optional_missing_item_as_supplement_warning(self) -> None:
        client = web_app_module.app.test_client()
        current_row = {
            "match_id": "M1",
            "issue": "20260429",
            "league": "Test League",
            "match_no": "1",
            "match_time": "2026-04-29 20:00:00",
            "home_team": "Home",
            "away_team": "Away",
            "collected_at": "2026-04-29 10:00:00",
            "collection_status": "success",
            "collection_quality_summary": (
                "dim1_strength.market_value_summary: status=missing; "
                "stage=anysearch; source=search; quality=0.00"
            ),
            "remarks": "",
            "actual_result": "",
            "actual_score": "",
            "result_status": "",
            "result_source_url": "",
            "result_synced_at": "",
        }
        with (
            patch.object(web_app_module, "_ensure_db_initialized"),
            patch.object(web_app_module, "get_database_status", return_value={"read_only": False, "message": "", "level": "info"}),
            patch.object(web_app_module, "expire_pending_manual_reviews"),
            patch.object(web_app_module, "list_matches_by_issue", return_value=[current_row]),
            patch.object(web_app_module, "list_issues", return_value=["20260429"]),
            patch.object(web_app_module, "get_match_analysis", return_value=current_row),
            patch.object(web_app_module, "list_prediction_runs", return_value=[]),
            patch.object(web_app_module, "list_pending_manual_review_runs", return_value=[]),
            patch.object(web_app_module, "get_canonical_prediction_run", return_value=None),
            patch.object(web_app_module, "get_collection_stats", return_value={"total_matches": 1, "success_analyses": 1, "failed_analyses": 0}),
            patch.object(web_app_module, "get_feedback_summary", return_value={"total_predictions": 0, "hit_predictions": 0, "miss_predictions": 0, "hit_rate": 0.0, "total_roi": 0.0, "avg_roi": 0.0}),
            patch.object(
                web_app_module,
                "summarize_backtest",
                return_value={"total_settled": 0, "message": "暂无样本"},
                create=True,
            ),
            patch.object(web_app_module, "list_backtest_rows", return_value=[], create=True),
            patch.object(
                web_app_module,
                "get_learning_overview",
                return_value={
                    "retention_issue_count": 90,
                    "settled_samples": 0,
                    "action_samples": 0,
                    "active_profile": None,
                    "latest_candidate": None,
                    "recent_profiles": [],
                },
                create=True,
            ),
            patch.object(web_app_module, "build_sections", return_value=[]),
        ):
            response = client.get("/?match_id=M1&issue=20260429")

        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('<span class="badge badge-warning">采集异常</span>', html)
        self.assertIn("补充项未命中", html)
        self.assertIn("球队球员身价", html)
        self.assertIn("采集异常场次", html)
        anomaly_tile = html.split("采集异常场次", 1)[1][:160]
        self.assertIn('<div class="summary-value">0</div>', anomaly_tile)


if __name__ == "__main__":
    unittest.main()











