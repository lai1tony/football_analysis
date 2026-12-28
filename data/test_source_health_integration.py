from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import feature_engine as fe
import source_supplement_client as sc
from source_lineup_client import LineupSupplementResult


def league_payload() -> dict:
    return {
        "league": "EPL", "season": "2026", "provider": "Football Charts",
        "source_url": "https://www.football-charts.com/leagues/england/premier-league/xg-table",
        "data_as_of": "2026-12-26",
        "teams": {
            "arsenal": {"title": "Arsenal", "matches": 16, "points": 36, "xg_per_game": 1.775, "xga_per_game": 1.11875},
            "chelsea": {"title": "Chelsea", "matches": 17, "points": 28, "xg_per_game": 1.6, "xga_per_game": 1.1},
        },
    }


class SourceHealthIntegrationTests(unittest.TestCase):
    def test_verified_backup_team_titles_match_existing_chinese_names(self) -> None:
        cases = (
            ("曼联", "Manchester Utd"), ("多特", "Dortmund"),
            ("门兴", "B. Monchengladbach"), ("马竞", "Atl. Madrid"),
            ("毕尔巴鄂", "Ath Bilbao"), ("贝蒂斯", "Betis"),
            ("罗马", "AS Roma"), ("罗斯托夫", "FK Rostov"),
        )
        for team, title in cases:
            with self.subTest(team=team, title=title):
                metrics = {"title": title, "xg_per_game": 1.5}
                self.assertIs(sc._lookup_team({title.lower(): metrics}, team), metrics)

    def test_empty_flashscore_lineup_tab_keeps_injury_field_missing(self) -> None:
        browser = MagicMock()
        browser.eval.side_effect = ["https://www.flashscore.com/match/test/summary/lineups/", [], [], []]
        with (
            patch.object(sc, "PlaywrightCliBrowser", return_value=browser),
            patch.object(sc, "_search_fs_match", return_value="https://www.flashscore.com/match/test/"),
            patch.object(sc, "_extract_fs_h2h", return_value="近2次交锋 1胜1平"),
            patch.object(sc, "_fallback_injury_or_lineup_notes", return_value=LineupSupplementResult(notes="")),
        ):
            result = sc.supplement_from_flashscore("Arsenal", "Chelsea", "2026-12-27 22:00:00")
        self.assertTrue(result["success"])
        self.assertEqual(result["head_to_head_summary"], "近2次交锋 1胜1平")
        self.assertEqual(result["injury_or_lineup_notes"], "")

    def test_strength_supplement_uses_verified_provider_and_chinese_team_aliases(self) -> None:
        with (
            patch.object(sc, "load_league_xg", return_value=league_payload(), create=True) as load,
            patch.object(sc, "_fetch_understat_html", return_value="<html>We will come back soon</html>", create=True),
        ):
            result = sc.supplement_xg_from_understat("阿森纳", "切尔西", "英超")
        self.assertTrue(result["success"])
        self.assertIn("xG 1.775/场", result["elo_home"])
        self.assertIn("xGA 1.1/场", result["elo_away"])
        self.assertEqual(result["source_label"], "Football Charts")
        self.assertEqual(result["source_url"], league_payload()["source_url"])
        load.assert_called_once_with("EPL", "2026")

    def test_missing_team_data_is_not_reported_as_success(self) -> None:
        payload = {**league_payload(), "teams": {}}
        with (
            patch.object(sc, "load_league_xg", return_value=payload, create=True),
            patch.object(sc, "_fetch_understat_html", return_value="<html>We will come back soon</html>", create=True),
        ):
            result = sc.supplement_xg_from_understat("Arsenal", "Chelsea", "英超")
        self.assertFalse(result["success"])
        self.assertEqual((result["elo_home"], result["elo_away"]), ("", ""))

    def test_feature_snapshot_reads_same_verified_xg_loader(self) -> None:
        with (
            patch("source_understat_client.load_league_xg", return_value=league_payload()),
            patch.object(fe, "_XG_LEAGUE_CACHE", {}),
        ):
            result = fe.extract_xg_metrics("阿森纳", "切尔西", "英超", season="2026")
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["home_xg_per_game"], 1.775)
        self.assertEqual(result["away_xga_per_game"], 1.1)
        self.assertEqual(result["provider"], "Football Charts")
        self.assertEqual(result["source_url"], league_payload()["source_url"])
        self.assertEqual(result["data_as_of"], "2026-12-26")

    def test_missing_lineup_uses_concrete_fallback_and_keeps_its_source(self) -> None:
        fallback = LineupSupplementResult(
            notes="RotoWire：主队阵容 Player A；客队伤停 Player B（缺阵）",
            source_labels=["RotoWire"], source_links=["https://www.rotowire.com/soccer/lineups.php"],
            lineup_found=True, injury_found=True,
        )
        with (
            patch.object(sc, "supplement_from_flashscore", return_value={
                "success": True, "injury_or_lineup_notes": fallback.notes,
                "sources": ["RotoWire: https://www.rotowire.com/soccer/lineups.php"],
            }) as supplement,
            patch.object(sc, "supplement_from_soccerway", return_value={"success": False, "error": "empty"}) as soccerway,
        ):
            result = sc.supplement_match_data(
                "Coventry", "Chelsea", "英超", "2026-12-27 22:00:00",
                missing_fields=["injury_or_lineup_notes"], missing_dimensions=["维度二：近期动态"],
            )
        self.assertEqual(result["injury_or_lineup_notes"], fallback.notes)
        self.assertIn("RotoWire: https://www.rotowire.com/soccer/lineups.php", result["sources"])
        supplement.assert_called_once()
        soccerway.assert_not_called()

    def test_empty_fallback_notes_do_not_become_lineup_data(self) -> None:
        with (
            patch.object(sc, "supplement_from_flashscore", return_value={"success": False, "error": "empty", "injury_or_lineup_notes": "未找到阵容"}),
            patch.object(sc, "supplement_from_soccerway", return_value={"success": False, "error": "empty"}),
        ):
            result = sc.supplement_match_data(
                "Coventry", "Chelsea", "英超", "2026-12-27 22:00:00",
                missing_fields=["injury_or_lineup_notes"], missing_dimensions=["维度二：近期动态"],
            )
        self.assertEqual(result["injury_or_lineup_notes"], "")


if __name__ == "__main__":
    unittest.main()
