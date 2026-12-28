from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import source_lineup_client as lineup_client
import source_supplement_client as client


def empty_flashscore_result():
    return {
        "success": False, "error": "missing", "source_url": "",
        "head_to_head_summary": "", "recent_form_home": "", "recent_form_away": "",
        "injury_or_lineup_notes": "",
    }


class SupplementLatencyTests(unittest.TestCase):
    def flashscore(self, fields, *, h2h="", recent="", lineup=False):
        browser = Mock()
        browser.eval.return_value = ""
        if lineup:
            browser.eval.side_effect = ["https://flashscore.test/match/lineups", ["Player A", "Player B"], [], []]
        with (
            patch.object(client, "PlaywrightCliBrowser", return_value=browser) as create,
            patch.object(client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(client, "_search_fs_match", return_value="https://flashscore.test/match"),
            patch.object(client, "_extract_fs_h2h", return_value=h2h) as extract_h2h,
            patch.object(client, "_extract_fs_recent_form", return_value=recent) as extract_recent,
            patch.object(client, "_fallback_injury_or_lineup_notes", return_value=lineup_client.LineupSupplementResult(notes="")),
        ):
            result = client.supplement_from_flashscore("Alpha", "Beta", "12-27 20:00", missing_fields=fields)
        return result, browser, create, extract_h2h, extract_recent

    def test_h2h_only_skips_lineup_and_recent_form(self):
        result, browser, _, h2h, recent = self.flashscore({"head_to_head_summary"}, h2h="recent meetings")
        self.assertEqual(result["head_to_head_summary"], "recent meetings")
        h2h.assert_called_once()
        recent.assert_not_called()
        browser.eval.assert_not_called()
        self.assertEqual(browser.goto.call_count, 1)

    def test_recent_home_only_extracts_requested_team(self):
        result, browser, _, h2h, recent = self.flashscore({"recent_form_home"}, recent="3 wins 2 draws")
        self.assertEqual(result["recent_form_home"], "3 wins 2 draws")
        self.assertEqual(result["recent_form_away"], "")
        recent.assert_called_once_with(browser, "Alpha")
        h2h.assert_not_called()
        browser.eval.assert_not_called()
        self.assertEqual(browser.goto.call_count, 1)

    def test_recent_both_extracts_each_requested_team(self):
        result, browser, _, h2h, recent = self.flashscore({"recent_form_home", "recent_form_away"}, recent="form")
        self.assertTrue(result["success"])
        self.assertEqual([call.args[1] for call in recent.call_args_list], ["Alpha", "Beta"])
        h2h.assert_not_called()
        browser.eval.assert_not_called()

    def test_injury_only_skips_h2h_and_recent_form(self):
        result, browser, _, h2h, recent = self.flashscore({"injury_or_lineup_notes"}, lineup=True)
        self.assertTrue(result["injury_or_lineup_notes"])
        self.assertEqual((result["home_lineup"], result["away_lineup"]), (["Player A"], ["Player B"]))
        h2h.assert_not_called()
        recent.assert_not_called()
        self.assertEqual(browser.eval.call_count, 4)

    def test_empty_target_does_not_start_browser(self):
        result, _, create, h2h, recent = self.flashscore(set())
        self.assertFalse(result["success"])
        create.assert_not_called()
        h2h.assert_not_called()
        recent.assert_not_called()

    def test_missing_recent_form_stays_missing(self):
        result, _, _, h2h, recent = self.flashscore({"recent_form_away"})
        self.assertFalse(result["success"])
        self.assertEqual(result["recent_form_away"], "")
        recent.assert_called_once()
        h2h.assert_not_called()

    def test_recent_form_uses_existing_text_extractor(self):
        browser = Mock()
        browser.body_text.return_value = "Alpha recent matches\n3胜2负\n"
        with (
            patch.object(client, "PlaywrightCliBrowser", return_value=browser),
            patch.object(client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(client, "_search_fs_match", return_value="https://flashscore.test/match"),
        ):
            result = client.supplement_from_flashscore("Alpha", "Beta", missing_fields={"recent_form_home"})
        self.assertEqual(result["recent_form_home"], "3胜2负")
        self.assertEqual(result["recent_form_away"], "")
        browser.body_text.assert_called_once()

    def test_recent_heading_does_not_turn_navigation_into_form(self):
        browser = Mock()
        browser.body_text.return_value = "Recent 5 matches Alpha\nAdvertisement\nSkip to content\n"
        with (
            patch.object(client, "PlaywrightCliBrowser", return_value=browser),
            patch.object(client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(client, "_search_fs_match", return_value="https://flashscore.test/match"),
        ):
            result = client.supplement_from_flashscore("Alpha", "Beta", missing_fields={"recent_form_home"})
        self.assertFalse(result["success"])
        self.assertEqual(result["recent_form_home"], "")

    def test_recent_form_requires_numeric_win_loss_record(self):
        browser = Mock()
        browser.body_text.return_value = "Alpha recent matches\n主队力争胜利并避免负面结果\n"
        self.assertEqual(client._extract_fs_recent_form(browser, "Alpha"), "")

    def test_existing_flashscore_data_keeps_source_after_injury_exception(self):
        fallback = lineup_client.LineupSupplementResult(
            notes="RotoWire lineup", lineup_found=True, source_labels=["RotoWire"],
            source_links=["https://rotowire.test/match"], structured_data={"home_lineup": ["Player A"]},
        )
        for field in ("head_to_head_summary", "recent_form_home"):
            with self.subTest(field=field):
                browser = Mock()
                browser.eval.side_effect = RuntimeError("lineup DOM error")
                with (
                    patch.object(client, "PlaywrightCliBrowser", return_value=browser),
                    patch.object(client.PlaywrightCliSettings, "from_env", return_value=object()),
                    patch.object(client, "_search_fs_match", return_value="https://flashscore.test/match"),
                    patch.object(client, "_extract_fs_h2h", return_value="verified meetings"),
                    patch.object(client, "_extract_fs_recent_form", return_value="3胜2负"),
                    patch.object(client, "_fallback_injury_or_lineup_notes", return_value=fallback),
                ):
                    result = client.supplement_from_flashscore("Alpha", "Beta", missing_fields={field, "injury_or_lineup_notes"})
                self.assertTrue(result["success"])
                self.assertTrue(result[field])
                self.assertEqual(result["injury_or_lineup_notes"], fallback.notes)
                self.assertEqual(result["sources"], ["Flashscore: https://flashscore.test/match", "RotoWire: https://rotowire.test/match"])

    def test_default_call_keeps_all_detail_fields(self):
        result, _, _, h2h, recent = self.flashscore(None, h2h="meetings", recent="form")
        self.assertTrue(result["success"])
        h2h.assert_called_once()
        self.assertEqual(recent.call_count, 2)

    def test_full_timestamp_passes_valid_date_to_existing_fallback(self):
        browser = Mock()
        with (
            patch.object(client, "PlaywrightCliBrowser", return_value=browser) as create,
            patch.object(client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(client, "_search_fs_match", return_value="") as search,
            patch.object(client, "_fallback_injury_or_lineup_notes", return_value=lineup_client.LineupSupplementResult(notes="")) as fallback,
        ):
            result = client.supplement_from_flashscore("Alpha", "Beta", "2026-12-27 22:00:00", missing_fields={"injury_or_lineup_notes"})
        self.assertFalse(result["success"])
        self.assertEqual(search.call_args.args[3], "2026-12-27")
        self.assertIs(fallback.call_args.args[0], browser)
        self.assertEqual(fallback.call_args.args[3], "2026-12-27")
        create.assert_called_once()
        browser.close.assert_called_once()

    def test_h2h_missing_does_not_call_injury_sources(self):
        with (
            patch.object(client, "supplement_from_flashscore", return_value=empty_flashscore_result()) as flashscore,
            patch.object(client, "supplement_from_soccerway") as soccerway,
            patch.object(client, "_fallback_injury_or_lineup_notes", create=True) as fallback,
        ):
            result = client.supplement_match_data("Alpha", "Beta", missing_fields=["head_to_head_summary"])
        flashscore.assert_called_once_with("Alpha", "Beta", "", missing_fields={"head_to_head_summary"})
        soccerway.assert_not_called()
        fallback.assert_not_called()
        self.assertEqual(result["head_to_head_summary"], "")

    def test_injury_hit_and_missing_h2h_does_not_call_soccerway(self):
        response = {**empty_flashscore_result(), "success": True, "injury_or_lineup_notes": "Player A injured"}
        with patch.object(client, "supplement_from_flashscore", return_value=response), patch.object(client, "supplement_from_soccerway") as soccerway:
            result = client.supplement_match_data("Alpha", "Beta", missing_fields=["head_to_head_summary", "injury_or_lineup_notes"])
        soccerway.assert_not_called()
        self.assertEqual(result["injury_or_lineup_notes"], "Player A injured")

    def test_injury_fallback_continues_transfermarkt_then_rotowire_without_second_flashscore(self):
        transfermarkt_miss = lineup_client.LineupSupplementResult(notes="")
        rotowire_hit = lineup_client.LineupSupplementResult(notes="RotoWire players", lineup_found=True, source_labels=["RotoWire"], source_links=["https://rotowire.test/match"])
        browser = Mock()
        with (
            patch.object(client, "supplement_from_flashscore", wraps=client.supplement_from_flashscore) as flashscore,
            patch.object(client, "_search_fs_match", return_value=""),
            patch.object(client, "PlaywrightCliBrowser", return_value=browser),
            patch.object(client.PlaywrightCliSettings, "from_env", return_value=object()),
            patch.object(lineup_client, "discover_flashscore_match_url") as second_flashscore,
            patch.object(lineup_client, "supplement_injury_or_lineup_notes_from_transfermarkt", return_value=transfermarkt_miss) as transfermarkt,
            patch.object(lineup_client, "supplement_injury_or_lineup_notes_from_rotowire", return_value=rotowire_hit) as rotowire,
            patch.object(client, "supplement_from_soccerway") as soccerway,
        ):
            result = client.supplement_match_data("Alpha", "Beta", match_time="12-27 20:00", missing_fields=["injury_or_lineup_notes"])
        flashscore.assert_called_once()
        second_flashscore.assert_not_called()
        transfermarkt.assert_called_once()
        rotowire.assert_called_once()
        soccerway.assert_not_called()
        self.assertEqual(result["injury_or_lineup_notes"], "RotoWire players")
        browser.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
