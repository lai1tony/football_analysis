import unittest
from unittest.mock import Mock, patch

import collection_service as service
import playwright_cli_client as client
import source_supplement_client as supplement


class CollectionBrowserSessionTests(unittest.TestCase):
    def setUp(self):
        self.settings = client.PlaywrightCliSettings(
            cli_bin="fake-playwright", headed=False, wait_ms=0,
            timeout_ms=1000, session_name="test-single-page",
        )
        self.run = Mock(return_value="")
        for item in (
            patch.object(client.PlaywrightCliSettings, "from_env", side_effect=lambda **kwargs: client.PlaywrightCliSettings(
                **{**self.settings.__dict__, **kwargs},
            )),
            patch.object(client.PlaywrightCliBrowser, "_run", self.run),
            patch.object(client.PlaywrightCliBrowser, "_wait_for_page"),
            patch.object(client.PlaywrightCliBrowser, "_document_html", return_value="<html>Match data</html>"),
            patch.object(client.PlaywrightCliBrowser, "title", return_value="Match"),
        ):
            item.start()
            self.addCleanup(item.stop)

    def assert_one_page_closed(self):
        commands = [call.args[0] for call in self.run.call_args_list]
        self.assertEqual(commands.count("open"), 1)
        self.assertEqual(commands.count("close"), 1)
        self.assertGreaterEqual(commands.count("goto"), 1)

    def test_real_collection_scope_shares_core_and_supplement_page_on_failure(self):
        match = {"match_id": "M1", "home_team": "Home", "away_team": "Away",
                 "shuju_url": "https://odds.500.com/fenxi/shuju-M1.shtml",
                 "ouzhi_url": "https://odds.500.com/fenxi/ouzhi-M1.shtml",
                 "yazhi_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
                 "touzhu_url": "https://odds.500.com/fenxi/touzhu-M1.shtml"}

        def pages(urls, **kwargs):
            for url in urls.values():
                client.fetch_html_via_playwright_cli(url, state_file="test-state.json")
            supplement.supplement_from_flashscore("Home", "Away", missing_fields=["recent_form_home"])
            raise RuntimeError("core parse failed")

        with (
            patch.object(service, "get_match", return_value=match),
            patch.object(service, "save_failed_analysis"),
            patch.object(service, "fetch_html_batch", side_effect=pages),
            patch.object(supplement, "_resolve_team_en_name", side_effect=lambda name: name),
            patch.object(supplement, "_search_fs_match", return_value=""),
        ):
            with self.assertRaisesRegex(RuntimeError, "core parse failed"):
                service.collect_match("M1")
        self.assert_one_page_closed()

    def test_auto_retry_keeps_one_page_until_success(self):
        attempts = 0

        def collector(match_id):
            nonlocal attempts
            attempts += 1
            client.fetch_html_via_playwright_cli("https://odds.500.com/fenxi/shuju-M1.shtml")
            browser = client.reuse_playwright_browser(client.PlaywrightCliBrowser, self.settings)
            browser.goto("https://example.com/supplement")
            browser.close()
            if attempts == 1:
                raise RuntimeError("temporary failure")
            return {"match_id": match_id, "collection_status": "success"}

        with patch.object(service, "get_collection_failure_reason", side_effect=lambda row: row.get("reason", "")):
            result = service.collect_match_with_auto_retry("M1", collector=collector, max_retries=1)
        self.assertEqual(result["auto_retry_count"], 1)
        self.assert_one_page_closed()

    def test_no_browser_is_created_for_empty_collection(self):
        with patch.object(service, "get_match", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "未找到"):
                service.collect_match("M1")
        self.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
