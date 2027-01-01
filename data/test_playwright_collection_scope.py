from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock, patch

import playwright_cli_client as client


def settings(state_file: str = "") -> client.PlaywrightCliSettings:
    return client.PlaywrightCliSettings("test-cli", False, 0, 1000, "test-session", 0, state_file)


def make_browser(value: client.PlaywrightCliSettings) -> client.PlaywrightCliBrowser:
    browser = client.PlaywrightCliBrowser(value)
    browser._run = Mock(return_value="")
    browser._document_html = Mock(return_value="<html><body>match data</body></html>")
    browser.title = Mock(return_value="Match")
    return browser


class PlaywrightCollectionScopeTests(unittest.TestCase):
    def test_dimensions_navigate_one_page_and_close_once(self) -> None:
        factory = Mock(side_effect=make_browser)
        with client.collection_browser_session(lambda: ""):
            browser = client.reuse_playwright_browser(factory, settings())
            browser.fetch_html("https://odds.500.com/fenxi/shuju-123.shtml")
            browser.close()
            second = client.reuse_playwright_browser(factory, settings())
            second.fetch_html("https://understat.com/league/EPL/2026")
            second.close()
            self.assertIs(browser, second)
            self.assertTrue(browser._is_open)
            self.assertNotIn(("close",), [call.args for call in browser._run.call_args_list])
        calls = [call.args for call in browser._run.call_args_list]
        factory.assert_called_once()
        self.assertEqual(sum(call[0] == "open" for call in calls), 1)
        self.assertIn(("goto", "https://understat.com/league/EPL/2026"), calls)
        self.assertEqual(calls.count(("close",)), 1)
        self.assertFalse(browser._is_open)

    def test_nested_scope_uses_outer_state_and_closes_after_error(self) -> None:
        factory = Mock(side_effect=make_browser)
        inner_state = Mock(side_effect=AssertionError("nested scope must reuse outer state"))
        with self.assertRaisesRegex(RuntimeError, "collection failed"):
            with client.collection_browser_session(lambda: "outer-state.json"):
                browser = client.reuse_playwright_browser(factory, settings("other-state.json"))
                browser._is_open = True
                with client.collection_browser_session(inner_state):
                    self.assertIs(client.reuse_playwright_browser(factory, settings()), browser)
                self.assertTrue(browser._is_open)
                raise RuntimeError("collection failed")
        self.assertEqual(factory.call_args.args[0].state_file, "outer-state.json")
        self.assertEqual(browser._run.call_args_list[0].args, ("close",))
        inner_state.assert_not_called()
        next_browser = client.reuse_playwright_browser(factory, settings("standalone-state.json"))
        self.assertIsNot(next_browser, browser)
        self.assertEqual(factory.call_args.args[0].state_file, "standalone-state.json")

    def test_empty_scope_does_not_construct_a_browser(self) -> None:
        with patch.object(client, "PlaywrightCliBrowser") as factory:
            with client.collection_browser_session(lambda: ""):
                pass
        factory.assert_not_called()

    def test_parallel_collections_use_independent_browsers(self) -> None:
        barrier = Barrier(2)

        def collect(state_file: str):
            with client.collection_browser_session(lambda: state_file):
                browser = client.reuse_playwright_browser(make_browser, settings())
                browser._is_open = True
                barrier.wait(timeout=5)
                self.assertIs(client.reuse_playwright_browser(make_browser, settings()), browser)
            return browser

        with ThreadPoolExecutor(max_workers=2) as executor:
            first, second = list(executor.map(collect, ("match-a.json", "match-b.json")))
        self.assertIsNot(first, second)
        self.assertEqual({first._settings.state_file, second._settings.state_file},
                         {"match-a.json", "match-b.json"})
        self.assertFalse(first._is_open)
        self.assertFalse(second._is_open)

    def test_scoped_fetch_preserves_first_factory_and_bypasses_global_lock(self) -> None:
        factory = Mock(side_effect=make_browser)
        with client.collection_browser_session(lambda: ""):
            browser = client.reuse_playwright_browser(factory, settings())
            with patch.object(client, "_BROWSER_LOCK", Mock()), \
                    patch.object(client.PlaywrightCliSettings, "from_env", return_value=settings()):
                html = client.fetch_html_via_playwright_cli("https://understat.com/league/EPL/2026")
            self.assertIn("match data", html)
            self.assertIs(client.reuse_playwright_browser(factory, settings()), browser)
        factory.assert_called_once()

    def test_scoped_state_is_saved_only_for_500_pages(self) -> None:
        with tempfile.TemporaryDirectory() as task_temp:
            state_file = str(Path(task_temp) / "500-state.json")
            with client.collection_browser_session(lambda: state_file):
                browser = client.reuse_playwright_browser(make_browser, settings())
                browser.fetch_html("https://understat.com/league/EPL/2026")
                self.assertNotIn(("state-save", state_file), [call.args for call in browser._run.call_args_list])
                browser.fetch_html("https://odds.500.com/fenxi/shuju-123.shtml")
                self.assertIn(("state-save", state_file), [call.args for call in browser._run.call_args_list])

    def test_standalone_fetch_keeps_non_500_state_save_and_close(self) -> None:
        with tempfile.TemporaryDirectory() as task_temp:
            state_file = str(Path(task_temp) / "standalone-state.json")
            browser = make_browser(settings(state_file))
            browser.fetch_html("https://understat.com/league/EPL/2026")
            self.assertIn(("state-save", state_file), [call.args for call in browser._run.call_args_list])
            browser.close()
            self.assertFalse(browser._is_open)

    def test_scoped_security_failure_does_not_open_a_second_browser(self) -> None:
        with client.collection_browser_session(lambda: ""), \
                patch.object(client, "fetch_html_via_opencli_connected_chrome") as recovery:
            browser = Mock()
            browser.fetch_html.side_effect = RuntimeError("500 页面安全验证未完成")
            with self.assertRaisesRegex(RuntimeError, "安全验证"):
                client._fetch_playwright_html_with_recovery(browser, "https://odds.500.com/fenxi/shuju-123.shtml")
            browser.fetch_html.side_effect = None
            browser.fetch_html.return_value = "<title>请求已被拦截</title><body>567 请求已被站点的安全策略拦截</body>"
            with self.assertRaisesRegex(RuntimeError, "安全验证|硬拦截"):
                client._fetch_playwright_html_with_recovery(browser, "https://odds.500.com/fenxi/shuju-123.shtml")
            recovery.assert_not_called()


class PlaywrightCollectionStateTests(unittest.TestCase):
    def test_scoped_security_pages_do_not_save_state(self) -> None:
        for html in ("<title>Security Verification</title>",
                     "<title>请求已被拦截</title><body>请求已被站点的安全策略拦截</body>"):
            with self.subTest(html=html), tempfile.TemporaryDirectory() as task_temp:
                state_file = str(Path(task_temp) / "500-state.json")
                with client.collection_browser_session(lambda: state_file):
                    browser = client.reuse_playwright_browser(make_browser, settings())
                    browser._document_html.return_value = html
                    with self.assertRaisesRegex(RuntimeError, "安全验证|硬拦截"):
                        browser.fetch_html("https://odds.500.com/fenxi/shuju-123.shtml")
                    self.assertNotIn(("state-save", state_file),
                                     [call.args for call in browser._run.call_args_list])

    def test_parallel_state_load_waits_for_state_save_to_finish(self) -> None:
        writing, release_write, reader_ready, reading = Event(), Event(), Event(), Event()
        with tempfile.TemporaryDirectory() as task_temp:
            state_path = Path(task_temp) / "500-state.json"
            state_path.write_text("{}", encoding="utf-8")

            def writer():
                with client.collection_browser_session(lambda: str(state_path)):
                    browser = client.reuse_playwright_browser(make_browser, settings())

                    def run(*args, **kwargs):
                        if args[0] == "state-save":
                            state_path.write_text("{", encoding="utf-8")
                            writing.set()
                            if not release_write.wait(timeout=5):
                                raise RuntimeError("state writer was not released")
                            state_path.write_text("{}", encoding="utf-8")
                        return ""

                    browser._run.side_effect = run
                    browser.fetch_html("https://odds.500.com/fenxi/shuju-123.shtml")

            def reader():
                with client.collection_browser_session(lambda: str(state_path)):
                    browser = client.reuse_playwright_browser(make_browser, settings())

                    def run(*args, **kwargs):
                        if args[0] == "state-load":
                            reading.set()
                            json.loads(state_path.read_text(encoding="utf-8"))
                        return ""

                    browser._run.side_effect = run
                    reader_ready.set()
                    browser.goto("https://understat.com/league/EPL/2026")

            with ThreadPoolExecutor(max_workers=2) as executor:
                write_future = executor.submit(writer)
                try:
                    self.assertTrue(writing.wait(timeout=5))
                    read_future = executor.submit(reader)
                    self.assertTrue(reader_ready.wait(timeout=5))
                    self.assertFalse(reading.wait(timeout=0.05))
                finally:
                    release_write.set()
                write_future.result(timeout=5)
                read_future.result(timeout=5)
                self.assertTrue(reading.is_set())


if __name__ == "__main__":
    unittest.main()
