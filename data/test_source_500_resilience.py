import os
import tempfile
from threading import Barrier
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import playwright_cli_client
import source_500_client


REQUEST_CHALLENGE_HTML = (
    '<script>document.cookie="__tst_status=ok#;";'
    'document.cookie="EO_Bot_Ssid=1;";</script>'
)
BROWSER_CHALLENGE_HTML = (
    "<html><head><title>Security Verification</title></head>"
    "<body>odds.500.com 正在验证连接安全性，请勾选下方复选框。"
    "Protected by Tencent Cloud EdgeOne</body></html>"
)
HARD_BLOCK_HTML = (
    "<html><head><title>请求已被拦截</title></head>"
    "<body>567 请求已被站点的安全策略拦截。请求 ID: 123456</body></html>"
)


class Source500ResilienceTests(unittest.TestCase):
    def test_fetch_html_recovers_request_verification_page_via_browser(self) -> None:
        actual_html = "<html><body>埃弗顿 vs 桑德兰 完整数据</body></html>"
        with (
            patch.object(
                source_500_client,
                "fetch_html_via_requests",
                return_value=REQUEST_CHALLENGE_HTML,
            ),
            patch.object(
                source_500_client,
                "fetch_html_via_playwright_cli",
                return_value=actual_html,
            ) as browser_fetch,
        ):
            result = source_500_client.fetch_html(
                "https://odds.500.com/fenxi/shuju-1420570.shtml",
                backend="requests",
            )

        self.assertEqual(result, actual_html)
        browser_fetch.assert_called_once()

    def test_fetch_html_batch_recovers_only_challenged_pages(self) -> None:
        urls = {
            "shuju": "https://odds.500.com/fenxi/shuju-1420570.shtml",
            "ouzhi": "https://odds.500.com/fenxi/ouzhi-1420570.shtml",
        }

        def _fake_requests(url: str) -> str:
            if "shuju-" in url:
                return REQUEST_CHALLENGE_HTML
            return f"<html><body>{url}</body></html>"

        with (
            patch.object(
                source_500_client,
                "_fetch_html_via_isolated_requests",
                side_effect=_fake_requests,
            ),
            patch.object(
                source_500_client,
                "fetch_html_via_playwright_cli",
                return_value="<html><body>browser recovered</body></html>",
            ) as browser_fetch,
        ):
            result = source_500_client.fetch_html_batch(urls, backend="requests")

        self.assertIn("browser recovered", result["shuju"])
        self.assertIn(urls["ouzhi"], result["ouzhi"])
        browser_fetch.assert_called_once()

    def test_optional_batch_page_failure_does_not_fail_required_pages(self) -> None:
        urls = {
            "shuju": "https://odds.500.com/fenxi/shuju-1420570.shtml",
            "over_under": "https://odds.500.com/fenxi/daxiao-1420570.shtml",
        }
        errors = {}

        def _fake_requests(url: str) -> str:
            if "daxiao-" in url:
                raise RuntimeError("optional source unavailable")
            return "<html><body>required data</body></html>"

        with patch.object(
            source_500_client,
            "_fetch_html_via_isolated_requests",
            side_effect=_fake_requests,
        ):
            result = source_500_client.fetch_html_batch(
                urls,
                backend="requests",
                optional_keys={"over_under"},
                optional_errors=errors,
            )

        self.assertIn("required data", result["shuju"])
        self.assertEqual(result["over_under"], "")
        self.assertEqual(errors, {"over_under": "optional source unavailable"})

    def test_optional_page_is_fetched_in_parallel_with_required_pages(self) -> None:
        urls = {
            "shuju": "https://odds.500.com/fenxi/shuju-1420570.shtml",
            "over_under": "https://odds.500.com/fenxi/daxiao-1420570.shtml",
        }
        barrier = Barrier(2)

        def _fake_requests(url: str) -> str:
            barrier.wait(timeout=2)
            return f"<html><body>{url}</body></html>"

        with patch.object(
            source_500_client,
            "_fetch_html_via_isolated_requests",
            side_effect=_fake_requests,
        ):
            result = source_500_client.fetch_html_batch(
                urls,
                backend="requests",
                max_workers=2,
                optional_keys={"over_under"},
            )

        self.assertIn(urls["shuju"], result["shuju"])
        self.assertIn(urls["over_under"], result["over_under"])

    def test_optional_challenged_page_failure_does_not_fail_batch(self) -> None:
        urls = {
            "shuju": "https://odds.500.com/fenxi/shuju-1420570.shtml",
            "over_under": "https://odds.500.com/fenxi/daxiao-1420570.shtml",
        }
        errors = {}

        def _fake_requests(url: str) -> str:
            if "daxiao-" in url:
                return REQUEST_CHALLENGE_HTML
            return "<html><body>required data</body></html>"

        with (
            patch.object(
                source_500_client,
                "_fetch_html_via_isolated_requests",
                side_effect=_fake_requests,
            ),
            patch.object(
                source_500_client,
                "_fetch_html_via_500_browser",
                side_effect=RuntimeError("browser recovery failed"),
            ),
        ):
            result = source_500_client.fetch_html_batch(
                urls,
                backend="requests",
                optional_keys={"over_under"},
                optional_errors=errors,
            )

        self.assertIn("required data", result["shuju"])
        self.assertEqual(result["over_under"], "")
        self.assertEqual(errors, {"over_under": "browser recovery failed"})

    def test_playwright_waits_for_security_verification_to_finish(self) -> None:
        actual_html = "<html><head><title>Match</title></head><body>完整数据</body></html>"
        with patch.dict(
            os.environ,
            {
                "PLAYWRIGHT_CLI_WAIT_MS": "0",
                "PLAYWRIGHT_CLI_SECURITY_TIMEOUT_MS": "100",
            },
            clear=False,
        ):
            settings = playwright_cli_client.PlaywrightCliSettings.from_env()
        browser = playwright_cli_client.PlaywrightCliBrowser(settings)

        with (
            patch.object(browser, "goto"),
            patch.object(
                browser,
                "_eval",
                side_effect=[BROWSER_CHALLENGE_HTML, actual_html],
            ),
            patch.object(browser, "title", return_value="Match"),
            patch("time.sleep"),
        ):
            result = browser.fetch_html("https://odds.500.com/fenxi/shuju-1420570.shtml")

        self.assertEqual(result, actual_html)

    def test_playwright_fails_instead_of_returning_unresolved_verification(self) -> None:
        with patch.dict(
            os.environ,
            {
                "PLAYWRIGHT_CLI_WAIT_MS": "0",
                "PLAYWRIGHT_CLI_SECURITY_TIMEOUT_MS": "0",
            },
            clear=False,
        ):
            settings = playwright_cli_client.PlaywrightCliSettings.from_env()
        browser = playwright_cli_client.PlaywrightCliBrowser(settings)

        with (
            patch.object(browser, "goto"),
            patch.object(browser, "_eval", return_value=BROWSER_CHALLENGE_HTML),
        ):
            with self.assertRaisesRegex(RuntimeError, "安全验证"):
                browser.fetch_html("https://odds.500.com/fenxi/shuju-1420570.shtml")

    def test_playwright_security_challenge_recovers_via_opencli_skill(self) -> None:
        actual_html = "<html><head><title>Match</title></head><body>完整数据</body></html>"
        fake_browser = SimpleNamespace(
            fetch_html=Mock(side_effect=RuntimeError("500 页面安全验证未完成"))
        )

        with (
            patch.object(playwright_cli_client, "_BROWSER", fake_browser),
            patch.object(
                playwright_cli_client,
                "fetch_html_via_opencli_connected_chrome",
                return_value=actual_html,
            ) as opencli_fetch,
        ):
            result = playwright_cli_client.fetch_html_via_playwright_cli(
                "https://odds.500.com/fenxi/shuju-1420570.shtml"
            )

        self.assertEqual(result, actual_html)
        opencli_fetch.assert_called_once()

    def test_playwright_hard_block_recovers_via_opencli_skill(self) -> None:
        actual_html = "<html><head><title>Match</title></head><body>完整数据</body></html>"
        fake_browser = SimpleNamespace(fetch_html=lambda _url: HARD_BLOCK_HTML)

        with (
            patch.object(playwright_cli_client, "_BROWSER", fake_browser),
            patch.object(
                playwright_cli_client,
                "fetch_html_via_opencli_connected_chrome",
                return_value=actual_html,
            ) as opencli_fetch,
        ):
            result = playwright_cli_client.fetch_html_via_playwright_cli(
                "https://odds.500.com/fenxi/shuju-1420570.shtml"
            )

        self.assertEqual(result, actual_html)
        opencli_fetch.assert_called_once()

    def test_playwright_hard_block_is_not_returned_when_recovery_fails(self) -> None:
        fake_browser = SimpleNamespace(fetch_html=lambda _url: HARD_BLOCK_HTML)

        with (
            patch.object(playwright_cli_client, "_BROWSER", fake_browser),
            patch.object(
                playwright_cli_client,
                "fetch_html_via_opencli_connected_chrome",
                side_effect=RuntimeError("Chrome extension is not connected"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "认证技能恢复失败"):
                playwright_cli_client.fetch_html_via_playwright_cli(
                    "https://odds.500.com/fenxi/shuju-1420570.shtml"
                )

    def test_opencli_connected_chrome_returns_business_html_without_challenge_actions(
        self,
    ) -> None:
        actual_html = (
            "<html><head><title>Match</title></head><body>"
            + "完整数据" * 100
            + "</body></html>"
        )
        with patch.object(
            playwright_cli_client,
            "_run_opencli_json",
            side_effect=[
                {"extensionConnected": True},
                {},
                "Match",
                actual_html,
                {},
            ],
        ) as run_opencli:
            result = playwright_cli_client.fetch_html_via_opencli_connected_chrome(
                "https://odds.500.com/fenxi/shuju-1420570.shtml"
            )

        self.assertEqual(result, actual_html)
        commands = [call.args for call in run_opencli.call_args_list]
        flattened = {arg for command in commands for arg in command}
        self.assertNotIn("click", flattened)
        self.assertNotIn("check", flattened)
        self.assertNotIn("eval", flattened)
        self.assertIn("close", flattened)

    def test_opencli_connected_chrome_stops_on_hard_block(self) -> None:
        with patch.object(
            playwright_cli_client,
            "_run_opencli_json",
            side_effect=[
                {"extensionConnected": True},
                {},
                "请求已被拦截",
                HARD_BLOCK_HTML,
                {},
            ],
        ) as run_opencli:
            with self.assertRaisesRegex(RuntimeError, "请求 ID 123456"):
                playwright_cli_client.fetch_html_via_opencli_connected_chrome(
                    "https://odds.500.com/fenxi/shuju-1420570.shtml"
                )

        commands = [call.args for call in run_opencli.call_args_list]
        self.assertIn("close", {arg for command in commands for arg in command})

    def test_playwright_reuses_saved_verification_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_file = Path(temp_dir) / "500-state.json"
            state_file.write_text("{}", encoding="utf-8")
            with patch.dict(
                os.environ,
                {
                    "PLAYWRIGHT_CLI_STATE_FILE": str(state_file),
                    "PLAYWRIGHT_CLI_HEADED": "1",
                },
                clear=False,
            ):
                settings = playwright_cli_client.PlaywrightCliSettings.from_env()
            browser = playwright_cli_client.PlaywrightCliBrowser(settings)

            with patch.object(browser, "_run") as run:
                browser._open("https://odds.500.com/fenxi/shuju-1420570.shtml")

            self.assertIn(
                ("open", "about:blank", "--headed"),
                [call.args for call in run.call_args_list],
            )
            self.assertIn(
                ("state-load", str(state_file.resolve())),
                [call.args for call in run.call_args_list],
            )

    def test_partial_collection_preserves_previous_valid_fields(self) -> None:
        from collection_service import preserve_existing_valid_collection_fields

        valid_handicap = "亚盘平均 初盘 0.90/半球/0.90 -> 即时 0.95/半球/0.85"
        existing = {
            "collected_at": "2026-12-22 10:00:00",
            "kickoff_at": "2026-12-26 23:00:00",
            "recent_form_home": "近10场 5胜3平2负，进16球失10球，胜率50%，赢盘率60%，大球率50%",
            "recent_form_away": "近10场 4胜2平4负，进12球失12球，胜率40%，赢盘率50%，大球率50%",
            "home_away_form": "主场 7场 4胜2平1负，进11球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            "head_to_head_summary": "近3次交锋 1胜1平1负，进4球失4球",
            "injury_or_lineup_notes": "主队一名后卫伤缺",
            "motivation_or_schedule_notes": "英超第17轮赛程",
            "european_odds_movement_summary": "初赔 1.80/3.50/4.20 -> 即时 1.85/3.50/4.10",
            "asian_handicap_summary": valid_handicap,
            "betting_ratio_summary": "投注比 胜50.00% 平27.00% 负23.00%",
        }
        current = {
            **existing,
            "recent_form_home": "",
            "recent_form_away": "",
            "home_away_form": "",
            "head_to_head_summary": "",
            "injury_or_lineup_notes": "",
            "european_odds_movement_summary": "",
            "asian_handicap_summary": "",
        }

        restored = preserve_existing_valid_collection_fields(existing, current)

        for field in (
            "recent_form_home",
            "recent_form_away",
            "home_away_form",
            "head_to_head_summary",
            "injury_or_lineup_notes",
            "european_odds_movement_summary",
            "asian_handicap_summary",
        ):
            self.assertEqual(current[field], existing[field])
            self.assertIn(field, restored)

    def test_current_500_average_odds_table_is_parsed(self) -> None:
        from collection_service import extract_average_odds

        html = """
        <table>
          <tr>
            <td rowspan="2">显示选择 共 23 家公司</td>
            <td>平均值</td>
            <td>2.01 3.31 3.74 1.83 3.40 4.35</td>
            <td>46.67% 28.21% 25.12%</td>
          </tr>
        </table>
        """

        self.assertEqual(
            extract_average_odds(html),
            ("2.01", "3.31", "3.74", "1.83", "3.40", "4.35"),
        )


if __name__ == "__main__":
    unittest.main()
