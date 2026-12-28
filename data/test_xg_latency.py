from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import feature_engine as fe
import source_understat_client as source


def league_payload() -> dict:
    return {
        "league": "EPL", "season": "2026", "provider": "Football Charts",
        "source_url": "https://www.football-charts.com/leagues/england/premier-league/xg-table",
        "data_as_of": "2026-12-26", "teams": {
            "arsenal": {"title": "Arsenal", "matches": 16, "xg_per_game": 1.775, "xga_per_game": 1.1187},
            "chelsea": {"title": "Chelsea", "matches": 16, "xg_per_game": 1.5, "xga_per_game": 1.1},
        },
    }


class XgMemoryLatencyTests(unittest.TestCase):
    def test_success_reuses_payload_until_source_timestamp_expires(self) -> None:
        fetched_at = datetime(2026, 12, 27, 10)
        payload = {**league_payload(), "fetched_at": fetched_at.strftime("%Y-%m-%d %H:%M:%S")}
        with (
            patch.object(fe, "_XG_LEAGUE_CACHE", {}),
            patch.object(fe, "datetime", wraps=datetime) as clock,
            patch.object(source, "load_league_xg", return_value=payload) as load,
        ):
            clock.now.return_value = fetched_at + timedelta(hours=11)
            self.assertEqual(fe.extract_xg_metrics("阿森纳", "切尔西", "英超", season="2026")["coverage"], 1)
            self.assertEqual(fe.extract_xg_metrics("阿森纳", "切尔西", "英超", season="2026")["coverage"], 1)
            self.assertEqual(load.call_count, 1)
            clock.now.return_value = fetched_at + timedelta(hours=12, seconds=1)
            fe.extract_xg_metrics("阿森纳", "切尔西", "英超", season="2026")
            self.assertEqual(load.call_count, 2)

    def test_failed_or_empty_source_does_not_poison_memory_cache(self) -> None:
        for failed in (RuntimeError("source unavailable"), {**league_payload(), "teams": {}}):
            with (
                self.subTest(failed=type(failed).__name__),
                patch.object(fe, "_XG_LEAGUE_CACHE", {}) as cache,
                patch.object(source, "load_league_xg", side_effect=[failed, league_payload()]) as load,
            ):
                self.assertEqual(fe.extract_xg_metrics("阿森纳", "切尔西", "英超", season="2026")["coverage"], 0)
                self.assertEqual(cache, {})
                self.assertEqual(fe.extract_xg_metrics("阿森纳", "切尔西", "英超", season="2026")["coverage"], 1)
                self.assertEqual(load.call_count, 2)


class XgSourceLatencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.failures = patch.object(source, "_LEAGUE_FAILURES", {}, create=True)
        self.failures.start()
        self.addCleanup(self.failures.stop)

    def test_failure_cooldown_skips_duplicate_network_and_expires(self) -> None:
        with (
            patch.object(source, "_read_cache", return_value=None) as cache,
            patch.object(source, "_fetch_league_html", side_effect=RuntimeError("primary down")) as primary,
            patch.object(source, "_fetch_footballcharts_league", side_effect=RuntimeError("backup down")) as backup,
            patch.object(source.time, "monotonic", return_value=100) as timer,
        ):
            with self.assertRaises(RuntimeError):
                source.load_league_xg("EPL", "2026")
            timer.return_value = 120
            with self.assertRaisesRegex(RuntimeError, "冷却"):
                source.load_league_xg("EPL", "2026")
            self.assertEqual((primary.call_count, backup.call_count), (1, 1))
            self.assertEqual(cache.call_count, 2)
            timer.return_value = 161
            with self.assertRaises(RuntimeError):
                source.load_league_xg("EPL", "2026")
            self.assertEqual((primary.call_count, backup.call_count), (2, 2))

    def test_force_refresh_bypasses_cooldown_and_success_clears_failure(self) -> None:
        with (
            patch.object(source, "_read_cache", return_value=None),
            patch.object(source, "_fetch_league_html", side_effect=RuntimeError("primary down")) as primary,
            patch.object(source, "_fetch_footballcharts_league", side_effect=[RuntimeError("backup down"), league_payload()]),
            patch.object(source, "_write_cache"),
            patch.object(source.time, "monotonic", return_value=100),
        ):
            with self.assertRaises(RuntimeError):
                source.load_league_xg("EPL", "2026")
            result = source.load_league_xg("EPL", "2026", force_refresh=True)
            self.assertEqual(result["provider"], "Football Charts")
            self.assertEqual(primary.call_count, 2)
            self.assertEqual(source._LEAGUE_FAILURES, {})

    def test_valid_disk_cache_recovers_during_failure_cooldown(self) -> None:
        with (
            patch.object(source, "_read_cache", side_effect=[None, league_payload()]),
            patch.object(source, "_fetch_league_html", side_effect=RuntimeError("primary down")) as primary,
            patch.object(source, "_fetch_footballcharts_league", side_effect=RuntimeError("backup down")),
            patch.object(source.time, "monotonic", return_value=100),
        ):
            with self.assertRaises(RuntimeError):
                source.load_league_xg("EPL", "2026")
            self.assertEqual(source.load_league_xg("EPL", "2026")["provider"], "Football Charts")
            self.assertEqual(primary.call_count, 1)
            self.assertEqual(source._LEAGUE_FAILURES, {})

    def test_cooldown_is_scoped_to_league_and_season(self) -> None:
        with (
            patch.object(source, "_read_cache", return_value=None),
            patch.object(source, "_fetch_league_html", side_effect=RuntimeError("primary down")),
            patch.object(source, "_fetch_footballcharts_league", side_effect=RuntimeError("backup down")) as backup,
            patch.object(source.time, "monotonic", return_value=100),
        ):
            for league, season in (("EPL", "2026"), ("La_liga", "2026"), ("EPL", "2025")):
                with self.assertRaises(RuntimeError):
                    source.load_league_xg(league, season)
            self.assertEqual(backup.call_count, 3)


if __name__ == "__main__":
    unittest.main()
