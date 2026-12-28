from __future__ import annotations

import unittest
from unittest.mock import call, patch

import source_market_value_client as client


def value(team: str, amount: float = 100.0, source: str = "Transfermarkt", error: str = ""):
    return client.TeamMarketValue(
        team_name=team, value_eur_m=amount,
        summary=f"{team}: squad market value EUR {amount:.2f}m (source: {source})",
        source_url="https://www.transfermarkt.com/mock/startseite/verein/1",
        source_label=source, error=error,
    )


class MarketValueLatencyTests(unittest.TestCase):
    def setUp(self):
        cache = patch.object(client, "_MARKET_VALUE_SUCCESS_CACHE", {}, create=True)
        clock = patch.object(client.time, "monotonic", return_value=1000.0)
        cache.start()
        self.clock = clock.start()
        self.addCleanup(cache.stop)
        self.addCleanup(clock.stop)

    def test_same_team_in_different_matches_reuses_its_success(self):
        with (
            patch.object(client, "fetch_team_market_value_via_playwright", side_effect=value) as primary,
            patch.object(client, "fetch_team_market_value_via_anysearch") as fallback,
        ):
            client.fetch_match_market_values("Arsenal", "Chelsea", "EPL")
            client.fetch_match_market_values("Arsenal", "Liverpool", "EPL")
        self.assertEqual(primary.call_args_list, [call("Arsenal"), call("Chelsea"), call("Liverpool")])
        fallback.assert_not_called()

    def test_a_failed_side_does_not_repeat_the_successful_side(self):
        def primary_value(team):
            return value(team) if team == "Arsenal" else client.TeamMarketValue(team_name=team, error="mock unavailable")

        with (
            patch.object(client, "fetch_team_market_value_via_playwright", side_effect=primary_value) as primary,
            patch.object(client, "fetch_team_market_value_via_anysearch", side_effect=lambda team, league: client.TeamMarketValue(team_name=team, error="mock unavailable")) as fallback,
        ):
            first = client.fetch_match_market_values("Arsenal", "Chelsea", "EPL")
            second = client.fetch_match_market_values("Arsenal", "Chelsea", "EPL")
        self.assertEqual((first["home_value_eur_m"], second["away_value_eur_m"]), (100.0, 0.0))
        self.assertEqual(primary.call_args_list, [call("Arsenal"), call("Chelsea"), call("Chelsea")])
        self.assertEqual(fallback.call_args_list, [call("Chelsea", "EPL"), call("Chelsea", "EPL")])

    def test_fallback_success_is_reused_and_primary_still_runs_first(self):
        order = []

        def primary(team):
            order.append(("primary", team))
            return client.TeamMarketValue(team_name=team, error="mock unavailable")

        def fallback(team, league):
            order.append(("fallback", team))
            return value(team, source="AnySearch")

        with (
            patch.object(client, "fetch_team_market_value_via_playwright", side_effect=primary),
            patch.object(client, "fetch_team_market_value_via_anysearch", side_effect=fallback),
        ):
            client.fetch_match_market_values("Arsenal", "Chelsea", "EPL")
            client.fetch_match_market_values("Arsenal", "Chelsea", "EPL")
        self.assertEqual(order, [("primary", "Arsenal"), ("fallback", "Arsenal"), ("primary", "Chelsea"), ("fallback", "Chelsea")])

    def test_cached_value_expires_after_twelve_hours(self):
        with patch.object(client, "fetch_team_market_value_via_playwright", side_effect=[value("Arsenal"), value("Arsenal", 200.0)]) as primary:
            self.assertEqual(client._fetch_team_market_value("Arsenal", "EPL").value_eur_m, 100.0)
            self.clock.return_value = 1000.0 + 12 * 3600 - 1
            self.assertEqual(client._fetch_team_market_value("Arsenal", "EPL").value_eur_m, 100.0)
            self.clock.return_value += 1
            self.assertEqual(client._fetch_team_market_value("Arsenal", "EPL").value_eur_m, 200.0)
        self.assertEqual(primary.call_count, 2)

    def test_cache_key_keeps_teams_and_leagues_separate(self):
        with patch.object(client, "fetch_team_market_value_via_playwright", side_effect=value) as primary:
            client._fetch_team_market_value("Arsenal", "EPL")
            client._fetch_team_market_value("Arsenal", "La Liga")
            client._fetch_team_market_value("Chelsea", "EPL")
            client._fetch_team_market_value(" Arsenal ", "epl")
        self.assertEqual(primary.call_args_list, [call("Arsenal"), call("Arsenal"), call("Chelsea")])

    def test_partial_nonfinite_and_error_results_are_not_success_cached(self):
        for result in (
            value("Arsenal", amount=0.0),
            value("Arsenal", amount=-1.0),
            value("Arsenal", source="AnySearch partial Transfermarkt"),
            value("Arsenal", amount=float("inf")),
            value("Arsenal", amount=float("nan")),
            value("Arsenal", error="mock incomplete"),
        ):
            with (
                self.subTest(result=result),
                patch.object(client, "_MARKET_VALUE_SUCCESS_CACHE", {}, create=True),
                patch.object(client, "fetch_team_market_value_via_playwright", return_value=result) as primary,
                patch.object(client, "fetch_team_market_value_via_anysearch", return_value=client.TeamMarketValue(team_name="Arsenal", error="mock unavailable")),
            ):
                client._fetch_team_market_value("Arsenal", "EPL")
                client._fetch_team_market_value("Arsenal", "EPL")
                self.assertEqual(primary.call_count, 2)

    def test_callers_and_source_objects_cannot_mutate_the_cached_value(self):
        source = value("Arsenal")
        original_summary = source.summary
        with patch.object(client, "fetch_team_market_value_via_playwright", return_value=source) as primary:
            first = client._fetch_team_market_value("Arsenal", "EPL")
            first.value_eur_m = 999.0
            first.summary = "caller mutation"
            source.value_eur_m = 888.0
            source.summary = "source mutation"
            second = client._fetch_team_market_value("Arsenal", "EPL")
        self.assertEqual(second.value_eur_m, 100.0)
        self.assertEqual(second.summary, original_summary)
        self.assertIsNot(first, second)
        self.assertEqual(primary.call_count, 1)


if __name__ == "__main__":
    unittest.main()
