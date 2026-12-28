from __future__ import annotations

import unittest
from unittest.mock import patch

import source_market_value_client as client


SEARCH_OUTPUT = """
## Search Results (1 results, 10ms)
### 1. Chelsea FC - Market value analysis - Transfermarkt
- **URL**: https://www.transfermarkt.com/fc-chelsea/marktwertanalyse/verein/631
- Chelsea FC. €1.14B. Total market value. Squad size: 28 Average age: 24.7.
"""


class MarketValueSourceHealthTests(unittest.TestCase):
    def test_real_search_punctuation_keeps_total_not_squad_size(self):
        self.assertEqual(client.extract_market_value_eur_m(
            "Chelsea FC. €1.14B. Total market value. Squad size: 28 Average age: 24.7."
        ), 1140.0)

    def test_total_label_without_an_amount_does_not_convert_squad_size_to_money(self):
        for text in (
            "Chelsea FC Total market value Squad size: 28 Average age: 24.7",
            "Total market value: 28 players",
        ):
            with self.subTest(text=text):
                self.assertEqual(client.extract_market_value_eur_m(text), 0.0)

    def test_reported_total_still_takes_priority_over_average_and_player_values(self):
        self.assertEqual(client.extract_market_value_eur_m(
            "Chelsea FC €1.14B Total market value Squad size: 28 "
            "Average market value €40.71m Player Market value €140.00m"
        ), 1140.0)

    def test_anysearch_uses_reported_total_instead_of_squad_size(self):
        with (
            patch.object(client, "_cached_failure_reason", return_value=""),
            patch.object(client, "_clear_failure"),
            patch.object(client, "_remember_failure"),
            patch.object(client, "_name_candidates", return_value=["Chelsea"]),
            patch.object(client, "_run_anysearch_search", return_value=SEARCH_OUTPUT),
            patch.object(client, "_run_anysearch_extract", return_value="Chelsea FC Player Market value €25.00m"),
        ):
            result = client.fetch_team_market_value_via_anysearch("Chelsea", "Premier League")
        self.assertEqual(result.value_eur_m, 1140.0)
        self.assertEqual(result.error, "")
        self.assertIn("EUR 1140.00m", result.summary)

    def test_anysearch_does_not_promote_a_partial_player_list_to_team_total(self):
        search_output = SEARCH_OUTPUT.replace(
            "Chelsea FC. €1.14B. Total market value. Squad size: 28 Average age: 24.7.",
            "Chelsea FC current squad with market values",
        )
        with (
            patch.object(client, "_cached_failure_reason", return_value=""),
            patch.object(client, "_clear_failure"),
            patch.object(client, "_remember_failure"),
            patch.object(client, "_name_candidates", return_value=["Chelsea"]),
            patch.object(client, "_run_anysearch_search", return_value=search_output),
            patch.object(client, "_run_anysearch_extract", return_value=(
                "Chelsea FC current squad with market values "
                "Moises Caicedo €100.00m Enzo Fernandez €90.00m Romeo Lavia €22.00m "
                "Dario Essugo €15.00m Marc Cucurella €40.00m"
            )),
        ):
            result = client.fetch_team_market_value_via_anysearch("Chelsea", "Premier League")
        self.assertEqual(result.value_eur_m, 0.0)
        self.assertEqual(result.summary, "")
        self.assertIn("AnySearch value not parsed", result.error)


if __name__ == "__main__":
    unittest.main()
