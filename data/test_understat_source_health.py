from __future__ import annotations

import unittest
import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import source_understat_client as client


HTML = """
<link rel="canonical" href="https://www.football-charts.com/leagues/england/premier-league/xg-table">
<h1>Premier League xG table 2026/27</h1>
<p>20 clubs · latest match 26 December 2026</p>
<table><thead><tr><th>Team</th><th>MP</th><th>xG</th><th>xGA</th><th>G</th><th>GA</th><th>xPts</th><th>Pts</th></tr></thead>
<tbody><tr><td>Arsenal</td><td>16</td><td>28.4</td><td>17.9</td><td>28</td><td>14</td><td>28.9</td><td>37</td></tr></tbody></table>
"""
SOURCE_URL = "https://www.football-charts.com/leagues/england/premier-league/xg-table"


class UnderstatSourceHealthTests(unittest.TestCase):
    def test_backup_rejects_future_data_date(self) -> None:
        with patch.object(client, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 27)
            with self.assertRaisesRegex(ValueError, "未来"):
                client._parse_footballcharts_table(HTML.replace("26 December 2026", "28 December 2026"), "EPL", "2026", SOURCE_URL)

    def test_backup_rejects_another_league_heading(self) -> None:
        with self.assertRaisesRegex(ValueError, "联赛"):
            client._parse_footballcharts_table(HTML.replace("Premier League", "LaLiga"), "EPL", "2026", SOURCE_URL)

    def test_backup_rejects_another_country_with_same_league_title(self) -> None:
        with self.assertRaisesRegex(ValueError, "联赛"):
            client._parse_footballcharts_table(HTML.replace("leagues/england", "leagues/russia"), "EPL", "2026", SOURCE_URL)

    def test_backup_rejects_another_country_canonical_url(self) -> None:
        html = '<link rel="canonical" href="https://www.football-charts.com/leagues/russia/premier-league/xg-table">' + HTML
        with self.assertRaisesRegex(ValueError, "联赛"):
            client._parse_footballcharts_table(html, "EPL", "2026", SOURCE_URL)

    def test_free_backup_reads_real_xg_and_keeps_provenance(self) -> None:
        payload = client._parse_footballcharts_table(HTML, "EPL", "2026", SOURCE_URL)
        self.assertEqual(payload["provider"], "Football Charts")
        self.assertEqual(payload["source_url"], SOURCE_URL)
        self.assertEqual(payload["data_as_of"], "2026-12-26")
        metrics = payload["teams"]["arsenal"]
        self.assertEqual(metrics["xg_total"], 28.4)
        self.assertEqual(metrics["xga_total"], 17.9)
        self.assertEqual(metrics["goals_against"], 14)
        self.assertEqual(metrics["xg_per_game"], 1.775)
        self.assertNotIn("wins", metrics)

    def test_backup_rejects_wrong_season_missing_columns_and_invalid_values(self) -> None:
        for html in (
            HTML.replace("2026/27", "2025/26"),
            HTML.replace("2026/27", "2026/28"),
            HTML.replace("<th>xGA</th>", "<th>GA</th>"),
            HTML.replace("28.4", "nan"),
            HTML.replace("17.9", "inf"),
            HTML.replace("17.9", "-2"),
            HTML.replace("<td>16</td>", "<td>0</td>"),
            HTML.replace("<td>16</td>", "<td>16.5</td>"),
            HTML.replace("26 December 2026", "unknown"),
            HTML.replace("26 December 2026", "26 December 2025"),
            "<h1>Checking your browser</h1>",
        ):
            with self.subTest(html=html), self.assertRaises(ValueError):
                client._parse_footballcharts_table(html, "EPL", "2026", SOURCE_URL)

    def test_understat_maintenance_uses_validated_backup(self) -> None:
        backup = {"provider": "Football Charts", "source_url": SOURCE_URL, "data_as_of": "2026-12-26", "teams": {"arsenal": {"xg_total": 28.4}}}
        with (
            patch.object(client, "_fetch_league_html", return_value="<h1>Understat.com</h1>We will come back soon"),
            patch.object(client, "_fetch_footballcharts_league", return_value=backup) as fetch,
            patch.object(client, "_write_cache") as write,
        ):
            result = client.load_league_xg("EPL", "2026", force_refresh=True)
        self.assertEqual(result["provider"], "Football Charts")
        self.assertIn("停站", result["fallback_reason"])
        fetch.assert_called_once_with("EPL", "2026")
        write.assert_called_once()

    def test_all_sources_failed_do_not_cache_or_invent_xg(self) -> None:
        with (
            patch.object(client, "_fetch_league_html", return_value="We will come back soon"),
            patch.object(client, "_fetch_footballcharts_league", side_effect=ValueError("赛季不匹配")),
            patch.object(client, "_write_cache") as write,
            self.assertRaisesRegex(RuntimeError, "Understat.*Football Charts"),
        ):
            client.load_league_xg("EPL", "2026", force_refresh=True)
        write.assert_not_called()

    def test_historical_backup_requests_explicit_season(self) -> None:
        response = unittest.mock.Mock()
        response.text = HTML.replace("2026/27", "2025/26").replace("26 December 2026", "26 May 2026").replace(SOURCE_URL, SOURCE_URL + "/2025-2026")
        with patch.object(client.requests, "Session") as session:
            session.return_value.__enter__.return_value.get.return_value = response
            result = client._fetch_footballcharts_league("EPL", "2025")
        self.assertTrue(result["source_url"].endswith("/2025-2026"))
        self.assertEqual(result["season"], "2025")

    def test_cache_rejects_old_unattributed_or_other_season_data(self) -> None:
        payload = {"league": "EPL", "season": "2026", "provider": "Football Charts", "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "teams": {"arsenal": {"xg_total": 28.4}}}
        with tempfile.TemporaryDirectory() as directory, patch.object(client, "CACHE_DIR", Path(directory)):
            path = Path(directory) / "EPL_2026.json"
            for changes in ({"provider": ""}, {"season": "2025"}, {"league": "La_liga"}):
                path.write_text(json.dumps({**payload, **changes}), encoding="utf-8")
                self.assertIsNone(client._read_cache("EPL", "2026"))
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(client._read_cache("EPL", "2026"), payload)


if __name__ == "__main__":
    unittest.main()
