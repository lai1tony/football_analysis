from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import source_lineup_client as client


def card(home: str = "Crystal Palace", away: str = "Arsenal", day: str = "December 27") -> str:
    return f"""<div class="lineup"><div class="lineup__time">{day} 2:00 PM ET</div>
    <div class="lineup__mteam is-home">{home}</div><div class="lineup__mteam is-visit">{away}</div>
    <ul class="lineup__list is-home"><li class="lineup__player"><a href="/soccer/player/dean-henderson-1" title="Dean Henderson">D. Henderson</a></li>
    <li class="lineup__title">Injuries</li><li class="lineup__player"><a href="/soccer/player/tyrick-mitchell-2" title="Tyrick Mitchell">T. Mitchell</a><span class="lineup__inj">QUES</span></li></ul>
    <ul class="lineup__list is-visit"><li class="lineup__player"><a href="/soccer/player/david-raya-3" title="David Raya">David Raya</a></li>
    <li class="lineup__title">Injuries</li><li class="lineup__player"><a href="/soccer/player/bukayo-saka-4" title="Bukayo Saka">Bukayo Saka</a><span class="lineup__inj">OUT</span></li>
    <li class="lineup__player"><a href="/soccer/player/ben-white-5" title="Ben White">Ben White</a><span class="lineup__inj">SUS</span></li></ul></div>"""


class LineupSourceHealthTests(unittest.TestCase):
    def parse(self, html: str):
        return client.build_rotowire_structured_data(
            html, "https://www.rotowire.com/soccer/lineups.php", "Premier League Lineups",
            "Crystal Palace", "Arsenal", "2026-12-28",
        )

    def test_flashscore_keeps_event_id_and_discards_tracking(self):
        url = "https://www.flashscore.com/match/football/arsenal-a/chelsea-b/summary/lineups/?mid=MLCecyn4&utm_source=test"
        self.assertEqual(client.normalize_flashscore_match_url(url),
                         "https://www.flashscore.com/match/football/arsenal-a/chelsea-b/?mid=MLCecyn4")

    def test_rotowire_keeps_league_query(self):
        url = "https://www.rotowire.com/soccer/lineups.php?league=La%20Liga&utm_source=test"
        self.assertEqual(client.normalize_rotowire_url(url), "https://www.rotowire.com/soccer/lineups.php?league=La+Liga")

    def test_rotowire_matches_fixture_and_separates_players_and_injuries(self):
        html = "<p>Starting lineups for December 27, 2026 - January 1, 2027</p>" + card("Coventry City", "Chelsea") + card()
        parsed = self.parse(html)
        self.assertEqual(parsed["home_lineup"], ["Dean Henderson"])
        self.assertEqual(parsed["away_lineup"], ["David Raya"])
        self.assertEqual(parsed["home_missing"][0]["status"], "doubtful")
        self.assertEqual(parsed["away_missing"][0]["player"], "Bukayo Saka")
        self.assertEqual(parsed["away_missing"][1]["reason"], "停赛")

    def test_rotowire_rejects_navigation_wrong_fixture_and_wrong_date(self):
        for html in ("Picks & Props\nInjuries\nEPL\nUpgrade", card("Arsenal", "Chelsea"), card(day="December 26")):
            with self.subTest(html=html):
                parsed = self.parse(html)
                self.assertFalse(parsed["home_lineup"] or parsed["away_lineup"] or parsed["home_missing"] or parsed["away_missing"])

    def test_direct_rotowire_listing_hit_skips_search(self):
        parsed = client.build_structured_lineup_data({"provider": "RotoWire", "lineup_home": ["Dean Henderson"], "lineup_away": ["David Raya"]})
        with patch.object(client, "fetch_rotowire_structured_data", return_value=(parsed, "https://www.rotowire.com/soccer/lineups.php")), patch.object(client, "discover_rotowire_url") as search:
            result = client.supplement_injury_or_lineup_notes_from_rotowire(Mock(), "Crystal Palace", "Arsenal", "2026-12-28")
        self.assertTrue(result.lineup_found)
        self.assertFalse(result.injury_found)
        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
