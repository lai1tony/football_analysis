from __future__ import annotations

import unittest

from rebuild_historical_understat_matches import (
    dedupe_matches,
    parse_league_matches,
    parse_team_calendar,
)


SAMPLE_HTML = """
<div class="calendar-container">
  <div class="calendar-date-container mini">
    <div class="calendar-date" data-result="w" data-side="a">Aug 17, 2025</div>
    <div class="calendar-games"><div class="calendar-game">
      <a class="match-info" data-isresult="true" href="match/28786">
        <div class="teams-goals"><span class="team-home">0</span><span class="team-away">1</span></div>
        <div class="teams-xG"><span class="team-home">1.<small>38</small></span><span class="team-away">1.<small>33</small></span></div>
      </a>
      <div class="team-title"><a href="team/Manchester_United/2025">Manchester United</a></div>
    </div></div>
  </div>
  <div class="calendar-date-container mini">
    <div class="calendar-date" data-side="h">May 17, 2026</div>
    <div class="calendar-games"><div class="calendar-game">
      <a class="match-info" data-isresult="false" href="match/29999"></a>
      <div class="team-title"><a>Leeds</a></div>
    </div></div>
  </div>
</div>
"""


class HistoricalUnderstatBuilderTests(unittest.TestCase):
    def test_parse_team_calendar_is_dated_and_conservative(self) -> None:
        rows = parse_team_calendar(
            SAMPLE_HTML,
            team_title="Arsenal",
            league="EPL",
            season="2025",
            source_url="https://understat.com/team/Arsenal/2025",
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["understat_match_id"], "28786")
        self.assertEqual(rows[0]["home_team"], "Manchester United")
        self.assertEqual(rows[0]["away_team"], "Arsenal")
        self.assertEqual(rows[0]["home_xg"], 1.38)
        self.assertEqual(rows[0]["away_xg"], 1.33)
        self.assertEqual(rows[0]["available_from"], "2025-08-18 00:00:00")

    def test_dedupe_reports_conflicting_source_rows(self) -> None:
        base = {
            "understat_match_id": "1",
            "match_time_utc": "2025-01-01 15:00:00",
            "league": "EPL",
            "season": "2024",
            "home_team": "A",
            "away_team": "B",
            "home_goals": 1,
            "away_goals": 0,
            "home_xg": 1.2,
            "away_xg": 0.7,
        }
        rows, conflicts = dedupe_matches([base, base, {**base, "home_xg": 1.3}])
        self.assertEqual(len(rows), 1)
        self.assertEqual(conflicts, ["1"])

    def test_parse_league_match_uses_precise_post_match_cutoff(self) -> None:
        payload = {
            "dates": [
                {
                    "id": "28786",
                    "isResult": True,
                    "h": {"id": "89", "title": "Manchester United"},
                    "a": {"id": "83", "title": "Arsenal"},
                    "goals": {"h": "0", "a": "1"},
                    "xG": {"h": "1.37653", "a": "1.3304"},
                    "datetime": "2025-08-17 15:30:00",
                },
                {"id": "future", "isResult": False},
            ]
        }
        rows = parse_league_matches(
            payload,
            league="EPL",
            season="2025",
            source_url="https://understat.com/getLeagueData/EPL/2025/",
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["available_from"], "2025-08-18 02:30:00")
        self.assertEqual(rows[0]["home_xg"], 1.37653)


if __name__ == "__main__":
    unittest.main()
