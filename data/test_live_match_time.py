from datetime import datetime
import unittest
from unittest.mock import patch

import collection_repository
import collection_service
import source_500_client
from test_feedback_backtest import TemporaryDatabaseTestCase


LIVE_HTML = """
<table>
  <tr fid="1467820" status="0">
    <td><input name="check_id[]" value="1467820"></td>
    <td>沙特联</td><td>第17轮</td><td>01-01&nbsp;01:00</td><td>未</td>
    <td><a>吉达联合</a></td><td>一球/球半</td><td><a>布赖代塔文</a></td>
    <td><a href="//odds.500.com/fenxi/shuju-1467820.shtml">析</a></td>
  </tr>
</table>
"""


class LiveMatchTimeTests(unittest.TestCase):
    def test_live_dates_follow_the_year_near_the_current_date(self) -> None:
        cases = [
            (datetime(2026, 12, 31, 23), "01-01 01:00", "2027-01-01 01:00"),
            (datetime(2027, 1, 1, 1), "12-31 23:00", "2026-12-31 23:00"),
            (datetime(2026, 7, 5, 12), "07-06 01:00", "2026-07-06 01:00"),
            (datetime(2026, 12, 31, 23), "2026-01-01 01:00", "2026-01-01 01:00"),
            (datetime(2026, 7, 5, 12), "07-32 01:00", "2026-07-32 01:00"),
            (datetime(2026, 7, 5, 12), "01:00", "01:00"),
            (datetime(2026, 7, 5, 12), "", ""),
        ]
        for now, source_time, expected in cases:
            with self.subTest(now=now, source_time=source_time):
                html = LIVE_HTML.replace("01-01&nbsp;01:00", source_time)
                with patch.object(source_500_client, "datetime") as mock_datetime:
                    mock_datetime.now.return_value = now
                    matches = source_500_client.parse_live_selectable_matches_html(html)
                self.assertEqual(matches[0]["match_time"], expected)


class LiveBackfillYearTests(TemporaryDatabaseTestCase):
    def test_year_end_source_match_is_added_once_and_history_is_preserved(self) -> None:
        now = datetime(2026, 12, 31, 23)
        self.insert_match("historical", issue="26098")
        historical = dict(collection_repository.get_match("historical"))
        with (
            patch.object(source_500_client, "fetch_html", return_value=LIVE_HTML),
            patch.object(source_500_client, "datetime") as source_datetime,
            patch.object(collection_service, "datetime") as service_datetime,
        ):
            source_datetime.now.return_value = now
            service_datetime.now.return_value = now
            service_datetime.fromisoformat.side_effect = datetime.fromisoformat
            result = collection_service.sync_finished_date_matches("", return_details=True)
            repeated = collection_service.sync_finished_date_matches("", return_details=True)

        self.assertEqual([match["match_id"] for match in result["matches"]], ["1467820"])
        self.assertEqual(result["issue"], "2026123101")
        self.assertEqual(result["status_level"], "success")
        self.assertEqual(collection_repository.get_match("1467820")["match_time"], "2027-01-01 01:00")
        self.assertEqual(repeated["matches"], [])
        self.assertEqual(dict(collection_repository.get_match("historical")), historical)
        self.assertEqual(set(collection_repository.list_issues()), {"26098", "2026123101"})
