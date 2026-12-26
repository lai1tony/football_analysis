from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import collection_repository
import collection_service
from test_feedback_backtest import TemporaryDatabaseTestCase


NOW = datetime(2026, 12, 25, 12, 0)


def live_match(match_id: str, match_time: datetime | str) -> dict:
    return {
        "match_id": match_id,
        "issue": "26099",
        "league": "Test League",
        "match_no": "9001",
        "match_time": match_time.isoformat() if isinstance(match_time, datetime) else match_time,
        "home_team": "Home",
        "away_team": "Away",
        "source_match_url": "https://live.500.com/2h1.php",
        "shuju_url": "",
        "ouzhi_url": "",
        "touzhu_url": "",
        "yazhi_url": "",
        "list_odds_win": "",
        "list_odds_draw": "",
        "list_odds_loss": "",
        "list_heat_win": "",
        "list_heat_draw": "",
        "list_heat_loss": "",
        "sync_time": NOW.isoformat(),
    }


class HalfHourBackfillTests(TemporaryDatabaseTestCase):
    def test_repeated_calls_add_fourteen_in_time_order_to_distinct_issues(self) -> None:
        candidates = [
            live_match(f"M{index:02}", NOW + timedelta(hours=1, minutes=index))
            for index in reversed(range(30))
        ]
        source_before = [dict(match) for match in candidates]
        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", return_value=candidates),
            patch.object(collection_service, "upsert_matches", wraps=collection_service.upsert_matches) as mock_upsert,
        ):
            mock_datetime.now.return_value = NOW
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            results = [collection_service.sync_finished_date_matches("", return_details=True) for _ in range(4)]

        self.assertEqual([len(result["matches"]) for result in results], [14, 14, 2, 0])
        self.assertEqual([result["issue"] for result in results], ["2026122501", "2026122502", "2026122503", ""])
        self.assertEqual(
            [match["match_id"] for result in results for match in result["matches"]],
            [f"M{index:02}" for index in range(30)],
        )
        for result in results[:3]:
            stored = collection_repository.list_matches_by_issue(result["issue"])
            self.assertEqual([str(row["match_no"]) for row in stored], [str(index + 1) for index in range(len(stored))])
            self.assertEqual([row["match_id"] for row in stored], [match["match_id"] for match in result["matches"]])
        self.assertEqual(mock_upsert.call_count, 3)
        self.assertEqual(results[3]["status_level"], "info")
        self.assertEqual(set(collection_repository.list_issues()), {"2026122501", "2026122502", "2026122503"})
        self.assertEqual(candidates, source_before)

    def test_existing_matches_and_repeated_source_ids_are_skipped(self) -> None:
        self.insert_match("existing", issue="26098", home_team="Original", match_time="2026-12-25 15:00:00")
        original = dict(collection_repository.get_match("existing"))
        candidates = [
            live_match("existing", NOW + timedelta(hours=1)),
            live_match("new", NOW + timedelta(hours=2)),
            live_match("new", NOW + timedelta(hours=2)),
        ]
        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", return_value=candidates),
        ):
            mock_datetime.now.return_value = NOW
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            result = collection_service.sync_finished_date_matches("", return_details=True)

        self.assertEqual([match["match_id"] for match in result["matches"]], ["new"])
        self.assertEqual(dict(collection_repository.get_match("existing")), original)
        self.assertEqual(collection_repository.get_match("new")["issue"], "2026122501")

    def test_only_valid_times_strictly_after_thirty_minutes_are_added(self) -> None:
        candidates = [
            live_match("invalid", "not-a-date"),
            live_match("blank", ""),
            live_match("started", NOW - timedelta(hours=1)),
            live_match("soon", NOW + timedelta(minutes=20)),
            live_match("boundary", NOW + timedelta(minutes=30)),
            live_match("eligible", NOW + timedelta(minutes=30, seconds=1)),
        ]
        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", return_value=candidates),
        ):
            mock_datetime.now.return_value = NOW
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            result = collection_service.sync_finished_date_matches("", return_details=True)

        self.assertEqual([match["match_id"] for match in result["matches"]], ["eligible"])
        self.assertEqual([row["match_id"] for row in collection_repository.list_matches()], ["eligible"])

    def test_times_are_sorted_as_datetimes_with_id_tiebreaker(self) -> None:
        candidates = [
            live_match("later", "2026-12-25 15:00:00"),
            live_match("B", "2026-12-25T14:00:00"),
            live_match("A", "2026-12-25 14:00:00"),
        ]
        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", return_value=candidates),
        ):
            mock_datetime.now.return_value = NOW
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            result = collection_service.sync_finished_date_matches("", return_details=True)

        self.assertEqual([match["match_id"] for match in result["matches"]], ["A", "B", "later"])
        self.assertEqual([match["match_no"] for match in result["matches"]], ["1", "2", "3"])

    def test_batch_number_follows_maximum_for_current_date_and_keeps_legacy_issue(self) -> None:
        for match_id, issue in [
            ("legacy", "20261225"),
            ("batch-two", "2026122502"),
            ("batch-nine", "2026122509"),
            ("previous-day", "2026122499"),
        ]:
            self.insert_match(match_id, issue=issue)
        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", return_value=[live_match("new", NOW + timedelta(hours=1))]),
        ):
            mock_datetime.now.return_value = NOW
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            result = collection_service.sync_finished_date_matches("", return_details=True)

        self.assertEqual(result["issue"], "2026122510")
        self.assertEqual(collection_repository.get_match("legacy")["issue"], "20261225")
        self.assertEqual(set(collection_repository.list_issues()), {"20261225", "2026122502", "2026122509", "2026122499", "2026122510"})

    def test_new_date_starts_own_batch_and_still_skips_previous_date_matches(self) -> None:
        candidates = [live_match(f"M{index:02}", NOW + timedelta(days=2, minutes=index)) for index in range(20)]
        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", return_value=candidates),
        ):
            mock_datetime.now.side_effect = [NOW, NOW + timedelta(days=1)]
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            first = collection_service.sync_finished_date_matches("", return_details=True)
            second = collection_service.sync_finished_date_matches("", return_details=True)

        self.assertEqual(first["issue"], "2026122501")
        self.assertEqual(second["issue"], "2026122601")
        self.assertEqual([len(first["matches"]), len(second["matches"])], [14, 6])
        self.assertEqual(collection_repository.get_match("M00")["issue"], first["issue"])

    def test_empty_source_does_not_write_or_create_an_issue(self) -> None:
        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", return_value=[]),
            patch.object(collection_service, "upsert_matches") as mock_upsert,
        ):
            mock_datetime.now.return_value = NOW
            result = collection_service.sync_finished_date_matches("", return_details=True)

        self.assertEqual(result["matches"], [])
        self.assertEqual(result["issue"], "")
        self.assertEqual(result["status_level"], "info")
        self.assertTrue(result["status_message"])
        self.assertEqual(collection_repository.list_issues(), [])
        mock_upsert.assert_not_called()

    def test_concurrent_calls_add_disjoint_fourteen_match_batches(self) -> None:
        candidates = [live_match(f"M{index:02}", NOW + timedelta(hours=1, minutes=index)) for index in range(30)]
        barrier = Barrier(2, timeout=10)

        def fetch_simultaneously(issue: str) -> list[dict]:
            barrier.wait()
            return candidates

        with (
            patch.object(collection_service, "datetime") as mock_datetime,
            patch.object(collection_service, "fetch_live_selectable_matches", side_effect=fetch_simultaneously),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            mock_datetime.now.return_value = NOW
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            futures = [executor.submit(collection_service.sync_finished_date_matches, "", return_details=True) for _ in range(2)]
            results = [future.result(timeout=15) for future in futures]

        self.assertEqual([len(result["matches"]) for result in results], [14, 14])
        self.assertEqual({result["issue"] for result in results}, {"2026122501", "2026122502"})
        batches = [{match["match_id"] for match in result["matches"]} for result in results]
        self.assertFalse(batches[0] & batches[1])
        self.assertEqual(batches[0] | batches[1], {f"M{index:02}" for index in range(28)})
        self.assertEqual(len(collection_repository.list_matches()), 28)
        for result in results:
            self.assertEqual(len(collection_repository.list_matches_by_issue(result["issue"])), 14)
