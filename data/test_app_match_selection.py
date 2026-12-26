import unittest
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

import app as web_app_module
import prediction_engine


class MatchSelectionRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        web_app_module.app.config["TESTING"] = True
        self.client = web_app_module.app.test_client()

    def test_collect_all_passes_selected_match_ids(self):
        calls = []

        def fake_collect_all(issue, *, progress_callback=None, return_details=False, match_ids=None):
            calls.append((issue, return_details, match_ids))
            return {"status_message": "ok", "status_level": "success"}

        with patch.object(web_app_module, "_ensure_db_initialized"), patch.object(
            web_app_module,
            "collect_all_matches",
            side_effect=fake_collect_all,
        ):
            response = self.client.post(
                "/collect-all",
                data={
                    "issue": "26001",
                    "match_id": "M1",
                    "selected_match_ids": ["M2", "M3"],
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(calls, [("26001", True, ["M2", "M3"])])

    def test_predict_all_passes_selected_match_ids(self):
        calls = []

        def fake_predict(issue, *, progress_callback=None, match_ids=None):
            calls.append((issue, match_ids))
            return {"status_message": "ok", "status_level": "success"}

        with patch.object(web_app_module, "_ensure_db_initialized"), patch.object(
            web_app_module,
            "_predict_issue_and_refresh_top_picks",
            side_effect=fake_predict,
        ):
            response = self.client.post(
                "/predict-all",
                data={
                    "issue": "26001",
                    "match_id": "M1",
                    "selected_match_ids": ["M2", "M3"],
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(calls, [("26001", ["M2", "M3"])])

    def test_settle_all_uses_full_scope_without_selection(self):
        calls = []

        def fake_settle(issue, *, progress_callback=None, match_ids=None):
            calls.append((issue, match_ids))
            return {"status_message": "ok", "status_level": "success"}

        with patch.object(web_app_module, "_ensure_db_initialized"), patch.object(
            web_app_module,
            "settle_issue_results",
            side_effect=fake_settle,
        ):
            response = self.client.post(
                "/settle-all",
                data={"issue": "26001", "match_id": "M1"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(calls, [("26001", None)])

    def test_delete_current_issue_deletes_all_matches_in_issue(self):
        with patch.object(web_app_module, "_ensure_db_initialized"), patch.object(
            web_app_module,
            "list_matches_by_issue",
            return_value=[{"match_id": "M1"}, {"match_id": "M2"}],
        ), patch.object(
            web_app_module,
            "remove_matches",
            return_value={"deleted_count": 2, "status_message": "ok", "status_level": "success"},
        ) as remove_matches:
            response = self.client.post(
                "/matches/delete-current-issue",
                data={"issue": "26001", "current_match_id": "M1"},
            )

        self.assertEqual(response.status_code, 302)
        remove_matches.assert_called_once_with(["M1", "M2"], issue="26001", return_details=True)
        params = parse_qs(urlparse(response.location).query)
        self.assertNotIn("match_id", params)
        self.assertIn("已删除当前期 26001 对赛 2 场及关联数据。", params["message"][0])

    def test_delete_current_issue_requires_issue(self):
        with patch.object(web_app_module, "_ensure_db_initialized"), patch.object(
            web_app_module,
            "remove_matches",
        ) as remove_matches:
            response = self.client.post(
                "/matches/delete-current-issue",
                data={"current_match_id": "M1"},
            )

        self.assertEqual(response.status_code, 302)
        remove_matches.assert_not_called()
        params = parse_qs(urlparse(response.location).query)
        self.assertEqual(params["match_id"], ["M1"])
        self.assertIn("请先选择要删除的期号。", params["message"][0])

    def test_target_batch_strategy_updates_only_selected_matches(self):
        rows = [
            {"run_id": 1, "match_id": "M1"},
            {"run_id": 2, "match_id": "M2"},
        ]
        updated_run_ids = []

        def fake_action_rows(mutable_rows, **_kwargs):
            return [
                {
                    "match_id": row["match_id"],
                    "outcome": "home",
                    "tier": "standard",
                    "stake_pct": 1.0,
                }
                for row in mutable_rows
            ]

        def fake_update(run_id, fields):
            updated_run_ids.append(run_id)

        with patch.object(
            prediction_engine,
            "_latest_issue_prediction_rows",
            return_value=rows,
        ), patch.object(
            prediction_engine,
            "get_feedback_log",
            return_value=None,
        ), patch.object(
            prediction_engine,
            "_wdl_strict_source_selector_action_rows",
            side_effect=fake_action_rows,
        ), patch.object(
            prediction_engine,
            "update_prediction_run_fields",
            side_effect=fake_update,
        ):
            result = prediction_engine.apply_target_batch_strategy_to_issue(
                "26001",
                match_ids=["M2"],
            )

        self.assertEqual(updated_run_ids, [2])
        self.assertEqual(result["updated_count"], 1)


if __name__ == "__main__":
    unittest.main()
