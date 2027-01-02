from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import prediction_engine


class ReviewPredictionIsolationTests(unittest.TestCase):
    def test_wdl_and_handicap_have_independent_requests_and_reasons(self) -> None:
        row = {
            "match_id": "isolation-1",
            "issue": "20261220",
            "match_time": "2026-12-20 20:00:00",
            "collected_at": "2026-12-20 10:00:00",
            "home_team": "主队",
            "away_team": "客队",
            "recent_form_home": "主队近期状态",
            "asian_handicap_summary": (
                "500亚盘单公司 初盘 0.90/主队让球半/0.95"
                " -> 即时 0.88/主队让球半/0.98"
            ),
            "actual_result": "home",
            "final_home_prob": 0.99,
            "algo_recommended_outcome": "DO_NOT_SEND",
            "predicted_score": "DO_NOT_SEND",
        }
        wdl_raw = json.dumps({"wdl": 3, "reason": "WDL_ONLY_REASON_主队小胜"}, ensure_ascii=False)
        handicap_raw = json.dumps({"handicap_side": "away", "reason": "AH_ONLY_REASON_客队受让赢盘"}, ensure_ascii=False)
        with (
            patch.dict(os.environ, {
                "LLM_REVIEW_ENABLED": "true",
                "COLLECTION_BASE_URL": "https://example.test/v1",
                "COLLECTION_APIKEY": "test-key",
                "COLLECTION_MODEL": "test-model",
            }),
            patch("prediction_engine._request_review_response", side_effect=[
                {"content": wdl_raw}, {"content": handicap_raw},
            ]) as request,
        ):
            result = prediction_engine.run_review_model_prediction(row)

        self.assertEqual(request.call_count, 2)
        wdl_messages = request.call_args_list[0].kwargs["messages"]
        handicap_messages = request.call_args_list[1].kwargs["messages"]
        for messages in (wdl_messages, handicap_messages):
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            prompt = json.dumps(messages, ensure_ascii=False)
            self.assertNotIn("DO_NOT_SEND", prompt)
            self.assertNotIn("actual_result", prompt)
            self.assertNotIn("final_home_prob", prompt)
        wdl_prompt = wdl_messages[1]["content"]
        handicap_prompt = handicap_messages[1]["content"]
        self.assertNotIn("asian_handicap_summary", wdl_prompt)
        self.assertNotIn("handicap_side", wdl_prompt)
        self.assertIn("asian_handicap_summary", handicap_prompt)
        self.assertNotIn("WDL_ONLY_REASON", handicap_prompt)
        self.assertNotIn('"wdl"', handicap_prompt)
        self.assertEqual(result["recommended_outcome"], "home")
        self.assertEqual(result["handicap_recommended_side"], "away")
        self.assertEqual(result["handicap_line"], -1.5)
        self.assertEqual(result["wdl_reason"], "WDL_ONLY_REASON_主队小胜")
        self.assertEqual(result["handicap_reason"], "AH_ONLY_REASON_客队受让赢盘")
        self.assertEqual(result["wdl_raw"], wdl_raw)
        self.assertEqual(result["handicap_raw"], handicap_raw)
        self.assertEqual(json.loads(result["raw"]), {
            "outcome": wdl_raw, "handicap": handicap_raw, "historical_analysis": False,
        })

    def test_handicap_request_and_result_are_unchanged_when_wdl_changes(self) -> None:
        row = {
            "match_id": "isolation-2", "issue": "20261220",
            "match_time": "2026-12-20 20:00:00", "collected_at": "2026-12-20 10:00:00",
            "home_team": "主队", "away_team": "客队",
            "asian_handicap_summary": "500亚盘单公司 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98",
        }
        handicap_messages = []
        for code in (3, 1, 0):
            with (
                self.subTest(code=code),
                patch.dict(os.environ, {
                    "LLM_REVIEW_ENABLED": "true", "COLLECTION_BASE_URL": "https://example.test/v1",
                    "COLLECTION_APIKEY": "test-key", "COLLECTION_MODEL": "test-model",
                }),
                patch("prediction_engine._request_review_response", side_effect=[
                    {"content": json.dumps({"wdl": code, "reason": f"ONLY_WDL_{code}"})},
                    {"content": json.dumps({"handicap_side": "away", "reason": "客队盘口更优"})},
                ]) as request,
            ):
                result = prediction_engine.run_review_model_prediction(row)
            self.assertEqual(request.call_count, 2)
            handicap_messages.append(request.call_args_list[1].kwargs["messages"])
            self.assertEqual(result["handicap_recommended_side"], "away")
            self.assertEqual(result["handicap_reason"], "客队盘口更优")
        self.assertEqual(handicap_messages[0], handicap_messages[1])
        self.assertEqual(handicap_messages[1], handicap_messages[2])

    def test_invalid_or_cross_task_output_never_saves_a_prediction(self) -> None:
        row = {
            "match_id": "isolation-3", "issue": "20261220",
            "match_time": "2026-12-20 20:00:00", "collected_at": "2026-12-20 10:00:00",
            "home_team": "主队", "away_team": "客队",
            "asian_handicap_summary": "500亚盘单公司 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98",
        }
        invalid_outputs = (
            ("outcome", {"wdl": 3, "handicap_side": "away", "reason": "混合两类结果"}),
            ("outcome", {"wdl": True, "reason": "非法编码"}),
            ("outcome", {"wdl": 2, "reason": "非法编码"}),
            ("outcome", {"wdl": 3, "reason": ""}),
            ("outcome", {"wdl": 3, "reason": None}),
            ("handicap", {"handicap_side": "away", "wdl": 3, "reason": "混合两类结果"}),
            ("handicap", {"handicap_side": "draw", "reason": "非法方向"}),
            ("handicap", {"handicap_side": "away", "reason": "  "}),
            ("handicap", {"handicap_side": "away", "reason": 3}),
        )
        for dimension, invalid in invalid_outputs:
            responses = [{"content": json.dumps(invalid)}]
            if dimension == "handicap":
                responses.insert(0, {"content": json.dumps({"wdl": 3, "reason": "主队赛果更优"})})
            with (
                self.subTest(dimension=dimension, invalid=invalid),
                patch.dict(os.environ, {
                    "LLM_REVIEW_ENABLED": "true", "COLLECTION_BASE_URL": "https://example.test/v1",
                    "COLLECTION_APIKEY": "test-key", "COLLECTION_MODEL": "test-model",
                }),
                patch("prediction_engine.init_db"),
                patch("prediction_engine.expire_pending_manual_reviews"),
                patch("prediction_engine.get_match_analysis", return_value=row),
                patch("prediction_engine.get_collection_failure_reason", return_value=""),
                patch.object(prediction_engine.collection_service, "list_odds_snapshots_for_match", return_value=[]),
                patch("prediction_engine._request_review_response", side_effect=responses) as request,
                patch("prediction_engine.save_prediction_run") as save,
            ):
                with self.assertRaises(RuntimeError):
                    prediction_engine.predict_match(row["match_id"])
            self.assertEqual(request.call_count, 1 if dimension == "outcome" else 2)
            save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
