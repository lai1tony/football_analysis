from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import collection_service as cs
import prediction_engine as pe
from test_over_under_collection import market_row
from test_over_under_prediction import match_data


class HistoricalOverUnderPredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        config = patch.dict(os.environ, {
            "COLLECTION_BASE_URL": "https://example.com/v1", "COLLECTION_APIKEY": "test-key",
            "COLLECTION_MODEL": "historical-test", "LLM_REVIEW_ENABLED": "true",
        })
        config.start()
        self.addCleanup(config.stop)
        self.row = match_data()
        self.row["collected_at"] = "2026-12-27 10:00:00"
        self.quote = json.loads(self.row["over_under_summary"])
        self.quote["captured_at"] = self.row["collected_at"]
        self.row["over_under_summary"] = json.dumps(self.quote)

    def test_historical_summary_uses_actual_company_line_and_water(self) -> None:
        html = '<table id="datatb">' + market_row() + "</table>"
        kwargs = {
            "captured_at": self.row["collected_at"], "kickoff_at": self.row["kickoff_at"],
            "source_url": self.quote["source_url"],
        }
        self.assertEqual(cs.build_over_under_summary(html, **kwargs), "")
        summary = cs.build_over_under_summary(html, **kwargs, allow_historical=True)
        self.assertEqual(cs.parse_over_under_summary(summary), {})
        quote = cs.parse_over_under_summary(summary, allow_historical=True)
        self.assertEqual(quote["bookmaker"], "立博")
        self.assertEqual(quote["current_line"], 2.75)
        self.assertEqual(quote["initial_line"], 2.5)
        self.assertEqual((quote["current_over_odds"], quote["current_under_odds"]), (0.83, 1.05))
        self.assertEqual(quote["captured_at"], self.row["collected_at"])

    def test_historical_parser_rejects_invalid_provenance_dates_and_quotes(self) -> None:
        for changes in (
            {"source": "estimated"}, {"bookmaker": "平均值"},
            {"source_url": "https://example.test/fenxi/daxiao-123.shtml"},
            {"source_url": "https://odds.500.com/fenxi/yazhi-123.shtml"},
            {"captured_at": "invalid"}, {"kickoff_at": ""},
            {"current_line": 2.6}, {"current_over_odds": 0}, {"current_under_odds": True},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(cs.parse_over_under_summary(
                    json.dumps({**self.quote, **changes}), allow_historical=True,
                ), {})

    def test_default_prediction_still_rejects_post_match_quotes(self) -> None:
        with patch("prediction_engine._request_review_response") as request:
            result = pe.run_review_model_over_under_prediction(self.row, prediction_at="2026-12-27 12:00:00")
        self.assertEqual(result["status"], "skipped")
        request.assert_not_called()

    def test_historical_prediction_uses_real_line_and_excludes_settlement_labels(self) -> None:
        with patch("prediction_engine._request_review_response", return_value={
            "content": '{"over_under":"under","reason":"根据真实盘口和近期状态复盘"}',
        }) as request:
            result = pe.run_review_model_over_under_prediction(
                self.row, prediction_at="2026-12-27 12:00:00", allow_historical=True,
            )
        self.assertEqual((result["status"], result["prediction"], result["line"]), ("completed", "under", 2.75))
        request.assert_called_once()
        prompt = request.call_args.kwargs["messages"][1]["content"]
        self.assertIn("2.75", prompt)
        for field in ("actual_result", "actual_score", "recommended_outcome", "handicap_recommended_side", "predicted_score"):
            self.assertNotIn(field, prompt)

    def test_historical_prediction_rejects_future_matches_quotes_and_wrong_source(self) -> None:
        for changes, row_changes in (
            ({"captured_at": "2026-12-27 13:00:00"}, {}),
            ({"kickoff_at": "2026-12-28 20:00:00"}, {"kickoff_at": "2026-12-28 20:00:00"}),
            ({"captured_at": "invalid"}, {}),
            ({"source_url": "https://odds.500.com/fenxi/daxiao-456.shtml"}, {}),
        ):
            row = {**self.row, **row_changes, "over_under_summary": json.dumps({**self.quote, **changes})}
            with self.subTest(changes=changes), patch("prediction_engine._request_review_response") as request:
                result = pe.run_review_model_over_under_prediction(
                    row, prediction_at="2026-12-27 12:00:00", allow_historical=True,
                )
                self.assertEqual(result["status"], "skipped")
                self.assertEqual(result["prediction"], "")
                request.assert_not_called()

    def test_historical_orchestration_sends_three_isolated_requests_and_saves_totals(self) -> None:
        with (
            patch("prediction_engine.collection_service.list_odds_snapshots_for_match", return_value=[]),
            patch("prediction_engine.save_prediction_run", return_value=7) as save,
            patch("prediction_engine.supersede_pending_manual_reviews"),
            patch("prediction_engine._request_review_response", side_effect=[
                {"content": '{"wdl":3,"reason":"独立胜平负依据"}'},
                {"content": '{"handicap_side":"away","reason":"独立让球依据"}'},
                {"content": '{"over_under":"under","reason":"独立大小球依据"}'},
            ]) as request,
        ):
            result = pe._predict_match_with_review_model(self.row, created_at="2026-12-27 12:00:00")
        self.assertEqual(request.call_count, 3)
        payload = save.call_args.args[0]
        self.assertEqual(payload["strategy_version"], "review_model_post_match_v1")
        self.assertEqual(payload["over_under_prediction_status"], "completed")
        self.assertEqual(payload["over_under_prediction"], "under")
        self.assertEqual(payload["over_under_line"], 2.75)
        self.assertEqual(payload["recommended_outcome"], "home")
        self.assertEqual(payload["handicap_recommended_side"], "away")
        self.assertEqual(result["execution_status"], "historical_analysis")


if __name__ == "__main__":
    unittest.main()
