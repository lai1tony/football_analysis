import json
import os
import unittest
from unittest.mock import patch

import prediction_engine
from collection_service import extract_company_handicap_quotes


class HandicapPredictionSourceTests(unittest.TestCase):
    def test_unknown_source_line_is_never_saved_as_flat(self):
        for text in ("", "-", "暂停", "未知球", "0.625"):
            with self.subTest(text=text):
                html = f'''<table><tr class="tr1" xls="row" id="2"><td>1</td><td>立博</td><td>
                  <table class="pl_table_data">
                    <tr><td>0.88</td><td>{text}</td><td>0.98</td></tr>
                    <tr><td>0.90</td><td>平手</td><td>0.95</td></tr>
                  </table></td></tr></table>'''
                self.assertEqual(extract_company_handicap_quotes(html), [])

    def test_model_and_saved_run_use_one_available_prematch_quote(self):
        row = {
            "match_id": "M1", "issue": "26189", "home_team": "Home", "away_team": "Away",
            "match_time": "2026-12-24 23:30:00", "kickoff_at": "2026-12-24 23:30:00",
            "asian_handicap_summary": "亚盘平均 初盘 0.884/-0.625/0.845 -> 即时 0.884/-0.625/0.845",
        }
        snapshots = []
        for bookmaker, line, home, away, captured_at in (
            ("Bet365", 0.75, 0.79, 0.98, "2026-12-24 22:31:53"),
            ("威廉希尔", 0.5, 0.99, 0.81, "2026-12-24 22:31:53"),
            ("立博", -1.0, 0.67, 1.07, "2026-12-24 23:00:00"),
        ):
            for market_type in ("handicap", "handicap_opening"):
                snapshots.append({
                    "market_type": market_type, "bookmaker": bookmaker,
                    "captured_at": captured_at, "is_executable": 1,
                    "source_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
                    "handicap_line": line, "handicap_home_odds": home, "handicap_away_odds": away,
                })
        with (
            patch.dict(os.environ, {
                "LLM_REVIEW_ENABLED": "true", "COLLECTION_BASE_URL": "https://example.test",
                "COLLECTION_APIKEY": "test", "COLLECTION_MODEL": "test",
            }),
            patch.object(prediction_engine.collection_service, "list_odds_snapshots_for_match", return_value=snapshots),
            patch.object(prediction_engine, "_request_review_response", side_effect=[
                {"content": json.dumps({"wdl": 3, "reason": "主队赛果更优"})},
                {"content": json.dumps({"handicap_side": "away", "reason": "客队盘口更优"})},
            ]) as request,
            patch.object(prediction_engine, "save_prediction_run", return_value=1) as save,
            patch.object(prediction_engine, "supersede_pending_manual_reviews"),
        ):
            prediction_engine._predict_match_with_review_model(row, created_at="2026-12-24 22:40:00")
        prompt = request.call_args.kwargs["messages"][1]["content"]
        self.assertIn("主队受让半球/一球", prompt)
        self.assertNotIn("0.625", prompt)
        saved = save.call_args.args[0]
        self.assertEqual(saved["handicap_line"], 0.75)
        self.assertEqual(saved["handicap_home_odds"], 0.79)
        self.assertEqual(saved["handicap_away_odds"], 0.98)
        self.assertEqual(saved["handicap_recommended_side"], "away")

    def test_average_only_data_is_blocked_before_model_request(self):
        with (
            patch.dict(os.environ, {
                "LLM_REVIEW_ENABLED": "true", "COLLECTION_BASE_URL": "https://example.test",
                "COLLECTION_APIKEY": "test", "COLLECTION_MODEL": "test",
            }),
            patch.object(prediction_engine, "_request_review_response") as request,
        ):
            with self.assertRaisesRegex(RuntimeError, "真实单公司"):
                prediction_engine.run_review_model_prediction({
                    "asian_handicap_summary": "亚盘平均 初盘 0.9/-0.5/0.98 -> 即时 0.9/-0.5/0.98",
                })
        request.assert_not_called()

    def test_postkickoff_single_company_without_prematch_evidence_is_blocked(self):
        with (
            patch.dict(os.environ, {
                "LLM_REVIEW_ENABLED": "true", "COLLECTION_BASE_URL": "https://example.test",
                "COLLECTION_APIKEY": "test", "COLLECTION_MODEL": "test",
            }),
            patch.object(prediction_engine, "_request_review_response") as request,
        ):
            with self.assertRaisesRegex(RuntimeError, "赛前公司"):
                prediction_engine.run_review_model_prediction({
                    "match_id": "M1", "issue": "26189",
                    "match_time": "2026-12-24 23:30:00", "collected_at": "2026-12-24 23:30:09",
                    "asian_handicap_summary": "500亚盘单公司 初盘 0.9/主队受让半球/0.98 -> 即时 0.9/主队受让半球/一球/0.98",
                })
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
