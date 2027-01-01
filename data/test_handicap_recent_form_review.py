from __future__ import annotations

import copy
import json
import os
import unittest
from unittest.mock import patch

import prediction_engine as pe


def match_data() -> dict:
    return {
        "match_id": "handicap-details-1", "issue": "20261220",
        "home_team": "主队", "away_team": "客队", "league": "测试联赛",
        "match_time": "2026-12-20 20:00:00", "collected_at": "2026-12-20 10:00:00",
        "recent_form_home": "主队近10场6胜2平2负，进20球失9球",
        "recent_form_away": "客队近10场3胜3平4负，进12球失15球",
        "home_away_form": "主场6胜2平2负，进20球失9球 | 客场3胜3平4负，进12球失15球",
        "asian_handicap_summary": "500亚盘单公司 初盘 0.90/主队让球半/0.95 -> 即时 0.88/主队让球半/0.98",
    }


def detailed_form() -> dict:
    details = {}
    for key, team, venue in (("home_recent", "主队", "all"), ("away_recent", "客队", "all"),
                             ("home_home", "主队", "home"), ("away_away", "客队", "away")):
        home = team if team == "主队" else "对手"
        away = "对手" if team == "主队" else team
        details[key] = {
            "team": team, "venue": venue, "source": "500.com/shuju#" + key,
            "records": [{"competition": "测试杯赛", "date": "2026-12-16",
                         "home_team": home, "away_team": away, "score": "2-1" if team == "主队" else "1-2",
                         "half_time": "1-0", "handicap": "-0.5", "result": "胜",
                         "handicap_result": "赢", "over_under": "大"}],
            "summary": {"count": 1, "wins": 1, "draws": 0, "losses": 0,
                        "goals_for": 2, "goals_against": 1, "goal_difference": 1, "win_rate": 100},
        }
    return details


class HandicapRecentFormReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = patch.dict(os.environ, {
            "LLM_REVIEW_ENABLED": "true", "COLLECTION_BASE_URL": "https://example.test/v1",
            "COLLECTION_APIKEY": "test-key", "COLLECTION_MODEL": "review-test",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def requests_for(self, row: dict):
        with patch("prediction_engine._request_review_response", side_effect=[
            {"content": '{"wdl":3,"reason":"胜平负独立依据"}'},
            {"content": '{"handicap_side":"away","reason":"让球独立依据"}'},
        ]) as request:
            result = pe.run_review_model_prediction(row, prediction_at="2026-12-20 12:00:00")
        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["handicap_recommended_side"], "away")
        self.assertEqual(result["handicap_line"], -1.5)
        prompts = [call.kwargs["messages"][1]["content"] for call in request.call_args_list]
        payloads = [json.loads(prompt.split("赛事采集数据：", 1)[1]) for prompt in prompts]
        return prompts, payloads

    def test_four_groups_are_sent_only_to_handicap_request(self) -> None:
        row = match_data()
        details = detailed_form()
        row["recent_form_details"] = json.dumps(details, ensure_ascii=False)
        prompts, payloads = self.requests_for(row)
        self.assertNotIn("recent_form_details", payloads[0])
        self.assertEqual(payloads[1]["recent_form_details"], details)
        self.assertIn("handicap_settlement_quote", payloads[1])
        self.assertIn("主队让球半", payloads[1]["handicap_settlement_quote"])
        self.assertNotIn("让球独立依据", prompts[0])

    def test_structured_detail_mapping_is_accepted(self) -> None:
        row = {**match_data(), "recent_form_details": detailed_form()}
        _, payloads = self.requests_for(row)
        self.assertEqual(payloads[1]["recent_form_details"], row["recent_form_details"])

    def test_empty_or_invalid_details_keep_original_summaries(self) -> None:
        for value in (None, "", "not-json", "[]", "null", "123", "{}"):
            with self.subTest(value=value):
                row = match_data()
                if value is not None:
                    row["recent_form_details"] = value
                _, payloads = self.requests_for(row)
                for payload in payloads:
                    self.assertNotIn("recent_form_details", payload)
                    self.assertEqual(payload["recent_form_home"], row["recent_form_home"])
                    self.assertEqual(payload["home_away_form"], row["home_away_form"])

    def test_prompt_explains_historical_handicap_and_team_perspectives(self) -> None:
        prompts, _ = self.requests_for({**match_data(), "recent_form_details": detailed_form()})
        for text in ("home_recent", "away_recent", "home_home", "away_away", "近5场",
                     "实际有效场次", "score/half_time", "result/handicap_result", "team",
                     "主队让球", "主队受让", "不重复加权", "handicap_settlement_quote"):
            self.assertIn(text, prompts[1])

    def test_other_model_and_final_strategy_outputs_do_not_change_handicap_prompt(self) -> None:
        row = {**match_data(), "recent_form_details": json.dumps(detailed_form(), ensure_ascii=False)}
        altered = {**copy.deepcopy(row), "predicted_score": "9-0", "score_model_lambda_home": 9.9,
                   "recommended_outcome": "away", "algo_recommended_outcome": "draw",
                   "final_home_prob": 0.99, "over_under_prediction": "under", "over_under_line": 9.5,
                   "handicap_recommended_side": "home", "handicap_recommendation": "主推",
                   "effective_recommendation": "主推", "effective_action_source": "other-strategy",
                   "actual_score": "9-9", "actual_result": "away"}
        original_prompts, _ = self.requests_for(row)
        changed_prompts, _ = self.requests_for(altered)
        self.assertEqual(original_prompts, changed_prompts)

    def test_details_do_not_change_win_draw_loss_request(self) -> None:
        original_prompts, _ = self.requests_for(match_data())
        added_prompts, _ = self.requests_for({**match_data(), "recent_form_details": detailed_form()})
        self.assertEqual(original_prompts[0], added_prompts[0])
        self.assertNotEqual(original_prompts[1], added_prompts[1])


if __name__ == "__main__":
    unittest.main()
