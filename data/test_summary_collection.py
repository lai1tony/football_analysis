from __future__ import annotations

import json
import unittest
from contextlib import ExitStack
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import collection_service


class SummaryCollectionTests(unittest.TestCase):
    _MATCH = {
        "match_id": "M1",
        "issue": "20261220",
        "league": "测试联赛",
        "match_no": "1",
        "match_time": "2026-12-20 20:00:00",
        "home_team": "主队",
        "away_team": "客队",
        "shuju_url": "https://example.com/shuju",
        "ouzhi_url": "https://example.com/ouzhi",
        "touzhu_url": "https://example.com/touzhu",
        "yazhi_url": "https://example.com/yazhi",
    }

    def _collect_with_summary_responses(
        self,
        responses,
        supplement,
        *,
        summary_model_configured=True,
        recent_forms=("主队近期状态", ""),
        match=None,
        asian_handicap_summaries=None,
    ):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.dict(
                "os.environ",
                {
                    "OPENAI_BASE_URL": "https://example.com/v1" if summary_model_configured else "",
                    "OPENAI_API_KEY": "test-key" if summary_model_configured else "",
                    "OPENAI_MODEL_RESEARCH": "summary-model" if summary_model_configured else "",
                },
            )
        )
        stack.enter_context(patch("collection_service.get_match", return_value=match or self._MATCH))
        stack.enter_context(
            patch(
                "collection_service.fetch_html_batch",
                return_value={"shuju": "", "ouzhi": "", "touzhu": "", "yazhi": ""},
            )
        )
        stack.enter_context(patch("collection_service.extract_recent_forms", return_value=recent_forms))
        stack.enter_context(
            patch("collection_service.extract_h2h", return_value="双方暂无交战历史")
        )
        stack.enter_context(
            patch(
                "collection_service.extract_lineup_notes",
                return_value="页面含预计阵容模块，可结合临场信息再人工复核伤停",
            )
        )
        stack.enter_context(
            patch(
                "collection_service.extract_strength_snapshots",
                return_value={"elo_home": "", "elo_away": "", "source_url": "", "note": ""},
            )
        )
        stack.enter_context(
            patch(
                "collection_service.extract_home_away_form",
                return_value="主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            )
        )
        stack.enter_context(
            patch("collection_service.build_odds_summary", return_value="初赔 2.10/3.20/3.80 -> 即时 2.05/3.25/3.90")
        )
        handicap_summary_builder = stack.enter_context(
            patch(
                "collection_service.build_asian_handicap_summary",
                side_effect=asian_handicap_summaries,
                return_value="亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98",
            )
        )
        stack.enter_context(patch(
            "collection_service.build_asian_handicap_summary_from_quotes",
            side_effect=handicap_summary_builder,
        ))
        stack.enter_context(patch("collection_service.build_betting_ratio_summary", return_value=""))
        stack.enter_context(
            patch("collection_service.extract_motivation", return_value="赛程正常")
        )
        stack.enter_context(
            patch(
                "collection_service.supplement_injury_or_lineup_notes",
                return_value=SimpleNamespace(
                    notes="页面含预计阵容模块，可结合临场信息再人工复核伤停",
                    source_links=[],
                    source_labels=[],
                    remarks=[],
                    structured_data={},
                ),
            )
        )
        stack.enter_context(patch("collection_service._fallback_ouzhi_url", return_value=""))
        stack.enter_context(patch("collection_service.update_match_kickoff_at"))
        stack.enter_context(patch("collection_service.extract_company_odds_quotes", return_value=[]))
        stack.enter_context(patch("collection_service.extract_company_handicap_quotes", return_value=[]))
        stack.enter_context(patch("collection_service.save_odds_snapshots"))
        stack.enter_context(patch("collection_service.list_odds_snapshots_for_match", return_value=[]))
        stack.enter_context(patch("collection_service.fetch_html", return_value="rendered yazhi page"))
        stack.enter_context(patch("collection_service.get_match_analysis", return_value=None))
        def apply_strategy(match, analysis, *, missing_fields=None, **_kwargs):
            if missing_fields is not None:
                supplement(match, analysis, [
                    f"{title}/{label}"
                    for title, field, label in collection_service.required_dimension_fields()
                    if field in missing_fields
                ])

        stack.enter_context(patch("collection_service.apply_unified_collection_strategy", side_effect=apply_strategy))
        stack.enter_context(
            patch(
                "collection_service.request_openai_compatible_chat",
                side_effect=[
                    response
                    if isinstance(response, BaseException)
                    else {"content": json.dumps(response, ensure_ascii=False)}
                    for response in responses
                ],
            )
        )
        stack.enter_context(
            patch(
                "collection_service.build_feature_snapshot",
                side_effect=lambda data, **_kwargs: {
                    "match_id": data["match_id"],
                    "recent_form_home": data.get("recent_form_home", ""),
                    "recent_form_away": data.get("recent_form_away", ""),
                    "asian_handicap_summary": data.get("asian_handicap_summary", ""),
                },
            )
        )
        save_analysis = stack.enter_context(patch("collection_service.save_analysis"))
        save_snapshot = stack.enter_context(patch("collection_service.save_feature_snapshot"))
        result = collection_service.collect_match("M1")
        return result, save_analysis, save_snapshot

    def test_collected_match_data_excludes_results_and_prediction_fields(self) -> None:
        collected = collection_service.collected_match_data(
            {
                "match_id": "M1",
                "issue": "20261220",
                "league": "测试联赛",
                "kickoff_at": "2026-12-21 00:30:00",
                "home_team": "主队",
                "away_team": "客队",
                "recent_form_home": "近况",
                "asian_handicap_summary": "亚盘数据",
                "actual_result": "home",
                "actual_score": "2-0",
                "recommendation": "主推",
                "final_home_prob": 0.7,
            }
        )

        self.assertEqual(collected["match_id"], "M1")
        self.assertEqual(collected["home_team"], "主队")
        self.assertEqual(collected["kickoff_at"], "2026-12-21 00:30:00")
        self.assertEqual(collected["recent_form_home"], "近况")
        self.assertEqual(collected["asian_handicap_summary"], "亚盘数据")
        self.assertNotIn("actual_result", collected)
        self.assertNotIn("actual_score", collected)
        self.assertNotIn("recommendation", collected)
        self.assertNotIn("final_home_prob", collected)

    def test_handicap_summary_can_be_built_from_company_quotes(self) -> None:
        summary = collection_service.build_asian_handicap_summary_from_quotes(
            [
                {
                    "bookmaker": "立博",
                    "initial_home_odds": 0.91,
                    "initial_line": -0.25,
                    "initial_away_odds": 0.88,
                    "current_home_odds": 0.82,
                    "current_line": -0.5,
                    "current_away_odds": 1.02,
                },
                {
                    "bookmaker": "Bet365",
                    "initial_home_odds": 0.90,
                    "initial_line": -0.25,
                    "initial_away_odds": 0.90,
                    "current_home_odds": 0.85,
                    "current_line": -0.5,
                    "current_away_odds": 1.00,
                },
            ],
            captured_at="2026-12-20 20:00:00",
            kickoff_at="2026-12-20 21:00:00",
        )

        self.assertTrue(collection_service.has_parseable_asian_handicap_summary(summary))
        self.assertIn("有效公司=2", summary)
        self.assertIn("立博", summary)

    def test_handicap_summary_uses_only_paired_executable_prematch_snapshots(self) -> None:
        snapshots = []
        for bookmaker in ("立博", "Bet365"):
            for market_type, line, home_odds, away_odds in (
                ("handicap_opening", -0.25, 0.91, 0.88),
                ("handicap", -0.5, 0.82, 1.02),
            ):
                snapshots.append(
                    {
                        "market_type": market_type,
                        "bookmaker": bookmaker,
                        "captured_at": "2026-12-20 20:00:00",
                        "handicap_line": line,
                        "handicap_home_odds": home_odds,
                        "handicap_away_odds": away_odds,
                        "source_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
                        "is_executable": 1,
                    }
                )
        snapshots.extend(
            [
                {
                    "market_type": "handicap",
                    "bookmaker": "皇冠",
                    "captured_at": "2026-12-20 21:10:00",
                    "handicap_line": -0.75,
                    "handicap_home_odds": 0.90,
                    "handicap_away_odds": 1.00,
                    "source_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
                    "is_executable": 0,
                },
                {
                    "market_type": "handicap",
                    "bookmaker": "易胜博",
                    "captured_at": "2026-12-20 20:00:00",
                    "handicap_line": -0.5,
                    "handicap_home_odds": 0.82,
                    "handicap_away_odds": 1.02,
                    "source_url": "https://odds.500.com/fenxi/yazhi-M1.shtml",
                    "is_executable": 1,
                },
            ]
        )

        summary = collection_service.build_asian_handicap_summary_from_snapshots(
            snapshots,
            kickoff_at="2026-12-20 21:00:00",
        )

        self.assertTrue(collection_service.has_parseable_asian_handicap_summary(summary))
        self.assertIn("有效公司=2", summary)
        self.assertNotIn("皇冠", summary)
        self.assertNotIn("易胜博", summary)

    def test_summary_model_review_accepts_only_missing_required_dimension_fields(self) -> None:
        response = {
            "missing_fields": [
                "recent_form_away",
                "elo_home",
                "injury_or_lineup_notes",
                "head_to_head_summary",
                "recommendation",
                "unknown_field",
            ],
            "reason": "客队近期状态为空",
        }

        with (
            patch.dict(
                "os.environ",
                {
                    "OPENAI_BASE_URL": "https://example.com/v1",
                    "OPENAI_API_KEY": "test-key",
                    "OPENAI_MODEL_RESEARCH": "summary-model",
                },
            ),
            patch(
                "collection_service.request_openai_compatible_chat",
                return_value={"content": json.dumps(response, ensure_ascii=False)},
            ) as mock_request,
        ):
            review = collection_service.review_collected_match_data(
                {
                    "match_id": "M1",
                    "issue": "20261220",
                    "league": "测试联赛",
                    "home_team": "主队",
                    "away_team": "客队",
                },
                {
                    "recent_form_away": "",
                    "elo_home": "",
                    "asian_handicap_summary": "亚盘数据",
                },
            )

        self.assertEqual(review["status"], "completed")
        self.assertEqual(review["missing_fields"], ["recent_form_away"])
        self.assertNotIn("response_format", mock_request.call_args.kwargs)
        self.assertEqual(mock_request.call_args.kwargs["max_retries"], 3)

    def test_summary_review_ignores_optional_head_to_head_missing(self) -> None:
        review_response = {
            "missing_fields": ["head_to_head_summary"],
            "reason": "交锋日期晚于比赛日期",
        }
        cases = (
            ("近3次交锋：2026-01-31 主队 3-1 客队", []),
            ("近3次交锋：2027-01-31 主队 3-1 客队", []),
        )

        with patch.dict(
            "os.environ",
            {
                "OPENAI_BASE_URL": "https://example.com/v1",
                "OPENAI_API_KEY": "test-key",
                "OPENAI_MODEL_RESEARCH": "summary-model",
            },
        ):
            for summary, expected_missing in cases:
                with patch(
                    "collection_service.request_openai_compatible_chat",
                    return_value={"content": json.dumps(review_response, ensure_ascii=False)},
                ) as mock_request:
                    review = collection_service.review_collected_match_data(
                        {
                            "match_id": "M1",
                            "issue": "20261220",
                            "league": "测试联赛",
                            "match_time": "12-21 00:30",
                            "kickoff_at": "2026-12-21 00:30:00",
                            "home_team": "主队",
                            "away_team": "客队",
                        },
                        {"head_to_head_summary": summary},
                    )

                self.assertEqual(review["missing_fields"], expected_missing)
                prompt = mock_request.call_args.kwargs["messages"][1]["content"]
                self.assertIn("2026-12-21 00:30:00", prompt)

        self.assertEqual(
            collection_service._summary_review_missing_dimensions(
                {"missing_fields": ["head_to_head_summary"]}
            ),
            [],
        )

    def test_summary_model_review_falls_back_when_not_configured(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "OPENAI_BASE_URL": "",
                "OPENAI_API_KEY": "",
                "OPENAI_MODEL_RESEARCH": "",
            },
        ):
            review = collection_service.review_collected_match_data({}, {})

        self.assertEqual(review["status"], "skipped")
        self.assertEqual(review["missing_fields"], [])

    def test_missing_dimension_labels_preserve_slashes_in_field_names(self) -> None:
        self.assertEqual(
            collection_service.missing_dimension_fields(
                [
                    "维度二：近期动态/伤停/阵容",
                    "维度二：近期动态/战意/赛程",
                ]
            ),
            ["injury_or_lineup_notes", "motivation_or_schedule_notes"],
        )

    def test_collect_match_rechecks_after_repair_and_builds_final_snapshot(self) -> None:
        def supplement(_match, analysis, missing_dimensions):
            self.assertIn("维度一：基础实力/客队近期状态", missing_dimensions)
            analysis["recent_form_away"] = "补采后客队近期状态"

        result, save_analysis, save_snapshot = self._collect_with_summary_responses(
            [
                {"missing_fields": ["recent_form_away"], "reason": "客队近期状态为空"},
                {"missing_fields": [], "reason": "三个维度完整"},
            ],
            supplement,
        )

        self.assertEqual(result["collection_status"], "success", result["missing_required_dimensions"])
        self.assertEqual(result["missing_required_dimensions"], [])
        self.assertIn("summary_review.status=completed; missing_fields=none", result["collection_quality_summary"])
        self.assertEqual(result["recent_form_away"], "补采后客队近期状态")
        self.assertEqual(save_analysis.call_args.args[0]["recent_form_away"], "补采后客队近期状态")
        self.assertEqual(save_snapshot.call_args.args[0]["recent_form_away"], "补采后客队近期状态")

    def test_summary_review_automatically_repairs_missing_asian_handicap(self) -> None:
        match = {
            **self._MATCH,
            "issue": "20990103",
            "match_time": "2099-01-03 20:00:00",
        }
        def unexpected_generic_supplement(_match, _analysis, missing_dimensions):
            self.fail(f"亚盘修复后仍触发通用补采：{missing_dimensions}")

        result, save_analysis, save_snapshot = self._collect_with_summary_responses(
            [
                {"missing_fields": ["asian_handicap_summary"], "reason": "让球亚盘变化缺失"},
                {"missing_fields": [], "reason": "复核通过"},
            ],
            unexpected_generic_supplement,
            match=match,
            recent_forms=("主队近期状态", "客队近期状态"),
            asian_handicap_summaries=[
                "",
                "亚盘平均 初盘 0.90/半球/0.95 -> 即时 0.88/半球/0.98",
            ],
        )

        self.assertEqual(result["collection_status"], "success", result["remarks"])
        self.assertEqual(result["missing_required_dimensions"], [])
        self.assertIn("亚盘平均 初盘", result["asian_handicap_summary"])
        self.assertIn("摘要复核亚盘自动修复成功", result["remarks"])
        self.assertIn("summary_review.status=completed; missing_fields=none", result["collection_quality_summary"])
        self.assertEqual(save_analysis.call_args.args[0]["asian_handicap_summary"], result["asian_handicap_summary"])
        self.assertEqual(save_snapshot.call_args.args[0]["asian_handicap_summary"], result["asian_handicap_summary"])

    def test_summary_review_replaces_nonempty_field_it_marks_invalid(self) -> None:
        def supplement(_match, analysis, missing_dimensions):
            self.assertIn("维度一：基础实力/主队近期状态", missing_dimensions)
            self.assertEqual(analysis["recent_form_home"], "")
            analysis["recent_form_home"] = "外部来源补采后的主队近期状态"

        result, save_analysis, save_snapshot = self._collect_with_summary_responses(
            [
                {"missing_fields": ["recent_form_home"], "reason": "字段内容明显无效"},
                {"missing_fields": [], "reason": "复核通过"},
            ],
            supplement,
            recent_forms=("无效旧内容", "客队近期状态"),
        )

        self.assertEqual(result["collection_status"], "success")
        self.assertEqual(result["recent_form_home"], "外部来源补采后的主队近期状态")
        self.assertEqual(save_analysis.call_args.args[0]["recent_form_home"], "外部来源补采后的主队近期状态")
        self.assertEqual(save_snapshot.call_args.args[0]["recent_form_home"], "外部来源补采后的主队近期状态")

    def test_unconfigured_summary_model_marks_complete_data_unreviewed_without_blocking_prediction(self) -> None:
        result, _save_analysis, _save_snapshot = self._collect_with_summary_responses(
            [],
            lambda *_args: None,
            summary_model_configured=False,
            recent_forms=("主队近期状态", "客队近期状态"),
        )

        self.assertEqual(result["collection_status"], "unreviewed")
        self.assertEqual(result["status_level"], "warning")
        self.assertIn("摘要模型未复核", result["status_message"])
        self.assertTrue(str(result["remarks"]).startswith("摘要模型未复核：摘要模型复核未完成："))
        self.assertEqual(collection_service.get_collection_failure_reason(result), "")
        self.assertIn("摘要模型未配置", collection_service.get_summary_review_unavailable_reason(result))

    def test_rerun_summary_review_repairs_missing_prematch_fields_from_500_html(self) -> None:
        kickoff = "2099-12-20 20:00:00"
        fields = [
            "recent_form_home",
            "recent_form_away",
            "home_away_form",
            "head_to_head_summary",
        ]
        saved_row = {
            **self._MATCH,
            "shuju_url": "https://odds.500.com/fenxi/shuju-M1.shtml",
            "match_time": kickoff,
            "kickoff_at": kickoff,
            "collected_at": "2099-12-20 18:00:00",
            "remarks": "采集失败：摘要模型复核未通过：旧结果",
            "collection_quality_summary": "",
        }
        saved_row.update(
            {field: "有效采集数据" for _title, field, _label in collection_service.required_dimension_fields()}
        )
        saved_row.update(
            {
                "recent_form_home": "",
                "recent_form_away": "",
                "home_away_form": "",
                "head_to_head_summary": "",
                "asian_handicap_summary": "初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98",
            }
        )
        html = """
        <div id="team_zhanji1_1"><p class="record_msg">近10场 5胜2平3负，进15球失12球，胜率50%，赢盘率60%，大球率40%</p></div>
        <div id="team_zhanji1_0"><p class="record_msg">近10场 4胜3平3负，进12球失10球，胜率40%，赢盘率50%，大球率30%</p></div>
        <div id="shuju-standings">
          <div class="team_a"><table class="pub_table"><tr><td>主场</td><td>10</td><td>6</td><td>2</td><td>2</td><td>18</td><td>8</td><td>0</td><td>0</td><td>0</td><td>60%</td></tr></table></div>
          <div class="team_b"><table class="pub_table"><tr><td>客场</td><td>10</td><td>3</td><td>3</td><td>4</td><td>12</td><td>14</td><td>0</td><td>0</td><td>0</td><td>30%</td></tr></table></div>
        </div>
        <div id="team_jiaozhan"><span class="his_info">双方近 3 次交战 2胜0平1负，进5球失4球</span></div>
        """

        expected = {
            "recent_form_home": "近10场 5胜2平3负，进15球失12球，胜率50%，赢盘率60%，大球率40%",
            "recent_form_away": "近10场 4胜3平3负，进12球失10球，胜率40%，赢盘率50%，大球率30%",
            "home_away_form": "主场 10场 6胜2平2负，进18球失8球，胜率60% | 客场 10场 3胜3平4负，进12球失14球，胜率30%",
            "head_to_head_summary": "近3次交锋 2胜0平1负，进5球失4球",
        }
        before = datetime(2099, 12, 20, 18)
        for case in ("complete", "no_history", "partial", "empty_page", "fetch_error", "dry_run", "kickoff_during_fetch", "unknown_kickoff"):
            with self.subTest(case=case):
                row = dict(saved_row)
                row["collection_quality_summary"] = "\n".join(
                    f"{'dim2_dynamics' if field == 'head_to_head_summary' else 'dim1_strength'}.{field}: status=missing; stage=anysearch"
                    for field in fields
                )
                page = html
                if case == "no_history":
                    page = html.replace("双方近 3 次交战 2胜0平1负，进5球失4球", "双方暂无交战历史")
                elif case == "partial":
                    page = '<div id="team_zhanji1_1"><p class="record_msg">近10场 5胜2平3负，进15球失12球，胜率50%，赢盘率60%，大球率40%</p></div>'
                elif case == "empty_page":
                    page = "<html>安全校验</html>"
                elif case == "unknown_kickoff":
                    row.update({"kickoff_at": "", "match_time": ""})

                def review(_match, analysis):
                    missing = [field for field in fields if not analysis.get(field)]
                    return {"status": "completed", "missing_fields": missing, "reason": "复核完成"}

                with (
                    patch.dict("os.environ", {"FOOTBALL_SKIP_EXTERNAL_SUPPLEMENT": "", "FOOTBALL_SKIP_PLAYWRIGHT_FIELD_FALLBACK": ""}),
                    patch("collection_service.datetime", wraps=datetime) as clock,
                    patch("collection_service.list_matches_by_issue", return_value=[row, {**row, "match_id": "UNSELECTED"}]),
                    patch("collection_service.get_match_analysis", return_value=row) as get_analysis,
                    patch("collection_service.review_collected_match_data", side_effect=review) as review_model,
                    patch("collection_service.fetch_html", return_value=page, side_effect=RuntimeError("offline") if case == "fetch_error" else None) as fetch,
                    patch("collection_service.save_analysis") as save_analysis,
                    patch("collection_service.build_feature_snapshot", return_value={"match_id": "M1"}) as build_snapshot,
                    patch("collection_service.save_feature_snapshot") as save_snapshot,
                ):
                    clock.now.side_effect = [before, datetime(2099, 12, 20, 20) if case == "kickoff_during_fetch" else before]
                    result = collection_service.rerun_summary_review("20261220", match_ids=["M1"], dry_run=case == "dry_run")

                get_analysis.assert_called_once_with("M1")
                complete = case in {"complete", "no_history"}
                repaired = complete or case == "partial"
                self.assertEqual(result["counts"]["success"], int(complete))
                self.assertEqual(review_model.call_count, 2 if repaired else 1)
                if case in {"dry_run", "unknown_kickoff"}:
                    fetch.assert_not_called()
                else:
                    fetch.assert_called_once_with(row["shuju_url"], backend="playwright-cli")
                self.assertEqual(save_snapshot.call_count, int(repaired))
                self.assertEqual(build_snapshot.call_count, int(repaired))
                if case == "dry_run":
                    save_analysis.assert_not_called()
                    continue
                saved = save_analysis.call_args.args[0]
                for field in fields:
                    value = expected[field] if complete or (case == "partial" and field == "recent_form_home") else ""
                    if case == "no_history" and field == "head_to_head_summary":
                        value = "双方暂无交战历史"
                    self.assertEqual(saved[field], value)
                if repaired:
                    self.assertIn("source=500.com/shuju", saved["collection_quality_summary"])
                    self.assertIn("captured_at=2099-12-20 18:00:00", saved["collection_quality_summary"])
                    self.assertIn(row["shuju_url"], saved["media_source_links"])
                if not complete:
                    self.assertIn("采集失败：摘要模型复核未通过", saved["remarks"])

    def test_rerun_summary_review_does_not_fetch_current_data_for_finished_match(self) -> None:
        kickoff = "2026-12-19 23:00:00"
        fields = [
            "recent_form_home",
            "recent_form_away",
            "home_away_form",
            "head_to_head_summary",
        ]
        saved_row = {
            **self._MATCH,
            "match_time": kickoff,
            "kickoff_at": kickoff,
            "collected_at": "2026-12-22 22:31:59",
            "remarks": "采集失败：摘要模型复核未通过：旧结果",
            "collection_quality_summary": "",
        }
        saved_row.update(
            {field: "有效采集数据" for _title, field, _label in collection_service.required_dimension_fields()}
        )
        saved_row.update({field: "" for field in fields})
        saved_row["asian_handicap_summary"] = "初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98"

        def review(_match, analysis):
            missing = [field for field in fields if not analysis.get(field)]
            return {"status": "completed", "missing_fields": missing, "reason": "赛前字段缺失"}

        with (
            patch("collection_service.list_matches_by_issue", return_value=[saved_row]),
            patch("collection_service.get_match_analysis", return_value=saved_row),
            patch("collection_service.review_collected_match_data", side_effect=review),
            patch("collection_service.fetch_html") as fetch,
            patch("collection_service.save_analysis") as save_analysis,
        ):
            result = collection_service.rerun_summary_review("26187")

        fetch.assert_not_called()
        self.assertEqual(result["counts"]["failed"], 1)
        self.assertEqual(result["results"][0]["missing_required_dimensions"], [
            "维度一：基础实力/主队近期状态",
            "维度一：基础实力/客队近期状态",
            "维度一：基础实力/主客场表现",
        ])
        self.assertTrue(save_analysis.called)

    def test_rerun_summary_review_uses_saved_rows_and_clears_old_review_failure(self) -> None:
        saved_row = {
            **self._MATCH,
            "collected_at": "2026-12-20 10:00:00",
            "remarks": "采集失败：摘要模型复核未通过：旧复核结果",
            "collection_quality_summary": (
                "strategy: primary -> playwright-cli -> anysearch\n"
                "summary_review.status=completed; missing_fields=recent_form_home"
            ),
            "elo_home": "100",
            "elo_away": "100",
            "recent_form_home": "主队近期状态",
            "recent_form_away": "客队近期状态",
            "home_away_form": "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球",
            "head_to_head_summary": "双方暂无交战历史",
            "injury_or_lineup_notes": "",
            "motivation_or_schedule_notes": "赛程正常",
            "european_odds_movement_summary": "初赔 2.10/3.20/3.80 -> 即时 2.05/3.25/3.90",
            "asian_handicap_summary": "初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98",
            "betting_ratio_summary": "",
            "betting_heat_summary": "",
            "market_value_summary": "",
            "media_source_links": "",
            "collected_sources": "",
        }
        with (
            patch("collection_service.list_matches_by_issue", return_value=[saved_row]),
            patch("collection_service.get_match_analysis", return_value=saved_row),
            patch(
                "collection_service.review_collected_match_data",
                return_value={"status": "completed", "missing_fields": [], "reason": "复核通过"},
            ),
            patch("collection_service.save_analysis") as save_analysis,
        ):
            result = collection_service.rerun_summary_review("20261220")

        self.assertEqual(result["counts"]["success"], 1)
        self.assertEqual(result["results"][0]["collection_status"], "success")
        saved = save_analysis.call_args.args[0]
        self.assertNotIn("摘要模型复核未通过", saved["remarks"])
        self.assertIn("summary_review.status=completed; missing_fields=none", saved["collection_quality_summary"])

    def test_summary_model_error_preserves_data_and_marks_it_unreviewed(self) -> None:
        result, save_analysis, _save_snapshot = self._collect_with_summary_responses(
            [RuntimeError("接口暂时不可用")],
            lambda *_args: None,
            recent_forms=("主队近期状态", "客队近期状态"),
        )

        self.assertEqual(result["collection_status"], "unreviewed")
        self.assertEqual(result["recent_form_home"], "主队近期状态")
        self.assertEqual(collection_service.get_collection_failure_reason(result), "")
        self.assertIn("摘要模型未复核", collection_service.get_summary_review_unavailable_reason(result))
        self.assertIn("接口暂时不可用", result["remarks"])
        self.assertEqual(save_analysis.call_args.args[0]["recent_form_home"], "主队近期状态")

    def test_auto_retry_does_not_repeat_collection_when_summary_is_unreviewed(self) -> None:
        result = {
            "match_id": "M1",
            "collection_status": "unreviewed",
            "collected_at": "2026-12-20 10:00:00",
            "remarks": "摘要模型未复核：摘要模型复核未完成：摘要模型未配置",
        }
        collector = Mock(return_value=result)

        retry_result = collection_service.collect_match_with_auto_retry(
            "M1",
            max_retries=2,
            collector=collector,
        )

        self.assertEqual(retry_result["collection_status"], "unreviewed")
        self.assertEqual(retry_result["auto_retry_count"], 0)
        collector.assert_called_once_with("M1")

    def test_fast_collection_repairs_known_fields_then_keeps_unreviewed_status(self) -> None:
        incomplete = {
            field: "有效采集数据"
            for _title, field, _label in collection_service.required_dimension_fields()
        }
        incomplete["home_away_form"] = (
            "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球"
        )
        incomplete.update({
            "match_id": "M1",
            "issue": "20261220",
            "collected_at": "2026-12-20 10:00:00",
            "home_team": "主队",
            "away_team": "客队",
            "recent_form_home": "主队近期状态",
            "recent_form_away": "",
            "asian_handicap_summary": (
                "亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98"
            ),
            "market_value_summary": "主客队身价摘要",
            "remarks": "",
            "collection_quality_summary": (
                "summary_review.status=skipped; missing_fields=none; reason=摘要模型未配置"
            ),
            "collection_status": "unreviewed",
            "missing_required_dimensions": ["维度一：基础实力/客队近期状态"],
        })
        match = {**self._MATCH}
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("collection_service.collect_match", return_value=incomplete))
        stack.enter_context(patch("collection_service.get_match", return_value=match))

        def repair(_match, analysis, *, missing_fields, **_kwargs):
            self.assertIn("recent_form_away", missing_fields)
            self.assertEqual(analysis["recent_form_away"], "")
            analysis["recent_form_away"] = "外部来源补采的客队近期状态"

        stack.enter_context(
            patch("collection_service.apply_unified_collection_strategy", side_effect=repair)
        )
        mock_review = stack.enter_context(
            patch(
                "collection_service.review_collected_match_data",
                return_value={
                    "status": "skipped",
                    "missing_fields": [],
                    "reason": "摘要模型未配置",
                },
            )
        )
        stack.enter_context(
            patch(
                "collection_service.build_feature_snapshot",
                return_value={"match_id": "M1", "recent_form_away": "外部来源补采的客队近期状态"},
            )
        )
        save_analysis = stack.enter_context(patch("collection_service.save_analysis"))
        save_snapshot = stack.enter_context(patch("collection_service.save_feature_snapshot"))

        result = collection_service._collect_match_fast_then_retry_if_incomplete("M1")

        self.assertEqual(result["collection_status"], "unreviewed")
        self.assertEqual(result["recent_form_away"], "外部来源补采的客队近期状态")
        self.assertIn("摘要模型未复核", result["status_message"])
        self.assertEqual(collection_service.get_collection_failure_reason(result), "")
        self.assertIn("摘要模型未复核", collection_service.get_summary_review_unavailable_reason(result))
        mock_review.assert_called_once_with(match, result)
        self.assertEqual(save_analysis.call_args.args[0]["recent_form_away"], "外部来源补采的客队近期状态")
        self.assertEqual(save_snapshot.call_args.args[0]["recent_form_away"], "外部来源补采的客队近期状态")

    def test_fast_collection_replaces_summary_rejected_nonempty_field(self) -> None:
        incomplete = {
            field: "有效采集数据"
            for _title, field, _label in collection_service.required_dimension_fields()
        }
        incomplete["home_away_form"] = (
            "主场 7场 4胜1平2负，进10球失6球 | 客场 8场 3胜2平3负，进9球失8球"
        )
        incomplete.update({
            "match_id": "M1",
            "issue": "20261220",
            "collected_at": "2026-12-20 10:00:00",
            "home_team": "主队",
            "away_team": "客队",
            "recent_form_home": "主队近期状态",
            "recent_form_away": "无法对应客队的错误数据",
            "head_to_head_summary": "双方暂无交战历史",
            "asian_handicap_summary": (
                "亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98"
            ),
            "market_value_summary": "主客队身价摘要",
            "remarks": "采集失败：摘要模型复核待补采：维度一：基础实力/客队近期状态",
            "collection_quality_summary": (
                "summary_review.status=completed; missing_fields=recent_form_away; "
                "reason=当前内容不属于客队"
            ),
            "collection_status": "failed",
            "missing_required_dimensions": ["维度一：基础实力/客队近期状态"],
        })
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("collection_service.collect_match", return_value=incomplete))
        stack.enter_context(patch("collection_service.get_match", return_value=self._MATCH))

        def repair(_match, analysis, *, missing_fields, **_kwargs):
            self.assertIn("recent_form_away", missing_fields)
            self.assertEqual(analysis["recent_form_away"], "")
            analysis["recent_form_away"] = "外部来源补采的客队近期状态"

        stack.enter_context(
            patch("collection_service.apply_unified_collection_strategy", side_effect=repair)
        )
        stack.enter_context(
            patch(
                "collection_service.review_collected_match_data",
                return_value={
                    "status": "completed",
                    "missing_fields": [],
                    "reason": "复核通过",
                },
            )
        )
        stack.enter_context(
            patch(
                "collection_service.build_feature_snapshot",
                return_value={"match_id": "M1", "recent_form_away": "外部来源补采的客队近期状态"},
            )
        )
        save_analysis = stack.enter_context(patch("collection_service.save_analysis"))
        save_snapshot = stack.enter_context(patch("collection_service.save_feature_snapshot"))

        result = collection_service._collect_match_fast_then_retry_if_incomplete("M1")

        self.assertEqual(result["collection_status"], "success", result["missing_required_dimensions"])
        self.assertEqual(result["recent_form_away"], "外部来源补采的客队近期状态")
        self.assertEqual(save_analysis.call_args.args[0]["recent_form_away"], "外部来源补采的客队近期状态")
        self.assertEqual(save_snapshot.call_args.args[0]["recent_form_away"], "外部来源补采的客队近期状态")

    def test_fast_batch_does_not_repair_optional_head_to_head_gap(self) -> None:
        row = {
            field: "有效采集数据"
            for _title, field, _label in collection_service.required_dimension_fields()
        }
        row.update(
            {
                "match_id": "M1",
                "collected_at": "2026-12-20 10:00:00",
                "home_away_form": (
                    "主场 7场 4胜1平2负，进10球失6球 | "
                    "客场 8场 3胜2平3负，进9球失8球"
                ),
                "head_to_head_summary": "",
                "asian_handicap_summary": (
                    "亚盘平均 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98"
                ),
                "collection_status": "success",
                "collection_quality_summary": (
                    "summary_review.status=completed; "
                    "missing_fields=head_to_head_summary; reason=交锋记录未命中"
                ),
                "remarks": "",
            }
        )

        with (
            patch("collection_service.collect_match", return_value=row),
            patch(
                "collection_service.get_match",
                return_value={
                    "match_id": "M1",
                    "home_team": "主队",
                    "away_team": "客队",
                },
            ),
            patch("collection_service.apply_unified_collection_strategy") as strategy,
        ):
            result = collection_service._collect_match_fast_then_retry_if_incomplete("M1")

        self.assertEqual(result["collection_status"], "success")
        strategy.assert_not_called()

    def test_fast_collection_does_not_clear_present_field_for_generic_failure(self) -> None:
        row = {
            field: "有效采集数据"
            for _title, field, _label in collection_service.required_dimension_fields()
        }
        row.update(
            {
                "match_id": "M1",
                "collected_at": "2026-12-20 10:00:00",
                "collection_status": "failed",
                "remarks": "采集失败：网络请求失败",
                "missing_required_dimensions": ["维度一：基础实力/客队近期状态"],
            }
        )
        with (
            patch("collection_service.collect_match", return_value=row),
            patch("collection_service.apply_unified_collection_strategy") as mock_strategy,
        ):
            result = collection_service._collect_match_fast_then_retry_if_incomplete("M1")

        self.assertEqual(result["recent_form_away"], "有效采集数据")
        mock_strategy.assert_not_called()

    def test_auto_retry_does_not_repeat_full_collection_when_known_gap_is_unreviewed(self) -> None:
        result = {
            "match_id": "M1",
            "collection_status": "unreviewed",
            "collected_at": "2026-12-20 10:00:00",
            "missing_required_dimensions": ["维度一：基础实力/客队近期状态"],
            "remarks": "摘要模型未复核：摘要模型未配置",
        }
        collector = Mock(return_value=result)

        retry_result = collection_service.collect_match_with_auto_retry(
            "M1",
            max_retries=2,
            collector=collector,
        )

        self.assertEqual(retry_result["collection_status"], "unreviewed")
        self.assertEqual(retry_result["auto_retry_count"], 0)
        collector.assert_called_once_with("M1")

    def test_collect_match_flags_partially_repaired_required_dimensions(self) -> None:
        def supplement(_match, analysis, _missing_dimensions):
            analysis["recent_form_home"] = "补采后主队近期状态"

        result, _save_analysis, _save_snapshot = self._collect_with_summary_responses(
            [
                {
                    "missing_fields": ["recent_form_home", "recent_form_away"],
                    "reason": "两队近期状态为空",
                },
                {"missing_fields": ["recent_form_away"], "reason": "客队近期状态仍为空"},
            ],
            supplement,
        )

        self.assertEqual(result["collection_status"], "failed")
        self.assertEqual(result["status_level"], "warning")
        self.assertIn("维度一：基础实力/客队近期状态", result["missing_required_dimensions"])
        self.assertTrue(str(result["remarks"]).startswith("采集失败：摘要模型复核未通过："))


if __name__ == "__main__":
    unittest.main()
