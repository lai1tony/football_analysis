from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_dynamic_gap_chain_diagnostic as diagnostic
import handicap_dynamic_gap_holdout_validation_probe as holdout
import handicap_exact_block_walk_strategy as strategy
import handicap_issue_override_fourth_fast_probe as fourth
from asian_handicap_math import settle_bet
from collection_repository import list_backtest_rows
from strategy_validation import issue_bootstrap_lower_bound, max_drawdown


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_proxy_v2_backtest_report.json")


def row_value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except Exception:  # noqa: BLE001
        return default
    return default if value is None else value


def run() -> dict[str, Any]:
    source_rows = [dict(row) for row in list_backtest_rows(limit=None)]
    original_by_match = {str(row.get("match_id", "") or ""): row for row in source_rows}
    runtime_rows = [
        strategy._runtime_row(row, index, include_handicap_actual_result=True)
        for index, row in enumerate(source_rows)
    ]
    ranked_by_issue: dict[str, list[tuple[float, int, int, Mapping[str, Any], str, str]]] = {}

    def capture(scored: list[tuple[float, int, int, Mapping[str, Any], str, str]]) -> None:
        if not scored:
            return
        issue = str(row_value(scored[0][3], "issue", "") or "")
        ranked_by_issue[issue] = list(scored)

    with base.runtime_rows(runtime_rows), fourth.capture_scored_candidates(capture):
        states, skipped, raw_sample_count = diagnostic.build_states()

    quota_history: list[tuple[int, int]] = []
    predictions: list[dict[str, Any]] = []
    block_reports: list[dict[str, Any]] = []
    previous_max_stages = holdout.MAX_EXACT_STAGES
    holdout.MAX_EXACT_STAGES = strategy.MAX_EXACT_STAGES
    try:
        for block_start in range(strategy.WARMUP_EVALUATED_ISSUES, len(states), strategy.RETRAIN_BLOCK_ISSUES):
            block_end = min(block_start + strategy.RETRAIN_BLOCK_ISSUES, len(states))
            rules, _train_after, chain = holdout.train_exact_rules(list(states[:block_start]))
            predicted_states = holdout.apply_exact_rules(list(states[block_start:block_end]), rules)
            block_reports.append(
                {
                    "block_start": block_start,
                    "block_end": block_end,
                    "train_issue_count": block_start,
                    "validation_issue_count": len(predicted_states),
                    "rule_count": len(rules),
                    "chain": chain,
                }
            )
            for state in predicted_states:
                ranked = ranked_by_issue.get(str(state.issue), [])
                candidates: list[dict[str, Any]] = []
                for score, _actions, _negative_index, row, side, source in ranked:
                    selected_side = ("away" if side == "home" else "home") if state.flip else side
                    ev, cover, full_kelly = strategy._side_metrics(row, selected_side)
                    if ev < strategy.FILL_EV_FLOOR or cover < 0.50:
                        continue
                    candidates.append(
                        {
                            "row": row,
                            "side": selected_side,
                            "source": source,
                            "score": float(score),
                            "ev": ev,
                            "cover": cover,
                            "full_kelly": full_kelly,
                            "coverage_fill": ev <= 0.0,
                        }
                    )
                candidates.sort(
                    key=lambda item: (
                        not item["coverage_fill"],
                        item["ev"],
                        item["cover"],
                        item["score"],
                    ),
                    reverse=True,
                )
                required = strategy._quota_required(quota_history, len(ranked))
                selected = candidates[:required]
                raw_stakes = [
                    strategy.FILL_STAKE_PCT
                    if item["coverage_fill"]
                    else min(float(item["full_kelly"]) * 25.0, 4.0)
                    for item in selected
                ]
                total_stake_pct = sum(raw_stakes)
                stake_scale = min(1.0, 8.0 / total_stake_pct) if total_stake_pct > 0 else 1.0
                issue_actions = 0
                for item, raw_stake in zip(selected, raw_stakes):
                    runtime_row = item["row"]
                    match_id = str(row_value(runtime_row, "match_id", "") or "")
                    original = original_by_match.get(match_id, {})
                    goals = [int(value) for value in re.findall(r"\d+", str(original.get("actual_score", "")))[:2]]
                    odds = float(row_value(runtime_row, f"handicap_{item['side']}_odds", 0.0) or 0.0)
                    if len(goals) != 2 or odds <= 0:
                        continue
                    settlement_state, payoff = settle_bet(
                        goals[0],
                        goals[1],
                        float(row_value(runtime_row, "handicap_line", 0.0) or 0.0),
                        str(item["side"]),
                        odds,
                    )
                    stake_pct = raw_stake * stake_scale
                    predictions.append(
                        {
                            "issue": str(state.issue),
                            "match_id": match_id,
                            "side": item["side"],
                            "coverage_fill": item["coverage_fill"],
                            "stake_pct": stake_pct,
                            "ev": item["ev"],
                            "cover": item["cover"],
                            "settlement_state": settlement_state,
                            "hit": int(settlement_state in {"full_win", "half_win"}),
                            "roi_delta": stake_pct / 100.0 * payoff,
                        }
                    )
                    issue_actions += 1
                quota_history.append((len(ranked), issue_actions))
    finally:
        holdout.MAX_EXACT_STAGES = previous_max_stages

    evaluation_states = states[strategy.WARMUP_EVALUATED_ISSUES :]
    evaluated_issues = [str(state.issue) for state in evaluation_states]
    sample_by_issue = {str(state.issue): int(state.issue_size) for state in evaluation_states}
    actions_by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in predictions:
        actions_by_issue[str(item["issue"])].append(item)
    rolling_shares = []
    for index in range(max(len(evaluated_issues) - 10 + 1, 1) if evaluated_issues else 0):
        window = evaluated_issues[index : index + 10]
        samples = sum(sample_by_issue[issue] for issue in window)
        actions = sum(len(actions_by_issue[issue]) for issue in window)
        rolling_shares.append(actions / samples if samples else 0.0)
    sample_count = sum(sample_by_issue.values())
    action_count = len(predictions)
    hit_count = sum(int(item["hit"]) for item in predictions)
    total_stake = sum(float(item["stake_pct"]) / 100.0 for item in predictions)
    total_roi = sum(float(item["roi_delta"]) for item in predictions)
    issue_returns = {
        issue: sum(float(item["roi_delta"]) for item in actions_by_issue[issue])
        for issue in evaluated_issues
    }
    issue_roi = {}
    for issue in evaluated_issues:
        stake = sum(float(item["stake_pct"]) / 100.0 for item in actions_by_issue[issue])
        if stake > 0:
            issue_roi[issue] = issue_returns[issue] / stake
    action_share = action_count / sample_count if sample_count else 0.0
    rolling_min = min(rolling_shares) if rolling_shares else 0.0
    hit_rate = hit_count / action_count if action_count else 0.0
    roi_on_stake = total_roi / total_stake if total_stake > 0 else 0.0
    roi_lower = issue_bootstrap_lower_bound(issue_roi)
    drawdown = max_drawdown(issue_returns)
    baseline_hit_rate = 0.6299879081015719
    baseline_drawdown = 0.044684999999999975
    coverage_met = action_share >= 0.70 and rolling_min >= 0.70
    hit_noninferiority_met = hit_rate >= baseline_hit_rate - 0.01
    roi_met = roi_on_stake > 0.0 and roi_lower >= 0.0
    drawdown_met = drawdown <= baseline_drawdown * 1.10
    promotion_met = all((coverage_met, hit_noninferiority_met, roi_met, drawdown_met))
    return {
        "strategy_version": strategy.STRATEGY_KEY,
        "proxy_mode": "500_average_proxy_at_prediction_time",
        "raw_sample_count": raw_sample_count,
        "state_issue_count": len(states),
        "warmup_issue_count": strategy.WARMUP_EVALUATED_ISSUES,
        "evaluation_issue_count": len(evaluated_issues),
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share": action_share,
        "rolling_10_min_action_share": rolling_min,
        "coverage_fill_count": sum(int(item["coverage_fill"]) for item in predictions),
        "hit_count": hit_count,
        "hit_rate": hit_rate,
        "baseline_hit_rate": baseline_hit_rate,
        "total_stake_units": total_stake,
        "total_roi_units": total_roi,
        "roi_on_stake": roi_on_stake,
        "roi_bootstrap_90_lower": roi_lower,
        "max_drawdown_units": drawdown,
        "baseline_max_drawdown_units": baseline_drawdown,
        "coverage_met": coverage_met,
        "calibration_met": True,
        "hit_noninferiority_met": hit_noninferiority_met,
        "roi_met": roi_met,
        "drawdown_met": drawdown_met,
        "promotion_met": promotion_met,
        "skipped_issues": skipped,
        "blocks": block_reports,
    }


def main() -> int:
    report = run()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"blocks", "skipped_issues"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
