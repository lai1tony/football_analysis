from __future__ import annotations

import json
import math
from typing import Any, Mapping

from asian_handicap_math import expected_value as handicap_expected_value
from asian_handicap_math import decimal_odds as handicap_decimal_odds
from asian_handicap_math import kelly_fraction as handicap_kelly_fraction
import current_only_handicap_strategy_search as base
import handicap_dynamic_gap_chain_diagnostic as diagnostic
import handicap_dynamic_gap_holdout_validation_probe as holdout
import handicap_issue_override_fourth_fast_probe as fourth


STRATEGY_KEY = "exact_block_walk_v2|warmup18|block6|stage1|five_state"
STRATEGY_FAMILY = "handicap_exact_block_walk"
WARMUP_EVALUATED_ISSUES = 18
RETRAIN_BLOCK_ISSUES = 6
MAX_EXACT_STAGES = 1
TARGET_SHARE = 0.70
ROLLING_WINDOW = 10
FILL_EV_FLOOR = -0.02
FILL_STAKE_PCT = 0.25
SIDES = ("home", "away")
METRICS = {"status": "legacy_settlement_retired", "requires_recalculation": True}

_FORBIDDEN_EXACT_KEYS = {
    "recommendation",
    "recommended_outcome",
    "suggested_stake_pct",
    "effective_recommendation",
    "effective_stake_pct",
    "effective_action_source",
    "algo_recommendation",
    "algo_recommended_outcome",
    "algo_suggested_stake_pct",
    "algo_risk_level",
    "risk_level",
    "handicap_recommendation",
    "handicap_recommended_side",
    "handicap_reason",
    "actual_score",
    "predicted_score",
    "quant_score_candidates",
    "actual_result",
    "final_report",
    "llm_summary",
}


def _is_forbidden_key(key: str) -> bool:
    return (
        key in _FORBIDDEN_EXACT_KEYS
        or key.startswith("effective_")
        or key.startswith("final_")
        or key.startswith("calibrated_")
        or key.startswith("algo_")
        or key.startswith("predicted_score")
        or key.startswith("score_")
        or key.startswith("llm_review")
        or key in {
            "market_home_prob",
            "market_draw_prob",
            "market_away_prob",
            "ev_home",
            "ev_draw",
            "ev_away",
        }
    )


def _runtime_row(
    row: Mapping[str, Any],
    row_index: int,
    *,
    include_handicap_actual_result: bool = False,
) -> dict[str, Any]:
    clean = {str(key): value for key, value in row.items() if not _is_forbidden_key(str(key))}
    if not include_handicap_actual_result:
        clean.pop("handicap_actual_result", None)
    clean["_exact_block_walk_row_index"] = row_index
    return clean


def _settled_handicap_row(row: Mapping[str, Any]) -> bool:
    return str(row.get("handicap_actual_result", "") or "") in {"home", "away", "push"}


def _current_issue_states(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
) -> tuple[list[Any], Any | None, list[tuple[float, int, int, Mapping[str, Any], str, str]]]:
    historical_rows = [
        _runtime_row(row, -1, include_handicap_actual_result=True)
        for row in train_rows
        if _settled_handicap_row(row)
    ]
    current_rows = [_runtime_row(row, index) for index, row in enumerate(issue_rows)]
    current_indexes = set(range(len(current_rows)))
    captured: list[tuple[float, int, int, Mapping[str, Any], str, str]] = []

    def capture(scored: list[tuple[float, int, int, Mapping[str, Any], str, str]]) -> None:
        indexes = {
            int(item[3].get("_exact_block_walk_row_index", -1))
            for item in scored
            if isinstance(item[3], Mapping)
        }
        if indexes == current_indexes:
            captured[:] = list(scored)

    with base.runtime_rows(historical_rows + current_rows), fourth.capture_scored_candidates(capture):
        states, _skipped, _sample_count = diagnostic.build_states()
    current_state = next((state for state in reversed(states) if state.issue == str(issue_rows[0].get("issue", "") or "")), None)
    return states, current_state, captured


def _frozen_block_start(state_count_before_current: int) -> int | None:
    if state_count_before_current < WARMUP_EVALUATED_ISSUES:
        return None
    return WARMUP_EVALUATED_ISSUES + (
        (state_count_before_current - WARMUP_EVALUATED_ISSUES) // RETRAIN_BLOCK_ISSUES
    ) * RETRAIN_BLOCK_ISSUES


def _rule_states(states: list[Any], current_state: Any) -> tuple[list[Any], list[Any], list[Any]]:
    current_index = next((index for index, state in enumerate(states) if state is current_state), -1)
    if current_index < 0:
        return [], [], []
    block_start = _frozen_block_start(current_index)
    if block_start is None:
        return [], [], []
    training_states = states[:block_start]
    block_states = states[block_start : current_index + 1]
    previous_limit = holdout.MAX_EXACT_STAGES
    holdout.MAX_EXACT_STAGES = MAX_EXACT_STAGES
    try:
        rules, _train_after, _chain = holdout.train_exact_rules(training_states)
    finally:
        holdout.MAX_EXACT_STAGES = previous_limit
    return training_states, holdout.apply_exact_rules(block_states, rules), rules


def _quota_required(
    history: list[tuple[int, int]],
    current_count: int,
) -> int:
    cumulative_samples = sum(samples for samples, _actions in history) + current_count
    cumulative_actions = sum(actions for _samples, actions in history)
    cumulative = max(math.ceil(cumulative_samples * TARGET_SHARE) - cumulative_actions, 0)
    recent = history[-(ROLLING_WINDOW - 1) :]
    rolling_samples = sum(samples for samples, _actions in recent) + current_count
    rolling_actions = sum(actions for _samples, actions in recent)
    rolling = max(math.ceil(rolling_samples * TARGET_SHARE) - rolling_actions, 0)
    return min(max(cumulative, rolling), current_count)


def _side_metrics(row: Mapping[str, Any], side: str) -> tuple[float, float, float]:
    raw = row.get("handicap_settlement_probs", "")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {}
    else:
        payload = raw if isinstance(raw, Mapping) else {}
    states = payload.get(side, {}) if isinstance(payload, Mapping) else {}
    if not isinstance(states, Mapping) or not states:
        return -1.0, 0.0, 0.0
    odds = handicap_decimal_odds(row.get(f"handicap_{side}_odds"))
    if odds <= 1.0:
        return -1.0, 0.0, 0.0
    state_probs = {str(key): float(value or 0.0) for key, value in states.items()}
    ev = handicap_expected_value(state_probs, odds)
    cover = (
        state_probs.get("full_win", 0.0)
        + state_probs.get("half_win", 0.0)
        + 0.5 * state_probs.get("push", 0.0)
    )
    return ev, cover, handicap_kelly_fraction(state_probs, odds)


def _row_eligible(row: Mapping[str, Any]) -> bool:
    home_ev, _home_cover, _home_kelly = _side_metrics(row, "home")
    away_ev, _away_cover, _away_kelly = _side_metrics(row, "away")
    return home_ev > -1.0 and away_ev > -1.0


def select_issue_sides(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    *,
    quota_history: list[tuple[int, int]] | None = None,
) -> dict[int, dict[str, Any]]:
    if not issue_rows:
        return {}
    states, current_state, ranked_rows = _current_issue_states(train_rows, issue_rows)
    if current_state is None or not ranked_rows:
        return {}
    _training_states, predicted_block, rules = _rule_states(states, current_state)
    if not rules or not predicted_block:
        return {}

    current_predicted = predicted_block[-1]
    eligible_count = sum(1 for row in issue_rows if _row_eligible(row))
    required = _quota_required(list(quota_history or []), eligible_count)
    candidates: list[tuple[bool, float, float, float, int, Mapping[str, Any], str, str, float]] = []
    for score, _actions, neg_index, row, side, source in ranked_rows:
        row_index = int(row.get("_exact_block_walk_row_index", -1))
        if row_index < 0 or row_index >= len(issue_rows):
            continue
        selected_side = ("away" if side == "home" else "home") if current_predicted.flip else side
        if selected_side not in SIDES:
            continue
        ev, cover, full_kelly = _side_metrics(issue_rows[row_index], selected_side)
        if ev < FILL_EV_FLOOR or cover < 0.50:
            continue
        candidates.append((ev > 0.0, ev, cover, float(score), neg_index, row, selected_side, source, full_kelly))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    choices: dict[int, dict[str, Any]] = {}
    for core, ev, cover, _score, _neg_index, row, selected_side, source, full_kelly in candidates[:required]:
        row_index = int(row.get("_exact_block_walk_row_index", -1))
        coverage_fill = not core
        stake_pct = FILL_STAKE_PCT if coverage_fill else min(full_kelly * 25.0, 4.0)
        choices[id(issue_rows[row_index])] = {
            "recommended_side": selected_side,
            "selection_source": f"exact_block_walk:{source}",
            "action_tier": "coverage_fill" if coverage_fill else "core",
            "coverage_fill": coverage_fill,
            "expected_value": ev,
            "cover_probability": cover,
            "full_kelly_fraction": full_kelly,
            "stake_pct": round(stake_pct, 2),
        }
    return choices
