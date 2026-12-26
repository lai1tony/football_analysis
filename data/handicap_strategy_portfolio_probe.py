from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_rolling_window_probe as rolling


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_strategy_portfolio_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class PortfolioSpec:
    name: str
    mode: str
    lookback_actions: int
    prior: float
    prior_weight: float
    min_actions: int
    quota_share: float


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
    }


def select_provider(issue_rows: list[Mapping[str, Any]], provider: str, quota: float) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side = base.provider_side(row, provider)
        if side not in SIDES:
            continue
        features = base.side_features(row, side)
        score = features["ev"] if provider == "ev_best" else features["cover"] + features["margin"] * 0.25
        scored.append((score, -row_index, row, side))
    scored.sort(reverse=True)
    return {
        id(row): side
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * quota)]
    }


def select_rolling_direct(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    window: int,
    quota: float,
    score_mode: str,
) -> dict[int, str]:
    model = residual.fit_numeric(train_rows[-window:])
    if model is None:
        return {}
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = residual.base_candidate(row, model)
        scored.append((rolling.prediction_score(row, side, side_prob, score_mode), -row_index, row, side))
    scored.sort(reverse=True)
    return {
        id(row): side
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * quota)]
        if side in SIDES
    }


RESIDUAL_SPEC = residual.ResidualGuardSpec(
    name="residual_best_single",
    quota_share=0.70,
    bucket_mode="market_line_side",
    prior_hit=0.52,
    prior_weight=36.0,
    min_actions=4,
    guard_weight=1.15,
    update_scope="selected",
    score_mode="guard",
)


def select_residual_best(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> tuple[dict[int, str], list[tuple[Mapping[str, Any], str, float, str]]]:
    model = residual.fit_numeric(train_rows)
    if model is None:
        return {}, []
    scored: list[tuple[float, int, Mapping[str, Any], str, float, str]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = residual.base_candidate(row, model)
        key = residual.bucket_key(row, side, side_prob, RESIDUAL_SPEC.bucket_mode)
        score = residual.guarded_score(row, side, side_prob, key, history, RESIDUAL_SPEC)
        scored.append((score, -row_index, row, side, side_prob, key))
    scored.sort(reverse=True)
    selected = scored[: math.ceil(len(issue_rows) * RESIDUAL_SPEC.quota_share)]
    return (
        {id(row): side for _score, _neg, row, side, _prob, _key in selected if side in SIDES},
        [(row, side, prob, key) for _score, _neg, row, side, prob, key in selected],
    )


REPAIR_SPEC = repair.RepairSpec(
    name="rolling_repair_best",
    window=350,
    quota_share=0.66,
    bucket_mode="line_side",
    prior=0.59,
    prior_weight=3.0,
    min_actions=0,
    history_weight=0.35,
    alt_penalty=0.04,
    score_mode="prob",
)


def select_rolling_repair_best(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> dict[int, str]:
    base_by_window = repair.base_candidates(train_rows, issue_rows, {REPAIR_SPEC.window})
    base_for_window = base_by_window.get(REPAIR_SPEC.window, [])
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]] = []
    for row_index, row, base_side, side_prob in base_for_window:
        if base_side not in SIDES:
            continue
        for side in (base_side, "away" if base_side == "home" else "home"):
            score, actions = repair.candidate_score(row, side, side_prob, base_side, history, REPAIR_SPEC)
            scored.append((score, actions, -row_index, row, side, base_side))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    for _score, _actions, _neg_index, row, side, _base_side in scored:
        if id(row) not in selected:
            selected[id(row)] = side
        if len(selected) >= math.ceil(len(issue_rows) * REPAIR_SPEC.quota_share):
            break
    return selected


def issue_strategy_predictions(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    residual_history: Mapping[str, Mapping[str, int]],
    repair_history: Mapping[str, Mapping[str, int]],
) -> tuple[dict[str, dict[int, str]], list[tuple[Mapping[str, Any], str, float, str]]]:
    residual_selected, residual_updates = select_residual_best(train_rows, issue_rows, residual_history)
    return {
        "rolling_direct300_quality": select_rolling_direct(train_rows, issue_rows, 300, 0.70, "prob_quality"),
        "rolling_direct320_quality": select_rolling_direct(train_rows, issue_rows, 320, 0.70, "prob_quality"),
        "rolling_direct340_prob": select_rolling_direct(train_rows, issue_rows, 340, 0.70, "prob"),
        "rolling_repair_best": select_rolling_repair_best(train_rows, issue_rows, repair_history),
        "residual_best": residual_selected,
        "numeric_all": select_rolling_direct(train_rows, issue_rows, len(train_rows), 0.70, "prob_quality"),
        "provider_ev": select_provider(issue_rows, "ev_best", 0.70),
        "provider_cover": select_provider(issue_rows, "cover_best", 0.70),
    }, residual_updates


def specs() -> list[PortfolioSpec]:
    items: list[PortfolioSpec] = []
    for mode in ("issue_best", "weighted_vote"):
        for lookback_actions in (120, 240, 480, 0):
            for prior in (0.54, 0.58, 0.62):
                for prior_weight in (24.0, 72.0):
                    for min_actions in (0, 80, 160):
                        for quota_share in (0.70, 0.71):
                            label = lookback_actions if lookback_actions else "all"
                            name = (
                                f"portfolio|{mode}|lb{label}|p{prior:.2f}|pw{prior_weight:.0f}"
                                f"|a{min_actions}|q{quota_share:.2f}"
                            )
                            items.append(
                                PortfolioSpec(
                                    name,
                                    mode,
                                    lookback_actions,
                                    prior,
                                    prior_weight,
                                    min_actions,
                                    quota_share,
                                )
                            )
    return items


def strategy_rate(history: deque[int], spec: PortfolioSpec) -> tuple[float, int]:
    values = list(history)[-spec.lookback_actions :] if spec.lookback_actions else list(history)
    actions = len(values)
    hits = sum(values)
    return (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight), actions


def choose_issue_strategy(
    strategy_histories: Mapping[str, deque[int]],
    strategy_names: list[str],
    spec: PortfolioSpec,
) -> str:
    ranked = []
    for name in strategy_names:
        rate, actions = strategy_rate(strategy_histories.get(name, deque()), spec)
        if actions < spec.min_actions:
            rate = spec.prior
        ranked.append((rate, actions, name))
    ranked.sort(reverse=True)
    return ranked[0][2] if ranked else ""


def weighted_vote_selection(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_histories: Mapping[str, deque[int]],
    spec: PortfolioSpec,
) -> dict[int, str]:
    weights: dict[str, float] = {}
    for name in predictions:
        rate, actions = strategy_rate(strategy_histories.get(name, deque()), spec)
        if actions < spec.min_actions:
            rate = spec.prior
        weights[name] = max(rate - 0.48, 0.01)
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side_scores = {"home": 0.0, "away": 0.0}
        for name, selected in predictions.items():
            side = selected.get(id(row), "")
            if side in SIDES:
                side_scores[side] += weights[name]
        if not side_scores["home"] and not side_scores["away"]:
            continue
        side = "home" if side_scores["home"] >= side_scores["away"] else "away"
        score = max(side_scores.values()) - min(side_scores.values())
        scored.append((score, -row_index, row, side))
    scored.sort(reverse=True)
    return {
        id(row): side
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * spec.quota_share)]
    }


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    strategy_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"sample_count": 0, "action_count": 0, "hit_count": 0})
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            repair.update_history(repair_history, issue_rows)
            continue
        predictions, residual_updates = issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        for spec in all_specs:
            if spec.mode == "issue_best":
                strategy_name = choose_issue_strategy(strategy_histories, strategy_names, spec)
                selected = predictions.get(strategy_name, {})
            else:
                selected = weighted_vote_selection(issue_rows, predictions, strategy_histories, spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)
        for name, selected in predictions.items():
            for row in issue_rows:
                strategy_stats[name]["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    row_hit = hit_for(row, side)
                    strategy_stats[name]["action_count"] += 1
                    strategy_stats[name]["hit_count"] += row_hit
                    strategy_histories[name].append(row_hit)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "strategy_summary": {name: summarize(values) for name, values in sorted(strategy_stats.items())},
        "leakage_guards": [
            "Base strategies train only on issues before the scored issue.",
            "Portfolio selection reads only prior strategy hit histories.",
            "Internal residual/repair histories are updated only after each issue is scored.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({"best_ge70": report["best_with_action_share_ge_70"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
