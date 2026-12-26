from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_minrisk_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class MinRiskFillSpec:
    name: str
    target_share: float
    prior: float
    prior_weight: float
    min_actions: int
    z_value: float
    merge: str
    side_weight: float
    guard_weight: float
    base_bonus: float
    flip_penalty: float
    fill_penalty: float
    market_weight: float
    side_risk_weight: float
    guard_risk_weight: float
    risk_min_actions: int
    risk_support_scale: float


def specs() -> list[MinRiskFillSpec]:
    items: list[MinRiskFillSpec] = []
    for side_risk_weight in (0.3, 0.6, 0.9, 1.2):
        for guard_risk_weight in (0.0, 0.3, 0.6):
            for risk_min_actions in (8, 16, 24):
                for risk_support_scale in (50.0, 100.0):
                    for fill_penalty in (0.04, 0.06, 0.08):
                        name = (
                            "guard_minrisk_fill"
                            f"|srw{side_risk_weight:.1f}|grw{guard_risk_weight:.1f}"
                            f"|ra{risk_min_actions}|rs{risk_support_scale:.0f}|fp{fill_penalty:.2f}"
                        )
                        items.append(
                            MinRiskFillSpec(
                                name,
                                0.70,
                                0.56,
                                12.0,
                                5,
                                0.0,
                                "max_lcb",
                                0.8,
                                0.6,
                                0.03,
                                0.06,
                                fill_penalty,
                                0.0,
                                side_risk_weight,
                                guard_risk_weight,
                                risk_min_actions,
                                risk_support_scale,
                            )
                        )
    return items


def risk_spec(spec: MinRiskFillSpec) -> risk_fill.RiskFillSpec:
    return risk_fill.RiskFillSpec(
        spec.name,
        spec.target_share,
        spec.prior,
        spec.prior_weight,
        spec.min_actions,
        spec.z_value,
        spec.merge,
        spec.side_weight,
        spec.guard_weight,
        spec.base_bonus,
        spec.flip_penalty,
        spec.fill_penalty,
        spec.market_weight,
    )


def low_history_score(
    history: Mapping[str, Mapping[str, int]],
    tokens: list[str],
    spec: MinRiskFillSpec,
) -> tuple[float, int]:
    values: list[tuple[float, int]] = []
    for token in tokens:
        rate, actions = risk_fill.adjusted_rate(history.get(token, {}), risk_spec(spec))
        if actions < spec.risk_min_actions:
            continue
        values.append((rate, actions))
    if not values:
        return spec.prior, 0
    return min(values, key=lambda item: (item[0], -item[1]))


def risk_penalty(value: float, actions: int, weight: float, spec: MinRiskFillSpec) -> float:
    if actions <= 0 or weight <= 0.0:
        return 0.0
    support = min(actions / spec.risk_support_scale, 1.0)
    return weight * max(spec.prior - value, 0.0) * support


def candidate_score(
    candidate: Mapping[str, Any],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    spec: MinRiskFillSpec,
) -> tuple[float, int]:
    base_score, base_actions = risk_fill.candidate_score(candidate, side_history, guard_history, risk_spec(spec))
    tokens = list(candidate["tokens"])
    side_low, side_low_actions = low_history_score(side_history, tokens, spec)
    guard_low, guard_low_actions = low_history_score(guard_history, tokens, spec)
    score = base_score
    score -= risk_penalty(side_low, side_low_actions, spec.side_risk_weight, spec)
    score -= risk_penalty(guard_low, guard_low_actions, spec.guard_risk_weight, spec)
    return score, base_actions + side_low_actions + guard_low_actions


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    spec: MinRiskFillSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for candidate in candidates:
        score, actions = candidate_score(candidate, side_history, guard_history, spec)
        scored.append((score, actions, -int(candidate["row_index"]), candidate["row"], str(candidate["side"])))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.target_share)
    for _score, _actions, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    source_stats = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_features,
            strategy_names,
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(
            issue_rows,
            guard_candidates,
            segment_history,
            risk_fill.GUARD_SPEC,
        )
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        source_by_row_side = {(id(item["row"]), str(item["side"])): str(item["source"]) for item in pool_candidates}

        for spec in all_specs:
            selected = select_with_spec(issue_rows, pool_candidates, side_history, selected_guard_history, spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = guard.hit_for(row, side)
                    source = source_by_row_side.get((id(row), side), "unknown")
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit
                    source_stats[spec.name][source] += 1
                    source_stats[spec.name][f"{source}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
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
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_source_stats": dict(source_stats.get(best_name, {})),
        "leakage_guards": [
            "Meta strategy, guard selection, and histories are trained only on completed prior issues.",
            "Min-risk token histories are updated only after the current issue is scored.",
            "Candidate tokens use pre-match dimensions only.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_side_stats": report["best_side_stats"],
                "best_source_stats": report["best_source_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
