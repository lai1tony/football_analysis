from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_quota_expert_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
TARGET_SHARE = 0.70
QUOTAS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.56, 0.60, 0.64, 0.66, 0.70, 0.76, 0.82, 0.86, 0.90, 0.95, 1.00)


@dataclass(frozen=True)
class ExpertSpec:
    name: str
    lookback: int
    metric: str
    mode: str
    prior: float
    prior_weight: float
    fallback_quota: float


def specs() -> list[ExpertSpec]:
    items: list[ExpertSpec] = []
    for lookback in (3, 5, 8, 12, 24, 0):
        for metric in ("rate", "margin70", "lcb70", "hit_count"):
            for mode in ("trend", "fade"):
                for prior, prior_weight in ((0.58, 8.0), (0.60, 12.0), (0.62, 16.0)):
                    for fallback in (0.64, 0.66, 0.70):
                        label = lookback if lookback else "all"
                        name = (
                            f"quota_expert|lb{label}|{metric}|{mode}"
                            f"|p{prior:.2f}|w{prior_weight:.0f}|fb{fallback:.2f}"
                        )
                        items.append(ExpertSpec(name, lookback, metric, mode, prior, prior_weight, fallback))
    return items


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


def expert_score(history: deque[tuple[int, int]], spec: ExpertSpec) -> float:
    values = list(history)[-spec.lookback :] if spec.lookback else list(history)
    actions = sum(item[0] for item in values)
    hits = sum(item[1] for item in values)
    if actions <= 0:
        return spec.prior
    rate = (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight)
    if spec.metric == "margin70":
        return hits - 0.70 * actions
    if spec.metric == "lcb70":
        variance = max(rate * (1.0 - rate) / max(actions, 1), 0.0)
        return rate - 0.70 - 0.8 * math.sqrt(variance)
    if spec.metric == "hit_count":
        return hits + spec.prior * spec.prior_weight
    return rate


def choose_quota(histories: Mapping[float, deque[tuple[int, int]]], spec: ExpertSpec) -> float:
    ready = [quota for quota, history in histories.items() if history]
    if not ready:
        return spec.fallback_quota
    scored = [(expert_score(histories[quota], spec), quota) for quota in ready]
    scored.sort(reverse=(spec.mode == "trend"))
    return scored[0][1]


def quota_issue_result(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]],
    quota: float,
) -> tuple[int, int]:
    count = min(len(issue_rows), math.ceil(len(issue_rows) * quota))
    hits = sum(guard.hit_for(row, side) for _score, _actions, _neg, row, side, _source in scored[:count])
    return count, hits


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    quota_counts = {spec.name: Counter() for spec in all_specs}
    expert_histories = {
        spec.name: {quota: deque(maxlen=48) for quota in QUOTAS}
        for spec in all_specs
    }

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
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)

        issue_quota_results = {quota: quota_issue_result(issue_rows, scored, quota) for quota in QUOTAS}
        for spec in all_specs:
            quota = choose_quota(expert_histories[spec.name], spec)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, side)

        for spec in all_specs:
            for quota, result in issue_quota_results.items():
                expert_histories[spec.name][quota].append(result)

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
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
    top_overall = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    ge70 = [item for item in top_overall if float(item["metrics"]["action_share_pct"]) >= 70.0]
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:30],
        "top_overall": top_overall[:30],
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "leakage_guards": [
            "Quota experts are scored only from prior issue full-information quota outcomes.",
            "Risk-fill score order is generated from prior issues only.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "Current issue labels update quota experts only after all specs score the current issue.",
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
                "best_quota_counts": report["best_quota_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
