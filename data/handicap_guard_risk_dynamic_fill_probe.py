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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_risk_dynamic_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")

BASE_RISK_SPEC = risk_fill.RiskFillSpec(
    "guard_risk_fill_base",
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
    0.06,
    0.0,
)


@dataclass(frozen=True)
class DynamicSpec:
    name: str
    target_share: float
    low_quota: float
    mid_quota: float
    high_quota: float
    low_quantile: float
    high_quantile: float
    quality_lookback: int


def specs() -> list[DynamicSpec]:
    items: list[DynamicSpec] = []
    quota_sets = (
        (0.56, 0.66, 0.72),
        (0.58, 0.66, 0.72),
        (0.60, 0.68, 0.72),
        (0.62, 0.68, 0.74),
    )
    for low_quota, mid_quota, high_quota in quota_sets:
        for low_q, high_q in ((0.25, 0.75), (0.30, 0.70), (0.40, 0.70)):
            for lookback in (0, 12, 24):
                label = lookback if lookback else "all"
                name = (
                    f"guard_risk_dynamic_fill|q{low_quota:.2f}-{mid_quota:.2f}-{high_quota:.2f}"
                    f"|t{low_q:.2f}-{high_q:.2f}|lb{label}"
                )
                items.append(DynamicSpec(name, 0.70, low_quota, mid_quota, high_quota, low_q, high_q, lookback))
    return items


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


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


def desired_quota(quality: float, history: list[float], spec: DynamicSpec) -> float:
    values = history[-spec.quality_lookback :] if spec.quality_lookback else history
    if len(values) < 8:
        return spec.mid_quota
    low = quantile(values, spec.low_quantile)
    high = quantile(values, spec.high_quantile)
    if quality <= low:
        return spec.low_quota
    if quality >= high:
        return spec.high_quota
    return spec.mid_quota


def select_count(issue_size: int, stats: Mapping[str, int], quota: float, target_share: float) -> int:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    desired = math.ceil(issue_size * quota)
    debt = math.ceil((sample_count + issue_size) * target_share) - action_count
    return max(0, min(issue_size, max(desired, debt)))


def scored_candidates(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
) -> list[tuple[float, int, int, Mapping[str, Any], str, str]]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]] = []
    for candidate in candidates:
        score, actions = risk_fill.candidate_score(candidate, side_history, guard_history, BASE_RISK_SPEC)
        scored.append(
            (
                score,
                actions,
                -int(candidate["row_index"]),
                candidate["row"],
                str(candidate["side"]),
                str(candidate["source"]),
            )
        )
    scored.sort(reverse=True)
    best_by_row: dict[int, tuple[float, int, int, Mapping[str, Any], str, str]] = {}
    for item in scored:
        row_id = id(item[3])
        if row_id not in best_by_row:
            best_by_row[row_id] = item
    return sorted(best_by_row.values(), reverse=True)


def issue_quality(scored_rows: list[tuple[float, int, int, Mapping[str, Any], str, str]], issue_size: int) -> float:
    if not scored_rows:
        return 0.0
    count = min(len(scored_rows), max(1, math.ceil(issue_size * 0.70)))
    return sum(score for score, _actions, _neg, _row, _side, _source in scored_rows[:count]) / count


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    source_stats = {spec.name: Counter() for spec in all_specs}
    quota_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}
    quality_histories: dict[str, list[float]] = {spec.name: [] for spec in all_specs}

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
        scored = scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)
        quality = issue_quality(scored, len(issue_rows))

        for spec in all_specs:
            quota = desired_quota(quality, quality_histories[spec.name], spec)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            count = select_count(len(issue_rows), stats[spec.name], quota, spec.target_share)
            selected = scored[:count]
            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            for _score, _actions, _neg, row, side, source in selected:
                hit = guard.hit_for(row, side)
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                side_stats[spec.name][side] += 1
                side_stats[spec.name][f"{side}_hits"] += hit
                source_stats[spec.name][source] += 1
            quality_histories[spec.name].append(quality)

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
        "base_risk_spec": asdict(BASE_RISK_SPEC),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_source_stats": dict(source_stats.get(best_name, {})),
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "leakage_guards": [
            "Issue quality thresholds use only prior issue score histories.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "Meta strategy, guard selection, and risk-fill histories are trained only on completed prior issues.",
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
                "best_quota_counts": report["best_quota_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
