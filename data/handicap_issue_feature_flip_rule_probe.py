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
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_meta_selector_probe as meta
import handicap_issue_quality_quota_probe as issue_quality
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_feature_flip_rule_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")


@dataclass(frozen=True)
class FlipSpec:
    name: str
    feature_key: str
    min_issues: int
    low_quantile: float
    high_quantile: float
    mode: str


def specs(feature_keys: list[str]) -> list[FlipSpec]:
    items: list[FlipSpec] = []
    thresholds = (
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.30, 0.65),
        (0.35, 0.70),
        (0.40, 0.65),
        (0.45, 0.60),
    )
    for feature_key in feature_keys:
        safe_key = feature_key.replace("|", "_")
        for min_issues in (6, 8, 10, 12, 16, 24):
            for low_q, high_q in thresholds:
                for mode in ("low", "high", "outside", "inside"):
                    name = f"issue_feature_flip|{safe_key}|min{min_issues}|t{low_q:.2f}-{high_q:.2f}|{mode}"
                    items.append(FlipSpec(name, feature_key, min_issues, low_q, high_q, mode))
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


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def quota_for(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> float:
    key = "hist_fixed70_rate_3_max"
    history = feature_histories.get(key, [])
    if len(history) < 10:
        return 0.66
    value = float(current_features.get(key, 0.0))
    low = quantile(history, 0.30)
    high = quantile(history, 0.70)
    if value <= low:
        return 0.86
    if value >= high:
        return 0.45
    return 0.66


def should_flip(value: float, history: list[float], spec: FlipSpec) -> bool:
    if len(history) < spec.min_issues:
        return False
    low = quantile(history, spec.low_quantile)
    high = quantile(history, spec.high_quantile)
    if spec.mode == "low":
        return value <= low
    if spec.mode == "high":
        return value >= high
    if spec.mode == "outside":
        return value <= low or value >= high
    return low < value < high


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs: list[FlipSpec] = []
    stats: dict[str, dict[str, int]] = {}
    flip_counts: dict[str, Counter[str]] = {}
    quota_counts: dict[str, Counter[str]] = {}
    feature_histories: dict[str, list[float]] = defaultdict(list)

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
    issue_examples: list[dict[str, Any]] = []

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
        current_meta_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_meta_features,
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
        current_features = issue_quality.issue_quality_features(issue_rows, scored, current_meta_features, strategy_name)
        current_features.update(flip_probe.rolling_features(issue_examples))

        if not all_specs:
            feature_keys = sorted(key for key, value in current_features.items() if math.isfinite(float(value)))
            all_specs = specs(feature_keys)
            stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
            flip_counts = {spec.name: Counter() for spec in all_specs}
            quota_counts = {spec.name: Counter() for spec in all_specs}

        quota = quota_for(current_features, feature_histories)
        for spec in all_specs:
            value = float(current_features.get(spec.feature_key, 0.0))
            flip = should_flip(value, feature_histories[spec.feature_key], spec)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            flip_counts[spec.name]["flip" if flip else "normal"] += 1
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                final_side = other_side(side) if flip else side
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, final_side)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        for key in feature_histories:
            feature_histories[key].append(float(current_features.get(key, 0.0)))
        for key, value in current_features.items():
            if key not in feature_histories:
                feature_histories[key].append(float(value))

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_meta_features)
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
        "issue_example_count": len(issue_examples),
        "quota_rule": "hist_fixed70_rate_3_max|min10|t0.30-0.70|q0.45-0.66-0.86|fade",
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:30],
        "top_overall": top_overall[:30],
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "best_flip_counts": dict(flip_counts.get(best_name, {})),
        "leakage_guards": [
            "Flip thresholds use only prior issue feature histories.",
            "Current issue features are pre-match risk-fill score and collection-feature aggregates.",
            "Current issue labels are appended only after all specs score the current issue.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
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
                "best_flip_counts": report["best_flip_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
