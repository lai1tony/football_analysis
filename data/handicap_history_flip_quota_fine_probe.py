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
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_history_flip_quota_fine_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
TARGET_SHARE = 0.70
FLIP_FEATURE_KEY = "hist_fixed70_flip_advantage_8_min"


@dataclass(frozen=True)
class ComboSpec:
    name: str
    quota_feature_key: str
    quota_min_issues: int
    quota_low_quantile: float
    quota_high_quantile: float
    low_quota: float
    mid_quota: float
    high_quota: float
    flip_min_issues: int
    flip_low_quantile: float
    flip_high_quantile: float


def specs() -> list[ComboSpec]:
    items: list[ComboSpec] = []
    quota_sets = []
    for low_quota in (0.35, 0.40, 0.45, 0.50, 0.55):
        for mid_quota in (0.64, 0.66, 0.70):
            for high_quota in (0.82, 0.86, 0.90, 0.94):
                if low_quota < mid_quota < high_quota:
                    quota_sets.append((low_quota, mid_quota, high_quota))
    quota_thresholds = (
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.30, 0.65),
        (0.35, 0.70),
        (0.40, 0.65),
        (0.45, 0.60),
    )
    flip_thresholds = (
        (0.25, 0.75),
        (0.30, 0.70),
        (0.30, 0.65),
        (0.35, 0.70),
        (0.40, 0.65),
    )
    for quota_min in (6, 8, 10, 12, 16, 24):
        for quota_low_q, quota_high_q in quota_thresholds:
            for low_quota, mid_quota, high_quota in quota_sets:
                for flip_min in (6, 8, 10, 12, 16):
                    for flip_low_q, flip_high_q in flip_thresholds:
                        name = (
                            f"history_flip_quota_fine|quota=hist_fixed70_rate_3_max|min{quota_min}"
                            f"|t{quota_low_q:.2f}-{quota_high_q:.2f}"
                            f"|q{low_quota:.2f}-{mid_quota:.2f}-{high_quota:.2f}"
                            f"|flip={FLIP_FEATURE_KEY}|min{flip_min}|t{flip_low_q:.2f}-{flip_high_q:.2f}|inside"
                        )
                        items.append(
                            ComboSpec(
                                name,
                                "hist_fixed70_rate_3_max",
                                quota_min,
                                quota_low_q,
                                quota_high_q,
                                low_quota,
                                mid_quota,
                                high_quota,
                                flip_min,
                                flip_low_q,
                                flip_high_q,
                            )
                        )
    return items


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    push_count = int(stats.get("push_count", 0) or 0)
    settled_decisions = max(action_count - push_count, 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "push_count": push_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
        "hit_rate_ex_push_pct": round(hit_count / settled_decisions * 100.0, 2) if settled_decisions else 0.0,
    }


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


def quota_for(value: float, history: list[float], spec: ComboSpec) -> float:
    if len(history) < spec.quota_min_issues:
        return spec.mid_quota
    low = quantile(history, spec.quota_low_quantile)
    high = quantile(history, spec.quota_high_quantile)
    if value <= low:
        return spec.high_quota
    if value >= high:
        return spec.low_quota
    return spec.mid_quota


def flip_for(value: float, history: list[float], spec: ComboSpec) -> bool:
    if len(history) < spec.flip_min_issues:
        return False
    low = quantile(history, spec.flip_low_quantile)
    high = quantile(history, spec.flip_high_quantile)
    return low < value < high


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {
        spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0, "push_count": 0}
        for spec in all_specs
    }
    quota_counts = {spec.name: Counter() for spec in all_specs}
    flip_counts = {spec.name: Counter() for spec in all_specs}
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
        current_features = flip_probe.rolling_features(issue_examples)

        for spec in all_specs:
            quota = quota_for(
                float(current_features.get(spec.quota_feature_key, 0.0)),
                feature_histories[spec.quota_feature_key],
                spec,
            )
            flip = flip_for(float(current_features.get(FLIP_FEATURE_KEY, 0.0)), feature_histories[FLIP_FEATURE_KEY], spec)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            flip_counts[spec.name]["flip" if flip else "normal"] += 1
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                final_side = flip_probe.other_side(side) if flip else side
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, final_side)
                if base.actual_side(row) == "push":
                    spec_stats["push_count"] += 1

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        for key in flip_probe.history_feature_keys():
            feature_histories[key].append(float(current_features.get(key, 0.0)))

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
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:30],
        "top_overall": top_overall[:30],
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "best_flip_counts": dict(flip_counts.get(best_name, {})),
        "leakage_guards": [
            "Quota and flip thresholds use only prior issue history feature values.",
            "Risk-fill score order is generated from prior issues only.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "Current issue labels are appended only after all specs score the current issue.",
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
