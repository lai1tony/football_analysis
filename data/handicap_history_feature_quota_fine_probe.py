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
import handicap_issue_quality_quota_probe as issue_quality
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_history_feature_quota_fine_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
TARGET_SHARE = 0.70


@dataclass(frozen=True)
class HistoryRuleSpec:
    name: str
    feature_key: str
    min_issues: int
    low_quantile: float
    high_quantile: float
    low_quota: float
    mid_quota: float
    high_quota: float
    mode: str


def specs(feature_keys: list[str]) -> list[HistoryRuleSpec]:
    items: list[HistoryRuleSpec] = []
    quota_sets = []
    for low_quota in (0.35, 0.40, 0.45, 0.50, 0.55):
        for mid_quota in (0.64, 0.66, 0.70):
            for high_quota in (0.86, 0.90, 0.94):
                if low_quota < mid_quota < high_quota:
                    quota_sets.append((low_quota, mid_quota, high_quota))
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
                for low_quota, mid_quota, high_quota in quota_sets:
                    name = (
                        f"history_feature_quota|{safe_key}|min{min_issues}|t{low_q:.2f}-{high_q:.2f}"
                        f"|q{low_quota:.2f}-{mid_quota:.2f}-{high_quota:.2f}|fade"
                    )
                    items.append(
                        HistoryRuleSpec(
                            name,
                            feature_key,
                            min_issues,
                            low_q,
                            high_q,
                            low_quota,
                            mid_quota,
                            high_quota,
                            "fade",
                        )
                    )
    return items


def history_feature_keys() -> list[str]:
    keys: list[str] = []
    for target_kind in ("fixed70_rate", "top50_rate", "all_rate"):
        for lookback in ("2", "3", "5", "8", "12", "24", "all"):
            for suffix in ("count", "mean", "std", "min", "max"):
                keys.append(f"hist_{target_kind}_{lookback}_{suffix}")
        keys.extend(
            [
                f"hist_{target_kind}_last",
                f"hist_{target_kind}_last_delta_all",
                f"hist_{target_kind}_last_slope",
            ]
        )
        for lookback in ("2", "3", "5"):
            for suffix in ("range", "mean_delta_all", "max_delta_all", "min_delta_all"):
                keys.append(f"hist_{target_kind}_{lookback}_{suffix}")
    return keys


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


def quota_for(value: float, history: list[float], spec: HistoryRuleSpec) -> float:
    if len(history) < spec.min_issues:
        return spec.mid_quota
    low = quantile(history, spec.low_quantile)
    high = quantile(history, spec.high_quantile)
    if value <= low:
        return spec.high_quota
    if value >= high:
        return spec.low_quota
    return spec.mid_quota


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs: list[HistoryRuleSpec] = []
    stats: dict[str, dict[str, int]] = {}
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
        current_features.update(issue_quality.rolling_label_features(issue_examples))

        if not all_specs:
            all_specs = specs(history_feature_keys())
            stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
            quota_counts = {spec.name: Counter() for spec in all_specs}

        for spec in all_specs:
            value = float(current_features.get(spec.feature_key, 0.0))
            quota = quota_for(value, feature_histories[spec.feature_key], spec)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, side)

        labels = issue_quality.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        for key in feature_histories:
            feature_histories[key].append(float(current_features.get(key, 0.0)))
        for key, value in current_features.items():
            if key.startswith("hist_") and key not in feature_histories:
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
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:30],
        "top_overall": top_overall[:30],
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "leakage_guards": [
            "History feature thresholds use only prior issue feature histories.",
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
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
