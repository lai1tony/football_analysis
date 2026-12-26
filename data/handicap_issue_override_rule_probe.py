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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_override_rule_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")

FEATURE_KEYS = (
    "hist_all_rate_last",
    "hist_all_flip_advantage_last",
    "risk_score_top50_std",
    "hist_all_rate_last_delta_all",
    "hist_all_flip_advantage_last_delta_all",
    "hist_fixed70_rate_last",
    "all_source_share=opposite",
    "hist_flip_all_rate_last_delta_all",
    "hist_fixed70_flip_advantage_last",
    "risk_score_top70_std",
    "abs_cover_diff_min",
    "row_abs_cover_diff_min",
    "rating_diff_min",
    "recent_ppg_diff_min",
    "hist_fixed70_flip_advantage_2_max",
    "row_rating_gap_abs_max",
    "hist_fixed70_rate_2_min",
    "abs_ev_diff_min",
    "row_abs_ev_diff_min",
    "row_max_ev_min",
    "row_max_ev_q10",
    "row_abs_ev_diff_q10",
    "home_rating_min",
    "hist_all_rate_3_mean_delta_all",
    "hist_all_flip_advantage_3_mean_delta_all",
    "hist_all_flip_advantage_12_max",
    "hist_all_flip_advantage_8_count",
    "row_match_weekday_mean",
    "row_match_month_mean",
)


@dataclass(frozen=True)
class OverrideSpec:
    name: str
    feature_key: str
    min_issues: int
    low_quantile: float
    high_quantile: float
    condition: str
    quota_override: float
    flip_override: str


def specs() -> list[OverrideSpec]:
    items: list[OverrideSpec] = []
    thresholds = (
        (0.20, 0.80),
        (0.30, 0.70),
        (0.35, 0.65),
        (0.40, 0.60),
        (0.45, 0.60),
    )
    quota_overrides = (0.0, 0.35, 0.45, 0.56, 0.66, 0.86, 0.95)
    flip_overrides = ("keep", "normal", "flip", "toggle")
    for feature_key in FEATURE_KEYS:
        safe_key = feature_key.replace("|", "_")
        for min_issues in (6, 10, 16, 24):
            for low_q, high_q in thresholds:
                for condition in ("low", "high", "outside", "inside"):
                    for quota_override in quota_overrides:
                        for flip_override in flip_overrides:
                            name = (
                                f"issue_override|{safe_key}|min{min_issues}|t{low_q:.2f}-{high_q:.2f}|{condition}"
                                f"|q{quota_override:.2f}|flip={flip_override}"
                            )
                            items.append(
                                OverrideSpec(
                                    name,
                                    feature_key,
                                    min_issues,
                                    low_q,
                                    high_q,
                                    condition,
                                    quota_override,
                                    flip_override,
                                )
                            )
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


def baseline_quota(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> float:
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


def baseline_flip(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> bool:
    key = "hist_fixed70_flip_advantage_8_min"
    history = feature_histories.get(key, [])
    if len(history) < 6:
        return False
    value = float(current_features.get(key, 0.0))
    low = quantile(history, 0.30)
    high = quantile(history, 0.70)
    return low < value < high


def condition_matches(value: float, history: list[float], spec: OverrideSpec) -> bool:
    if len(history) < spec.min_issues:
        return False
    low = quantile(history, spec.low_quantile)
    high = quantile(history, spec.high_quantile)
    if spec.condition == "low":
        return value <= low
    if spec.condition == "high":
        return value >= high
    if spec.condition == "outside":
        return value <= low or value >= high
    return low < value < high


def apply_override(quota: float, flip: bool, current_features: Mapping[str, float], history: Mapping[str, list[float]], spec: OverrideSpec) -> tuple[float, bool, bool]:
    value = float(current_features.get(spec.feature_key, 0.0))
    matched = condition_matches(value, history.get(spec.feature_key, []), spec)
    if not matched:
        return quota, flip, False
    if spec.quota_override > 0.0:
        quota = spec.quota_override
    if spec.flip_override == "normal":
        flip = False
    elif spec.flip_override == "flip":
        flip = True
    elif spec.flip_override == "toggle":
        flip = not flip
    return quota, flip, True


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    quota_counts = {spec.name: Counter() for spec in all_specs}
    flip_counts = {spec.name: Counter() for spec in all_specs}
    match_counts = {spec.name: Counter() for spec in all_specs}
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
        base_quota = baseline_quota(current_features, feature_histories)
        base_flip = baseline_flip(current_features, feature_histories)

        for spec in all_specs:
            quota, flip, matched = apply_override(base_quota, base_flip, current_features, feature_histories, spec)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            flip_counts[spec.name]["flip" if flip else "normal"] += 1
            match_counts[spec.name]["matched" if matched else "base"] += 1
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                final_side = other_side(side) if flip else side
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, final_side)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        for key in set(FEATURE_KEYS) | set(flip_probe.history_feature_keys()):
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
        "baseline": "hist_fixed70_rate_3_max quota plus hist_fixed70_flip_advantage_8_min issue flip",
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:30],
        "top_overall": top_overall[:30],
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "best_flip_counts": dict(flip_counts.get(best_name, {})),
        "best_match_counts": dict(match_counts.get(best_name, {})),
        "leakage_guards": [
            "Override thresholds use only prior issue feature histories.",
            "Baseline quota and flip rules use only prior issue history features.",
            "Current issue features are pre-match risk-fill score and collection-feature aggregates.",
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
                "best_match_counts": report["best_match_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
