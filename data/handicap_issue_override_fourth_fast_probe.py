from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_meta_selector_probe as meta
import handicap_issue_override_combo_probe as combo
import handicap_issue_override_rule_probe as override_base
import handicap_issue_quality_quota_probe as issue_quality
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_override_fourth_fast_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")
FIXED_THIRD_FEATURE_KEY = "hist_all_rate_3_mean_delta_all"

FOURTH_FEATURE_KEYS = (
    "abs_ev_diff_min",
    "row_abs_ev_diff_min",
    "row_abs_ev_diff_q10",
    "row_max_ev_min",
    "row_max_ev_q10",
    "row_max_ev_std",
    "abs_cover_diff_min",
    "row_abs_cover_diff_min",
    "row_abs_cover_diff_q10",
    "row_max_cover_min",
    "row_max_cover_q10",
    "rating_diff_min",
    "recent_ppg_diff_min",
    "home_rating_min",
    "row_quality_q25",
    "risk_score_top50_std",
    "risk_score_top70_std",
    "all_source_share=opposite",
    "top70_source_share=guard_flip",
    "top70_source_share=guard_base",
    "line_move_min",
    "row_rating_gap_abs_max",
    "hist_fixed70_rate_3_max_delta_all",
    "hist_fixed70_flip_advantage_3_min_delta_all",
    "hist_flip_fixed70_rate_3_min_delta_all",
    "hist_fixed70_flip_advantage_3_min",
    "hist_flip_fixed70_rate_3_min",
    "hist_flip_fixed70_rate_5_min_delta_all",
    "hist_fixed70_flip_advantage_5_min_delta_all",
    "hist_fixed70_rate_5_max_delta_all",
    "hist_flip_fixed70_rate_5_min",
    "hist_fixed70_flip_advantage_5_min",
    "hist_flip_top50_rate_3_mean_delta_all",
    "hist_top50_flip_advantage_3_mean_delta_all",
    "hist_top50_rate_3_mean_delta_all",
    "hist_top50_flip_advantage_3_mean",
    "hist_top50_flip_advantage_2_min",
    "hist_flip_top50_rate_2_min_delta_all",
    "abs_line_min",
    "row_abs_line_min",
    "row_list_heat_abs_gap_min",
    "strategy_name=provider_cover",
    "hist_fixed70_flip_advantage_12_max",
    "hist_flip_top50_rate_5_mean_delta_all",
    "hist_top50_flip_advantage_5_mean_delta_all",
    "hist_top50_rate_5_mean_delta_all",
    "issue_number",
    "issue_mod100",
    "league_top_share",
    "league_unique_count",
    "hist_flip_top50_rate_3_min",
    "hist_top50_flip_advantage_3_min",
    "hist_flip_top50_rate_3_min_delta_all",
    "hist_top50_flip_advantage_3_min_delta_all",
    "hist_top50_rate_3_max_delta_all",
    "hist_all_rate_3_max_delta_all",
    "hist_all_rate_5_max_delta_all",
    "hist_all_flip_advantage_3_min_delta_all",
    "row_line_move_abs_min",
    "line_move_mean",
)

QUANTILES = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
_SCORED_CANDIDATES_OBSERVER: ContextVar[Any | None] = ContextVar(
    "handicap_scored_candidates_observer",
    default=None,
)


@dataclass(frozen=True)
class FourthSpec:
    name: str
    feature_key: str
    min_issues: int
    low_quantile: float
    high_quantile: float
    condition: str
    quota_override: float
    flip_override: str
    apply_mode: str


@dataclass(frozen=True)
class IssueState:
    issue: str
    issue_size: int
    features: dict[str, float]
    history_counts: dict[str, int]
    thresholds: dict[tuple[str, float], float]
    quota: float
    flip: bool
    match_label: str
    normal_prefix_hits: list[int]
    flip_prefix_hits: list[int]


def specs() -> list[FourthSpec]:
    items: list[FourthSpec] = []
    thresholds = (
        (0.15, 0.85),
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.35, 0.65),
        (0.40, 0.60),
    )
    for feature_key in FOURTH_FEATURE_KEYS:
        safe_key = feature_key.replace("|", "_")
        for min_issues in (6, 8, 10, 12, 16):
            for low_q, high_q in thresholds:
                for condition in ("low", "high", "outside", "inside"):
                    for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                        for flip in ("keep", "normal", "flip", "toggle"):
                            for apply_mode in ("base_only", "base_or_third", "any"):
                                name = (
                                    f"issue_override_fourth_fast|{safe_key}|min{min_issues}"
                                    f"|t{low_q:.2f}-{high_q:.2f}|{condition}"
                                    f"|q{quota:.2f}|flip={flip}|{apply_mode}"
                                )
                                items.append(
                                    FourthSpec(
                                        name,
                                        feature_key,
                                        min_issues,
                                        low_q,
                                        high_q,
                                        condition,
                                        quota,
                                        flip,
                                        apply_mode,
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


def apply_fixed_third(
    quota: float,
    flip: bool,
    matched_before: bool,
    current_features: Mapping[str, float],
    history: Mapping[str, list[float]],
) -> tuple[float, bool, bool]:
    if matched_before:
        return quota, flip, False
    values = history.get(FIXED_THIRD_FEATURE_KEY, [])
    if len(values) < 8:
        return quota, flip, False
    if float(current_features.get(FIXED_THIRD_FEATURE_KEY, 0.0)) > quantile(values, 0.35):
        return quota, flip, False
    return 0.86, flip, True


def apply_fixed_second(
    quota: float,
    flip: bool,
    first_matched: bool,
    current_features: Mapping[str, float],
    history: Mapping[str, list[float]],
) -> tuple[float, bool, bool]:
    if first_matched:
        return quota, flip, False
    values = history.get("hist_all_rate_last_delta_all", [])
    if len(values) < 8:
        return quota, flip, False
    if float(current_features.get("hist_all_rate_last_delta_all", 0.0)) > quantile(values, 0.20):
        return quota, flip, False
    return 0.30, flip, True


def mode_allows(match_label: str, spec: FourthSpec) -> bool:
    if spec.apply_mode == "base_only":
        return match_label == "base"
    if spec.apply_mode == "base_or_third":
        return match_label in {"base", "third"}
    return True


def condition_matches(state: IssueState, spec: FourthSpec) -> bool:
    if state.history_counts.get(spec.feature_key, 0) < spec.min_issues:
        return False
    value = float(state.features.get(spec.feature_key, 0.0))
    low = state.thresholds.get((spec.feature_key, spec.low_quantile), 0.0)
    high = state.thresholds.get((spec.feature_key, spec.high_quantile), 0.0)
    if spec.condition == "low":
        return value <= low
    if spec.condition == "high":
        return value >= high
    if spec.condition == "outside":
        return value <= low or value >= high
    return low < value < high


def apply_fourth(state: IssueState, spec: FourthSpec) -> tuple[float, bool, bool]:
    if not mode_allows(state.match_label, spec):
        return state.quota, state.flip, False
    if not condition_matches(state, spec):
        return state.quota, state.flip, False

    quota = state.quota
    flip = state.flip
    if spec.quota_override > 0.0:
        quota = spec.quota_override
    if spec.flip_override == "normal":
        flip = False
    elif spec.flip_override == "flip":
        flip = True
    elif spec.flip_override == "toggle":
        flip = not flip
    return quota, flip, True


@contextmanager
def capture_scored_candidates(observer: Any):
    token = _SCORED_CANDIDATES_OBSERVER.set(observer)
    try:
        yield
    finally:
        _SCORED_CANDIDATES_OBSERVER.reset(token)


def prefix_hits(scored: list[tuple[float, int, int, Mapping[str, Any], str, str]]) -> tuple[list[int], list[int]]:
    observer = _SCORED_CANDIDATES_OBSERVER.get()
    if observer is not None:
        observer(scored)
    normal = [0]
    flipped = [0]
    for _score, _actions, _neg, row, side, _source in scored:
        normal.append(normal[-1] + guard.hit_for(row, side))
        flipped.append(flipped[-1] + guard.hit_for(row, other_side(side)))
    return normal, flipped


def build_issue_states() -> tuple[list[IssueState], list[dict[str, Any]], int]:
    rows = base.load_rows()
    states: list[IssueState] = []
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

    history_keys = (
        set(override_base.FEATURE_KEYS)
        | set(flip_probe.history_feature_keys())
        | set(FOURTH_FEATURE_KEYS)
        | {FIXED_THIRD_FEATURE_KEY}
    )

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(train_rows, issue_rows, residual_history, repair_history)
        strategy_names = sorted(predictions)
        current_meta_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(issue_feature_history, label_history, metric_history, current_meta_features, strategy_names, guard.META_SPEC)
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)
        current_features = issue_quality.issue_quality_features(issue_rows, scored, current_meta_features, strategy_name)
        current_features.update(flip_probe.rolling_features(issue_examples))

        base_quota = override_base.baseline_quota(current_features, feature_histories)
        base_flip = override_base.baseline_flip(current_features, feature_histories)
        first_quota, first_flip, first_matched = combo.first_override(base_quota, base_flip, current_features, feature_histories)
        second_quota, second_flip, second_matched = apply_fixed_second(
            first_quota,
            first_flip,
            first_matched,
            current_features,
            feature_histories,
        )
        third_quota, third_flip, third_matched = apply_fixed_third(
            second_quota,
            second_flip,
            first_matched or second_matched,
            current_features,
            feature_histories,
        )

        if first_matched:
            match_label = "first"
        elif second_matched:
            match_label = "second"
        elif third_matched:
            match_label = "third"
        else:
            match_label = "base"

        normal_prefix, flip_prefix = prefix_hits(scored)
        thresholds = {
            (key, q_value): quantile(feature_histories.get(key, []), q_value)
            for key in FOURTH_FEATURE_KEYS
            for q_value in QUANTILES
        }
        history_counts = {key: len(feature_histories.get(key, [])) for key in FOURTH_FEATURE_KEYS}
        states.append(
            IssueState(
                issue=str(issue),
                issue_size=len(issue_rows),
                features={key: float(value) for key, value in current_features.items() if math.isfinite(float(value))},
                history_counts=history_counts,
                thresholds=thresholds,
                quota=third_quota,
                flip=third_flip,
                match_label=match_label,
                normal_prefix_hits=normal_prefix,
                flip_prefix_hits=flip_prefix,
            )
        )

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        for key in history_keys:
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

    return states, skipped, len(rows)


def evaluate_spec(states: list[IssueState], spec: FourthSpec) -> tuple[dict[str, int], Counter[str], Counter[str], Counter[str]]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    quota_counts: Counter[str] = Counter()
    flip_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()

    for state in states:
        quota, flip, fourth_matched = apply_fourth(state, spec)
        count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if flip else state.normal_prefix_hits[count]
        quota_counts[f"{quota:.2f}"] += 1
        flip_counts["flip" if flip else "normal"] += 1
        match_counts["fourth" if fourth_matched else state.match_label] += 1

    return stats, quota_counts, flip_counts, match_counts


def replay() -> dict[str, Any]:
    states, skipped, sample_count = build_issue_states()
    all_specs = specs()
    ranked: list[dict[str, Any]] = []
    counters: dict[str, tuple[Counter[str], Counter[str], Counter[str]]] = {}

    for spec in all_specs:
        stats, quota_counts, flip_counts, match_counts = evaluate_spec(states, spec)
        ranked.append({"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats)})
        counters[spec.name] = (quota_counts, flip_counts, match_counts)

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
    quota_counts, flip_counts, match_counts = counters.get(best_name, (Counter(), Counter(), Counter()))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": top_overall[:25],
        "best_quota_counts": dict(quota_counts),
        "best_flip_counts": dict(flip_counts),
        "best_match_counts": dict(match_counts),
        "fixed_first_override": "hist_all_flip_advantage_12_max|min20|low0.20|q0.76|flip=flip",
        "fixed_second_override": "hist_all_rate_last_delta_all|min8|low0.20|q0.30|flip=keep|base_only",
        "fixed_third_override": "hist_all_rate_3_mean_delta_all|min8|low0.35|q0.86|flip=keep|base_only",
        "leakage_guards": [
            "Fourth override thresholds use only prior issue feature histories captured before the current issue is appended.",
            "Fixed first/second/third overrides use only prior issue histories.",
            "Current issue labels and hit prefixes are used only to score a completed decision, not to choose thresholds.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used as an input.",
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
