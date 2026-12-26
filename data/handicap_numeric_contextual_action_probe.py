from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base
import handicap_contextual_quota_flip_model_probe as contextual
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_meta_selector_probe as meta
import handicap_issue_quality_quota_probe as issue_quality
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_numeric_contextual_action_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")

FEATURE_KEYS = (
    "issue_match_count",
    "issue_number",
    "issue_mod100",
    "risk_score_all_mean",
    "risk_score_all_std",
    "risk_score_all_min",
    "risk_score_all_max",
    "risk_score_all_q10",
    "risk_score_all_q25",
    "risk_score_all_q50",
    "risk_score_all_q75",
    "risk_score_all_q90",
    "risk_score_top70_mean",
    "risk_score_top70_std",
    "risk_score_top70_min",
    "risk_score_top70_max",
    "risk_score_top70_q10",
    "risk_score_top70_q25",
    "risk_score_top70_q50",
    "risk_score_top70_q75",
    "risk_score_top70_q90",
    "risk_score_top50_mean",
    "risk_score_top50_std",
    "risk_score_top50_to_top70",
    "risk_score_top70_to_all",
    "risk_support_top70_mean",
    "risk_support_top70_std",
    "top70_side_share=home",
    "top70_side_share=away",
    "top70_source_share=guard_base",
    "top70_source_share=guard_flip",
    "top70_source_share=fill",
    "top70_source_share=opposite",
    "row_abs_line_mean",
    "row_abs_line_std",
    "row_line_move_abs_mean",
    "row_max_cover_mean",
    "row_abs_cover_diff_mean",
    "row_max_ev_mean",
    "row_abs_ev_diff_mean",
    "row_confidence_mean",
    "row_quality_mean",
    "row_rating_gap_abs_mean",
    "row_list_heat_abs_gap_mean",
    "league_unique_count",
    "league_top_share",
    "hist_fixed70_rate_2_mean",
    "hist_fixed70_rate_3_mean",
    "hist_fixed70_rate_3_min",
    "hist_fixed70_rate_3_max",
    "hist_fixed70_rate_3_range",
    "hist_fixed70_rate_3_mean_delta_all",
    "hist_fixed70_rate_5_mean",
    "hist_fixed70_rate_8_mean",
    "hist_fixed70_rate_8_min",
    "hist_fixed70_rate_8_max",
    "hist_top50_rate_3_mean",
    "hist_top50_rate_3_min",
    "hist_top50_rate_3_max",
    "hist_top50_rate_5_mean",
    "hist_top50_rate_8_mean",
    "hist_all_rate_3_mean",
    "hist_all_rate_3_max",
    "hist_all_rate_5_mean",
    "hist_fixed70_flip_advantage_3_mean",
    "hist_fixed70_flip_advantage_3_min",
    "hist_fixed70_flip_advantage_3_max",
    "hist_fixed70_flip_advantage_8_min",
    "hist_fixed70_flip_advantage_8_mean",
    "hist_fixed70_flip_advantage_8_max",
    "hist_top50_flip_advantage_3_mean",
    "hist_top50_flip_advantage_8_mean",
    "hist_all_flip_advantage_3_mean",
    "hist_all_flip_advantage_8_mean",
)


@dataclass(frozen=True)
class NumericSpec:
    name: str
    model_kind: str
    target_kind: str
    train_window: int
    min_issues: int
    alpha: float
    quota_penalty: float
    k: int


def specs() -> list[NumericSpec]:
    items: list[NumericSpec] = []
    for target_kind in ("rate", "margin70", "utility65", "utility60"):
        for train_window in (0, 48):
            for min_issues in (10, 16, 24):
                for alpha in (0.5, 2.0, 8.0):
                    for quota_penalty in (0.0, 0.03, 0.06):
                        label = train_window if train_window else "all"
                        name = (
                            f"numeric_context_action|ridge|{target_kind}|w{label}|min{min_issues}"
                            f"|a{alpha:.1f}|pen{quota_penalty:.2f}"
                        )
                        items.append(NumericSpec(name, "ridge", target_kind, train_window, min_issues, alpha, quota_penalty, 0))
                for k in (5, 9, 15):
                    for quota_penalty in (0.0, 0.03):
                        label = train_window if train_window else "all"
                        name = (
                            f"numeric_context_action|knn{k}|{target_kind}|w{label}|min{min_issues}"
                            f"|pen{quota_penalty:.2f}"
                        )
                        items.append(NumericSpec(name, "knn", target_kind, train_window, min_issues, 0.0, quota_penalty, k))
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


def feature_value(features: Mapping[str, Any], key: str) -> float:
    value = base.safe_float(features.get(key, 0.0))
    return value if math.isfinite(value) else 0.0


def numeric_vector(issue_features: Mapping[str, Any], action: contextual.Action, issue_size: int) -> list[float]:
    action_count = min(issue_size, math.ceil(issue_size * action.quota))
    values = [feature_value(issue_features, key) for key in FEATURE_KEYS]
    action_values = [
        action.quota,
        action_count / max(issue_size, 1),
        1.0 if action.flip else 0.0,
        action.quota * (1.0 if action.flip else 0.0),
    ]
    interaction_keys = (
        "hist_fixed70_rate_3_max",
        "hist_fixed70_rate_8_mean",
        "hist_fixed70_flip_advantage_8_min",
        "risk_score_top70_mean",
        "top70_source_share=guard_base",
    )
    interactions: list[float] = []
    for key in interaction_keys:
        value = feature_value(issue_features, key)
        interactions.extend([action.quota * value, (1.0 if action.flip else 0.0) * value])
    return values + action_values + interactions


def issue_action_examples(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]],
    issue_features: Mapping[str, Any],
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for action in contextual.action_grid():
        labels = contextual.action_result(issue_rows, scored, action)
        examples.append(
            {
                "action": action,
                "features": numeric_vector(issue_features, action, len(issue_rows)),
                "labels": labels,
            }
        )
    return examples


def scoped_examples(examples: list[dict[str, Any]], spec: NumericSpec) -> list[dict[str, Any]]:
    grid_size = len(contextual.action_grid())
    if spec.train_window:
        return examples[-spec.train_window * grid_size :]
    return examples


def predict_scores(
    train_examples: list[dict[str, Any]],
    current_examples: list[dict[str, Any]],
    spec: NumericSpec,
) -> list[float] | None:
    scoped = scoped_examples(train_examples, spec)
    issue_count = len(scoped) // len(contextual.action_grid())
    if issue_count < spec.min_issues:
        return None
    y = np.asarray([float(example["labels"][spec.target_kind]) for example in scoped], dtype=float)
    x_train = np.asarray([example["features"] for example in scoped], dtype=float)
    x_current = np.asarray([example["features"] for example in current_examples], dtype=float)
    if spec.model_kind == "knn":
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_train)
        current_scaled = scaler.transform(x_current)
        preds: list[float] = []
        k = min(spec.k, len(scoped))
        for row in current_scaled:
            distances = np.linalg.norm(x_scaled - row, axis=1)
            top = np.argsort(distances)[:k]
            weights = 1.0 / np.maximum(distances[top], 0.001)
            preds.append(float(np.average(y[top], weights=weights)))
        return preds
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    current_scaled = scaler.transform(x_current)
    model = Ridge(alpha=spec.alpha)
    model.fit(x_scaled, y)
    return [float(value) for value in model.predict(current_scaled)]


def choose_action(
    predictions: list[float] | None,
    current_examples: list[dict[str, Any]],
    spec: NumericSpec,
    fallback: contextual.Action,
) -> contextual.Action:
    if predictions is None:
        return fallback
    ranked: list[tuple[float, float, int, contextual.Action]] = []
    for index, (prediction, example) in enumerate(zip(predictions, current_examples)):
        action = example["action"]
        score = prediction - spec.quota_penalty * action.quota
        ranked.append((score, action.quota, -index, action))
    ranked.sort(reverse=True)
    return ranked[0][3]


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    action_counts = {spec.name: Counter() for spec in all_specs}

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
    action_examples: list[dict[str, Any]] = []
    feature_histories: dict[str, list[float]] = defaultdict(list)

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
        current_action_examples = issue_action_examples(issue_rows, scored, current_features)
        fallback = contextual.fallback_action(current_features, feature_histories)

        prediction_cache: dict[tuple[str, str, int, float, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.target_kind, spec.train_window, spec.alpha, spec.k)
            if key not in prediction_cache:
                prediction_cache[key] = predict_scores(action_examples, current_action_examples, spec)
            action = choose_action(prediction_cache[key], current_action_examples, spec, fallback)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, action.quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            action_counts[spec.name][f"q{action.quota:.2f}|flip{int(action.flip)}"] += 1
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                final_side = contextual.other_side(side) if action.flip else side
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, final_side)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        action_examples.extend(issue_action_examples(issue_rows, scored, current_features))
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
        "action_example_count": len(action_examples),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": top_overall[:25],
        "best_action_counts": dict(action_counts.get(best_name, {})),
        "fallback_rule": "hist_fixed70_rate_3_max quota plus hist_fixed70_flip_advantage_8_min issue flip",
        "leakage_guards": [
            "Numeric action models train only on prior issue action-grid examples.",
            "Current issue labels are appended only after all specs score the current issue.",
            "Risk-fill score order and issue features are generated from prior histories only.",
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
                "best_action_counts": report["best_action_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
