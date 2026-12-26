from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_contextual_quota_flip_model_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")
ACTION_QUOTAS = (0.35, 0.40, 0.45, 0.50, 0.56, 0.64, 0.66, 0.70, 0.76, 0.82, 0.86, 0.90, 0.95, 1.00)


@dataclass(frozen=True)
class ContextSpec:
    name: str
    model_kind: str
    target_kind: str
    min_issues: int
    train_window: int
    quota_penalty: float


@dataclass(frozen=True)
class Action:
    quota: float
    flip: bool


def specs() -> list[ContextSpec]:
    items: list[ContextSpec] = []
    for model_kind in ("ridge", "knn"):
        for target_kind in ("rate", "margin70", "utility65", "utility60"):
            for min_issues in (10, 16):
                for train_window in (0, 48):
                    for quota_penalty in (0.0, 0.05):
                        label = train_window if train_window else "all"
                        name = (
                            f"contextual_quota_flip|{model_kind}|{target_kind}|min{min_issues}"
                            f"|w{label}|pen{quota_penalty:.2f}"
                        )
                        items.append(ContextSpec(name, model_kind, target_kind, min_issues, train_window, quota_penalty))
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


def fallback_action(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> Action:
    quota_key = "hist_fixed70_rate_3_max"
    quota_history = feature_histories.get(quota_key, [])
    if len(quota_history) < 10:
        quota = 0.66
    else:
        quota_value = float(current_features.get(quota_key, 0.0))
        quota_low = quantile(quota_history, 0.30)
        quota_high = quantile(quota_history, 0.70)
        if quota_value <= quota_low:
            quota = 0.86
        elif quota_value >= quota_high:
            quota = 0.45
        else:
            quota = 0.66

    flip_key = "hist_fixed70_flip_advantage_8_min"
    flip_history = feature_histories.get(flip_key, [])
    flip = False
    if len(flip_history) >= 6:
        flip_value = float(current_features.get(flip_key, 0.0))
        flip_low = quantile(flip_history, 0.30)
        flip_high = quantile(flip_history, 0.70)
        flip = flip_low < flip_value < flip_high
    return Action(quota, flip)


def action_grid() -> list[Action]:
    return [Action(quota, flip) for quota in ACTION_QUOTAS for flip in (False, True)]


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def action_result(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]],
    action: Action,
) -> dict[str, float]:
    count = min(len(issue_rows), math.ceil(len(issue_rows) * action.quota))
    hits = 0
    for _score, _actions, _neg, row, side, _source in scored[:count]:
        final_side = other_side(side) if action.flip else side
        hits += guard.hit_for(row, final_side)
    return {
        "action_count": float(count),
        "hit_count": float(hits),
        "rate": hits / count if count else 0.0,
        "margin70": hits - 0.70 * count,
        "utility65": hits - 0.65 * count,
        "utility60": hits - 0.60 * count,
    }


def action_features(issue_features: Mapping[str, float], action: Action, issue_size: int) -> dict[str, float]:
    output = {key: float(value) for key, value in issue_features.items() if math.isfinite(float(value))}
    action_count = min(issue_size, math.ceil(issue_size * action.quota))
    output["action_quota"] = action.quota
    output["action_count_share"] = action_count / max(issue_size, 1)
    output["action_flip"] = 1.0 if action.flip else 0.0
    output[f"action_quota={action.quota:.2f}"] = 1.0
    output[f"action_flip={int(action.flip)}"] = 1.0
    output[f"action_pair={action.quota:.2f}|{int(action.flip)}"] = 1.0
    return output


def issue_action_examples(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]],
    issue_features: Mapping[str, float],
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for action in action_grid():
        labels = action_result(issue_rows, scored, action)
        examples.append(
            {
                "action": action,
                "features": action_features(issue_features, action, len(issue_rows)),
                "labels": labels,
            }
        )
    return examples


def fit_predict(
    train_examples: list[dict[str, Any]],
    current_examples: list[dict[str, Any]],
    spec: ContextSpec,
) -> list[float] | None:
    if len(train_examples) < spec.min_issues * len(action_grid()):
        return None
    scoped = train_examples[-spec.train_window * len(action_grid()) :] if spec.train_window else train_examples
    issue_count = len(scoped) // len(action_grid())
    if issue_count < spec.min_issues:
        return None

    y = np.asarray([float(example["labels"][spec.target_kind]) for example in scoped], dtype=float)
    train_dicts = [dict(example["features"]) for example in scoped]
    current_dicts = [dict(example["features"]) for example in current_examples]
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(train_dicts)
    x_current = vectorizer.transform(current_dicts)

    if spec.model_kind == "knn":
        sims = cosine_similarity(x_current, x_train)
        preds: list[float] = []
        k = min(42, len(scoped))
        for row in sims:
            top = np.argsort(row)[-k:]
            weights = np.asarray([max(float(row[index]), 0.001) for index in top], dtype=float)
            preds.append(float(np.average(y[top], weights=weights)))
        return preds

    if spec.model_kind == "extra":
        model = ExtraTreesRegressor(n_estimators=32, max_depth=4, min_samples_leaf=5, random_state=42, n_jobs=1)
        x_fit = x_train
    elif spec.model_kind == "rf":
        model = RandomForestRegressor(n_estimators=64, max_depth=5, min_samples_leaf=5, random_state=42, n_jobs=1)
        x_fit = x_train
    else:
        model = make_pipeline(StandardScaler(), Ridge(alpha=3.0))
        x_fit = x_train
    model.fit(x_fit, y)
    return [float(value) for value in model.predict(x_current)]


def scoped_issue_count(train_examples: list[dict[str, Any]], spec: ContextSpec) -> int:
    grid_size = len(action_grid())
    if spec.train_window:
        return min(len(train_examples), spec.train_window * grid_size) // grid_size
    return len(train_examples) // grid_size


def choose_action(
    predictions: list[float] | None,
    current_examples: list[dict[str, Any]],
    spec: ContextSpec,
    fallback: Action,
) -> Action:
    if predictions is None:
        return fallback
    ranked: list[tuple[float, float, int, Action]] = []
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

        current_issue_features = issue_quality.issue_quality_features(issue_rows, scored, current_meta_features, strategy_name)
        current_issue_features.update(flip_probe.rolling_features(issue_examples))
        current_action_examples = issue_action_examples(issue_rows, scored, current_issue_features)
        fallback = fallback_action(current_issue_features, feature_histories)

        model_cache: dict[tuple[str, str, int], list[float] | None] = {}
        for spec in all_specs:
            if scoped_issue_count(action_examples, spec) < spec.min_issues:
                predictions_for_spec = None
            else:
                key = (spec.model_kind, spec.target_kind, spec.train_window)
                if key not in model_cache:
                    model_cache[key] = fit_predict(action_examples, current_action_examples, spec)
                predictions_for_spec = model_cache[key]
            action = choose_action(predictions_for_spec, current_action_examples, spec, fallback)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, action.quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            action_counts[spec.name][f"q{action.quota:.2f}|flip{int(action.flip)}"] += 1
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                final_side = other_side(side) if action.flip else side
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, final_side)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_issue_features, "labels": labels})
        action_examples.extend(issue_action_examples(issue_rows, scored, current_issue_features))
        for key in flip_probe.history_feature_keys():
            feature_histories[key].append(float(current_issue_features.get(key, 0.0)))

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
            "Contextual action models train only on prior issue action-grid examples.",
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
