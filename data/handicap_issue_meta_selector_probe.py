from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_meta_selector_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_META_ISSUES = 12
SIDES = ("home", "away")


@dataclass(frozen=True)
class MetaSpec:
    name: str
    mode: str
    model_kind: str
    min_meta_issues: int
    fallback: str
    knn_k: int = 5


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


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


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = safe_mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


def strategy_rate(history: deque[int], lookback: int, prior: float = 0.56, weight: float = 36.0) -> tuple[float, int]:
    values = list(history)[-lookback:] if lookback else list(history)
    actions = len(values)
    hits = sum(values)
    return (hits + prior * weight) / (actions + weight), actions


def add_numeric(features: dict[str, float], key: str, value: Any) -> None:
    number = base.safe_float(value)
    if math.isfinite(number):
        features[key] = number


def issue_features(
    issue_rows: list[Mapping[str, Any]],
    strategy_histories: Mapping[str, deque[int]],
    strategy_names: list[str],
) -> dict[str, float]:
    output: dict[str, float] = {"issue_match_count": float(len(issue_rows))}
    numeric_series: dict[str, list[float]] = defaultdict(list)
    league_counts: Counter[str] = Counter()
    line_counts: Counter[str] = Counter()
    for row in issue_rows:
        league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
        league_counts[league] += 1
        line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
        line_bucket = f"{floor_bucket(line, 0.25, 5.0):.2f}"
        line_counts[line_bucket] += 1
        home_cover = base.cover_prob(row, "home")
        away_cover = base.cover_prob(row, "away")
        home_ev = base.side_ev(row, "home")
        away_ev = base.side_ev(row, "away")
        values = {
            "line": line,
            "abs_line": abs(line),
            "line_move": line - base.safe_float(base.row_value(row, "handicap_initial_line", 0.0)),
            "quality": base.safe_float(base.row_value(row, "quality_score", 0.0)),
            "confidence": base.safe_float(base.row_value(row, "handicap_confidence", 0.0)),
            "cover_diff": home_cover - away_cover,
            "abs_cover_diff": abs(home_cover - away_cover),
            "ev_diff": home_ev - away_ev,
            "abs_ev_diff": abs(home_ev - away_ev),
            "market_diff": base.safe_float(base.row_value(row, "market_home_prob", 0.0))
            - base.safe_float(base.row_value(row, "market_away_prob", 0.0)),
            "final_diff": base.safe_float(base.row_value(row, "final_home_prob", 0.0))
            - base.safe_float(base.row_value(row, "final_away_prob", 0.0)),
            "home_rating": base.safe_float(base.row_value(row, "home_rating", 0.0)),
            "away_rating": base.safe_float(base.row_value(row, "away_rating", 0.0)),
            "rating_diff": base.safe_float(base.row_value(row, "home_rating", 0.0))
            - base.safe_float(base.row_value(row, "away_rating", 0.0)),
            "recent_ppg_diff": base.safe_float(base.row_value(row, "recent_home_ppg", 0.0))
            - base.safe_float(base.row_value(row, "recent_away_ppg", 0.0)),
        }
        for key, value in values.items():
            numeric_series[key].append(value)
    for key, values in numeric_series.items():
        output[f"{key}_mean"] = safe_mean(values)
        output[f"{key}_std"] = safe_std(values)
        output[f"{key}_min"] = min(values) if values else 0.0
        output[f"{key}_max"] = max(values) if values else 0.0
    total = max(len(issue_rows), 1)
    for league, count in league_counts.most_common(10):
        output[f"league_share={league}"] = count / total
    for line, count in line_counts.most_common(12):
        output[f"line_share={line}"] = count / total
    output["league_unique_count"] = float(len(league_counts))
    output["line_unique_count"] = float(len(line_counts))
    for name in strategy_names:
        rate_all, actions_all = strategy_rate(strategy_histories.get(name, deque()), 0)
        rate_120, actions_120 = strategy_rate(strategy_histories.get(name, deque()), 120)
        rate_240, actions_240 = strategy_rate(strategy_histories.get(name, deque()), 240)
        output[f"strategy_{name}_rate_all"] = rate_all
        output[f"strategy_{name}_actions_all"] = math.log1p(actions_all)
        output[f"strategy_{name}_rate_120"] = rate_120
        output[f"strategy_{name}_actions_120"] = math.log1p(actions_120)
        output[f"strategy_{name}_rate_240"] = rate_240
        output[f"strategy_{name}_actions_240"] = math.log1p(actions_240)
    return output


def strategy_issue_metrics(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
) -> dict[str, dict[str, float | int]]:
    metrics: dict[str, dict[str, float | int]] = {}
    for name, selected in predictions.items():
        action = 0
        hit = 0
        for row in issue_rows:
            side = selected.get(id(row), "")
            if side in SIDES:
                action += 1
                hit += hit_for(row, side)
        metrics[name] = {
            "action_count": action,
            "hit_count": hit,
            "hit_rate": hit / action if action else 0.0,
        }
    return metrics


def best_strategy_name(metrics: Mapping[str, Mapping[str, Any]]) -> str:
    ranked = []
    for name, values in metrics.items():
        action = int(values.get("action_count", 0) or 0)
        hit = int(values.get("hit_count", 0) or 0)
        rate = hit / action if action else 0.0
        ranked.append((rate, hit, action, name))
    ranked.sort(reverse=True)
    return ranked[0][3] if ranked else ""


def specs() -> list[MetaSpec]:
    items: list[MetaSpec] = []
    for fallback in ("rolling_repair_best", "rolling_direct300_quality"):
        for min_issues in (12,):
            items.extend(
                [
                    MetaSpec(f"issue_meta|reg_rf|min{min_issues}|fb={fallback}", "reg", "rf", min_issues, fallback),
                    MetaSpec(f"issue_meta|reg_extra|min{min_issues}|fb={fallback}", "reg", "extra", min_issues, fallback),
                ]
            )
            for k in (5,):
                items.append(MetaSpec(f"issue_meta|knn{k}|min{min_issues}|fb={fallback}", "knn", "knn", min_issues, fallback, k))
    return items


def class_model(kind: str) -> Any:
    if kind == "rf":
        return RandomForestClassifier(n_estimators=120, max_depth=4, min_samples_leaf=4, random_state=42, n_jobs=1)
    if kind == "extra":
        return ExtraTreesClassifier(n_estimators=160, max_depth=4, min_samples_leaf=4, random_state=42, n_jobs=1)
    return RandomForestClassifier(n_estimators=120, max_depth=4, min_samples_leaf=4, random_state=42, n_jobs=1)


def reg_model(kind: str) -> Any:
    if kind == "rf":
        return RandomForestRegressor(n_estimators=40, max_depth=3, min_samples_leaf=4, random_state=42, n_jobs=1)
    if kind == "extra":
        return ExtraTreesRegressor(n_estimators=40, max_depth=3, min_samples_leaf=4, random_state=42, n_jobs=1)
    return Ridge(alpha=2.0, random_state=42)


def choose_by_class(
    issue_feature_history: list[dict[str, float]],
    labels: list[str],
    current_features: dict[str, float],
    spec: MetaSpec,
) -> str:
    if len(issue_feature_history) < spec.min_meta_issues or len(set(labels)) < 2:
        return spec.fallback
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(issue_feature_history)
    model = class_model(spec.model_kind)
    model.fit(x_train, labels)
    return str(model.predict(vectorizer.transform([current_features]))[0])


def choose_by_regression(
    issue_feature_history: list[dict[str, float]],
    metric_history: list[dict[str, dict[str, float | int]]],
    current_features: dict[str, float],
    strategy_names: list[str],
    spec: MetaSpec,
) -> str:
    if len(issue_feature_history) < spec.min_meta_issues:
        return spec.fallback
    train_features: list[dict[str, float]] = []
    train_targets: list[float] = []
    for features, metrics in zip(issue_feature_history, metric_history):
        for name in strategy_names:
            row = dict(features)
            row[f"candidate_strategy={name}"] = 1.0
            train_features.append(row)
            train_targets.append(float(metrics.get(name, {}).get("hit_rate", 0.0)))
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(train_features)
    model = reg_model(spec.model_kind)
    model.fit(x_train, np.asarray(train_targets, dtype=float))
    scored = []
    for name in strategy_names:
        row = dict(current_features)
        row[f"candidate_strategy={name}"] = 1.0
        score = float(model.predict(vectorizer.transform([row]))[0])
        scored.append((score, name))
    scored.sort(reverse=True)
    return scored[0][1] if scored else spec.fallback


def choose_by_knn(
    issue_feature_history: list[dict[str, float]],
    labels: list[str],
    current_features: dict[str, float],
    spec: MetaSpec,
) -> str:
    if len(issue_feature_history) < spec.min_meta_issues:
        return spec.fallback
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(issue_feature_history)
    x_current = vectorizer.transform([current_features])
    similarities = cosine_similarity(x_current, x_train)[0]
    ranked = sorted(enumerate(similarities), key=lambda item: item[1], reverse=True)[: spec.knn_k]
    votes: Counter[str] = Counter()
    for index, similarity in ranked:
        votes[labels[index]] += max(float(similarity), 0.0) + 0.001
    return votes.most_common(1)[0][0] if votes else spec.fallback


def choose_strategy(
    issue_feature_history: list[dict[str, float]],
    label_history: list[str],
    metric_history: list[dict[str, dict[str, float | int]]],
    current_features: dict[str, float],
    strategy_names: list[str],
    spec: MetaSpec,
) -> str:
    if spec.mode == "class":
        return choose_by_class(issue_feature_history, label_history, current_features, spec)
    if spec.mode == "reg":
        return choose_by_regression(issue_feature_history, metric_history, current_features, strategy_names, spec)
    return choose_by_knn(issue_feature_history, label_history, current_features, spec)


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    selected_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}
    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            repair.update_history(repair_history, issue_rows)
            continue
        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_features = issue_features(issue_rows, strategy_histories, strategy_names)
        for spec in all_specs:
            strategy_name = choose_strategy(
                issue_feature_history,
                label_history,
                metric_history,
                current_features,
                strategy_names,
                spec,
            )
            if strategy_name not in predictions:
                strategy_name = spec.fallback if spec.fallback in predictions else strategy_names[0]
            selected_counts[spec.name][strategy_name] += 1
            selected = predictions[strategy_name]
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        metrics = strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(hit_for(row, side))
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(values)}
        for spec, values in ((spec, stats[spec.name]) for spec in all_specs)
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
        "meta_issue_count": len(issue_feature_history),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_selected_strategy_counts": dict(selected_counts.get(best_name, {})),
        "leakage_guards": [
            "Base strategies train only on issues before the scored issue.",
            "Meta models train only on completed prior issue-level examples.",
            "Current issue labels are appended to meta history only after the issue is scored.",
            "Strategy-history features are updated only after each issue is scored.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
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
                "best_selected_strategy_counts": report["best_selected_strategy_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
