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
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_quality_quota_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
TARGET_SHARE = 0.70


@dataclass(frozen=True)
class IssueQuotaSpec:
    name: str
    model_kind: str
    target_kind: str
    min_issues: int
    train_window: int
    low_quota: float
    mid_quota: float
    high_quota: float
    low_quantile: float
    high_quantile: float
    mode: str


def specs() -> list[IssueQuotaSpec]:
    items: list[IssueQuotaSpec] = []
    quota_sets = (
        (0.35, 0.66, 0.95),
        (0.40, 0.66, 0.90),
        (0.45, 0.66, 0.90),
        (0.50, 0.70, 0.86),
        (0.56, 0.70, 0.82),
    )
    for model_kind in ("ridge", "extra", "knn"):
        for target_kind in ("fixed70_rate", "top50_rate"):
            for min_issues in (10, 16):
                for train_window in (0, 48):
                    for low_quota, mid_quota, high_quota in quota_sets:
                        for low_q, high_q in ((0.30, 0.70), (0.40, 0.65)):
                            for mode in ("trend", "fade"):
                                label = train_window if train_window else "all"
                                name = (
                                    f"issue_quality_quota|{model_kind}|{target_kind}|min{min_issues}|w{label}"
                                    f"|q{low_quota:.2f}-{mid_quota:.2f}-{high_quota:.2f}"
                                    f"|t{low_q:.2f}-{high_q:.2f}|{mode}"
                                )
                                items.append(
                                    IssueQuotaSpec(
                                        name,
                                        model_kind,
                                        target_kind,
                                        min_issues,
                                        train_window,
                                        low_quota,
                                        mid_quota,
                                        high_quota,
                                        low_q,
                                        high_q,
                                        mode,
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


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = safe_mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


def add_stats(features: dict[str, float], prefix: str, values: list[float]) -> None:
    if not values:
        features[f"{prefix}_mean"] = 0.0
        features[f"{prefix}_std"] = 0.0
        features[f"{prefix}_min"] = 0.0
        features[f"{prefix}_max"] = 0.0
        return
    features[f"{prefix}_mean"] = safe_mean(values)
    features[f"{prefix}_std"] = safe_std(values)
    features[f"{prefix}_min"] = min(values)
    features[f"{prefix}_max"] = max(values)
    for q_value in (0.10, 0.25, 0.50, 0.75, 0.90):
        features[f"{prefix}_q{int(q_value * 100)}"] = quantile(values, q_value)


def issue_quality_features(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]],
    base_features: Mapping[str, float],
    strategy_name: str,
) -> dict[str, float]:
    features = dict(base_features)
    issue_size = max(len(issue_rows), 1)
    issue_text = str(base.row_value(issue_rows[0], "issue", "") or "") if issue_rows else ""
    try:
        issue_number = float(int(issue_text))
    except ValueError:
        issue_number = 0.0
    features["issue_number"] = issue_number / 100000.0
    features["issue_mod100"] = (issue_number % 100.0) / 100.0 if issue_number else 0.0
    top70_count = min(len(scored), math.ceil(issue_size * 0.70))
    top50_count = min(len(scored), math.ceil(issue_size * 0.50))
    all_scores = [float(item[0]) for item in scored]
    all_actions = [math.log1p(max(int(item[1]), 0)) for item in scored]
    top70 = scored[:top70_count]
    top50 = scored[:top50_count]
    add_stats(features, "risk_score_all", all_scores)
    add_stats(features, "risk_score_top70", [float(item[0]) for item in top70])
    add_stats(features, "risk_score_top50", [float(item[0]) for item in top50])
    add_stats(features, "risk_support_all", all_actions)
    add_stats(features, "risk_support_top70", [math.log1p(max(int(item[1]), 0)) for item in top70])
    features["risk_score_top70_to_all"] = features["risk_score_top70_mean"] - features["risk_score_all_mean"]
    features["risk_score_top50_to_top70"] = features["risk_score_top50_mean"] - features["risk_score_top70_mean"]
    features["strategy_name_hash"] = float(abs(hash(strategy_name)) % 997) / 997.0
    features[f"strategy_name={strategy_name}"] = 1.0

    for prefix, rows in (("top70", top70), ("top50", top50), ("all", scored)):
        total = max(len(rows), 1)
        side_counts = Counter(str(item[4]) for item in rows)
        source_counts = Counter(str(item[5]) for item in rows)
        for side in SIDES:
            features[f"{prefix}_side_share={side}"] = side_counts[side] / total
        for source in ("guard_base", "guard_flip", "fill", "opposite"):
            features[f"{prefix}_source_share={source}"] = source_counts[source] / total

    row_series: dict[str, list[float]] = defaultdict(list)
    league_counts: Counter[str] = Counter()
    for row in issue_rows:
        league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
        league_counts[league] += 1
        home_cover = base.cover_prob(row, "home")
        away_cover = base.cover_prob(row, "away")
        home_ev = base.side_ev(row, "home")
        away_ev = base.side_ev(row, "away")
        line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
        initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
        row_series["abs_line"].append(abs(line))
        row_series["line_move_abs"].append(abs(line - initial_line))
        row_series["max_cover"].append(max(home_cover, away_cover))
        row_series["abs_cover_diff"].append(abs(home_cover - away_cover))
        row_series["max_ev"].append(max(home_ev, away_ev))
        row_series["abs_ev_diff"].append(abs(home_ev - away_ev))
        row_series["confidence"].append(base.safe_float(base.row_value(row, "handicap_confidence", 0.0)))
        row_series["quality"].append(base.safe_float(base.row_value(row, "quality_score", 0.0)))
        row_series["rating_gap_abs"].append(
            abs(
                base.safe_float(base.row_value(row, "home_rating", 0.0))
                - base.safe_float(base.row_value(row, "away_rating", 0.0))
            )
        )
        row_series["list_heat_abs_gap"].append(
            abs(
                base.safe_float(base.row_value(row, "list_heat_win", 0.0))
                - base.safe_float(base.row_value(row, "list_heat_loss", 0.0))
            )
        )
        match_time = str(base.row_value(row, "match_time", "") or "").strip().replace("/", "-")
        try:
            parsed_time = datetime.fromisoformat(match_time)
        except ValueError:
            parsed_time = None
        if parsed_time is not None:
            row_series["match_month"].append(float(parsed_time.month))
            row_series["match_weekday"].append(float(parsed_time.weekday()))
            row_series["match_hour"].append(float(parsed_time.hour))
    for key, values in row_series.items():
        add_stats(features, f"row_{key}", values)
    total = max(len(issue_rows), 1)
    features["league_unique_count"] = float(len(league_counts))
    features["league_top_share"] = league_counts.most_common(1)[0][1] / total if league_counts else 0.0
    return {key: value for key, value in features.items() if math.isfinite(value)}


def issue_labels(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]],
) -> dict[str, float]:
    issue_size = max(len(issue_rows), 1)
    hits = [guard.hit_for(row, side) for _score, _actions, _neg, row, side, _source in scored]
    top70_count = min(len(hits), math.ceil(issue_size * 0.70))
    top50_count = min(len(hits), math.ceil(issue_size * 0.50))
    return {
        "fixed70_rate": sum(hits[:top70_count]) / top70_count if top70_count else 0.0,
        "top50_rate": sum(hits[:top50_count]) / top50_count if top50_count else 0.0,
        "all_rate": sum(hits) / len(hits) if hits else 0.0,
    }


def rolling_label_features(issue_examples: list[dict[str, Any]]) -> dict[str, float]:
    features: dict[str, float] = {}
    for target_kind in ("fixed70_rate", "top50_rate", "all_rate"):
        history = [float(item["labels"][target_kind]) for item in issue_examples]
        for lookback in (2, 3, 5, 8, 12, 24, 0):
            values = history[-lookback:] if lookback else history
            label = str(lookback) if lookback else "all"
            features[f"hist_{target_kind}_{label}_count"] = float(len(values))
            features[f"hist_{target_kind}_{label}_mean"] = safe_mean(values)
            features[f"hist_{target_kind}_{label}_std"] = safe_std(values)
            features[f"hist_{target_kind}_{label}_min"] = min(values) if values else 0.0
            features[f"hist_{target_kind}_{label}_max"] = max(values) if values else 0.0
        if history:
            features[f"hist_{target_kind}_last"] = history[-1]
            features[f"hist_{target_kind}_last_delta_all"] = history[-1] - safe_mean(history)
        if len(history) >= 2:
            features[f"hist_{target_kind}_last_slope"] = history[-1] - history[-2]
        for lookback in (2, 3, 5):
            values = history[-lookback:]
            if len(values) < lookback:
                continue
            all_mean = safe_mean(history)
            features[f"hist_{target_kind}_{lookback}_range"] = max(values) - min(values)
            features[f"hist_{target_kind}_{lookback}_mean_delta_all"] = safe_mean(values) - all_mean
            features[f"hist_{target_kind}_{lookback}_max_delta_all"] = max(values) - all_mean
            features[f"hist_{target_kind}_{lookback}_min_delta_all"] = min(values) - all_mean
    return features


def model_prediction(
    examples: list[dict[str, Any]],
    current_features: dict[str, float],
    spec: IssueQuotaSpec,
) -> float | None:
    if len(examples) < spec.min_issues:
        return None
    scoped = examples[-spec.train_window :] if spec.train_window else examples
    if len(scoped) < spec.min_issues:
        return None
    y = np.asarray([float(item["labels"][spec.target_kind]) for item in scoped], dtype=float)
    x_dicts = [dict(item["features"]) for item in scoped]
    if spec.model_kind == "knn":
        vectorizer = DictVectorizer(sparse=False)
        x_train = vectorizer.fit_transform(x_dicts)
        x_current = vectorizer.transform([current_features])
        sims = cosine_similarity(x_current, x_train)[0]
        count = min(7, len(scoped))
        top = np.argsort(sims)[-count:]
        weights = np.asarray([max(float(sims[index]), 0.001) for index in top], dtype=float)
        return float(np.average(y[top], weights=weights))

    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(x_dicts)
    x_current = vectorizer.transform([current_features])
    if spec.model_kind == "extra":
        model = ExtraTreesRegressor(n_estimators=48, max_depth=4, min_samples_leaf=4, random_state=42, n_jobs=1)
    elif spec.model_kind == "rf":
        model = RandomForestRegressor(n_estimators=80, max_depth=4, min_samples_leaf=4, random_state=42, n_jobs=1)
    else:
        model = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
    model.fit(x_train, y)
    return float(model.predict(x_current)[0])


def quota_from_prediction(prediction: float | None, label_history: list[float], spec: IssueQuotaSpec) -> float:
    if prediction is None or len(label_history) < spec.min_issues:
        return spec.mid_quota
    low = quantile(label_history, spec.low_quantile)
    high = quantile(label_history, spec.high_quantile)
    if spec.mode == "fade":
        if prediction <= low:
            return spec.high_quota
        if prediction >= high:
            return spec.low_quota
        return spec.mid_quota
    if prediction <= low:
        return spec.low_quota
    if prediction >= high:
        return spec.high_quota
    return spec.mid_quota


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    quota_counts = {spec.name: Counter() for spec in all_specs}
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
        current_features = issue_quality_features(issue_rows, scored, current_meta_features, strategy_name)
        current_features.update(rolling_label_features(issue_examples))

        prediction_cache: dict[tuple[str, str, int, int], float | None] = {}
        for spec in all_specs:
            model_key = (spec.model_kind, spec.target_kind, spec.min_issues, spec.train_window)
            if model_key not in prediction_cache:
                prediction_cache[model_key] = model_prediction(issue_examples, current_features, spec)
            target_history = [float(item["labels"][spec.target_kind]) for item in issue_examples]
            quota = quota_from_prediction(prediction_cache[model_key], target_history, spec)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, side)

        labels = issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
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
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": top_overall[:25],
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "leakage_guards": [
            "Issue quota models train only on prior issue feature/label examples.",
            "Current issue features are pre-match risk-fill score and collection-feature aggregates.",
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
