from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_issue_override_fifth_fast_probe as fifth


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_quota_surface_model_probe_latest.json")
TARGET_SHARE = 0.70
QUOTA_SETS = (
    (0.30, 0.45, 0.66, 0.76, 0.86),
    (0.30, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95),
    (0.35, 0.50, 0.66, 0.82, 0.95),
)


@dataclass(frozen=True)
class SurfaceSpec:
    name: str
    model_kind: str
    min_issues: int
    train_window: int
    quota_values: tuple[float, ...]
    quota_weight: float
    fallback: str


def specs() -> list[SurfaceSpec]:
    items: list[SurfaceSpec] = []
    for model_kind in ("knn", "ridge", "extra"):
        for min_issues in (8, 12, 16):
            for train_window in (0, 48):
                for quota_values in QUOTA_SETS:
                    quota_label = "-".join(f"{value:.2f}" for value in quota_values)
                    for quota_weight in (-0.06, -0.03, 0.0, 0.03, 0.06):
                        for fallback in ("fixed", "middle"):
                            window_label = train_window if train_window else "all"
                            name = (
                                f"issue_quota_surface|{model_kind}|min{min_issues}|w{window_label}"
                                f"|q={quota_label}|qw{quota_weight:+.2f}|fb={fallback}"
                            )
                            items.append(
                                SurfaceSpec(
                                    name,
                                    model_kind,
                                    min_issues,
                                    train_window,
                                    quota_values,
                                    quota_weight,
                                    fallback,
                                )
                            )
    return items


def summarize(stats: dict[str, int]) -> dict[str, Any]:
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


def rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


def add_top(items: list[dict[str, Any]], item: dict[str, Any], limit: int = 25) -> None:
    items.append(item)
    if len(items) > limit * 2:
        items.sort(key=rank_key, reverse=True)
        del items[limit:]


def hit_prefix(state: fifth.fourth.IssueState) -> list[int]:
    return state.flip_prefix_hits if state.flip else state.normal_prefix_hits


def quota_rate_labels(state: fifth.fourth.IssueState, quota_values: tuple[float, ...]) -> list[float]:
    prefix = hit_prefix(state)
    labels: list[float] = []
    for quota in quota_values:
        count = max(1, min(state.issue_size, math.ceil(state.issue_size * quota)))
        labels.append(prefix[count] / count if count else 0.0)
    return labels


def model_prediction(
    examples: list[dict[str, Any]],
    current_features: dict[str, float],
    spec: SurfaceSpec,
) -> np.ndarray | None:
    if len(examples) < spec.min_issues:
        return None
    scoped = examples[-spec.train_window :] if spec.train_window else examples
    if len(scoped) < spec.min_issues:
        return None

    y = np.asarray([item["labels"][spec.quota_values] for item in scoped], dtype=float)
    x_dicts = [dict(item["features"]) for item in scoped]
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(x_dicts)
    x_current = vectorizer.transform([current_features])

    if spec.model_kind == "knn":
        sims = cosine_similarity(x_current, x_train)[0]
        count = min(9, len(scoped))
        top = np.argsort(sims)[-count:]
        weights = np.asarray([max(float(sims[index]), 0.001) for index in top], dtype=float)
        return np.average(y[top], weights=weights, axis=0)

    if spec.model_kind == "extra":
        model = ExtraTreesRegressor(n_estimators=64, max_depth=4, min_samples_leaf=3, random_state=42, n_jobs=1)
    else:
        model = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
    model.fit(x_train, y)
    return np.asarray(model.predict(x_current)[0], dtype=float)


def choose_quota(prediction: np.ndarray | None, state: fifth.fourth.IssueState, spec: SurfaceSpec) -> float:
    if prediction is None:
        if spec.fallback == "middle":
            return spec.quota_values[len(spec.quota_values) // 2]
        return state.quota
    scores = [float(value) + spec.quota_weight * quota for value, quota in zip(prediction, spec.quota_values)]
    return spec.quota_values[int(np.argmax(scores))]


def replay() -> dict[str, Any]:
    states, skipped, sample_count = fifth.build_states()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    quota_counts = {spec.name: Counter() for spec in all_specs}
    top_overall: list[dict[str, Any]] = []
    top_ge70: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []

    for state in states:
        prediction_cache: dict[tuple[str, int, int, tuple[float, ...]], np.ndarray | None] = {}
        for spec in all_specs:
            model_key = (spec.model_kind, spec.min_issues, spec.train_window, spec.quota_values)
            if model_key not in prediction_cache:
                prediction_cache[model_key] = model_prediction(examples, state.features, spec)
            quota = choose_quota(prediction_cache[model_key], state, spec)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(state.issue_size, spec_stats, quota, TARGET_SHARE)
            prefix = hit_prefix(state)
            spec_stats["sample_count"] += state.issue_size
            spec_stats["action_count"] += count
            spec_stats["hit_count"] += prefix[count]
            quota_counts[spec.name][f"{quota:.2f}"] += 1

        labels_by_quota = {quota_values: quota_rate_labels(state, quota_values) for quota_values in QUOTA_SETS}
        examples.append({"features": state.features, "labels": labels_by_quota})

    best_ge70: dict[str, Any] = {}
    best_quota_counts: Counter[str] = Counter()
    for spec in all_specs:
        item = {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        add_top(top_overall, item)
        if float(item["metrics"]["action_share_pct"]) >= 70.0:
            add_top(top_ge70, item)
            if not best_ge70 or rank_key(item) > rank_key(best_ge70):
                best_ge70 = item
                best_quota_counts = quota_counts[spec.name]

    top_overall.sort(key=rank_key, reverse=True)
    top_ge70.sort(key=rank_key, reverse=True)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": best_ge70,
        "top_with_action_share_ge_70": top_ge70[:25],
        "top_overall": top_overall[:25],
        "best_quota_counts": dict(best_quota_counts),
        "fixed_stack": [
            "first: hist_all_flip_advantage_12_max|min20|low0.20|q0.76|flip=flip",
            "second: hist_all_rate_last_delta_all|min8|low0.20|q0.30|flip=keep|base_only",
            "third: hist_all_rate_3_mean_delta_all|min8|low0.35|q0.86|flip=keep|base_only",
            "fourth: row_max_ev_q10|min16|inside0.40-0.60|q0.86|flip=keep|any",
            "fifth: abs_ev_diff_min|min6|inside0.15-0.85|q=keep|flip=normal|base_only",
        ],
        "leakage_guards": [
            "Quota-surface models train only on prior issue feature/label examples.",
            "Current issue quota labels are appended only after all specs score the current issue.",
            "The selected side direction is the fixed fifth-stack direction; models choose quota only.",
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
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
