from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as guard


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_residual_meta_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_META_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ResidualMetaSpec:
    name: str
    model_kind: str
    quota_share: float
    score_mode: str


def specs() -> list[ResidualMetaSpec]:
    items: list[ResidualMetaSpec] = []
    for model_kind in ("hgb", "logit", "rf"):
        for quota_share in (0.70, 0.74, 0.78):
            for score_mode in ("meta", "meta_base", "meta_ev", "meta_cover"):
                name = f"residual_meta|{model_kind}|q{quota_share:.2f}|{score_mode}"
                items.append(ResidualMetaSpec(name, model_kind, quota_share, score_mode))
    return items


def empty_stats() -> dict[str, float | int]:
    return {"sample_count": 0, "action_count": 0, "hit_count": 0, "total_roi": 0.0}


def add_prediction(stats: dict[str, float | int], row: Mapping[str, Any], side: str) -> None:
    stats["sample_count"] = int(stats["sample_count"]) + 1
    if side not in SIDES:
        return
    stats["action_count"] = int(stats["action_count"]) + 1
    stats["hit_count"] = int(stats["hit_count"]) + base.hit_for(row, side)
    stats["total_roi"] = float(stats["total_roi"]) + base.roi_for(row, side)


def metric_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    metrics = base.metrics_from_stats(stats)
    return {
        "sample_count": metrics["sample_count"],
        "action_count": metrics["action_count"],
        "action_share_pct": metrics["action_share_pct"],
        "hit_count": metrics["hit_count"],
        "hit_rate_pct": metrics["hit_rate_pct"],
        "roi_on_stake": metrics["roi_on_stake"],
    }


def candidate_vector(row: Mapping[str, Any], side: str, side_prob: float) -> list[float]:
    features = base.side_features(row, side)
    return base.side_success_feature_vector(row, side) + [
        side_prob,
        features["ev"],
        features["cover"],
        features["margin"],
        features["confidence"],
        features["quality"],
        features["abs_line"],
    ]


def build_model(model_kind: str) -> Any:
    if model_kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=70,
            learning_rate=0.05,
            max_leaf_nodes=11,
            min_samples_leaf=18,
            l2_regularization=0.20,
            random_state=42,
        )
    if model_kind == "rf":
        return RandomForestClassifier(
            n_estimators=80,
            max_depth=5,
            min_samples_leaf=14,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.65, max_iter=1000, solver="lbfgs", random_state=42),
    )


def positive_class_index(model: Any) -> int:
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        classes = list(model.named_steps["logisticregression"].classes_)
    return classes.index(1) if 1 in classes else len(classes) - 1


def positive_probabilities(model: Any, x: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(x)
    return probs[:, positive_class_index(model)]


def fit_meta_models(meta_features: list[list[float]], meta_labels: list[int]) -> dict[str, Any]:
    if len(meta_labels) < MIN_META_SAMPLES or len(set(meta_labels)) < 2:
        return {}
    x = np.asarray(meta_features, dtype=float)
    y = np.asarray(meta_labels, dtype=int)
    models: dict[str, Any] = {}
    for model_kind in ("hgb", "logit", "rf"):
        model = build_model(model_kind)
        model.fit(x, y)
        models[model_kind] = model
    return models


def row_score(row: Mapping[str, Any], side: str, side_prob: float, meta_prob: float, spec: ResidualMetaSpec) -> float:
    features = base.side_features(row, side)
    if spec.score_mode == "meta_base":
        return meta_prob * 0.75 + side_prob * 0.25
    if spec.score_mode == "meta_ev":
        return meta_prob * 0.70 + max(features["ev"], -0.80) * 0.18 + features["margin"] * 0.12
    if spec.score_mode == "meta_cover":
        return meta_prob * 0.70 + features["cover"] * 0.22 + features["margin"] * 0.08
    return meta_prob


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    meta_features: list[list[float]] = []
    meta_labels: list[int] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        base_model = guard.fit_numeric(train_rows)
        if base_model is None:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "base model unavailable"})
            train_rows.extend(issue_rows)
            continue
        candidates: list[tuple[Mapping[str, Any], str, float, list[float]]] = []
        for row in issue_rows:
            side, side_prob = guard.base_candidate(row, base_model)
            candidates.append((row, side, side_prob, candidate_vector(row, side, side_prob)))

        meta_models = fit_meta_models(meta_features, meta_labels)
        meta_probs_by_kind: dict[str, dict[int, float]] = {}
        if meta_models:
            x_issue = np.asarray([vector for _row, _side, _side_prob, vector in candidates], dtype=float)
            for model_kind, model in meta_models.items():
                probs = positive_probabilities(model, x_issue)
                meta_probs_by_kind[model_kind] = {
                    id(row): float(prob) for (row, _side, _side_prob, _vector), prob in zip(candidates, probs)
                }

        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            model_probs = meta_probs_by_kind.get(spec.model_kind, {})
            for row_index, (row, side, side_prob, _vector) in enumerate(candidates):
                meta_prob = model_probs.get(id(row), side_prob)
                scored.append((row_score(row, side, side_prob, meta_prob, spec), -row_index, row, side))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.quota_share)
            selected = {id(row): side for _score, _neg, row, side in scored[:target_count]}
            for row in issue_rows:
                add_prediction(stats_by_name[spec.name], row, selected.get(id(row), ""))

        for row, side, side_prob, vector in candidates:
            meta_features.append(vector)
            meta_labels.append(base.hit_for(row, side))
        train_rows.extend(issue_rows)

    ranked = []
    spec_by_name = {spec.name: spec for spec in all_specs}
    for name, stats in stats_by_name.items():
        ranked.append({"name": name, "spec": asdict(spec_by_name[name]), "metrics": metric_summary(stats)})
    ge70 = [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0]
    ge70_by_hit = sorted(
        ge70,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            float(item["metrics"]["roi_on_stake"]),
        ),
        reverse=True,
    )
    ranked_by_goal = sorted(ranked, key=lambda item: base.candidate_score(item["metrics"], 0.70, 0.70), reverse=True)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Residual meta-classifier over the base numeric candidate side. Meta models train only on prior issue candidate outcomes.",
        "sample_count": int(ranked[0]["metrics"]["sample_count"]) if ranked else 0,
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "best_by_goal": ranked_by_goal[:20],
        "leakage_guards": [
            "Base model trains only on prior issues.",
            "Residual meta model trains only on prior issue base-candidate rows.",
            "Current issue candidate labels are appended only after the issue is scored.",
            "No match_id side map, final recommendation, or current-issue result is used for side selection.",
        ],
    }


def main() -> int:
    report = evaluate()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_with_action_share_ge_70"] or report["best_by_goal"][0]
    metrics = best["metrics"]
    print(f"wrote {OUTPUT_PATH}")
    print(
        "best_ge70_or_goal",
        metrics["sample_count"],
        metrics["action_count"],
        f"{metrics['action_share_pct']}%",
        metrics["hit_count"],
        f"{metrics['hit_rate_pct']}%",
    )
    print(best["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
