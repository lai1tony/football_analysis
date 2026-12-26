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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_sklearn_quota_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class SklearnQuotaSpec:
    name: str
    model_kind: str
    share: float
    score_mode: str


def specs() -> list[SklearnQuotaSpec]:
    items: list[SklearnQuotaSpec] = []
    for model_kind in ("side_hgb", "side_rf", "side_logit"):
        for share in (0.70, 0.74, 0.78):
            for score_mode in ("prob", "prob_ev", "prob_cover"):
                name = f"sklearn|{model_kind}|q{share:.2f}|{score_mode}"
                items.append(SklearnQuotaSpec(name, model_kind, share, score_mode))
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


def outcome_vector(row: Mapping[str, Any]) -> list[float]:
    return (
        base.logistic_feature_vector(row)
        + base.text_feature_vector(row)
        + base.categorical_feature_vector(row, include_derived=True)
    )


def outcome_arrays(rows: list[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        actual = base.actual_side(row)
        if actual not in SIDES:
            continue
        features.append(outcome_vector(row))
        labels.append(1 if actual == "home" else 0)
    if not features:
        return np.zeros((0, len(outcome_vector({}))), dtype=float), np.zeros((0,), dtype=int)
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=int)


def side_arrays(rows: list[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        actual = base.actual_side(row)
        if actual not in SIDES:
            continue
        for side in SIDES:
            features.append(base.side_success_feature_vector(row, side))
            labels.append(1 if actual == side else 0)
    if not features:
        return np.zeros((0, len(base.side_success_feature_vector({}, "home"))), dtype=float), np.zeros((0,), dtype=int)
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=int)


def build_model(model_kind: str) -> Any:
    if model_kind.endswith("_hgb"):
        return HistGradientBoostingClassifier(
            max_iter=50,
            learning_rate=0.045,
            max_leaf_nodes=15,
            min_samples_leaf=22,
            l2_regularization=0.15,
            random_state=42,
        )
    if model_kind.endswith("_rf"):
        return RandomForestClassifier(
            n_estimators=80,
            max_depth=6,
            min_samples_leaf=18,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.75, max_iter=1000, solver="lbfgs", random_state=42),
    )


def fit_model(train_rows: list[Mapping[str, Any]], model_kind: str) -> Any | None:
    if model_kind.startswith("outcome"):
        x, y = outcome_arrays(train_rows)
    else:
        x, y = side_arrays(train_rows)
    if len(y) < 20 or len(set(int(v) for v in y)) < 2:
        return None
    model = build_model(model_kind)
    model.fit(x, y)
    return model


def positive_class_index(model: Any) -> int:
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        classes = list(model.named_steps["logisticregression"].classes_)
    if 1 in classes:
        return classes.index(1)
    return len(classes) - 1 if classes else -1


def positive_probabilities(model: Any, x: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(x)
    index = positive_class_index(model)
    if index < 0:
        return probs[:, -1]
    return probs[:, index]


def issue_side_predictions(
    issue_rows: list[Mapping[str, Any]],
    model: Any,
    model_kind: str,
) -> dict[int, tuple[str, float]]:
    if model_kind.startswith("outcome"):
        x = np.asarray([outcome_vector(row) for row in issue_rows], dtype=float)
        home_probs = positive_probabilities(model, x)
        return {
            id(row): ("home", float(prob)) if prob >= 0.5 else ("away", float(1.0 - prob))
            for row, prob in zip(issue_rows, home_probs)
        }
    home_x = np.asarray([base.side_success_feature_vector(row, "home") for row in issue_rows], dtype=float)
    away_x = np.asarray([base.side_success_feature_vector(row, "away") for row in issue_rows], dtype=float)
    home_probs = positive_probabilities(model, home_x)
    away_probs = positive_probabilities(model, away_x)
    return {
        id(row): ("home", float(home_prob)) if home_prob >= away_prob else ("away", float(away_prob))
        for row, home_prob, away_prob in zip(issue_rows, home_probs, away_probs)
    }


def row_score(row: Mapping[str, Any], side: str, side_prob: float, spec: SklearnQuotaSpec) -> float:
    features = base.side_features(row, side)
    if spec.score_mode == "prob_ev":
        return side_prob * 0.55 + max(features["ev"], -0.80) * 0.25 + features["margin"] * 0.20
    if spec.score_mode == "prob_cover":
        return side_prob * 0.55 + features["cover"] * 0.30 + features["margin"] * 0.15
    return side_prob


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    model_kinds = sorted({spec.model_kind for spec in all_specs})
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        models = {model_kind: fit_model(train_rows, model_kind) for model_kind in model_kinds}
        predictions_by_model = {
            model_kind: issue_side_predictions(issue_rows, model, model_kind)
            for model_kind, model in models.items()
            if model is not None
        }
        for spec in all_specs:
            predictions = predictions_by_model.get(spec.model_kind)
            if predictions is None:
                for row in issue_rows:
                    add_prediction(stats_by_name[spec.name], row, "")
                continue
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                side, side_prob = predictions[id(row)]
                scored.append((row_score(row, side, side_prob, spec), -row_index, row, side))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.share)
            selected = {id(row): side for _score, _neg, row, side in scored[:target_count]}
            for row in issue_rows:
                add_prediction(stats_by_name[spec.name], row, selected.get(id(row), ""))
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
        "description": "scikit-learn walk-forward quota probe using outcome and side-success models. Each issue trains only on previous issues.",
        "sample_count": int(ranked[0]["metrics"]["sample_count"]) if ranked else 0,
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "best_by_goal": ranked_by_goal[:20],
        "top_by_action_share": sorted(
            ranked,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
            ),
            reverse=True,
        )[:20],
        "leakage_guards": [
            "Models train only on rows from issues before the scored issue.",
            "Current issue labels are used only after prediction for metric scoring.",
            "No match_id side map or final strategy recommendation is used as a feature.",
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
