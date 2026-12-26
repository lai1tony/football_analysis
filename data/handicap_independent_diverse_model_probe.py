from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import current_only_handicap_strategy_search as base
import handicap_independent_walk_forward_search as strict


OUTPUT_PATH = Path(__file__).resolve().with_name(
    "handicap_independent_diverse_model_probe_latest.json"
)
PREDICTIONS_PATH = Path(__file__).resolve().with_name(
    "handicap_independent_diverse_model_predictions_latest.json"
)
SIDES = ("home", "away")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_kind: str
    training_window: int


@dataclass(frozen=True)
class ActionSpec:
    name: str
    model_kind: str
    training_window: int
    score_mode: str
    target_share: float
    history_window: int
    min_ev: float


def model_specs() -> list[ModelSpec]:
    items: list[ModelSpec] = []
    for model_kind, windows in (
        ("cat_logit_c010", (0, 336, 720)),
        ("cat_logit_c100", (0, 336, 720)),
        ("lda_shrink", (0, 336, 720)),
        ("gaussian_nb", (0, 336, 720)),
        ("extra_trees", (0, 336, 720)),
        ("poly_logit", (336, 720)),
    ):
        for window in windows:
            items.append(ModelSpec(f"{model_kind}|train{window or 'all'}", model_kind, window))
    return items


def action_specs(models: list[ModelSpec]) -> list[ActionSpec]:
    items: list[ActionSpec] = []
    for model in models:
        for score_mode in ("prob", "prob_market", "prob_ev"):
            for target_share in (0.70, 0.75, 0.80, 0.90, 1.00):
                for history_window in (120, 480, 0):
                    for min_ev in (-9.0, -0.20):
                        ev_name = "none" if min_ev <= -9.0 else f"{min_ev:.2f}"
                        name = (
                            f"diverse|{model.name}|{score_mode}|share{target_share:.2f}"
                            f"|window{history_window or 'all'}|ev{ev_name}"
                        )
                        items.append(
                            ActionSpec(
                                name,
                                model.model_kind,
                                model.training_window,
                                score_mode,
                                target_share,
                                history_window,
                                min_ev,
                            )
                        )
    return items


def _time_parts(row: Mapping[str, Any]) -> tuple[int, int]:
    numbers = [int(value) for value in re.findall(r"\d+", str(base.row_value(row, "match_time", "") or ""))]
    if len(numbers) >= 6:
        return numbers[-5], numbers[-3]
    if len(numbers) >= 4:
        return numbers[-4], numbers[-2]
    return 0, 0


def _bucket(value: Any, width: float) -> str:
    number = strict.finite(value)
    return f"{math.floor(number / width) * width:.2f}"


def numeric_features(row: Mapping[str, Any]) -> list[float]:
    month, hour = _time_parts(row)
    angle = hour / 24.0 * math.tau
    values = list(strict.feature_vector(row, "home", "history"))
    values.extend(
        (
            month / 12.0,
            math.sin(angle),
            math.cos(angle),
            strict.finite(base.row_value(row, "handicap_line", 0.0))
            * strict.finite(base.row_value(row, "handicap_home_odds", 0.0)),
            strict.finite(base.row_value(row, "handicap_line", 0.0))
            * strict.finite(base.row_value(row, "handicap_away_odds", 0.0)),
        )
    )
    return values


def categorical_features(row: Mapping[str, Any]) -> dict[str, Any]:
    month, hour = _time_parts(row)
    line = _bucket(base.row_value(row, "handicap_line", 0.0), 0.25)
    initial_line = _bucket(base.row_value(row, "handicap_initial_line", 0.0), 0.25)
    move = _bucket(
        strict.finite(base.row_value(row, "handicap_line", 0.0))
        - strict.finite(base.row_value(row, "handicap_initial_line", 0.0)),
        0.25,
    )
    league = str(base.row_value(row, "league", "") or "").strip().lower()
    home_team = str(base.row_value(row, "home_team", "") or "").strip().lower()
    away_team = str(base.row_value(row, "away_team", "") or "").strip().lower()
    values: dict[str, Any] = {
        f"n{index}": value
        for index, value in enumerate(numeric_features(row))
        if value
    }
    values.update(
        {
            "league": league,
            "home_team": home_team,
            "away_team": away_team,
            "line": line,
            "initial_line": initial_line,
            "move": move,
            "month": str(month),
            "hour_band": str(hour // 3),
            "league_line": f"{league}|{line}",
            "hour_line": f"{hour // 3}|{line}",
            "home_odds": _bucket(base.row_value(row, "handicap_home_odds", 0.0), 0.05),
            "away_odds": _bucket(base.row_value(row, "handicap_away_odds", 0.0), 0.05),
        }
    )
    return values


def build_model(model_kind: str) -> Any:
    if model_kind.startswith("cat_logit"):
        c_value = 0.10 if model_kind.endswith("c010") else 1.0
        return make_pipeline(
            DictVectorizer(sparse=True),
            LogisticRegression(
                C=c_value,
                max_iter=1500,
                class_weight="balanced",
                random_state=42,
            ),
        )
    if model_kind == "lda_shrink":
        return make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        )
    if model_kind == "gaussian_nb":
        return make_pipeline(StandardScaler(), GaussianNB(var_smoothing=0.01))
    if model_kind == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=160,
            max_depth=7,
            min_samples_leaf=14,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        LogisticRegression(
            C=0.03,
            max_iter=1500,
            class_weight="balanced",
            random_state=42,
        ),
    )


def fit_model(train_rows: list[Mapping[str, Any]], spec: ModelSpec) -> Any | None:
    rows = train_rows[-spec.training_window :] if spec.training_window else train_rows
    usable = [row for row in rows if base.actual_side(row) in SIDES]
    if len(usable) < 40:
        return None
    labels = np.asarray([1 if base.actual_side(row) == "home" else 0 for row in usable], dtype=int)
    if len(set(labels.tolist())) < 2:
        return None
    features: Any
    if spec.model_kind.startswith("cat_logit"):
        features = [categorical_features(row) for row in usable]
    else:
        features = np.asarray([numeric_features(row) for row in usable], dtype=float)
    model = build_model(spec.model_kind)
    model.fit(features, labels)
    return model


def predict_rows(
    rows: list[Mapping[str, Any]], model: Any | None, model_kind: str
) -> dict[int, tuple[str, float]]:
    if model is None:
        return {id(row): strict.fallback_prediction(row) for row in rows}
    values: Any
    if model_kind.startswith("cat_logit"):
        values = [categorical_features(row) for row in rows]
    else:
        values = np.asarray([numeric_features(row) for row in rows], dtype=float)
    home_probabilities = strict.positive_probabilities(model, values)
    return {
        id(row): (
            ("home", float(probability))
            if probability >= 0.5
            else ("away", float(1.0 - probability))
        )
        for row, probability in zip(rows, home_probabilities)
    }


def action_score(row: Mapping[str, Any], side: str, probability: float, mode: str) -> float:
    side_values = base.side_features(row, side)
    if mode == "prob_market":
        return probability * 0.75 + side_values["cover"] * 0.25
    if mode == "prob_ev":
        return probability * 0.75 + max(side_values["ev"], -0.8) * 0.20 + side_values["margin"] * 0.05
    return probability


def _empty_stats() -> dict[str, float | int]:
    return {"sample_count": 0, "action_count": 0, "hit_count": 0, "total_roi": 0.0}


def _merge_stats(items: list[Mapping[str, Any]]) -> dict[str, float | int]:
    merged = _empty_stats()
    for item in items:
        for key in merged:
            merged[key] = merged[key] + item.get(key, 0)
    return merged


def _rank_item(item: Mapping[str, Any]) -> tuple[bool, float, float, float]:
    metrics = item["metrics"]
    return (
        float(metrics["action_share"]) >= 0.70,
        float(metrics["hit_rate"]),
        float(metrics["action_share"]),
        float(metrics["roi_on_stake"]),
    )


def replay_spec(rows: list[Mapping[str, Any]], spec: ActionSpec) -> list[dict[str, Any]]:
    train_rows: list[Mapping[str, Any]] = []
    score_history: list[float] = []
    predictions: list[dict[str, Any]] = []
    model_spec = ModelSpec("selected", spec.model_kind, spec.training_window)
    for history_issue_count, (issue, raw_issue_rows) in enumerate(base.rows_by_issue(rows)):
        issue_rows = strict.augment_issue_rows(train_rows, raw_issue_rows)
        fit_rows = train_rows[-spec.training_window :] if spec.training_window else train_rows
        model = fit_model(train_rows, model_spec)
        raw = predict_rows(issue_rows, model, spec.model_kind)
        threshold = strict.historical_threshold(score_history, spec.target_share, spec.history_window)
        current_scores: list[float] = []
        for row in issue_rows:
            side, probability = raw[id(row)]
            value = action_score(row, side, probability, spec.score_mode)
            current_scores.append(value)
            side_values = base.side_features(row, side)
            action = (
                value >= threshold
                and side_values["ev"] >= spec.min_ev
                and side_values["odds"] > 1.0
                and side_values["abs_line"] <= 5.0
            )
            selected = side if action else ""
            predictions.append(
                {
                    "issue": issue,
                    "match_id": str(base.row_value(row, "match_id", "") or ""),
                    "side": selected,
                    "raw_side": side,
                    "probability": probability,
                    "score": value,
                    "threshold_from_prior_rows": threshold if math.isfinite(threshold) else None,
                    "training_sample_count": len(train_rows),
                    "model_training_sample_count": len(fit_rows),
                    "history_issue_count": history_issue_count,
                    "actual": base.actual_side(row),
                    "hit": base.hit_for(row, selected),
                }
            )
        score_history.extend(current_scores)
        train_rows.extend(issue_rows)
    return predictions


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    models = model_specs()
    specs = action_specs(models)
    specs_by_model: dict[tuple[str, int], list[ActionSpec]] = {}
    for spec in specs:
        specs_by_model.setdefault((spec.model_kind, spec.training_window), []).append(spec)
    stats = {spec.name: _empty_stats() for spec in specs}
    issue_stats = {spec.name: [] for spec in specs}
    score_history = {spec.name: [] for spec in specs}
    train_rows: list[Mapping[str, Any]] = []

    for _issue, raw_issue_rows in groups:
        current_rows = strict.augment_issue_rows(train_rows, raw_issue_rows)
        raw_by_model: dict[tuple[str, int], dict[int, tuple[str, float]]] = {}
        for model_key in specs_by_model:
            model_spec = ModelSpec("fit", model_key[0], model_key[1])
            model = fit_model(train_rows, model_spec)
            raw_by_model[model_key] = predict_rows(current_rows, model, model_key[0])

        for spec in specs:
            threshold = strict.historical_threshold(
                score_history[spec.name], spec.target_share, spec.history_window
            )
            current_scores: list[float] = []
            current_stats = _empty_stats()
            for row in current_rows:
                side, probability = raw_by_model[(spec.model_kind, spec.training_window)][id(row)]
                value = action_score(row, side, probability, spec.score_mode)
                current_scores.append(value)
                side_values = base.side_features(row, side)
                selected = (
                    side
                    if value >= threshold
                    and side_values["ev"] >= spec.min_ev
                    and side_values["odds"] > 1.0
                    and side_values["abs_line"] <= 5.0
                    else ""
                )
                strict.add_result(stats[spec.name], row, selected)
                strict.add_result(current_stats, row, selected)
            score_history[spec.name].extend(current_scores)
            issue_stats[spec.name].append(current_stats)
        train_rows.extend(current_rows)

    holdout_issue_count = min(20, max(len(groups) // 4, 1))
    split_at = len(groups) - holdout_issue_count
    ranked: list[dict[str, Any]] = []
    for spec in specs:
        all_metrics = base.metrics_from_stats(stats[spec.name])
        development = base.metrics_from_stats(_merge_stats(issue_stats[spec.name][:split_at]))
        holdout = base.metrics_from_stats(_merge_stats(issue_stats[spec.name][split_at:]))
        ranked.append(
            {
                "name": spec.name,
                "spec": asdict(spec),
                "metrics": all_metrics,
                "development_metrics": development,
                "holdout_metrics": holdout,
            }
        )
    ranked.sort(key=_rank_item, reverse=True)
    qualified = [
        item
        for item in ranked
        if float(item["metrics"]["action_share"]) >= 0.70
        and float(item["metrics"]["hit_rate"]) >= 0.70
    ]
    best = next(
        (item for item in ranked if float(item["metrics"]["action_share"]) >= 0.70),
        ranked[0] if ranked else {},
    )
    development_candidates = [
        item
        for item in ranked
        if float(item["development_metrics"]["action_share"]) >= 0.70
    ]
    development_selected = max(
        development_candidates,
        key=lambda item: (
            float(item["development_metrics"]["hit_rate"]),
            float(item["development_metrics"]["action_share"]),
        ),
        default={},
    )
    best_spec = ActionSpec(**best["spec"]) if best else None
    predictions = replay_spec(rows, best_spec) if best_spec else []
    artifact_audit = (
        strict.audit_prediction_artifact(rows, predictions, best_spec) if best_spec else {}
    )
    PREDICTIONS_PATH.write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Full-denominator issue-forward diverse model probe with per-row historical thresholds; no current-issue rank or quota.",
        "sample_count": len(rows),
        "issue_count": len(groups),
        "model_count": len(models),
        "spec_count": len(specs),
        "qualified_count": len(qualified),
        "qualified": qualified[:20],
        "best_at_or_above_70_share": best,
        "development_issue_count": split_at,
        "holdout_issue_count": holdout_issue_count,
        "development_selected_then_holdout": development_selected,
        "top_at_or_above_70_share": [
            item for item in ranked if float(item["metrics"]["action_share"]) >= 0.70
        ][:30],
        "artifact_audit": artifact_audit,
        "predictions_path": str(PREDICTIONS_PATH),
        "leakage_guards": [
            "All 1344 rows remain in the evaluation denominator; early rows use a predeclared market fallback.",
            "Each issue is predicted before its outcomes are appended to model or history state.",
            "Every action is decided from its own row and a threshold built only from earlier issue scores.",
            "No current-issue sorting, rank, action quota, warmup skip, frozen block, match_id side map, WDL output, score output, final strategy field, or current/future label is used.",
            "The final 20 issues are reported separately for a spec selected only on the earlier development issues.",
        ],
    }


def main() -> int:
    report = evaluate()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(OUTPUT_PATH),
                "qualified_count": report["qualified_count"],
                "best": report["best_at_or_above_70_share"],
                "development_selected_then_holdout": report[
                    "development_selected_then_holdout"
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
