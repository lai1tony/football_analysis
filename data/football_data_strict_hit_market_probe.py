from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from football_data_handicap_models import (
    ALL_MODELS,
    BLIND_SEASONS,
    MIN_COVERAGE,
    MIN_HIT_RATE,
    _before_season,
    _usable_columns,
    make_classifier,
    market_feature_columns,
)
from football_data_training_config import TrainingPaths
from football_data_training_store import STATE_INDEX, utc_now


FEATURE_FILES = {
    "base": "handicap_features.parquet",
    "multibook": "handicap_features_multibook.parquet",
    "bookmaker_identity": "handicap_features_bookmaker_identity.parquet",
}
PHASES = ("early", "close")
SCORE_MODES = ("strict_probability", "conditional_probability", "side_margin")
CALIBRATION_SEASON = "2122"
CONFIRMATION_SEASON = "2223"
CLASS_NAMES = ("home_hit", "away_hit", "no_hit")
PROBE_MODELS = (*ALL_MODELS, "fast_linear")


def strict_target_labels(frame: pd.DataFrame) -> np.ndarray:
    labels = frame["home_label"].astype(int).to_numpy()
    return np.where(
        np.isin(labels, [STATE_INDEX["full_win"], STATE_INDEX["half_win"]]),
        0,
        np.where(
            np.isin(labels, [STATE_INDEX["full_loss"], STATE_INDEX["half_loss"]]),
            1,
            2,
        ),
    ).astype(int)


def market_only_columns(frame: pd.DataFrame) -> list[str]:
    base = set(market_feature_columns(frame))
    return [
        column
        for column in frame.columns
        if column in base or column.startswith(("mb_", "bk_"))
    ]


def aligned_probabilities(model: Any, matrix: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(model.predict_proba(matrix), dtype=float)
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = model.named_steps["model"].classes_
    result = np.zeros((len(matrix), len(CLASS_NAMES)), dtype=float)
    for source_index, label in enumerate(classes):
        result[:, int(label)] = raw[:, source_index]
    result = np.clip(result, 1e-12, 1.0)
    return result / result.sum(axis=1, keepdims=True)


def make_probe_classifier(name: str) -> Any:
    if name != "fast_linear":
        return make_classifier(name)
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "model",
                SGDClassifier(
                    loss="log_loss",
                    alpha=0.0005,
                    max_iter=300,
                    tol=1e-3,
                    average=True,
                    random_state=20260729,
                ),
            ),
        ]
    )


def decision_scores(probabilities: np.ndarray, mode: str) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=float)
    side_probabilities = probs[:, :2]
    strict_probability = side_probabilities.max(axis=1)
    if mode == "strict_probability":
        return strict_probability
    if mode == "conditional_probability":
        return strict_probability / np.maximum(side_probabilities.sum(axis=1), 1e-12)
    if mode == "side_margin":
        return np.abs(side_probabilities[:, 0] - side_probabilities[:, 1])
    raise ValueError(f"Unknown score mode: {mode}")


def action_metrics(
    labels: Sequence[int],
    probabilities: np.ndarray,
    threshold: float,
    mode: str,
) -> dict[str, float | int]:
    target = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    selected_side = probs[:, :2].argmax(axis=1)
    scores = decision_scores(probs, mode)
    action = (scores >= float(threshold)) & (probs[:, :2].max(axis=1) >= probs[:, 2])
    actions = int(action.sum())
    hits = int((selected_side[action] == target[action]).sum()) if actions else 0
    rows = int(len(target))
    return {
        "threshold": float(threshold),
        "rows": rows,
        "actions": actions,
        "hits": hits,
        "coverage": actions / rows if rows else 0.0,
        "hit_rate": hits / actions if actions else 0.0,
    }


def choose_threshold(
    labels: Sequence[int],
    probabilities: np.ndarray,
    mode: str,
) -> dict[str, float | int]:
    scores = decision_scores(probabilities, mode)
    thresholds = np.unique(np.quantile(scores, np.linspace(0.0, 0.5, 201)))
    table = [action_metrics(labels, probabilities, threshold, mode) for threshold in thresholds]
    eligible = [row for row in table if row["coverage"] >= MIN_COVERAGE]
    candidates = eligible or table
    return max(
        candidates,
        key=lambda row: (row["hit_rate"], row["coverage"], row["threshold"]),
    )


def fit_predict(
    frame: pd.DataFrame,
    phase: str,
    validation_season: str,
    model_name: str,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    phase_frame = frame.loc[frame["phase"].eq(phase)].copy()
    train = phase_frame.loc[_before_season(phase_frame, validation_season)].copy()
    validation = phase_frame.loc[phase_frame["season"].eq(validation_season)].copy()
    if train.empty or validation.empty:
        raise ValueError(
            f"Insufficient {phase} rows for validation season {validation_season}"
        )
    columns = _usable_columns(train, market_only_columns(train))
    model = make_probe_classifier(model_name)
    model.fit(train[columns], strict_target_labels(train))
    return validation, aligned_probabilities(model, validation[columns]), columns


def phase_probe(
    frame: pd.DataFrame,
    phase: str,
    model_names: Sequence[str] = PROBE_MODELS,
) -> dict[str, Any]:
    candidates = []
    for model_name in model_names:
        calibration, calibration_probs, calibration_columns = fit_predict(
            frame,
            phase,
            CALIBRATION_SEASON,
            model_name,
        )
        confirmation, confirmation_probs, confirmation_columns = fit_predict(
            frame,
            phase,
            CONFIRMATION_SEASON,
            model_name,
        )
        calibration_labels = strict_target_labels(calibration)
        confirmation_labels = strict_target_labels(confirmation)
        for mode in SCORE_MODES:
            selected = choose_threshold(calibration_labels, calibration_probs, mode)
            confirmed = action_metrics(
                confirmation_labels,
                confirmation_probs,
                float(selected["threshold"]),
                mode,
            )
            candidates.append(
                {
                    "model": model_name,
                    "score_mode": mode,
                    "feature_count_calibration": len(calibration_columns),
                    "feature_count_confirmation": len(confirmation_columns),
                    "calibration": selected,
                    "confirmation": confirmed,
                    "passes_calibration_gate": bool(
                        selected["coverage"] >= MIN_COVERAGE
                        and selected["hit_rate"] >= MIN_HIT_RATE
                    ),
                    "passes_confirmation_gate": bool(
                        confirmed["coverage"] >= MIN_COVERAGE
                        and confirmed["hit_rate"] >= MIN_HIT_RATE
                    ),
                }
            )
    ranked = sorted(
        candidates,
        key=lambda row: (
            row["passes_calibration_gate"] and row["passes_confirmation_gate"],
            row["confirmation"]["hit_rate"]
            if row["confirmation"]["coverage"] >= MIN_COVERAGE
            else -1.0,
            row["confirmation"]["coverage"],
            row["calibration"]["hit_rate"],
        ),
        reverse=True,
    )
    return {
        "calibration_season": CALIBRATION_SEASON,
        "confirmation_season": CONFIRMATION_SEASON,
        "candidate_count": len(candidates),
        "qualified_candidate_count": sum(
            row["passes_calibration_gate"] and row["passes_confirmation_gate"]
            for row in candidates
        ),
        "best_candidate": ranked[0],
        "top_candidates": ranked[:10],
    }


def run_probe(
    paths: TrainingPaths,
    *,
    feature_sets: Sequence[str] = tuple(FEATURE_FILES),
    model_names: Sequence[str] = PROBE_MODELS,
    report_filename: str = "handicap_strict_hit_market_probe_report.json",
) -> dict[str, Any]:
    feature_reports: dict[str, Any] = {}
    for feature_set in feature_sets:
        filename = FEATURE_FILES[feature_set]
        path = paths.parquet / filename
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path)
        development = frame.loc[~frame["season"].isin(BLIND_SEASONS)].copy()
        if development["season"].isin(BLIND_SEASONS).any():
            raise AssertionError("Consumed blind seasons entered the development probe")
        feature_reports[feature_set] = {
            "filename": filename,
            "development_rows": int(len(development)),
            "phases": {
                phase: phase_probe(development, phase, model_names)
                for phase in PHASES
            },
        }

    qualified = [
        {
            "feature_set": feature_set,
            "phase": phase,
            **phase_report["best_candidate"],
        }
        for feature_set, feature_report in feature_reports.items()
        for phase, phase_report in feature_report["phases"].items()
        if phase_report["qualified_candidate_count"] > 0
    ]
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_strict_hit_market_probe",
        "method": (
            "Direct three-class market-only learning for home strict hit, away strict hit, "
            "or no hit. Thresholds are selected on 2122 and fixed before 2223 confirmation."
        ),
        "targets": {
            "minimum_coverage": MIN_COVERAGE,
            "minimum_strict_hit_rate": MIN_HIT_RATE,
            "push_is_hit": False,
        },
        "consumed_blind_seasons_excluded": list(BLIND_SEASONS),
        "requested_feature_sets": list(feature_sets),
        "requested_models": list(model_names),
        "feature_sets": feature_reports,
        "qualified_feature_phase_count": len(qualified),
        "promising_for_future_holdout_freeze": bool(qualified),
        "production_integration_allowed": False,
    }
    output = paths.reports / report_filename
    output.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe direct strict-hit market models without reopening consumed blind seasons."
    )
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument(
        "--feature-set",
        action="append",
        choices=tuple(FEATURE_FILES),
        dest="feature_sets",
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=PROBE_MODELS,
        dest="model_names",
    )
    parser.add_argument("--report-file", default="")
    args = parser.parse_args()
    paths = (
        TrainingPaths.from_root(args.artifact_root)
        if args.artifact_root
        else TrainingPaths.from_root()
    )
    feature_sets = tuple(args.feature_sets or FEATURE_FILES)
    model_names = tuple(args.model_names or PROBE_MODELS)
    suffix = "_".join((*feature_sets, *model_names))
    report_filename = args.report_file or f"handicap_strict_hit_market_probe_{suffix}.json"
    report = run_probe(
        paths,
        feature_sets=feature_sets,
        model_names=model_names,
        report_filename=report_filename,
    )
    print(
        json.dumps(
            {
                "promising": report["promising_for_future_holdout_freeze"],
                "qualified_feature_phase_count": report["qualified_feature_phase_count"],
                "best": {
                    feature_set: {
                        phase: phase_report["best_candidate"]
                        for phase, phase_report in feature_report["phases"].items()
                    }
                    for feature_set, feature_report in report["feature_sets"].items()
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
