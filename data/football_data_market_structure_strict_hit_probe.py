from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from football_data_handicap_models import (
    MIN_COVERAGE,
    MIN_HIT_RATE,
    _before_season,
    _usable_columns,
    market_feature_columns,
)
from football_data_strict_hit_market_probe import (
    aligned_probabilities,
    make_probe_classifier,
    strict_target_labels,
)
from football_data_training_config import TrainingPaths
from football_data_training_store import STATE_INDEX, utc_now


CALIBRATION_SEASON = "2122"
CONFIRMATION_SEASON = "2223"
PHASES = ("early", "close")
FEATURE_SETS = ("structure_only", "market_plus_structure")
MODELS = ("hgb_market_residual", "extra_trees_market_residual", "fast_linear")


def feature_columns(frame: pd.DataFrame, feature_set: str) -> list[str]:
    structure = [column for column in frame.columns if column.startswith("ms_")]
    controls = [
        column
        for column in market_feature_columns(frame)
        if column.startswith(("league_", "month_")) or column == "season_start_year"
    ]
    if feature_set == "structure_only":
        return [*controls, *structure]
    if feature_set == "market_plus_structure":
        return list(dict.fromkeys([*market_feature_columns(frame), *structure]))
    raise ValueError(f"Unknown feature set: {feature_set}")


def fit_predict(
    frame: pd.DataFrame,
    phase: str,
    validation_season: str,
    feature_set: str,
    model_name: str,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    phase_frame = frame.loc[frame["phase"].eq(phase)].copy()
    train = phase_frame.loc[_before_season(phase_frame, validation_season)].copy()
    validation = phase_frame.loc[phase_frame["season"].eq(validation_season)].copy()
    columns = _usable_columns(train, feature_columns(train, feature_set))
    model = make_probe_classifier(model_name)
    model.fit(train[columns], strict_target_labels(train))
    return validation, aligned_probabilities(model, validation[columns]), columns


def action_metrics(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    probs = np.asarray(probabilities, dtype=float)
    selected_side = probs[:, :2].argmax(axis=1)
    confidence = probs[:, :2].max(axis=1)
    action = (confidence >= float(threshold)) & (confidence >= probs[:, 2])
    labels = strict_target_labels(frame)
    actions = int(action.sum())
    hits = int((selected_side[action] == labels[action]).sum()) if actions else 0

    home_labels = frame["home_label"].to_numpy(dtype=int)
    selected_state = np.where(selected_side == 0, home_labels, 4 - home_labels)
    selected_odds = np.where(
        selected_side == 0,
        frame["handicap_home_odds"].to_numpy(dtype=float),
        frame["handicap_away_odds"].to_numpy(dtype=float),
    )
    profit = np.select(
        [
            selected_state == STATE_INDEX["full_win"],
            selected_state == STATE_INDEX["half_win"],
            selected_state == STATE_INDEX["push"],
            selected_state == STATE_INDEX["half_loss"],
        ],
        [selected_odds - 1.0, 0.5 * (selected_odds - 1.0), 0.0, -0.5],
        default=-1.0,
    )
    rows = int(len(frame))
    return {
        "threshold": float(threshold),
        "rows": rows,
        "actions": actions,
        "hits": hits,
        "coverage": actions / rows if rows else 0.0,
        "hit_rate": hits / actions if actions else 0.0,
        "roi": float(profit[action].mean()) if actions else 0.0,
    }


def choose_threshold(frame: pd.DataFrame, probabilities: np.ndarray) -> dict[str, float | int]:
    confidence = np.asarray(probabilities, dtype=float)[:, :2].max(axis=1)
    thresholds = np.unique(np.quantile(confidence, np.linspace(0.0, 0.5, 201)))
    table = [action_metrics(frame, probabilities, threshold) for threshold in thresholds]
    eligible = [row for row in table if row["coverage"] >= MIN_COVERAGE]
    candidates = eligible or table
    return max(
        candidates,
        key=lambda row: (row["hit_rate"], row["coverage"], row["roi"], row["threshold"]),
    )


def candidate(
    frame: pd.DataFrame,
    phase: str,
    feature_set: str,
    model_name: str,
) -> dict[str, Any]:
    calibration, calibration_probs, calibration_columns = fit_predict(
        frame,
        phase,
        CALIBRATION_SEASON,
        feature_set,
        model_name,
    )
    confirmation, confirmation_probs, confirmation_columns = fit_predict(
        frame,
        phase,
        CONFIRMATION_SEASON,
        feature_set,
        model_name,
    )
    selected = choose_threshold(calibration, calibration_probs)
    confirmed = action_metrics(
        confirmation,
        confirmation_probs,
        float(selected["threshold"]),
    )
    return {
        "feature_set": feature_set,
        "model": model_name,
        "feature_count_calibration": len(calibration_columns),
        "feature_count_confirmation": len(confirmation_columns),
        "calibration": selected,
        "confirmation": confirmed,
        "passes_calibration_gate": bool(
            selected["coverage"] >= MIN_COVERAGE and selected["hit_rate"] >= MIN_HIT_RATE
        ),
        "passes_confirmation_gate": bool(
            confirmed["coverage"] >= MIN_COVERAGE and confirmed["hit_rate"] >= MIN_HIT_RATE
        ),
    }


def run_probe(paths: TrainingPaths) -> dict[str, Any]:
    feature_path = paths.parquet / "handicap_features_market_structure.parquet"
    if not feature_path.exists():
        raise FileNotFoundError("Build market structure features first")
    frame = pd.read_parquet(feature_path)
    phase_reports = {}
    for phase in PHASES:
        candidates = [
            candidate(frame, phase, feature_set, model_name)
            for feature_set in FEATURE_SETS
            for model_name in MODELS
        ]
        eligible = [
            row for row in candidates if row["confirmation"]["coverage"] >= MIN_COVERAGE
        ]
        ranked = sorted(
            eligible or candidates,
            key=lambda row: (
                row["confirmation"]["hit_rate"],
                row["confirmation"]["coverage"],
                row["confirmation"]["roi"],
            ),
            reverse=True,
        )
        phase_reports[phase] = {
            "candidate_count": len(candidates),
            "qualified_candidate_count": sum(
                row["passes_calibration_gate"] and row["passes_confirmation_gate"]
                for row in candidates
            ),
            "best_candidate": ranked[0],
            "candidates": ranked,
        }
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_market_structure_strict_hit_probe",
        "method": (
            "Direct three-class strict-hit models over market-implied score structure features, "
            "with thresholds selected on 2122 and fixed for 2223 confirmation."
        ),
        "calibration_season": CALIBRATION_SEASON,
        "confirmation_season": CONFIRMATION_SEASON,
        "consumed_blind_seasons_present": False,
        "targets": {
            "minimum_coverage": MIN_COVERAGE,
            "minimum_strict_hit_rate": MIN_HIT_RATE,
            "push_is_hit": False,
        },
        "phases": phase_reports,
        "qualified_phase_count": sum(
            phase_report["qualified_candidate_count"] > 0
            for phase_report in phase_reports.values()
        ),
        "promising_for_future_holdout_freeze": False,
        "production_integration_allowed": False,
    }
    report["promising_for_future_holdout_freeze"] = bool(
        report["qualified_phase_count"] == len(PHASES)
    )
    output = paths.reports / "handicap_market_structure_strict_hit_probe_report.json"
    output.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe strict-hit models over market-implied score structure features."
    )
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = (
        TrainingPaths.from_root(args.artifact_root)
        if args.artifact_root
        else TrainingPaths.from_root()
    )
    report = run_probe(paths)
    print(
        json.dumps(
            {
                "promising": report["promising_for_future_holdout_freeze"],
                "best": {
                    phase: phase_report["best_candidate"]
                    for phase, phase_report in report["phases"].items()
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
