from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_data_handicap_feasibility_audit import prefix_frontier
from football_data_handicap_features import feature_columns
from football_data_handicap_models import (
    BLIND_SEASONS,
    CANDIDATE_MODELS,
    DEVELOPMENT_VALIDATION_SEASONS,
    PHASES,
    _aligned_probabilities,
    _before_season,
    action_details,
    fit_classifier,
    probability_metrics,
)
from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


def development_probe(frame: pd.DataFrame, phase: str) -> dict[str, Any]:
    phase_frame = frame.loc[frame["phase"].eq(phase)].copy()
    prediction_parts = {name: [] for name in CANDIDATE_MODELS}
    validation_parts = []
    fold_rows = {}
    for validation_season in DEVELOPMENT_VALIDATION_SEASONS:
        train = phase_frame.loc[_before_season(phase_frame, validation_season)].copy()
        validation = phase_frame.loc[phase_frame["season"].eq(validation_season)].copy()
        fold_rows[validation_season] = {"train": int(len(train)), "validation": int(len(validation))}
        columns = feature_columns(train)
        for name in CANDIDATE_MODELS:
            model, used_columns = fit_classifier(name, train, columns)
            prediction_parts[name].append(_aligned_probabilities(model, validation[used_columns]))
        validation_parts.append(validation)
    evaluation = pd.concat(validation_parts, ignore_index=True)
    labels = evaluation["home_label"].astype(int).to_numpy()
    models = {}
    for name in CANDIDATE_MODELS:
        probabilities = np.vstack(prediction_parts[name])
        details = action_details(evaluation, probabilities, threshold=-1e9)
        frontier = prefix_frontier(details[["best_ev", "hit", "profit"]])
        models[name] = {
            "probability_metrics": probability_metrics(labels, probabilities),
            "action_frontier": frontier,
            "passes_development_action_gate": bool(
                frontier["any_threshold_meets_hit_and_roi_at_65pct_coverage"]
            ),
        }
    selected = min(
        CANDIDATE_MODELS,
        key=lambda name: (
            models[name]["probability_metrics"]["five_state_log_loss"],
            models[name]["probability_metrics"]["five_state_brier"],
        ),
    )
    return {
        "rows": int(len(evaluation)),
        "fold_rows": fold_rows,
        "selected_by_probability_metrics": selected,
        "models": models,
        "promising_for_prospective_freeze": bool(
            any(models[name]["passes_development_action_gate"] for name in CANDIDATE_MODELS)
        ),
    }


def run_probe(
    paths: TrainingPaths,
    feature_filename: str = "handicap_features_multibook.parquet",
    report_filename: str = "handicap_multibook_model_probe_report.json",
) -> dict[str, Any]:
    path = paths.parquet / feature_filename
    frame = pd.read_parquet(path)
    development = frame.loc[~frame["season"].isin(BLIND_SEASONS)].copy()
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_multibook_probe",
        "phases": {
            phase: development_probe(development, phase)
            for phase in PHASES
        },
    }
    report["promising_for_prospective_freeze"] = bool(
        any(report["phases"][phase]["promising_for_prospective_freeze"] for phase in PHASES)
    )
    output = paths.reports / report_filename
    output.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe multi-book handicap features on development seasons only.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--feature-file", default="handicap_features_multibook.parquet")
    parser.add_argument("--report-file", default="handicap_multibook_model_probe_report.json")
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = run_probe(paths, args.feature_file, args.report_file)
    print(
        json.dumps(
            {
                "promising": report["promising_for_prospective_freeze"],
                "phases": {
                    phase: {
                        name: report["phases"][phase]["models"][name]["action_frontier"][
                            "best_hit_rate_with_coverage_at_least_65pct"
                        ]
                        for name in CANDIDATE_MODELS
                    }
                    for phase in PHASES
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
