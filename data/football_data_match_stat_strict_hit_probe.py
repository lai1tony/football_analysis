from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from football_data_handicap_features import feature_columns
from football_data_handicap_models import (
    BLIND_SEASONS,
    MIN_COVERAGE,
    MIN_HIT_RATE,
    _before_season,
    _usable_columns,
)
from football_data_strict_hit_market_probe import (
    CALIBRATION_SEASON,
    CLASS_NAMES,
    CONFIRMATION_SEASON,
    PHASES,
    PROBE_MODELS,
    SCORE_MODES,
    action_metrics,
    aligned_probabilities,
    choose_threshold,
    make_probe_classifier,
    market_only_columns,
    strict_target_labels,
)
from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


FEATURE_FILENAME = "handicap_features_match_stats.parquet"
REPORT_FILENAME = "handicap_match_stat_strict_hit_probe_report.json"
FEATURE_VARIANTS = ("market_plus_match_stats", "all_base_plus_match_stats")


def selected_feature_columns(frame: pd.DataFrame, variant: str) -> list[str]:
    stat_columns = [column for column in frame.columns if column.startswith("stat_")]
    if variant == "market_plus_match_stats":
        candidates = [*market_only_columns(frame), *stat_columns]
    elif variant == "all_base_plus_match_stats":
        candidates = feature_columns(frame)
    else:
        raise ValueError(f"Unknown feature variant: {variant}")
    return list(dict.fromkeys(candidates))


def fit_predict(
    frame: pd.DataFrame,
    *,
    phase: str,
    validation_season: str,
    model_name: str,
    feature_variant: str,
) -> tuple[pd.DataFrame, Any, list[str]]:
    phase_frame = frame.loc[frame["phase"].eq(phase)].copy()
    train = phase_frame.loc[_before_season(phase_frame, validation_season)].copy()
    validation = phase_frame.loc[phase_frame["season"].eq(validation_season)].copy()
    if train.empty or validation.empty:
        raise ValueError(
            f"Insufficient {phase} rows for validation season {validation_season}"
        )
    columns = _usable_columns(train, selected_feature_columns(train, feature_variant))
    model = make_probe_classifier(model_name)
    model.fit(train[columns], strict_target_labels(train))
    probabilities = aligned_probabilities(model, validation[columns])
    return validation, probabilities, columns


def phase_probe(
    frame: pd.DataFrame,
    *,
    phase: str,
    feature_variant: str,
    model_names: Sequence[str],
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for model_name in model_names:
        calibration, calibration_probs, calibration_columns = fit_predict(
            frame,
            phase=phase,
            validation_season=CALIBRATION_SEASON,
            model_name=model_name,
            feature_variant=feature_variant,
        )
        confirmation, confirmation_probs, confirmation_columns = fit_predict(
            frame,
            phase=phase,
            validation_season=CONFIRMATION_SEASON,
            model_name=model_name,
            feature_variant=feature_variant,
        )
        calibration_labels = strict_target_labels(calibration)
        confirmation_labels = strict_target_labels(confirmation)
        for score_mode in SCORE_MODES:
            selected = choose_threshold(calibration_labels, calibration_probs, score_mode)
            confirmed = action_metrics(
                confirmation_labels,
                confirmation_probs,
                float(selected["threshold"]),
                score_mode,
            )
            candidates.append(
                {
                    "model": model_name,
                    "score_mode": score_mode,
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
    feature_variants: Sequence[str] = FEATURE_VARIANTS,
    model_names: Sequence[str] = PROBE_MODELS,
) -> dict[str, Any]:
    feature_path = paths.parquet / FEATURE_FILENAME
    if not feature_path.exists():
        raise FileNotFoundError(feature_path)
    frame = pd.read_parquet(feature_path)
    development = frame.loc[~frame["season"].isin(BLIND_SEASONS)].copy()
    if development["season"].isin(BLIND_SEASONS).any():
        raise AssertionError("Consumed blind seasons entered the match-stat probe")

    variants = {
        variant: {
            "phases": {
                phase: phase_probe(
                    development,
                    phase=phase,
                    feature_variant=variant,
                    model_names=model_names,
                )
                for phase in PHASES
            }
        }
        for variant in feature_variants
    }
    qualified = [
        {"feature_variant": variant, "phase": phase}
        for variant, variant_report in variants.items()
        for phase, phase_report in variant_report["phases"].items()
        if phase_report["qualified_candidate_count"] > 0
    ]
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_strict_hit_match_stat_probe",
        "method": (
            "Leakage-safe rolling shots, shots on target, fouls, corners, yellow cards, and red cards "
            "combined with pre-match market features. Thresholds are selected on 2122 and fixed before "
            "2223 confirmation."
        ),
        "decision_contract": {
            "one_match_one_phase": True,
            "cross_match_ranking": False,
            "quota": False,
            "strict_hit_classes": list(CLASS_NAMES),
            "push_is_hit": False,
        },
        "targets": {
            "minimum_coverage": MIN_COVERAGE,
            "minimum_strict_hit_rate": MIN_HIT_RATE,
        },
        "consumed_blind_seasons_excluded": list(BLIND_SEASONS),
        "development_rows": int(len(development)),
        "feature_variants": variants,
        "qualified_feature_phase_count": len(qualified),
        "promising_for_future_holdout_freeze": bool(qualified),
        "production_integration_allowed": False,
    }
    output = paths.reports / REPORT_FILENAME
    output.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe leakage-safe rolling match statistics under the strict handicap gate."
    )
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument(
        "--feature-variant",
        action="append",
        choices=FEATURE_VARIANTS,
        dest="feature_variants",
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=PROBE_MODELS,
        dest="model_names",
    )
    args = parser.parse_args()
    paths = (
        TrainingPaths.from_root(args.artifact_root)
        if args.artifact_root
        else TrainingPaths.from_root()
    )
    report = run_probe(
        paths,
        feature_variants=tuple(args.feature_variants or FEATURE_VARIANTS),
        model_names=tuple(args.model_names or PROBE_MODELS),
    )
    summary = {
        variant: {
            phase: phase_report["best_candidate"]
            for phase, phase_report in variant_report["phases"].items()
        }
        for variant, variant_report in report["feature_variants"].items()
    }
    print(
        json.dumps(
            {
                "qualified_feature_phase_count": report[
                    "qualified_feature_phase_count"
                ],
                "best_by_variant": summary,
            },
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
