from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from football_data_handicap_models import (
    ALL_MODELS,
    MIN_COVERAGE,
    MIN_HIT_RATE,
    _usable_columns,
    market_feature_columns,
)
from football_data_strict_hit_market_probe import (
    CLASS_NAMES,
    PHASES,
    SCORE_MODES,
    action_metrics,
    aligned_probabilities,
    choose_threshold,
    make_probe_classifier,
    strict_target_labels,
)
from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


FEATURE_FILENAME = "handicap_features_exchange.parquet"
REPORT_FILENAME = "handicap_exchange_strict_hit_probe_report.json"
DEVELOPMENT_SEASON = "2425"
CONFIRMATION_SEASON = "2526"
FUTURE_HOLDOUT_SEASON = "2627"
TRAIN_DATE_FRACTION = 0.60
CALIBRATION_DATE_FRACTION = 0.20
FEATURE_VARIANTS = (
    "base_market",
    "base_market_plus_exchange",
    "multibook_market",
    "multibook_plus_exchange",
)


def selected_feature_columns(frame: pd.DataFrame, variant: str) -> list[str]:
    base_market = market_feature_columns(frame)
    multibook = [column for column in frame.columns if column.startswith("mb_")]
    exchange = [column for column in frame.columns if column.startswith("bfe_")]
    if variant == "base_market":
        candidates = base_market
    elif variant == "base_market_plus_exchange":
        candidates = [*base_market, *exchange]
    elif variant == "multibook_market":
        candidates = [*base_market, *multibook]
    elif variant == "multibook_plus_exchange":
        candidates = [*base_market, *multibook, *exchange]
    else:
        raise ValueError(f"Unknown feature variant: {variant}")
    return list(dict.fromkeys(candidates))


def chronological_date_split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if frame.empty:
        raise ValueError("Cannot split an empty frame")
    ordered = frame.copy()
    ordered["_split_date"] = pd.to_datetime(ordered["match_date"], errors="raise").dt.normalize()
    dates = sorted(ordered["_split_date"].unique())
    if len(dates) < 5:
        raise ValueError("At least five distinct match dates are required")

    train_end = max(1, min(len(dates) - 2, int(len(dates) * TRAIN_DATE_FRACTION)))
    calibration_end = max(
        train_end + 1,
        min(len(dates) - 1, int(len(dates) * (TRAIN_DATE_FRACTION + CALIBRATION_DATE_FRACTION))),
    )
    train_dates = set(dates[:train_end])
    calibration_dates = set(dates[train_end:calibration_end])
    internal_dates = set(dates[calibration_end:])

    def segment(selected_dates: set[pd.Timestamp]) -> pd.DataFrame:
        result = ordered.loc[ordered["_split_date"].isin(selected_dates)].copy()
        return result.drop(columns="_split_date").sort_values(["match_date", "match_id"]).reset_index(drop=True)

    return {
        "train": segment(train_dates),
        "calibration": segment(calibration_dates),
        "internal_check": segment(internal_dates),
    }


def _passes_gate(metrics: dict[str, Any]) -> bool:
    return bool(metrics["coverage"] >= MIN_COVERAGE and metrics["hit_rate"] >= MIN_HIT_RATE)


def _candidate_rank(candidate: dict[str, Any]) -> tuple[bool, float, float, float]:
    internal = candidate["internal_check"]
    calibration = candidate["calibration"]
    return (
        bool(candidate["passes_calibration_gate"] and candidate["passes_internal_gate"]),
        float(internal["hit_rate"]) if internal["coverage"] >= MIN_COVERAGE else -1.0,
        float(internal["coverage"]),
        float(calibration["hit_rate"]),
    )


def _segment_report(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(len(frame)),
        "first_date": str(frame["match_date"].min()),
        "last_date": str(frame["match_date"].max()),
        "bfe_rows": int(frame["bfe_available"].sum()),
        "bfe_coverage": float(frame["bfe_available"].mean()),
    }


def variant_probe(
    frame: pd.DataFrame,
    *,
    phase: str,
    variant: str,
    model_names: Sequence[str],
) -> dict[str, Any]:
    development = frame.loc[
        frame["phase"].eq(phase) & frame["season"].eq(DEVELOPMENT_SEASON)
    ].copy()
    confirmation = frame.loc[
        frame["phase"].eq(phase) & frame["season"].eq(CONFIRMATION_SEASON)
    ].copy()
    if development.empty or confirmation.empty:
        raise ValueError(f"Missing {phase} rows for exchange development or confirmation")
    splits = chronological_date_split(development)
    train = splits["train"]
    calibration = splits["calibration"]
    internal = splits["internal_check"]
    calibration_labels = strict_target_labels(calibration)
    internal_labels = strict_target_labels(internal)

    fitted_candidates: list[tuple[dict[str, Any], Any, list[str]]] = []
    for model_name in model_names:
        columns = _usable_columns(train, selected_feature_columns(train, variant))
        model = make_probe_classifier(model_name)
        model.fit(train[columns], strict_target_labels(train))
        calibration_probabilities = aligned_probabilities(model, calibration[columns])
        internal_probabilities = aligned_probabilities(model, internal[columns])
        for score_mode in SCORE_MODES:
            selected = choose_threshold(calibration_labels, calibration_probabilities, score_mode)
            checked = action_metrics(
                internal_labels,
                internal_probabilities,
                float(selected["threshold"]),
                score_mode,
            )
            candidate = {
                "model": model_name,
                "score_mode": score_mode,
                "feature_count": len(columns),
                "calibration": selected,
                "internal_check": checked,
                "passes_calibration_gate": _passes_gate(selected),
                "passes_internal_gate": _passes_gate(checked),
            }
            fitted_candidates.append((candidate, model, columns))

    fitted_candidates.sort(key=lambda item: _candidate_rank(item[0]), reverse=True)
    selected_candidate, selected_model, selected_columns = fitted_candidates[0]
    confirmation_probabilities = aligned_probabilities(selected_model, confirmation[selected_columns])
    confirmed = action_metrics(
        strict_target_labels(confirmation),
        confirmation_probabilities,
        float(selected_candidate["calibration"]["threshold"]),
        str(selected_candidate["score_mode"]),
    )
    selected_candidate = dict(selected_candidate)
    selected_candidate["confirmation"] = confirmed
    selected_candidate["passes_confirmation_gate"] = _passes_gate(confirmed)
    selected_candidate["passes_all_development_gates"] = bool(
        selected_candidate["passes_calibration_gate"]
        and selected_candidate["passes_internal_gate"]
        and selected_candidate["passes_confirmation_gate"]
    )

    top_candidates = [dict(item[0]) for item in fitted_candidates[:10]]
    return {
        "feature_variant": variant,
        "candidate_count": len(fitted_candidates),
        "split": {name: _segment_report(segment) for name, segment in splits.items()},
        "confirmation_segment": _segment_report(confirmation),
        "selected_on_2425": selected_candidate,
        "top_2425_candidates": top_candidates,
        "qualified_for_future_holdout": selected_candidate["passes_all_development_gates"],
    }


def _increment_report(
    variants: dict[str, dict[str, Any]], baseline: str, exchange: str
) -> dict[str, float]:
    baseline_metrics = variants[baseline]["selected_on_2425"]["confirmation"]
    exchange_metrics = variants[exchange]["selected_on_2425"]["confirmation"]
    return {
        "confirmation_hit_rate_delta": float(
            exchange_metrics["hit_rate"] - baseline_metrics["hit_rate"]
        ),
        "confirmation_coverage_delta": float(
            exchange_metrics["coverage"] - baseline_metrics["coverage"]
        ),
        "confirmation_action_delta": int(exchange_metrics["actions"] - baseline_metrics["actions"]),
    }


def phase_probe(
    frame: pd.DataFrame,
    *,
    phase: str,
    feature_variants: Sequence[str],
    model_names: Sequence[str],
) -> dict[str, Any]:
    variants = {
        variant: variant_probe(
            frame,
            phase=phase,
            variant=variant,
            model_names=model_names,
        )
        for variant in feature_variants
    }
    selected_variant = max(
        variants,
        key=lambda name: _candidate_rank(variants[name]["selected_on_2425"]),
    )
    increments: dict[str, Any] = {}
    if {"base_market", "base_market_plus_exchange"}.issubset(variants):
        increments["base_market_explicit_exchange"] = _increment_report(
            variants, "base_market", "base_market_plus_exchange"
        )
    if {"multibook_market", "multibook_plus_exchange"}.issubset(variants):
        increments["multibook_explicit_exchange"] = _increment_report(
            variants, "multibook_market", "multibook_plus_exchange"
        )
    return {
        "selected_variant_on_2425": selected_variant,
        "selected_candidate": variants[selected_variant]["selected_on_2425"],
        "qualified_variant_count": sum(
            report["qualified_for_future_holdout"] for report in variants.values()
        ),
        "variants": variants,
        "explicit_exchange_confirmation_increment": increments,
    }


def run_probe(
    paths: TrainingPaths,
    *,
    feature_variants: Sequence[str] = FEATURE_VARIANTS,
    model_names: Sequence[str] = ALL_MODELS,
) -> dict[str, Any]:
    feature_path = paths.parquet / FEATURE_FILENAME
    if not feature_path.exists():
        raise FileNotFoundError(feature_path)
    frame = pd.read_parquet(feature_path)
    duplicate_rows = int(frame.duplicated(["match_id", "phase"]).sum())
    if duplicate_rows:
        raise ValueError("Exchange feature store contains duplicate match-phase rows")

    phases = {
        phase: phase_probe(
            frame,
            phase=phase,
            feature_variants=feature_variants,
            model_names=model_names,
        )
        for phase in PHASES
    }
    qualified_phases = [
        phase for phase, report in phases.items() if report["qualified_variant_count"] > 0
    ]
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_explicit_betfair_exchange_strict_hit_probe",
        "method": (
            "For each phase, 2425 is split by whole match dates into 60% model training, 20% "
            "threshold calibration, and 20% internal checking. Candidate selection reads only 2425. "
            "The unchanged fitted model and threshold are then checked once on consumed 2526 evidence."
        ),
        "decision_contract": {
            "one_match_one_phase": True,
            "cross_match_ranking": False,
            "quota": False,
            "fixed_threshold_after_calibration": True,
            "strict_hit_classes": list(CLASS_NAMES),
            "push_is_hit": False,
        },
        "targets": {
            "minimum_coverage": MIN_COVERAGE,
            "minimum_strict_hit_rate": MIN_HIT_RATE,
        },
        "development_season": DEVELOPMENT_SEASON,
        "development_split_by_whole_date": True,
        "confirmation_season": CONFIRMATION_SEASON,
        "confirmation_is_blind": False,
        "consumed_evidence_warning": "2425 and 2526 are development evidence and cannot be called blind tests.",
        "future_untouched_holdout": FUTURE_HOLDOUT_SEASON,
        "requested_feature_variants": list(feature_variants),
        "requested_models": list(model_names),
        "phases": phases,
        "qualified_phase_count": len(qualified_phases),
        "promising_for_future_holdout_freeze": bool(qualified_phases),
        "production_integration_allowed": False,
    }
    output_path = paths.reports / REPORT_FILENAME
    output_path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe explicit Betfair Exchange WDL handicap signals.")
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument(
        "--feature-variant",
        action="append",
        choices=FEATURE_VARIANTS,
        dest="feature_variants",
    )
    parser.add_argument("--model", action="append", choices=ALL_MODELS, dest="model_names")
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = run_probe(
        paths,
        feature_variants=tuple(args.feature_variants or FEATURE_VARIANTS),
        model_names=tuple(args.model_names or ALL_MODELS),
    )
    print(
        json.dumps(
            {
                "qualified_phase_count": report["qualified_phase_count"],
                "best": {
                    phase: phase_report["selected_candidate"]
                    for phase, phase_report in report["phases"].items()
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
