from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from football_data_handicap_models import make_classifier, sha256_file
from prospective_market_training_dataset import (
    FORBIDDEN_FEATURE_TOKENS,
    IDENTITY_COLUMNS,
    LABEL_COLUMNS,
)


MODEL_NAMES = (
    "market_logistic",
    "hgb_market_residual",
    "extra_trees_market_residual",
)
CLASS_NAMES = ("home", "away", "no_hit")
THRESHOLDS = (0.0,) + tuple(round(value / 100.0, 2) for value in range(34, 91))
MIN_DATASET_ROWS = 3000
MIN_TEST_ACTIONS = 300
TARGET_COVERAGE = 0.65
TARGET_HIT_RATE = 0.70


class TrainingRefused(RuntimeError):
    pass


def _target_labels(frame: pd.DataFrame) -> np.ndarray:
    home = frame["home_hit"].astype(int).to_numpy()
    away = frame["away_hit"].astype(int).to_numpy()
    if np.any((home == 1) & (away == 1)):
        raise ValueError("home_hit and away_hit cannot both be 1")
    return np.where(home == 1, 0, np.where(away == 1, 1, 2)).astype(int)


def dataset_feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = set(IDENTITY_COLUMNS) | set(LABEL_COLUMNS)
    columns = sorted(column for column in frame.columns if column not in excluded)
    forbidden = [
        column
        for column in columns
        if any(token in column.casefold() for token in FORBIDDEN_FEATURE_TOKENS)
    ]
    if forbidden:
        raise ValueError(f"forbidden feature columns: {forbidden}")
    return columns


def _split_group(frame: pd.DataFrame) -> pd.Series:
    issue = frame["issue"].fillna("").astype(str).str.strip()
    match_id = frame["match_id"].fillna("").astype(str)
    return issue.where(issue.ne(""), "match:" + match_id)


def chronological_issue_split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    working = frame.copy()
    working["_kickoff"] = pd.to_datetime(working["kickoff_at"], errors="coerce")
    if working["_kickoff"].isna().any():
        raise ValueError("all kickoff_at values must be valid datetimes")
    working["_split_group"] = _split_group(working)
    groups = (
        working.groupby("_split_group", sort=False)["_kickoff"]
        .min()
        .sort_values(kind="stable")
        .index.tolist()
    )
    if len(groups) < 5:
        raise TrainingRefused("at least five chronological issue groups are required")
    train_end = max(1, int(len(groups) * 0.60))
    calibration_end = max(train_end + 1, int(len(groups) * 0.80))
    calibration_end = min(calibration_end, len(groups) - 1)
    group_sets = {
        "train": set(groups[:train_end]),
        "calibration": set(groups[train_end:calibration_end]),
        "test": set(groups[calibration_end:]),
    }
    result = {
        name: working.loc[working["_split_group"].isin(selected)]
        .sort_values(["_kickoff", "match_id"], kind="stable")
        .drop(columns=["_kickoff", "_split_group"])
        .reset_index(drop=True)
        for name, selected in group_sets.items()
    }
    if any(result[name].empty for name in result):
        raise TrainingRefused("train, calibration and test splits must all be non-empty")
    train_last = pd.to_datetime(result["train"]["kickoff_at"]).max()
    calibration_first = pd.to_datetime(result["calibration"]["kickoff_at"]).min()
    calibration_last = pd.to_datetime(result["calibration"]["kickoff_at"]).max()
    test_first = pd.to_datetime(result["test"]["kickoff_at"]).min()
    if train_last >= calibration_first or calibration_last >= test_first:
        raise TrainingRefused("issue groups overlap chronological split boundaries")
    return result


def _usable_columns(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    usable = []
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().any() and values.nunique(dropna=True) > 1:
            usable.append(column)
    if not usable:
        raise TrainingRefused("no non-constant numeric feature columns are available")
    return usable


def _numeric_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")


def _aligned_probabilities(model: Any, matrix: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(model.predict_proba(matrix), dtype=float)
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = model.named_steps["model"].classes_
    result = np.zeros((len(matrix), len(CLASS_NAMES)), dtype=float)
    for source_index, label in enumerate(classes):
        result[:, int(label)] = raw[:, source_index]
    result = np.clip(result, 1e-12, 1.0)
    return result / result.sum(axis=1, keepdims=True)


def decision_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    side_probabilities = probabilities[:, :2]
    selected_side = side_probabilities.argmax(axis=1)
    confidence = side_probabilities.max(axis=1)
    action = (confidence >= float(threshold)) & (confidence >= probabilities[:, 2])
    actions = int(action.sum())
    hits = int((selected_side[action] == labels[action]).sum()) if actions else 0
    rows = int(len(labels))
    return {
        "threshold": float(threshold),
        "rows": rows,
        "actions": actions,
        "hits": hits,
        "coverage": actions / rows if rows else 0.0,
        "hit_rate": hits / actions if actions else 0.0,
        "home_actions": int(((selected_side == 0) & action).sum()),
        "away_actions": int(((selected_side == 1) & action).sum()),
    }


def select_threshold(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    table = [decision_metrics(labels, probabilities, threshold) for threshold in THRESHOLDS]
    target = [
        row
        for row in table
        if row["coverage"] >= TARGET_COVERAGE and row["hit_rate"] >= TARGET_HIT_RATE
    ]
    coverage_eligible = [row for row in table if row["coverage"] >= TARGET_COVERAGE]
    if target:
        selected = max(
            target,
            key=lambda row: (row["coverage"], row["hit_rate"], row["actions"], row["threshold"]),
        )
    elif coverage_eligible:
        selected = max(
            coverage_eligible,
            key=lambda row: (row["hit_rate"], row["coverage"], row["actions"], row["threshold"]),
        )
    else:
        selected = max(
            table,
            key=lambda row: (row["coverage"], row["hit_rate"], row["actions"], row["threshold"]),
        )
    return {
        "selected": selected,
        "meets_target": bool(
            selected["coverage"] >= TARGET_COVERAGE
            and selected["hit_rate"] >= TARGET_HIT_RATE
        ),
        "table": table,
    }


def _probability_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    one_hot = np.eye(len(CLASS_NAMES), dtype=float)[labels]
    return {
        "multiclass_log_loss": float(log_loss(labels, probabilities, labels=[0, 1, 2])),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
    }


def _wilson_interval(hits: int, actions: int) -> dict[str, float]:
    if actions <= 0:
        return {"lower_95": 0.0, "upper_95": 0.0}
    z = 1.959963984540054
    rate = hits / actions
    denominator = 1.0 + z * z / actions
    center = (rate + z * z / (2.0 * actions)) / denominator
    half_width = (
        z
        * math.sqrt(rate * (1.0 - rate) / actions + z * z / (4.0 * actions * actions))
        / denominator
    )
    return {"lower_95": center - half_width, "upper_95": center + half_width}


def _split_summary(split: pd.DataFrame) -> dict[str, Any]:
    kickoff = pd.to_datetime(split["kickoff_at"])
    return {
        "rows": int(len(split)),
        "issues": int(_split_group(split).nunique()),
        "first_kickoff": kickoff.min().isoformat(),
        "last_kickoff": kickoff.max().isoformat(),
    }


def train_and_gate(
    frame: pd.DataFrame,
    *,
    phase: str,
    minimum_rows: int = MIN_DATASET_ROWS,
    minimum_test_actions: int = MIN_TEST_ACTIONS,
    candidate_models: Sequence[str] = MODEL_NAMES,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if phase not in {"opening", "close"}:
        raise ValueError("phase must be opening or close")
    if len(frame) < max(int(minimum_rows), 1):
        raise TrainingRefused(
            f"{phase} dataset has {len(frame)} rows; at least {minimum_rows} are required"
        )
    if frame.duplicated(["match_id", "stage"]).any():
        raise TrainingRefused("dataset must contain one row per match and stage")
    observed_phases = set(frame["phase"].fillna("").astype(str))
    if observed_phases != {phase}:
        raise TrainingRefused(f"dataset phases {sorted(observed_phases)} do not match {phase}")
    observed_stages = set(frame["stage"].fillna("").astype(str))
    if len(observed_stages) != 1:
        raise TrainingRefused(f"dataset must contain exactly one stage, got {sorted(observed_stages)}")

    base_columns = dataset_feature_columns(frame)
    splits = chronological_issue_split(frame)
    columns = _usable_columns(splits["train"], base_columns)
    train_labels = _target_labels(splits["train"])
    calibration_labels = _target_labels(splits["calibration"])
    test_labels = _target_labels(splits["test"])
    if len(set(train_labels.tolist())) < 2:
        raise TrainingRefused("training split must contain at least two target classes")

    candidates: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    for model_name in candidate_models:
        model = make_classifier(model_name)
        model.fit(_numeric_matrix(splits["train"], columns), train_labels)
        calibration_probabilities = _aligned_probabilities(
            model,
            _numeric_matrix(splits["calibration"], columns),
        )
        threshold = select_threshold(calibration_labels, calibration_probabilities)
        candidate = {
            "model": model_name,
            "probability_metrics": _probability_metrics(
                calibration_labels, calibration_probabilities
            ),
            "threshold_selection": threshold,
        }
        candidates.append(candidate)
        fitted[model_name] = model

    def candidate_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
        action = candidate["threshold_selection"]["selected"]
        return (
            candidate["threshold_selection"]["meets_target"],
            action["hit_rate"],
            action["coverage"],
            -candidate["probability_metrics"]["multiclass_log_loss"],
        )

    selected = max(candidates, key=candidate_key)
    selected_model = fitted[selected["model"]]
    threshold = float(selected["threshold_selection"]["selected"]["threshold"])
    test_probabilities = _aligned_probabilities(
        selected_model,
        _numeric_matrix(splits["test"], columns),
    )
    test_action = decision_metrics(test_labels, test_probabilities, threshold)
    test_probability = _probability_metrics(test_labels, test_probabilities)
    gates = {
        "calibration_coverage": bool(
            selected["threshold_selection"]["selected"]["coverage"] >= TARGET_COVERAGE
        ),
        "calibration_hit_rate": bool(
            selected["threshold_selection"]["selected"]["hit_rate"] >= TARGET_HIT_RATE
        ),
        "calibration_actions": bool(
            selected["threshold_selection"]["selected"]["actions"]
            >= int(minimum_test_actions)
        ),
        "test_coverage": bool(test_action["coverage"] >= TARGET_COVERAGE),
        "test_hit_rate": bool(test_action["hit_rate"] >= TARGET_HIT_RATE),
        "test_actions": bool(test_action["actions"] >= int(minimum_test_actions)),
    }
    report = {
        "classification": "prospective_independent_market_model_blind_test",
        "generated_at": datetime.now().astimezone().isoformat(),
        "phase": phase,
        "stage": str(frame["stage"].iloc[0]),
        "decision_contract": {
            "one_match_one_stage": True,
            "fixed_probability_threshold": True,
            "cross_match_ranking": False,
            "per_issue_quota": False,
            "strict_hit_states": ["full_win", "half_win"],
            "push_is_hit": False,
        },
        "targets": {
            "minimum_dataset_rows": int(minimum_rows),
            "minimum_test_actions": int(minimum_test_actions),
            "coverage": TARGET_COVERAGE,
            "hit_rate": TARGET_HIT_RATE,
        },
        "dataset": {
            "rows": int(len(frame)),
            "feature_columns": columns,
            "class_counts": {
                CLASS_NAMES[index]: int((_target_labels(frame) == index).sum())
                for index in range(len(CLASS_NAMES))
            },
        },
        "splits": {name: _split_summary(split) for name, split in splits.items()},
        "calibration_candidates": candidates,
        "selected_model": selected["model"],
        "selected_threshold": threshold,
        "selected_calibration_action": selected["threshold_selection"]["selected"],
        "blind_test": {
            "probability_metrics": test_probability,
            "action_metrics": test_action,
            "hit_rate_wilson_95": _wilson_interval(test_action["hits"], test_action["actions"]),
            "gates": gates,
            "passes_all_gates": bool(all(gates.values())),
        },
        "blind_test_consumed": True,
        "production_integration_allowed": bool(all(gates.values())),
        "production_strategy_changed": False,
    }
    bundle = None
    if report["production_integration_allowed"]:
        bundle = {
            "phase": phase,
            "stage": report["stage"],
            "selected_model": selected["model"],
            "threshold": threshold,
            "feature_columns": columns,
            "class_names": CLASS_NAMES,
            "model": selected_model,
        }
    return report, bundle


def _refusal_report(phase: str, dataset_path: Path, reason: str) -> dict[str, Any]:
    return {
        "classification": "prospective_independent_market_model_training_refusal",
        "generated_at": datetime.now().astimezone().isoformat(),
        "phase": phase,
        "dataset_path": str(dataset_path),
        "targets": {
            "minimum_dataset_rows": MIN_DATASET_ROWS,
            "coverage": TARGET_COVERAGE,
            "hit_rate": TARGET_HIT_RATE,
        },
        "training_refusal": reason,
        "blind_test_consumed": False,
        "production_integration_allowed": False,
        "production_strategy_changed": False,
    }


def run_training_file(
    *,
    dataset_path: Path,
    report_path: Path,
    model_output: Path,
    phase: str,
) -> tuple[dict[str, Any], int]:
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous.get("blind_test_consumed"):
            raise FileExistsError("blind test report already exists and cannot be overwritten")
    if not dataset_path.exists():
        report = _refusal_report(phase, dataset_path, "training dataset does not exist")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report, 2
    frame = pd.read_csv(dataset_path)
    try:
        report, bundle = train_and_gate(frame, phase=phase)
    except TrainingRefused as exc:
        report = _refusal_report(phase, dataset_path, str(exc))
        report["dataset_sha256"] = sha256_file(dataset_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report, 2
    report["dataset_sha256"] = sha256_file(dataset_path)
    report["modeling_code_sha256"] = sha256_file(Path(__file__))
    if bundle is not None:
        if model_output.exists():
            raise FileExistsError("promoted model artifact already exists and cannot be overwritten")
        model_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_output, compress=3)
        report["model_path"] = str(model_output)
        report["model_sha256"] = sha256_file(model_output)
    else:
        report["model_path"] = ""
        report["model_sha256"] = ""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report, 0 if report["production_integration_allowed"] else 3


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and blind-test a fixed-threshold independent market handicap model."
    )
    parser.add_argument("--phase", choices=("opening", "close"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    args = parser.parse_args()
    report, exit_code = run_training_file(
        dataset_path=args.dataset,
        report_path=args.report,
        model_output=args.model_output,
        phase=args.phase,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
