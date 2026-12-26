from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skellam

from football_data_handicap_models import BLIND_SEASONS, poisson_state_probabilities
from football_data_market_implied_score_probe import (
    REQUIRED_COLUMNS,
    infer_market_lambdas,
)
from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


STATE_NAMES = ("full_win", "half_win", "push", "half_loss", "full_loss")


def _wdl_fit_error(
    home_lambda: np.ndarray,
    away_lambda: np.ndarray,
    frame: pd.DataFrame,
    prefix: str,
) -> np.ndarray:
    if prefix == "current":
        columns = (
            "wdl_home_probability",
            "wdl_draw_probability",
            "wdl_away_probability",
        )
    else:
        columns = (
            "early_wdl_home_probability",
            "early_wdl_draw_probability",
            "early_wdl_away_probability",
        )
    draw = skellam.pmf(0, home_lambda, away_lambda)
    away = skellam.cdf(-1, home_lambda, away_lambda)
    home = 1.0 - away - draw
    target = frame.loc[:, list(columns)].to_numpy(dtype=float)
    fitted = np.column_stack([home, draw, away])
    return np.sqrt(np.mean((fitted - target) ** 2, axis=1))


def build_market_structure_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    valid = frame.loc[:, list(REQUIRED_COLUMNS)].notna().all(axis=1)
    result["ms_valid"] = valid.astype(int)
    structure_columns = [
        "ms_current_lambda_home",
        "ms_current_lambda_away",
        "ms_current_lambda_total",
        "ms_current_lambda_difference",
        "ms_current_home_share",
        "ms_early_lambda_home",
        "ms_early_lambda_away",
        "ms_early_lambda_total",
        "ms_early_lambda_difference",
        "ms_early_home_share",
        "ms_lambda_home_movement",
        "ms_lambda_away_movement",
        "ms_lambda_total_movement",
        "ms_lambda_difference_movement",
        "ms_current_wdl_fit_rmse",
        "ms_early_wdl_fit_rmse",
        "ms_current_home_hit_probability",
        "ms_current_away_hit_probability",
        "ms_current_no_hit_probability",
        "ms_current_strict_side_margin",
        "ms_current_strict_confidence",
        "ms_current_effective_home_probability",
        "ms_current_handicap_market_residual",
        "ms_early_home_hit_probability",
        "ms_early_away_hit_probability",
        "ms_early_no_hit_probability",
        "ms_early_strict_side_margin",
        "ms_strict_side_margin_movement",
    ]
    for column in structure_columns:
        result[column] = np.nan
    if not valid.any():
        return result

    market = frame.loc[valid].copy()
    current_home, current_away = infer_market_lambdas(market, "current")
    early_home, early_away = infer_market_lambdas(market, "early")
    current_probs = poisson_state_probabilities(
        current_home,
        current_away,
        market["handicap_line"].to_numpy(dtype=float),
    )
    early_probs = poisson_state_probabilities(
        early_home,
        early_away,
        market["early_handicap_line"].to_numpy(dtype=float),
    )
    current_home_hit = current_probs[:, 0] + current_probs[:, 1]
    current_away_hit = current_probs[:, 3] + current_probs[:, 4]
    early_home_hit = early_probs[:, 0] + early_probs[:, 1]
    early_away_hit = early_probs[:, 3] + early_probs[:, 4]
    current_effective_home = (current_probs[:, 0] + 0.5 * current_probs[:, 1]) / np.maximum(
        current_probs[:, 0]
        + 0.5 * current_probs[:, 1]
        + current_probs[:, 4]
        + 0.5 * current_probs[:, 3],
        1e-12,
    )
    values = {
        "ms_current_lambda_home": current_home,
        "ms_current_lambda_away": current_away,
        "ms_current_lambda_total": current_home + current_away,
        "ms_current_lambda_difference": current_home - current_away,
        "ms_current_home_share": current_home / np.maximum(current_home + current_away, 1e-12),
        "ms_early_lambda_home": early_home,
        "ms_early_lambda_away": early_away,
        "ms_early_lambda_total": early_home + early_away,
        "ms_early_lambda_difference": early_home - early_away,
        "ms_early_home_share": early_home / np.maximum(early_home + early_away, 1e-12),
        "ms_lambda_home_movement": current_home - early_home,
        "ms_lambda_away_movement": current_away - early_away,
        "ms_lambda_total_movement": current_home + current_away - early_home - early_away,
        "ms_lambda_difference_movement": current_home - current_away - early_home + early_away,
        "ms_current_wdl_fit_rmse": _wdl_fit_error(current_home, current_away, market, "current"),
        "ms_early_wdl_fit_rmse": _wdl_fit_error(early_home, early_away, market, "early"),
        "ms_current_home_hit_probability": current_home_hit,
        "ms_current_away_hit_probability": current_away_hit,
        "ms_current_no_hit_probability": current_probs[:, 2],
        "ms_current_strict_side_margin": current_home_hit - current_away_hit,
        "ms_current_strict_confidence": np.maximum(current_home_hit, current_away_hit),
        "ms_current_effective_home_probability": current_effective_home,
        "ms_current_handicap_market_residual": (
            current_effective_home - market["handicap_home_probability"].to_numpy(dtype=float)
        ),
        "ms_early_home_hit_probability": early_home_hit,
        "ms_early_away_hit_probability": early_away_hit,
        "ms_early_no_hit_probability": early_probs[:, 2],
        "ms_early_strict_side_margin": early_home_hit - early_away_hit,
        "ms_strict_side_margin_movement": (
            current_home_hit - current_away_hit - early_home_hit + early_away_hit
        ),
    }
    for column, data in values.items():
        result.loc[valid, column] = data
    return result


def build_feature_store(paths: TrainingPaths) -> dict[str, Any]:
    source = paths.parquet / "handicap_features.parquet"
    frame = pd.read_parquet(
        source,
        filters=[("season", "not in", list(BLIND_SEASONS))],
    )
    if frame["season"].isin(BLIND_SEASONS).any():
        raise AssertionError("Consumed blind seasons entered the structure feature store")
    structure = build_market_structure_features(frame)
    output = pd.concat([frame.reset_index(drop=True), structure.reset_index(drop=True)], axis=1)
    output_path = paths.parquet / "handicap_features_market_structure.parquet"
    output.to_parquet(output_path, index=False, compression="zstd")
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_market_structure_features",
        "rows": int(len(output)),
        "blind_seasons_excluded": list(BLIND_SEASONS),
        "structure_feature_count": sum(column.startswith("ms_") for column in output.columns),
        "valid_market_rows": int(output["ms_valid"].sum()),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    report_path = paths.reports / "handicap_market_structure_feature_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build development-only structural features from WDL, totals and handicap markets."
    )
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = (
        TrainingPaths.from_root(args.artifact_root)
        if args.artifact_root
        else TrainingPaths.from_root()
    )
    report = build_feature_store(paths)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
