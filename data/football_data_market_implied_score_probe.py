from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import poisson, skellam

from asian_handicap_math import split_line
from football_data_handicap_models import (
    MIN_COVERAGE,
    MIN_HIT_RATE,
    poisson_state_probabilities,
)
from football_data_strict_hit_market_probe import strict_target_labels
from football_data_training_config import TrainingPaths
from football_data_training_store import STATE_INDEX, utc_now


CALIBRATION_SEASON = "2122"
CONFIRMATION_SEASON = "2223"
PHASES = ("early", "close")
LAMBDA_GRID = np.linspace(0.3, 6.0, 571)
SHARE_GRID = np.linspace(0.08, 0.92, 169)
TOTAL_GOALS = np.arange(0, 16)
REQUIRED_COLUMNS = (
    "totals_line",
    "totals_over_probability",
    "wdl_home_probability",
    "wdl_draw_probability",
    "wdl_away_probability",
    "early_totals_line",
    "early_totals_over_probability",
    "early_wdl_home_probability",
    "early_wdl_draw_probability",
    "early_wdl_away_probability",
    "handicap_line",
    "early_handicap_line",
    "handicap_home_probability",
    "handicap_home_odds",
    "handicap_away_odds",
)


def total_over_effective_probability_curve(line: float) -> np.ndarray:
    components = split_line(line)
    win_weight = np.zeros_like(TOTAL_GOALS, dtype=float)
    loss_weight = np.zeros_like(TOTAL_GOALS, dtype=float)
    for index, goals in enumerate(TOTAL_GOALS):
        signs = [
            1 if goals - component > 1e-9 else -1 if goals - component < -1e-9 else 0
            for component in components
        ]
        if all(sign > 0 for sign in signs):
            win_weight[index] = 1.0
        elif any(sign > 0 for sign in signs) and any(sign == 0 for sign in signs):
            win_weight[index] = 0.5
        elif any(sign < 0 for sign in signs) and any(sign == 0 for sign in signs):
            loss_weight[index] = 0.5
        elif any(sign < 0 for sign in signs):
            loss_weight[index] = 1.0
    probabilities = poisson.pmf(TOTAL_GOALS[None, :], LAMBDA_GRID[:, None])
    wins = probabilities @ win_weight
    losses = probabilities @ loss_weight
    return wins / np.maximum(wins + losses, 1e-12)


def infer_total_lambdas(lines: Sequence[float], over_probabilities: Sequence[float]) -> np.ndarray:
    line_values = np.round(np.asarray(lines, dtype=float) * 4.0) / 4.0
    targets = np.asarray(over_probabilities, dtype=float)
    result = np.zeros(len(line_values), dtype=float)
    for line in np.unique(line_values):
        mask = line_values == line
        curve = total_over_effective_probability_curve(float(line))
        clipped = np.clip(targets[mask], curve.min(), curve.max())
        result[mask] = np.interp(clipped, curve, LAMBDA_GRID)
    return result


def infer_market_lambdas(frame: pd.DataFrame, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    if prefix == "current":
        total_line = frame["totals_line"].to_numpy(dtype=float)
        over_probability = frame["totals_over_probability"].to_numpy(dtype=float)
        wdl_columns = (
            "wdl_home_probability",
            "wdl_draw_probability",
            "wdl_away_probability",
        )
    elif prefix == "early":
        total_line = frame["early_totals_line"].to_numpy(dtype=float)
        over_probability = frame["early_totals_over_probability"].to_numpy(dtype=float)
        wdl_columns = (
            "early_wdl_home_probability",
            "early_wdl_draw_probability",
            "early_wdl_away_probability",
        )
    else:
        raise ValueError("prefix must be current or early")

    totals = infer_total_lambdas(total_line, over_probability)
    target_home, target_draw, target_away = (
        frame[column].to_numpy(dtype=float) for column in wdl_columns
    )
    home_lambdas = np.zeros(len(frame), dtype=float)
    away_lambdas = np.zeros(len(frame), dtype=float)
    for start in range(0, len(frame), 1000):
        stop = min(start + 1000, len(frame))
        batch_total = totals[start:stop, None]
        home = batch_total * SHARE_GRID[None, :]
        away = batch_total - home
        draw_probability = skellam.pmf(0, home, away)
        away_probability = skellam.cdf(-1, home, away)
        home_probability = 1.0 - away_probability - draw_probability
        error = (
            (home_probability - target_home[start:stop, None]) ** 2
            + (draw_probability - target_draw[start:stop, None]) ** 2
            + (away_probability - target_away[start:stop, None]) ** 2
        )
        selected = error.argmin(axis=1)
        rows = np.arange(stop - start)
        home_lambdas[start:stop] = home[rows, selected]
        away_lambdas[start:stop] = away[rows, selected]
    return home_lambdas, away_lambdas


def structural_signals(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    current_home, current_away = infer_market_lambdas(frame, "current")
    early_home, early_away = infer_market_lambdas(frame, "early")
    current = poisson_state_probabilities(
        current_home,
        current_away,
        frame["handicap_line"].to_numpy(dtype=float),
    )
    early = poisson_state_probabilities(
        early_home,
        early_away,
        frame["early_handicap_line"].to_numpy(dtype=float),
    )

    home_hit = current[:, 0] + current[:, 1]
    away_hit = current[:, 3] + current[:, 4]
    effective_home = (current[:, 0] + 0.5 * current[:, 1]) / np.maximum(
        current[:, 0] + 0.5 * current[:, 1] + current[:, 4] + 0.5 * current[:, 3],
        1e-12,
    )
    market_home = frame["handicap_home_probability"].to_numpy(dtype=float)
    current_advantage = home_hit - away_hit
    early_advantage = early[:, 0] + early[:, 1] - early[:, 3] - early[:, 4]
    current_difference = current_home - current_away
    early_difference = early_home - early_away
    return {
        "market_implied_level": (
            np.where(home_hit >= away_hit, 0, 1),
            np.maximum(home_hit, away_hit),
        ),
        "cross_market_residual": (
            np.where(effective_home >= market_home, 0, 1),
            np.abs(effective_home - market_home),
        ),
        "goal_difference_movement": (
            np.where(current_difference >= early_difference, 0, 1),
            np.abs(current_difference - early_difference),
        ),
        "strict_advantage_movement": (
            np.where(current_advantage >= early_advantage, 0, 1),
            np.abs(current_advantage - early_advantage),
        ),
    }


def action_metrics(
    frame: pd.DataFrame,
    selected_side: np.ndarray,
    score: np.ndarray,
    threshold: float,
    valid: np.ndarray,
) -> dict[str, float | int]:
    action = valid & (np.asarray(score, dtype=float) >= float(threshold))
    actions = int(action.sum())
    labels = strict_target_labels(frame)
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
        "valid_market_rows": int(valid.sum()),
        "actions": actions,
        "hits": hits,
        "coverage": actions / rows if rows else 0.0,
        "hit_rate": hits / actions if actions else 0.0,
        "roi": float(profit[action].mean()) if actions else 0.0,
    }


def choose_threshold(
    frame: pd.DataFrame,
    selected_side: np.ndarray,
    score: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float | int]:
    if not valid.any():
        return action_metrics(frame, selected_side, score, float("inf"), valid)
    thresholds = np.unique(np.quantile(score[valid], np.linspace(0.0, 0.5, 201)))
    table = [
        action_metrics(frame, selected_side, score, threshold, valid)
        for threshold in thresholds
    ]
    eligible = [row for row in table if row["coverage"] >= MIN_COVERAGE]
    candidates = eligible or table
    return max(
        candidates,
        key=lambda row: (row["hit_rate"], row["coverage"], row["roi"], row["threshold"]),
    )


def season_phase_frame(frame: pd.DataFrame, season: str, phase: str) -> pd.DataFrame:
    return frame.loc[frame["season"].eq(season) & frame["phase"].eq(phase)].reset_index(
        drop=True
    )


def valid_market_rows(frame: pd.DataFrame) -> np.ndarray:
    return frame.loc[:, list(REQUIRED_COLUMNS)].notna().all(axis=1).to_numpy()


def candidate_metrics(
    calibration: pd.DataFrame,
    confirmation: pd.DataFrame,
    signal_name: str,
) -> dict[str, Any]:
    calibration_valid = valid_market_rows(calibration)
    confirmation_valid = valid_market_rows(confirmation)
    calibration_side = np.zeros(len(calibration), dtype=int)
    calibration_score = np.zeros(len(calibration), dtype=float)
    confirmation_side = np.zeros(len(confirmation), dtype=int)
    confirmation_score = np.zeros(len(confirmation), dtype=float)
    if calibration_valid.any():
        side, score = structural_signals(calibration.loc[calibration_valid])[signal_name]
        calibration_side[calibration_valid] = side
        calibration_score[calibration_valid] = score
    if confirmation_valid.any():
        side, score = structural_signals(confirmation.loc[confirmation_valid])[signal_name]
        confirmation_side[confirmation_valid] = side
        confirmation_score[confirmation_valid] = score

    selected = choose_threshold(
        calibration,
        calibration_side,
        calibration_score,
        calibration_valid,
    )
    confirmed = action_metrics(
        confirmation,
        confirmation_side,
        confirmation_score,
        float(selected["threshold"]),
        confirmation_valid,
    )
    return {
        "signal": signal_name,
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
    feature_path = paths.parquet / "handicap_features.parquet"
    frame = pd.read_parquet(
        feature_path,
        filters=[("season", "in", [CALIBRATION_SEASON, CONFIRMATION_SEASON])],
    )
    phase_reports: dict[str, Any] = {}
    for phase in PHASES:
        calibration = season_phase_frame(frame, CALIBRATION_SEASON, phase)
        confirmation = season_phase_frame(frame, CONFIRMATION_SEASON, phase)
        signal_names = ["market_implied_level", "cross_market_residual"]
        if phase == "close":
            signal_names.extend(("goal_difference_movement", "strict_advantage_movement"))
        candidates = [
            candidate_metrics(calibration, confirmation, signal_name)
            for signal_name in signal_names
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
            "candidates": candidates,
        }

    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_market_implied_score_probe",
        "method": (
            "Infer independent-Poisson home and away goal rates from same-phase no-vig WDL "
            "and Asian totals markets, then price the observed Asian handicap."
        ),
        "targets": {
            "minimum_coverage": MIN_COVERAGE,
            "minimum_strict_hit_rate": MIN_HIT_RATE,
            "push_is_hit": False,
        },
        "calibration_season": CALIBRATION_SEASON,
        "confirmation_season": CONFIRMATION_SEASON,
        "consumed_blind_seasons_read": False,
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
    output = paths.reports / "handicap_market_implied_score_probe_report.json"
    output.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe cross-market implied score distributions for Asian handicap decisions."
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
