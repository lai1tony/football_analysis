from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from football_data_training_config import CORE_DIVISIONS, TrainingPaths, season_start_year
from football_data_training_store import utc_now


ROLLING_WINDOWS = (5, 10)
ELO_HOME_ADVANTAGE = 60.0
ELO_K = 20.0


def _mean(records: Iterable[Mapping[str, float]], key: str, limit: int) -> float:
    selected = list(records)[-limit:]
    if not selected:
        return math.nan
    return float(sum(float(item[key]) for item in selected) / len(selected))


def _team_key(league: str, team: str) -> str:
    return f"{league.split('-', 1)[0]}|{team}"


def _days_since(previous: date | None, current: date) -> float:
    if previous is None:
        return math.nan
    return float(max((current - previous).days, 0))


def _side_features(
    prefix: str,
    team_key: str,
    current_date: date,
    histories: Mapping[str, deque[dict[str, float]]],
    venue_histories: Mapping[tuple[str, str], deque[dict[str, float]]],
    last_dates: Mapping[str, date],
    ratings: Mapping[str, float],
    venue: str,
) -> dict[str, float]:
    history = histories.get(team_key, deque())
    venue_history = venue_histories.get((team_key, venue), deque())
    result = {
        f"{prefix}_history_games": float(len(history)),
        f"{prefix}_elo": float(ratings.get(team_key, 1500.0)),
        f"{prefix}_rest_days": _days_since(last_dates.get(team_key), current_date),
    }
    for window in ROLLING_WINDOWS:
        result[f"{prefix}_points_{window}"] = _mean(history, "points", window)
        result[f"{prefix}_goals_for_{window}"] = _mean(history, "goals_for", window)
        result[f"{prefix}_goals_against_{window}"] = _mean(history, "goals_against", window)
        result[f"{prefix}_goal_difference_{window}"] = _mean(history, "goal_difference", window)
    result[f"{prefix}_{venue}_points_5"] = _mean(venue_history, "points", 5)
    result[f"{prefix}_{venue}_goals_for_5"] = _mean(venue_history, "goals_for", 5)
    result[f"{prefix}_{venue}_goals_against_5"] = _mean(venue_history, "goals_against", 5)
    return result


def build_rolling_match_features(matches: pd.DataFrame) -> pd.DataFrame:
    required = {
        "match_id",
        "league",
        "match_date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    }
    missing = sorted(required - set(matches.columns))
    if missing:
        raise ValueError(f"Matches are missing required columns: {missing}")
    ordered = matches.copy()
    ordered["match_date"] = pd.to_datetime(ordered["match_date"]).dt.date
    ordered.sort_values(["match_date", "match_id"], inplace=True)
    histories: defaultdict[str, deque[dict[str, float]]] = defaultdict(lambda: deque(maxlen=20))
    venue_histories: defaultdict[tuple[str, str], deque[dict[str, float]]] = defaultdict(
        lambda: deque(maxlen=10)
    )
    last_dates: dict[str, date] = {}
    ratings: defaultdict[str, float] = defaultdict(lambda: 1500.0)
    features: list[dict[str, Any]] = []

    for match_date, date_rows in ordered.groupby("match_date", sort=True):
        pending_updates: list[dict[str, Any]] = []
        for row in date_rows.to_dict(orient="records"):
            home_key = _team_key(str(row["league"]), str(row["home_team"]))
            away_key = _team_key(str(row["league"]), str(row["away_team"]))
            item: dict[str, Any] = {"match_id": row["match_id"]}
            item.update(
                _side_features(
                    "home",
                    home_key,
                    match_date,
                    histories,
                    venue_histories,
                    last_dates,
                    ratings,
                    "home",
                )
            )
            item.update(
                _side_features(
                    "away",
                    away_key,
                    match_date,
                    histories,
                    venue_histories,
                    last_dates,
                    ratings,
                    "away",
                )
            )
            item["elo_difference"] = item["home_elo"] - item["away_elo"]
            item["history_games_min"] = min(item["home_history_games"], item["away_history_games"])
            features.append(item)
            if pd.notna(row["home_goals"]) and pd.notna(row["away_goals"]):
                pending_updates.append(
                    {
                        "home_key": home_key,
                        "away_key": away_key,
                        "home_goals": int(row["home_goals"]),
                        "away_goals": int(row["away_goals"]),
                    }
                )
        for update in pending_updates:
            home_key, away_key = update["home_key"], update["away_key"]
            home_goals, away_goals = update["home_goals"], update["away_goals"]
            if home_goals > away_goals:
                home_points, away_points, actual_home = 3.0, 0.0, 1.0
            elif home_goals < away_goals:
                home_points, away_points, actual_home = 0.0, 3.0, 0.0
            else:
                home_points, away_points, actual_home = 1.0, 1.0, 0.5
            home_record = {
                "points": home_points,
                "goals_for": float(home_goals),
                "goals_against": float(away_goals),
                "goal_difference": float(home_goals - away_goals),
            }
            away_record = {
                "points": away_points,
                "goals_for": float(away_goals),
                "goals_against": float(home_goals),
                "goal_difference": float(away_goals - home_goals),
            }
            histories[home_key].append(home_record)
            histories[away_key].append(away_record)
            venue_histories[(home_key, "home")].append(home_record)
            venue_histories[(away_key, "away")].append(away_record)
            expected_home = 1.0 / (
                1.0
                + 10.0
                ** (
                    -(
                        ratings[home_key]
                        + ELO_HOME_ADVANTAGE
                        - ratings[away_key]
                    )
                    / 400.0
                )
            )
            delta = ELO_K * (actual_home - expected_home)
            ratings[home_key] += delta
            ratings[away_key] -= delta
            last_dates[home_key] = match_date
            last_dates[away_key] = match_date
    return pd.DataFrame(features)


def _devig(frame: pd.DataFrame, columns: list[str], prefix: str) -> None:
    inverses = [1.0 / frame[column].astype(float) for column in columns]
    total = sum(inverses)
    frame[f"{prefix}_overround"] = total
    for column, inverse in zip(columns, inverses, strict=True):
        selection = column.removeprefix(prefix + "_").removesuffix("_odds")
        frame[f"{prefix}_{selection}_probability"] = inverse / total


def add_market_features(examples: pd.DataFrame) -> pd.DataFrame:
    frame = examples.copy()
    numeric_columns = [
        column
        for column in frame.columns
        if column.endswith("_odds") or column.endswith("_line")
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    _devig(frame, ["handicap_home_odds", "handicap_away_odds"], "handicap")
    _devig(frame, ["wdl_home_odds", "wdl_draw_odds", "wdl_away_odds"], "wdl")
    _devig(frame, ["totals_over_odds", "totals_under_odds"], "totals")
    _devig(
        frame,
        ["early_handicap_home_odds", "early_handicap_away_odds"],
        "early_handicap",
    )
    _devig(
        frame,
        ["early_wdl_home_odds", "early_wdl_draw_odds", "early_wdl_away_odds"],
        "early_wdl",
    )
    _devig(
        frame,
        ["early_totals_over_odds", "early_totals_under_odds"],
        "early_totals",
    )

    frame["is_close"] = (frame["phase"] == "close").astype(int)
    frame["handicap_line_movement"] = frame["handicap_line"] - frame["early_handicap_line"]
    frame["handicap_home_probability_movement"] = (
        frame["handicap_home_probability"] - frame["early_handicap_home_probability"]
    )
    frame["wdl_home_probability_movement"] = frame["wdl_home_probability"] - frame["early_wdl_home_probability"]
    frame["wdl_draw_probability_movement"] = frame["wdl_draw_probability"] - frame["early_wdl_draw_probability"]
    frame["wdl_away_probability_movement"] = frame["wdl_away_probability"] - frame["early_wdl_away_probability"]
    frame["totals_over_probability_movement"] = (
        frame["totals_over_probability"] - frame["early_totals_over_probability"]
    )
    early_mask = frame["phase"] == "early"
    movement_columns = [column for column in frame.columns if column.endswith("_movement")]
    frame.loc[early_mask, movement_columns] = 0.0
    frame["season_start_year"] = frame["season"].map(season_start_year)
    match_month = pd.to_datetime(frame["match_date"]).dt.month.astype(float)
    frame["month_sin"] = np.sin(2.0 * np.pi * match_month / 12.0)
    frame["month_cos"] = np.cos(2.0 * np.pi * match_month / 12.0)
    for division in CORE_DIVISIONS:
        frame[f"league_{division}"] = (frame["division"] == division).astype(int)
    required_market = [
        "handicap_line",
        "handicap_home_odds",
        "handicap_away_odds",
        "wdl_home_odds",
        "wdl_draw_odds",
        "wdl_away_odds",
        "totals_line",
        "totals_over_odds",
        "totals_under_odds",
    ]
    frame["market_complete"] = frame[required_market].notna().all(axis=1).astype(int)
    return frame


IDENTIFIER_COLUMNS = [
    "match_id",
    "phase",
    "division",
    "league",
    "season",
    "match_date",
    "kickoff_at_local",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "goal_difference",
    "home_settlement_state",
    "away_settlement_state",
    "home_label",
    "handicap_home_odds",
    "handicap_away_odds",
    "market_complete",
]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = set(IDENTIFIER_COLUMNS) | {
        "is_core",
        "handicap_bookmaker",
        "wdl_bookmaker",
        "totals_bookmaker",
    }
    return [
        column
        for column in frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
    ]


def build_features(paths: TrainingPaths) -> dict[str, Any]:
    matches_path = paths.parquet / "matches.parquet"
    examples_path = paths.parquet / "handicap_training_examples.parquet"
    if not matches_path.exists() or not examples_path.exists():
        raise FileNotFoundError("Build the historical training store before features")
    matches = pd.read_parquet(matches_path)
    examples = pd.read_parquet(examples_path)
    rolling = build_rolling_match_features(matches)
    core_examples = examples.loc[examples["is_core"] == 1].copy()
    features = add_market_features(core_examples).merge(rolling, on="match_id", how="left", validate="many_to_one")
    columns = feature_columns(features)
    output = paths.parquet / "handicap_features.parquet"
    features.to_parquet(output, index=False, compression="zstd")
    missing_rates = {
        column: float(features[column].isna().mean())
        for column in columns
        if features[column].isna().any()
    }
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "row_count": int(len(features)),
        "market_complete_count": int(features["market_complete"].sum()),
        "feature_columns": columns,
        "missing_rates": dict(sorted(missing_rates.items(), key=lambda item: item[1], reverse=True)),
        "by_phase": {
            phase: {
                "rows": int(len(group)),
                "market_complete": int(group["market_complete"].sum()),
                "first_date": str(group["match_date"].min()),
                "last_date": str(group["match_date"].max()),
            }
            for phase, group in features.groupby("phase")
        },
        "same_day_update_policy": "All matches on a calendar date are featurized before any result from that date is applied.",
    }
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / "handicap_feature_report.json").write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-safe handicap training features.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = build_features(paths)
    print(json.dumps({"rows": report["row_count"], "by_phase": report["by_phase"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
