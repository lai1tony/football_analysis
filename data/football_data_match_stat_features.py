from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from football_data_training_config import TrainingPaths
from football_data_training_store import decode_csv_bytes, make_match_id, utc_now


RAW_STAT_PAIRS = {
    "shots": ("HS", "AS"),
    "shots_on_target": ("HST", "AST"),
    "fouls": ("HF", "AF"),
    "corners": ("HC", "AC"),
    "yellow_cards": ("HY", "AY"),
    "red_cards": ("HR", "AR"),
}
RAW_STAT_COLUMNS = tuple(column for pair in RAW_STAT_PAIRS.values() for column in pair)
ROLLING_WINDOWS = (5, 10)
OUTPUT_FILENAME = "handicap_features_match_stats.parquet"
REPORT_FILENAME = "handicap_match_stat_feature_report.json"


def _parse_match_dates(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    for date_format in ("%d/%m/%y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%y", "%d-%m-%Y"):
        missing = parsed.isna()
        if not missing.any():
            break
        parsed.loc[missing] = pd.to_datetime(
            text.loc[missing], format=date_format, errors="coerce"
        )
    return parsed


def load_match_stats(paths: TrainingPaths, known_match_ids: set[str]) -> pd.DataFrame:
    cache = paths.soccerdata_home / "data" / "MatchHistory"
    frames: list[pd.DataFrame] = []
    for path in sorted(cache.glob("*.csv")):
        division, season = path.stem.rsplit("_", 1)
        source = pd.read_csv(
            io.StringIO(decode_csv_bytes(path.read_bytes(), season)),
            low_memory=False,
        )
        required = {"Date", "HomeTeam", "AwayTeam"}
        if not required.issubset(source.columns):
            continue
        dates = _parse_match_dates(source["Date"])
        valid = dates.notna() & source["HomeTeam"].notna() & source["AwayTeam"].notna()
        source = source.loc[valid].copy()
        dates = dates.loc[valid]
        frame = pd.DataFrame(
            {
                "match_id": [
                    make_match_id(
                        division,
                        season,
                        match_date.date().isoformat(),
                        str(home_team).strip(),
                        str(away_team).strip(),
                    )
                    for match_date, home_team, away_team in zip(
                        dates,
                        source["HomeTeam"],
                        source["AwayTeam"],
                        strict=True,
                    )
                ]
            },
            index=source.index,
        )
        for column in RAW_STAT_COLUMNS:
            frame[column] = (
                pd.to_numeric(source[column], errors="coerce")
                if column in source.columns
                else np.nan
            )
        frames.append(frame.reset_index(drop=True))
    if not frames:
        raise FileNotFoundError(f"No normalized Football-Data files found under {cache}")
    result = pd.concat(frames, ignore_index=True)
    result = result.loc[result["match_id"].isin(known_match_ids)].copy()
    if result["match_id"].duplicated().any():
        raise ValueError("Raw match statistics contain duplicate match ids")
    return result


def _team_key(league: str, team: str) -> str:
    return f"{league.split('-', 1)[0]}|{team}"


def _mean(history: deque[dict[str, float]], key: str, window: int) -> float:
    values = [record[key] for record in list(history)[-window:]]
    return float(sum(values) / len(values)) if values else math.nan


def _side_features(
    prefix: str,
    history: deque[dict[str, float]],
) -> dict[str, float]:
    features = {f"stat_{prefix}_history_games": float(len(history))}
    for window in ROLLING_WINDOWS:
        for stat_name in RAW_STAT_PAIRS:
            for direction in ("for", "against"):
                key = f"{stat_name}_{direction}"
                features[f"stat_{prefix}_{key}_{window}"] = _mean(history, key, window)
    return features


def _records(row: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, float]] | None:
    values = [float(row[column]) for column in RAW_STAT_COLUMNS if pd.notna(row[column])]
    if len(values) != len(RAW_STAT_COLUMNS) or not all(math.isfinite(value) for value in values):
        return None
    home: dict[str, float] = {}
    away: dict[str, float] = {}
    for stat_name, (home_column, away_column) in RAW_STAT_PAIRS.items():
        home_value = float(row[home_column])
        away_value = float(row[away_column])
        home[f"{stat_name}_for"] = home_value
        home[f"{stat_name}_against"] = away_value
        away[f"{stat_name}_for"] = away_value
        away[f"{stat_name}_against"] = home_value
    return home, away


def build_rolling_match_stat_features(
    matches: pd.DataFrame,
    stats: pd.DataFrame,
) -> pd.DataFrame:
    required = {"match_id", "league", "match_date", "home_team", "away_team"}
    missing = sorted(required - set(matches.columns))
    if missing:
        raise ValueError(f"Matches are missing required columns: {missing}")
    missing_stats = sorted(({"match_id"} | set(RAW_STAT_COLUMNS)) - set(stats.columns))
    if missing_stats:
        raise ValueError(f"Match statistics are missing required columns: {missing_stats}")

    ordered = matches[list(required)].merge(stats, on="match_id", how="left", validate="one_to_one")
    ordered["match_date"] = pd.to_datetime(ordered["match_date"]).dt.date
    ordered.sort_values(["match_date", "match_id"], inplace=True)
    histories: defaultdict[str, deque[dict[str, float]]] = defaultdict(
        lambda: deque(maxlen=max(ROLLING_WINDOWS) * 2)
    )
    features: list[dict[str, Any]] = []

    for _, date_rows in ordered.groupby("match_date", sort=True):
        pending: list[tuple[str, str, dict[str, float], dict[str, float]]] = []
        for row in date_rows.to_dict(orient="records"):
            home_key = _team_key(str(row["league"]), str(row["home_team"]))
            away_key = _team_key(str(row["league"]), str(row["away_team"]))
            item: dict[str, Any] = {"match_id": row["match_id"]}
            item.update(_side_features("home", histories[home_key]))
            item.update(_side_features("away", histories[away_key]))
            item["stat_history_games_min"] = min(
                item["stat_home_history_games"], item["stat_away_history_games"]
            )
            for window in ROLLING_WINDOWS:
                for stat_name in RAW_STAT_PAIRS:
                    for direction in ("for", "against"):
                        key = f"{stat_name}_{direction}_{window}"
                        item[f"stat_{key}_difference"] = (
                            item[f"stat_home_{key}"] - item[f"stat_away_{key}"]
                        )
            features.append(item)
            records = _records(row)
            if records is not None:
                pending.append((home_key, away_key, records[0], records[1]))
        for home_key, away_key, home_record, away_record in pending:
            histories[home_key].append(home_record)
            histories[away_key].append(away_record)
    return pd.DataFrame(features)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_features(paths: TrainingPaths) -> dict[str, Any]:
    matches_path = paths.parquet / "matches.parquet"
    base_path = paths.parquet / "handicap_features.parquet"
    if not matches_path.exists() or not base_path.exists():
        raise FileNotFoundError("Build the Football-Data training store and base features first")
    matches = pd.read_parquet(matches_path)
    base = pd.read_parquet(base_path)
    stats = load_match_stats(paths, set(matches["match_id"].astype(str)))
    rolling = build_rolling_match_stat_features(matches, stats)
    output = base.merge(rolling, on="match_id", how="left", validate="many_to_one")
    stat_columns = [column for column in rolling.columns if column != "match_id"]
    output_path = paths.parquet / OUTPUT_FILENAME
    output.to_parquet(output_path, index=False, compression="zstd")

    complete_raw = stats[list(RAW_STAT_COLUMNS)].notna().all(axis=1)
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_leakage_safe_rolling_match_stats",
        "rows": int(len(output)),
        "raw_stat_matches": int(len(stats)),
        "complete_raw_stat_matches": int(complete_raw.sum()),
        "added_feature_count": len(stat_columns),
        "feature_columns": stat_columns,
        "source_fields": RAW_STAT_PAIRS,
        "same_day_update_policy": (
            "All matches on a calendar date are featurized before that date's match statistics update team histories."
        ),
        "coverage_by_phase": {
            phase: {
                "rows": int(len(group)),
                "rows_with_five_prior_stat_matches": int(
                    group["stat_history_games_min"].ge(5).sum()
                ),
            }
            for phase, group in output.groupby("phase")
        },
        "output_sha256": _sha256(output_path),
    }
    report_path = paths.reports / REPORT_FILENAME
    report_path.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe rolling Football-Data match-stat features."
    )
    parser.add_argument("--artifact-root", type=Path)
    args = parser.parse_args()
    paths = (
        TrainingPaths.from_root(args.artifact_root)
        if args.artifact_root
        else TrainingPaths.from_root()
    )
    report = build_features(paths)
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
