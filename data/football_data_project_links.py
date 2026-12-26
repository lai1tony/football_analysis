from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from football_data_training_config import DATA_ROOT, TrainingPaths
from football_data_training_store import utc_now


LOCAL_LEAGUE_TO_DIVISION = {
    "英超": "E0",
    "英冠": "E1",
    "德甲": "D1",
    "德乙": "D2",
    "意甲": "I1",
    "西甲": "SP1",
    "法甲": "F1",
    "法乙": "F2",
    "荷甲": "N1",
    "葡超": "P1",
}
MAX_KICKOFF_DIFFERENCE_MINUTES = 120.0
MAX_ODDS_LOG_RMSE = 0.06
MIN_EXPECTED_LINK_RATE = 0.95


def parse_local_kickoff(issue: str, match_time: str) -> datetime | None:
    value = str(match_time or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", value):
        return pd.Timestamp(value).to_pydatetime()
    if re.match(r"^\d{2}-\d{2}", value) and re.match(r"^\d{5}$", str(issue or "")):
        return pd.Timestamp(f"20{str(issue)[:2]}-{value}").to_pydatetime()
    return None


def parse_score(value: str) -> tuple[int, int] | None:
    match = re.match(r"^(\d+)-(\d+)$", str(value or "").strip())
    return (int(match.group(1)), int(match.group(2))) if match else None


def odds_log_rmse(left: Sequence[float], right: Sequence[float]) -> float:
    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    if (
        left_values.shape != (3,)
        or right_values.shape != (3,)
        or not np.isfinite(left_values).all()
        or not np.isfinite(right_values).all()
        or (left_values <= 1.0).any()
        or (right_values <= 1.0).any()
    ):
        return math.inf
    return float(np.sqrt(np.mean(np.log(left_values / right_values) ** 2)))


def kickoff_in_shanghai(kickoff_at_local: str, timezone: str) -> datetime:
    local = pd.Timestamp(kickoff_at_local).to_pydatetime().replace(tzinfo=ZoneInfo(timezone))
    return local.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)


def assign_one_to_one(
    local_ids: Sequence[str],
    edges: Iterable[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    edge_rows = list(edges)
    if not local_ids or not edge_rows:
        return {}
    ordered_local = list(dict.fromkeys(local_ids))
    training_ids = sorted({str(edge["training_match_id"]) for edge in edge_rows})
    local_index = {match_id: index for index, match_id in enumerate(ordered_local)}
    training_index = {match_id: index for index, match_id in enumerate(training_ids)}
    dummy_cost = 1.0
    costs = np.full(
        (len(ordered_local), len(training_ids) + len(ordered_local)),
        10.0,
        dtype=float,
    )
    for index in range(len(ordered_local)):
        costs[index, len(training_ids) + index] = dummy_cost
    edge_by_pair: dict[tuple[str, str], Mapping[str, Any]] = {}
    for edge in edge_rows:
        local_id = str(edge["local_match_id"])
        training_id = str(edge["training_match_id"])
        cost = float(edge["odds_log_rmse"]) + float(edge["kickoff_diff_minutes"]) / 1_000_000.0
        pair = (local_id, training_id)
        if pair not in edge_by_pair or cost < costs[local_index[local_id], training_index[training_id]]:
            costs[local_index[local_id], training_index[training_id]] = cost
            edge_by_pair[pair] = edge
    row_indices, column_indices = linear_sum_assignment(costs)
    assignments: dict[str, Mapping[str, Any]] = {}
    for row_index, column_index in zip(row_indices, column_indices, strict=True):
        if column_index >= len(training_ids) or costs[row_index, column_index] >= dummy_cost:
            continue
        local_id = ordered_local[row_index]
        training_id = training_ids[column_index]
        assignments[local_id] = edge_by_pair[(local_id, training_id)]
    return assignments


def _load_local_matches(source_db: Path) -> pd.DataFrame:
    uri = f"file:{source_db.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        frame = pd.read_sql_query(
            """
            SELECT
                match_id, issue, league, match_time, home_team, away_team,
                actual_score, list_odds_win, list_odds_draw, list_odds_loss
            FROM matches
            WHERE result_status = 'settled'
            """,
            conn,
        )
    finally:
        conn.close()
    frame = frame.loc[frame["league"].isin(LOCAL_LEAGUE_TO_DIVISION)].copy()
    frame["division"] = frame["league"].map(LOCAL_LEAGUE_TO_DIVISION)
    frame["derived_local_kickoff"] = [
        parse_local_kickoff(issue, match_time)
        for issue, match_time in zip(frame["issue"], frame["match_time"], strict=True)
    ]
    scores = frame["actual_score"].map(parse_score)
    frame["home_goals"] = scores.map(lambda score: score[0] if score else math.nan)
    frame["away_goals"] = scores.map(lambda score: score[1] if score else math.nan)
    for column in ("list_odds_win", "list_odds_draw", "list_odds_loss"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.loc[
        frame["derived_local_kickoff"].notna()
        & frame[["home_goals", "away_goals"]].notna().all(axis=1)
        & frame[["list_odds_win", "list_odds_draw", "list_odds_loss"]].notna().all(axis=1)
    ].copy()


def _market_quotes(features: pd.DataFrame) -> dict[str, list[tuple[str, np.ndarray]]]:
    result: dict[str, list[tuple[str, np.ndarray]]] = {}
    columns = ["wdl_home_odds", "wdl_draw_odds", "wdl_away_odds"]
    for match_id, group in features.groupby("match_id", sort=False):
        quotes = []
        for row in group.itertuples(index=False):
            values = np.asarray([getattr(row, column) for column in columns], dtype=float)
            if np.isfinite(values).all() and (values > 1.0).all():
                quotes.append((str(row.phase), values))
        result[str(match_id)] = quotes
    return result


def build_project_links(paths: TrainingPaths, source_db: Path) -> dict[str, Any]:
    if not source_db.exists():
        raise FileNotFoundError(source_db)
    matches_path = paths.parquet / "matches.parquet"
    features_path = paths.parquet / "handicap_features.parquet"
    if not matches_path.exists() or not features_path.exists() or not paths.store.exists():
        raise FileNotFoundError("Build the training store and handicap features before project links")

    local = _load_local_matches(source_db)
    training = pd.read_parquet(matches_path)
    training = training.loc[training["is_core"].eq(1) & training["home_goals"].notna()].copy()
    training["training_kickoff_shanghai"] = [
        kickoff_in_shanghai(kickoff, timezone)
        for kickoff, timezone in zip(training["kickoff_at_local"], training["timezone"], strict=True)
    ]
    feature_quotes = pd.read_parquet(
        features_path,
        columns=["match_id", "phase", "wdl_home_odds", "wdl_draw_odds", "wdl_away_odds"],
    )
    quotes_by_match = _market_quotes(feature_quotes)
    training_groups = {
        division: group.copy()
        for division, group in training.groupby("division", sort=False)
    }
    edges: list[dict[str, Any]] = []
    candidate_counts: dict[str, int] = {}
    acceptable_counts: dict[str, int] = {}
    for row in local.to_dict(orient="records"):
        local_id = str(row["match_id"])
        candidates = training_groups.get(str(row["division"]), training.iloc[0:0]).copy()
        candidates["kickoff_diff_minutes"] = (
            candidates["training_kickoff_shanghai"] - row["derived_local_kickoff"]
        ).abs().dt.total_seconds() / 60.0
        candidates = candidates.loc[
            candidates["kickoff_diff_minutes"].le(MAX_KICKOFF_DIFFERENCE_MINUTES)
            & candidates["home_goals"].eq(int(row["home_goals"]))
            & candidates["away_goals"].eq(int(row["away_goals"]))
        ]
        candidate_counts[local_id] = int(len(candidates))
        local_odds = [row["list_odds_win"], row["list_odds_draw"], row["list_odds_loss"]]
        acceptable = 0
        for candidate in candidates.to_dict(orient="records"):
            distances = [
                (odds_log_rmse(local_odds, quote), phase)
                for phase, quote in quotes_by_match.get(str(candidate["match_id"]), [])
            ]
            if not distances:
                continue
            distance, phase = min(distances)
            if distance > MAX_ODDS_LOG_RMSE:
                continue
            acceptable += 1
            edges.append(
                {
                    "local_match_id": local_id,
                    "training_match_id": str(candidate["match_id"]),
                    "matched_phase": phase,
                    "odds_log_rmse": distance,
                    "kickoff_diff_minutes": float(candidate["kickoff_diff_minutes"]),
                    "training_kickoff_shanghai": candidate["training_kickoff_shanghai"],
                    "training_home_team": candidate["home_team"],
                    "training_away_team": candidate["away_team"],
                }
            )
        acceptable_counts[local_id] = acceptable

    assignments = assign_one_to_one(local["match_id"].astype(str).tolist(), edges)
    output_rows: list[dict[str, Any]] = []
    for row in local.to_dict(orient="records"):
        local_id = str(row["match_id"])
        assignment = assignments.get(local_id)
        if assignment:
            status, reason = "linked", "one_to_one_time_score_odds_match"
        elif candidate_counts[local_id] == 0:
            status, reason = "unmatched", "no_time_score_candidate"
        elif acceptable_counts[local_id] == 0:
            status, reason = "unmatched", "odds_distance_above_threshold"
        else:
            status, reason = "unmatched", "one_to_one_conflict"
        output_rows.append(
            {
                "local_match_id": local_id,
                "training_match_id": assignment["training_match_id"] if assignment else None,
                "status": status,
                "reason": reason,
                "division": row["division"],
                "local_league": row["league"],
                "issue": row["issue"],
                "local_match_time": row["match_time"],
                "derived_local_kickoff": row["derived_local_kickoff"],
                "training_kickoff_shanghai": assignment["training_kickoff_shanghai"] if assignment else None,
                "kickoff_diff_minutes": assignment["kickoff_diff_minutes"] if assignment else None,
                "local_home_team": row["home_team"],
                "local_away_team": row["away_team"],
                "training_home_team": assignment["training_home_team"] if assignment else None,
                "training_away_team": assignment["training_away_team"] if assignment else None,
                "home_goals": int(row["home_goals"]),
                "away_goals": int(row["away_goals"]),
                "local_wdl_home_odds": float(row["list_odds_win"]),
                "local_wdl_draw_odds": float(row["list_odds_draw"]),
                "local_wdl_away_odds": float(row["list_odds_loss"]),
                "matched_phase": assignment["matched_phase"] if assignment else None,
                "odds_log_rmse": assignment["odds_log_rmse"] if assignment else None,
                "time_score_candidate_count": candidate_counts[local_id],
                "acceptable_candidate_count": acceptable_counts[local_id],
            }
        )
    output = pd.DataFrame(output_rows)
    output_path = paths.parquet / "project_match_links.parquet"
    output.to_parquet(output_path, index=False, compression="zstd")

    conn = sqlite3.connect(paths.store)
    try:
        conn.execute("DROP TABLE IF EXISTS project_match_links")
        output.to_sql("project_match_links", conn, index=False)
        conn.execute("CREATE UNIQUE INDEX idx_project_match_links_local ON project_match_links(local_match_id)")
        conn.execute("CREATE UNIQUE INDEX idx_project_match_links_training ON project_match_links(training_match_id) WHERE training_match_id IS NOT NULL")
        conn.commit()
    finally:
        conn.close()

    linked = output.loc[output["status"].eq("linked")]
    link_rate = float(len(linked) / len(output)) if len(output) else 0.0
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "source_database": str(source_db.resolve()),
        "source_database_mode": "read_only",
        "eligible_local_matches": int(len(output)),
        "linked_matches": int(len(linked)),
        "link_rate": link_rate,
        "minimum_expected_link_rate": MIN_EXPECTED_LINK_RATE,
        "passes_link_audit": bool(link_rate >= MIN_EXPECTED_LINK_RATE),
        "thresholds": {
            "kickoff_difference_minutes": MAX_KICKOFF_DIFFERENCE_MINUTES,
            "odds_log_rmse": MAX_ODDS_LOG_RMSE,
        },
        "status_counts": output["reason"].value_counts().astype(int).to_dict(),
        "linked_by_division": linked.groupby("division").size().astype(int).to_dict(),
        "matched_phase": linked["matched_phase"].value_counts().astype(int).to_dict(),
        "odds_log_rmse_quantiles": {
            str(quantile): float(linked["odds_log_rmse"].quantile(quantile))
            for quantile in (0.0, 0.5, 0.9, 0.95, 0.99, 1.0)
        },
        "parquet_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "method": "Global one-to-one minimum-cost assignment over division, exact score, kickoff window, and WDL odds fingerprint.",
    }
    report_path = paths.reports / "project_match_link_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Link local settled matches to the isolated Football-Data store.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--source-db", type=Path, default=DATA_ROOT / "football_data.db")
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = build_project_links(paths, args.source_db)
    print(json.dumps({"linked": report["linked_matches"], "rate": report["link_rate"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
