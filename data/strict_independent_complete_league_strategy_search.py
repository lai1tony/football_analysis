"""Strict issue-forward handicap search with complete Football-Data histories."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import strict_independent_65pct_strategy_search as search
import strict_independent_multimarket_strategy_search as multimarket


ROOT = Path(__file__).resolve().parent
HISTORY_PATH = ROOT / "historical_football_data_matches_v1.json"
REPORT_PATH = ROOT / "strict_independent_complete_league_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_complete_league_decisions_latest.json"
WINDOWS = (5, 15, 40)
METRICS = (
    "goals_for",
    "goals_against",
    "shots_for",
    "shots_against",
    "shots_on_target_for",
    "shots_on_target_against",
    "corners_for",
    "corners_against",
    "result_points",
    "goal_difference",
    "shot_data_available",
)
FITTED_BINARY_MODELS = {"logit_num", "trust_logit", "side_extra"}
FITTED_MARGIN_MODELS = {"margin_ridge"}
BASE_FIT_BINARY = search.fit_binary
BASE_FIT_MARGIN = search.fit_margin


def finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def build_team_histories(matches: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    histories: dict[str, list[dict[str, Any]]] = {}
    for row in matches:
        home_goals = finite(row.get("fthg"))
        away_goals = finite(row.get("ftag"))
        for home_side in (True, False):
            prefix, opponent_prefix = ("h", "a") if home_side else ("a", "h")
            team = str(row["home_team"] if home_side else row["away_team"])
            goals_for = home_goals if home_side else away_goals
            goals_against = away_goals if home_side else home_goals
            shots = row.get(f"{prefix}s")
            shots_against = row.get(f"{opponent_prefix}s")
            histories.setdefault(team, []).append(
                {
                    "available_from": str(row["available_from"]),
                    "match_time_utc": str(row["match_time_utc"]),
                    "side": "home" if home_side else "away",
                    "goals_for": goals_for,
                    "goals_against": goals_against,
                    "shots_for": finite(shots),
                    "shots_against": finite(shots_against),
                    "shots_on_target_for": finite(row.get(f"{prefix}st")),
                    "shots_on_target_against": finite(row.get(f"{opponent_prefix}st")),
                    "corners_for": finite(row.get(f"{prefix}c")),
                    "corners_against": finite(row.get(f"{opponent_prefix}c")),
                    "fouls_for": finite(row.get(f"{prefix}f")),
                    "yellow_cards": finite(row.get(f"{prefix}y")),
                    "red_cards": finite(row.get(f"{prefix}r")),
                    "result_points": 1.0 if goals_for > goals_against else 0.5 if goals_for == goals_against else 0.0,
                    "goal_difference": goals_for - goals_against,
                    "shot_data_available": float(shots is not None and shots_against is not None),
                }
            )
    for rows in histories.values():
        rows.sort(key=lambda row: str(row["available_from"]))
    return histories


def records_before_cutoff(
    histories: Mapping[str, list[Mapping[str, Any]]], team: str, cutoff: str
) -> list[Mapping[str, Any]]:
    rows = histories.get(team, [])
    times = [str(row["available_from"]) for row in rows]
    return rows[: bisect.bisect_left(times, cutoff)]


def mean(values: Iterable[float]) -> float:
    data = list(values)
    return sum(data) / len(data) if data else 0.0


def summarize(records: list[Mapping[str, Any]]) -> list[float]:
    output: list[float] = []
    for window in WINDOWS:
        sample = records[-window:]
        output.append(math.log1p(len(sample)) / math.log1p(window))
        output.extend(mean(finite(row.get(field)) for row in sample) for field in METRICS)
    return output


def build_history_vector(
    home_history: list[Mapping[str, Any]],
    away_history: list[Mapping[str, Any]],
    cutoff: str,
) -> tuple[list[float], dict[str, Any]]:
    home_values = summarize(home_history)
    away_values = summarize(away_history)
    cutoff_time = datetime.strptime(cutoff, "%Y-%m-%d %H:%M:%S")

    def recency(records: list[Mapping[str, Any]]) -> float:
        if not records:
            return 1.0
        last = datetime.strptime(str(records[-1]["available_from"]), "%Y-%m-%d %H:%M:%S")
        return min(max((cutoff_time - last).total_seconds() / 86400.0, 0.0), 365.0) / 365.0

    vector = [
        float(bool(home_history)),
        float(bool(away_history)),
        float(bool(home_history) and bool(away_history)),
        math.log1p(len(home_history)) / 5.0,
        math.log1p(len(away_history)) / 5.0,
        recency(home_history),
        recency(away_history),
        *home_values,
        *away_values,
        *(home - away for home, away in zip(home_values, away_values)),
    ]
    used = home_history + away_history
    return vector, {
        "cutoff": cutoff,
        "home_history_count": len(home_history),
        "away_history_count": len(away_history),
        "max_used_available_from": max(
            (str(row["available_from"]) for row in used), default=""
        ),
    }


def load_rows_complete_league() -> list[dict[str, Any]]:
    rows = multimarket.load_rows_multimarket()
    artifact = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    mappings = artifact.get("team_mappings") or {}
    histories = build_team_histories(artifact.get("matches") or [])
    issue_cutoffs: dict[str, str] = {}
    for row in rows:
        issue = str(row["issue"])
        cutoff = str(row.get("decision_cutoff") or "")
        if cutoff and (issue not in issue_cutoffs or cutoff < issue_cutoffs[issue]):
            issue_cutoffs[issue] = cutoff

    for row in rows:
        cutoff = issue_cutoffs.get(str(row["issue"]), "")
        home_title = str(mappings.get(str(row["home_team"])) or "")
        away_title = str(mappings.get(str(row["away_team"])) or "")
        if cutoff:
            home_history = records_before_cutoff(histories, home_title, cutoff)
            away_history = records_before_cutoff(histories, away_title, cutoff)
            vector, meta = build_history_vector(home_history, away_history, cutoff)
        else:
            vector, meta = build_history_vector([], [], "1970-01-01 00:00:00")
        row["market_vector"].extend(vector)
        row["complete_league_feature_meta"] = {
            **meta,
            "home_source_team": home_title,
            "away_source_team": away_title,
        }
    return rows


def feature_audit(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    leaked = [
        str(row["match_id"])
        for row in rows
        if row["complete_league_feature_meta"]["max_used_available_from"]
        and row["complete_league_feature_meta"]["max_used_available_from"]
        >= row["complete_league_feature_meta"]["cutoff"]
    ]
    issue_cutoffs: dict[str, set[str]] = {}
    for row in rows:
        issue_cutoffs.setdefault(str(row["issue"]), set()).add(
            str(row["complete_league_feature_meta"]["cutoff"])
        )
    return {
        "rows": len(rows),
        "home_history_available": sum(
            row["complete_league_feature_meta"]["home_history_count"] > 0 for row in rows
        ),
        "away_history_available": sum(
            row["complete_league_feature_meta"]["away_history_count"] > 0 for row in rows
        ),
        "both_histories_available": sum(
            row["complete_league_feature_meta"]["home_history_count"] > 0
            and row["complete_league_feature_meta"]["away_history_count"] > 0
            for row in rows
        ),
        "issues_with_single_frozen_cutoff": sum(
            len(values) == 1 for values in issue_cutoffs.values()
        ),
        "issue_count": len(issue_cutoffs),
        "cutoff_violations": leaked,
    }


def fit_binary_scoped(train: list[Mapping[str, Any]], kind: str) -> Any | None:
    return BASE_FIT_BINARY(train, kind) if kind in FITTED_BINARY_MODELS else None


def fit_margin_scoped(
    train: list[Mapping[str, Any]], kind: str
) -> tuple[Any, float] | None:
    return BASE_FIT_MARGIN(train, kind) if kind in FITTED_MARGIN_MODELS else None


if __name__ == "__main__":
    search.TRAJECTORY_PATHS = multimarket.ASIAN_TRAJECTORY_PATHS
    search.EUROPEAN_TRAJECTORY_PATH = multimarket.EUROPEAN_TRAJECTORY_PATHS["3"]
    search.REPORT_PATH = REPORT_PATH
    search.DECISION_PATH = DECISION_PATH
    search.load_rows = load_rows_complete_league
    search.fit_binary = fit_binary_scoped
    search.fit_margin = fit_margin_scoped
    exit_code = search.main()

    rows = load_rows_complete_league()
    audit = feature_audit(rows)
    artifact_hash = hashlib.sha256(HISTORY_PATH.read_bytes()).hexdigest()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["method"] += (
        " Complete dated Football-Data league histories add rolling goals, shots, shots on target, "
        "corners, results, and location-aware form, frozen at the earliest cutoff of each issue."
    )
    report["complete_league_extension"] = {
        "artifact": str(HISTORY_PATH),
        "artifact_sha256": artifact_hash,
        "windows": list(WINDOWS),
        "fitted_binary_models": sorted(FITTED_BINARY_MODELS),
        "fitted_margin_models": sorted(FITTED_MARGIN_MODELS),
        "unfitted_model_names_fall_back_to_market_probability": True,
        "feature_audit": audit,
    }
    report["leakage_guards"].extend(
        [
            "Football-Data mapping uses only league, kickoff date, home/away identity, and reviewed team aliases; target scores are never read for mapping.",
            "Minute-precision source rows become available only three hours after local kickoff; date-only rows wait until the next local day.",
            "Every row in an issue uses the same earliest issue decision cutoff, and only source rows strictly earlier than that cutoff enter features.",
        ]
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    decisions["complete_league_artifact_sha256"] = artifact_hash
    decisions["complete_league_feature_audit"] = audit
    DECISION_PATH.write_text(
        json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raise SystemExit(exit_code)
