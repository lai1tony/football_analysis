"""Strict issue-forward handicap search with dated rolling Understat strength."""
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
UNDERSTAT_PATH = ROOT / "historical_understat_matches_v1.json"
REPORT_PATH = ROOT / "strict_independent_understat_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_understat_decisions_latest.json"
WINDOWS = (5, 15, 40)
FITTED_BINARY_MODELS = {"logit_num", "trust_logit", "side_extra"}
FITTED_MARGIN_MODELS = {"margin_ridge"}
BASE_FIT_BINARY = search.fit_binary
BASE_FIT_MARGIN = search.fit_margin
METRICS = (
    "xg",
    "xga",
    "npxg",
    "npxga",
    "xpts",
    "goals_for",
    "goals_against",
    "deep",
    "deep_allowed",
)


def mean(values: Iterable[float]) -> float:
    data = list(values)
    return sum(data) / len(data) if data else 0.0


def ppda_value(row: Mapping[str, Any], *, allowed: bool = False) -> float:
    prefix = "ppda_allowed" if allowed else "ppda"
    denominator = float(row.get(f"{prefix}_def") or 0.0)
    numerator = float(row.get(f"{prefix}_att") or 0.0)
    return min(numerator / denominator, 40.0) if denominator > 0.0 else 0.0


def summarize_history(records: list[Mapping[str, Any]]) -> list[float]:
    values: list[float] = []
    for window in WINDOWS:
        sample = records[-window:]
        values.append(math.log1p(len(sample)) / math.log1p(window))
        values.extend(mean(float(row.get(field) or 0.0) for row in sample) for field in METRICS)
        values.append(mean(ppda_value(row) for row in sample))
        values.append(mean(ppda_value(row, allowed=True) for row in sample))
    return values


def records_before_cutoff(
    histories: Mapping[tuple[str, str, str], list[Mapping[str, Any]]],
    mapping_items: Iterable[Mapping[str, Any]],
    cutoff: str,
) -> list[Mapping[str, Any]]:
    selected: list[Mapping[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for item in mapping_items:
        key = (str(item["season"]), str(item["league"]), str(item["team_id"]))
        rows = histories.get(key, [])
        times = [str(row["available_from"]) for row in rows]
        for row in rows[: bisect.bisect_left(times, cutoff)]:
            identity = (*key, str(row["match_time_utc"]))
            if identity not in seen:
                seen.add(identity)
                selected.append(row)
    return sorted(selected, key=lambda row: str(row["available_from"]))


def build_understat_vector(
    home_history: list[Mapping[str, Any]],
    away_history: list[Mapping[str, Any]],
    cutoff: str,
) -> tuple[list[float], dict[str, Any]]:
    home_values = summarize_history(home_history)
    away_values = summarize_history(away_history)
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


def load_rows_understat() -> list[dict[str, Any]]:
    rows = multimarket.load_rows_multimarket()
    artifact = json.loads(UNDERSTAT_PATH.read_text(encoding="utf-8"))
    mappings = artifact.get("team_mappings") or {}
    histories: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in artifact.get("team_histories") or []:
        key = (str(row["season"]), str(row["league"]), str(row["team_id"]))
        histories.setdefault(key, []).append(row)
    for values in histories.values():
        values.sort(key=lambda row: str(row["available_from"]))

    issue_cutoffs: dict[str, str] = {}
    for row in rows:
        issue = str(row["issue"])
        cutoff = str(row.get("decision_cutoff") or "")
        if cutoff and (issue not in issue_cutoffs or cutoff < issue_cutoffs[issue]):
            issue_cutoffs[issue] = cutoff

    for row in rows:
        cutoff = issue_cutoffs.get(str(row["issue"]), "")
        if not cutoff:
            vector, meta = build_understat_vector([], [], "1970-01-01 00:00:00")
        else:
            home_history = records_before_cutoff(
                histories, mappings.get(str(row["home_team"]), []), cutoff
            )
            away_history = records_before_cutoff(
                histories, mappings.get(str(row["away_team"]), []), cutoff
            )
            vector, meta = build_understat_vector(home_history, away_history, cutoff)
        row["market_vector"].extend(vector)
        row["understat_feature_meta"] = meta
    return rows


def feature_audit(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    leaked = [
        str(row["match_id"])
        for row in rows
        if row["understat_feature_meta"]["max_used_available_from"]
        and row["understat_feature_meta"]["max_used_available_from"]
        >= row["understat_feature_meta"]["cutoff"]
    ]
    by_issue: dict[str, set[str]] = {}
    for row in rows:
        by_issue.setdefault(str(row["issue"]), set()).add(
            str(row["understat_feature_meta"]["cutoff"])
        )
    return {
        "rows": len(rows),
        "home_history_available": sum(
            row["understat_feature_meta"]["home_history_count"] > 0 for row in rows
        ),
        "away_history_available": sum(
            row["understat_feature_meta"]["away_history_count"] > 0 for row in rows
        ),
        "both_histories_available": sum(
            row["understat_feature_meta"]["home_history_count"] > 0
            and row["understat_feature_meta"]["away_history_count"] > 0
            for row in rows
        ),
        "issues_with_single_frozen_cutoff": sum(len(values) == 1 for values in by_issue.values()),
        "issue_count": len(by_issue),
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
    search.load_rows = load_rows_understat
    search.fit_binary = fit_binary_scoped
    search.fit_margin = fit_margin_scoped
    exit_code = search.main()

    rows = load_rows_understat()
    audit = feature_audit(rows)
    artifact_hash = hashlib.sha256(UNDERSTAT_PATH.read_bytes()).hexdigest()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["method"] += (
        " Dated Understat league histories add rolling xG, npxG, xGA, npxGA, xPTS, "
        "goals, PPDA, and deep-progression features, frozen at the earliest cutoff of each issue."
    )
    report["understat_extension"] = {
        "artifact": str(UNDERSTAT_PATH),
        "artifact_sha256": artifact_hash,
        "windows": list(WINDOWS),
        "fitted_binary_models": sorted(FITTED_BINARY_MODELS),
        "fitted_margin_models": sorted(FITTED_MARGIN_MODELS),
        "unfitted_model_names_fall_back_to_market_probability": True,
        "feature_audit": audit,
    }
    report["leakage_guards"].extend(
        [
            "Understat source timestamps are UTC and are converted to Asia/Shanghai plus three hours before becoming available.",
            "Every row in an issue uses the same earliest issue decision cutoff; no between-match issue update is allowed.",
            "Only Understat team histories with available_from strictly earlier than the frozen issue cutoff enter a feature vector.",
        ]
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    decisions["understat_artifact_sha256"] = artifact_hash
    decisions["understat_feature_audit"] = audit
    DECISION_PATH.write_text(
        json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raise SystemExit(exit_code)
