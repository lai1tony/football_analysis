"""Strict issue-forward search with confirmed-starting-lineup features."""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import strict_independent_65pct_strategy_search as search
import strict_independent_elo_market_strategy_search as elo_market
import strict_independent_multimarket_strategy_search as multimarket


ROOT = Path(__file__).resolve().parent
LINEUP_PATH = ROOT / "historical_espn_lineups_v1.json"
REPORT_PATH = ROOT / "strict_independent_espn_lineup_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_espn_lineup_decisions_latest.json"
FITTED_BINARY_MODELS = {"logit_num", "trust_logit", "side_extra"}
BASE_FIT_BINARY = search.fit_binary


def formation_numbers(value: Any) -> list[float]:
    parts = [part for part in str(value or "").split("-") if part.isdigit()]
    return [float(parts[index]) if index < len(parts) else 0.0 for index in range(3)]


def position_bucket(value: Any) -> str:
    text = str(value or "").upper()
    if text.startswith("G") or "GOAL" in text:
        return "goalkeeper"
    if any(token in text for token in ("DEF", "BACK", "CB", "LB", "RB", "CD")):
        return "defender"
    if any(token in text for token in ("F", "FW", "ST", "FORWARD", "STRIKER")):
        return "forward"
    return "midfielder"


def lineup_side_features(
    lineup: Mapping[str, Any] | None,
    team: str,
    state: Mapping[str, Mapping[str, Any]],
) -> tuple[list[float], dict[str, Any]]:
    if not lineup:
        return [0.0] * 14, {"available": False, "team": team, "player_ids": [], "formation": ""}
    starters = list(lineup.get("starters") or [])
    ids = [str(player.get("athlete_id") or "") for player in starters if player.get("athlete_id")]
    current = set(ids)
    previous = state.get(team) or {}
    previous_ids = set(previous.get("last_ids") or [])
    starts = previous.get("starts") or {}
    appearances = int(previous.get("appearances") or 0)
    continuity = len(current & previous_ids) / 11.0 if previous_ids else 0.0
    newcomer_share = sum(int(not starts.get(player_id)) for player_id in ids) / 11.0 if ids else 1.0
    experience = sum(float(starts.get(player_id, 0)) for player_id in ids) / len(ids) if ids else 0.0
    experience_scaled = math.log1p(experience) / math.log1p(10.0)
    counts = collections.Counter(position_bucket(player.get("position")) for player in starters)
    formation = str(lineup.get("formation") or "")
    formation_changed = float(bool(previous_ids) and str(previous.get("formation") or "") != formation)
    values = [
        1.0,
        continuity,
        1.0 - continuity,
        newcomer_share,
        experience_scaled,
        math.log1p(appearances) / math.log1p(10.0),
        formation_changed,
        counts["goalkeeper"] / 11.0,
        counts["defender"] / 11.0,
        counts["midfielder"] / 11.0,
        counts["forward"] / 11.0,
        *[value / 5.0 for value in formation_numbers(formation)],
    ]
    return values, {
        "available": True,
        "team": team,
        "player_ids": ids,
        "formation": formation,
        "continuity": continuity,
        "newcomer_share": newcomer_share,
        "experience": experience,
    }


def build_lineup_feature_rows(
    rows: list[dict[str, Any]], artifact: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries = {str(entry["match_id"]): entry for entry in artifact.get("entries") or []}
    by_issue: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_issue[str(row["issue"])].append(row)
    states: dict[str, dict[str, Any]] = {}
    issue_cutoffs: dict[str, set[str]] = {}
    for issue in sorted(by_issue, key=search.issue_key):
        issue_rows = by_issue[issue]
        pending_updates: list[tuple[str, list[str], str]] = []
        for row in issue_rows:
            entry = entries.get(str(row["match_id"])) or {}
            home_lineup = (entry.get("lineup") or {}).get("home")
            away_lineup = (entry.get("lineup") or {}).get("away")
            home_values, home_meta = lineup_side_features(home_lineup, str(row["home_team"]), states)
            away_values, away_meta = lineup_side_features(away_lineup, str(row["away_team"]), states)
            home_available, away_available = home_meta["available"], away_meta["available"]
            vector = [
                float(home_available),
                float(away_available),
                float(home_available and away_available),
                *home_values[1:],
                *away_values[1:],
                (home_values[1] - away_values[1]) if home_available and away_available else 0.0,
                (home_values[4] - away_values[4]) if home_available and away_available else 0.0,
            ]
            row["market_vector"].extend(vector)
            row["lineup_feature_meta"] = {
                "decision_cutoff": str(row.get("decision_cutoff") or ""),
                "home": home_meta,
                "away": away_meta,
            }
            issue_cutoffs.setdefault(issue, set()).add(str(row.get("decision_cutoff") or ""))
            if home_meta["available"]:
                pending_updates.append((str(row["home_team"]), home_meta["player_ids"], home_meta["formation"]))
            if away_meta["available"]:
                pending_updates.append((str(row["away_team"]), away_meta["player_ids"], away_meta["formation"]))
        # Deliberately update only after every row in this issue has been predicted.
        for team, player_ids, formation in pending_updates:
            state = states.setdefault(team, {"starts": {}, "appearances": 0})
            starts = state.setdefault("starts", {})
            for player_id in player_ids:
                starts[player_id] = int(starts.get(player_id, 0)) + 1
            state["appearances"] = int(state.get("appearances", 0)) + 1
            state["last_ids"] = list(player_ids)
            state["formation"] = formation
    audit = {
        "rows": len(rows),
        "issues": len(by_issue),
        "issues_with_single_frozen_cutoff": sum(len(values) == 1 for values in issue_cutoffs.values()),
        "home_lineup_available": sum(row["lineup_feature_meta"]["home"]["available"] for row in rows),
        "away_lineup_available": sum(row["lineup_feature_meta"]["away"]["available"] for row in rows),
        "both_lineups_available": sum(
            row["lineup_feature_meta"]["home"]["available"] and row["lineup_feature_meta"]["away"]["available"]
            for row in rows
        ),
    }
    return rows, audit


def load_rows_lineup() -> list[dict[str, Any]]:
    rows = elo_market.load_rows_elo_market()
    artifact = json.loads(LINEUP_PATH.read_text(encoding="utf-8"))
    rows, _ = build_lineup_feature_rows(rows, artifact)
    return rows


def feature_audit(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    issue_cutoffs: dict[str, set[str]] = {}
    violations: list[str] = []
    for row in rows:
        meta = row["lineup_feature_meta"]
        issue_cutoffs.setdefault(str(row["issue"]), set()).add(str(meta["decision_cutoff"]))
        entry_cutoff = str(meta["decision_cutoff"] or "")
        if not entry_cutoff:
            violations.append(str(row["match_id"]))
    return {
        "rows": len(rows),
        "home_lineup_available": sum(row["lineup_feature_meta"]["home"]["available"] for row in rows),
        "away_lineup_available": sum(row["lineup_feature_meta"]["away"]["available"] for row in rows),
        "both_lineups_available": sum(
            row["lineup_feature_meta"]["home"]["available"] and row["lineup_feature_meta"]["away"]["available"]
            for row in rows
        ),
        "issues_with_single_frozen_cutoff": sum(len(values) == 1 for values in issue_cutoffs.values()),
        "issue_count": len(issue_cutoffs),
        "cutoff_violations": sorted(set(violations)),
    }


def fit_binary_scoped(train: list[Mapping[str, Any]], kind: str) -> Any | None:
    return BASE_FIT_BINARY(train, kind) if kind in FITTED_BINARY_MODELS else None


def fit_margin_scoped(
    train: list[Mapping[str, Any]], kind: str
) -> tuple[Any, float] | None:
    return None


if __name__ == "__main__":
    search.TRAJECTORY_PATHS = multimarket.ASIAN_TRAJECTORY_PATHS
    search.EUROPEAN_TRAJECTORY_PATH = multimarket.EUROPEAN_TRAJECTORY_PATHS["3"]
    search.REPORT_PATH = REPORT_PATH
    search.DECISION_PATH = DECISION_PATH
    search.load_rows = load_rows_lineup
    search.fit_binary = fit_binary_scoped
    search.fit_margin = fit_margin_scoped
    exit_code = search.main()

    rows = load_rows_lineup()
    audit = feature_audit(rows)
    artifact_hash = hashlib.sha256(LINEUP_PATH.read_bytes()).hexdigest()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["method"] += (
        " Confirmed starting-player identity, position, formation, prior lineup continuity, "
        "newcomer share, and prior start experience are added from ESPN summaries; all lineup "
        "state updates occur only after the complete issue is predicted."
    )
    report["espn_lineup_extension"] = {
        "artifact": str(LINEUP_PATH),
        "artifact_sha256": artifact_hash,
        "all_base_model_families_fitted": False,
        "fitted_binary_models": sorted(FITTED_BINARY_MODELS),
        "fitted_margin_models": [],
        "unfitted_model_names_fall_back_to_market_probability": True,
        "post_match_fields_retained": [],
        "feature_audit": audit,
    }
    report["leakage_guards"].extend(
        [
            "Only ESPN starter identity, position, formation, and target kickoff metadata are retained; roster stats, scores, winners, substitutions, odds, and commentary are discarded.",
            "Current-issue lineups are added to features before prediction but lineup state is updated only after every row in the issue has been predicted.",
            "Prior lineup continuity and player start experience are computed solely from earlier issues; no target result is used in lineup feature construction.",
        ]
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    decisions["espn_lineup_artifact_sha256"] = artifact_hash
    decisions["espn_lineup_feature_audit"] = audit
    DECISION_PATH.write_text(json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(exit_code)
