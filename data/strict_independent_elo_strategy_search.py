"""Strict issue-forward handicap search with pre-cutoff Elo ratings."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import strict_independent_65pct_strategy_search as search
import strict_independent_complete_league_strategy_search as complete
import strict_independent_multimarket_strategy_search as multimarket


ROOT = Path(__file__).resolve().parent
ELO_PATH = ROOT / "historical_elo_ratings_v1.json"
REPORT_PATH = ROOT / "strict_independent_elo_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_elo_decisions_latest.json"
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


def build_elo_vector(entry: Mapping[str, Any]) -> list[float]:
    home, away = entry.get("home") or {}, entry.get("away") or {}
    home_available = home.get("rating") is not None
    away_available = away.get("rating") is not None
    home_rating = finite(home.get("rating"))
    away_rating = finite(away.get("rating"))
    home_rank = finite(home.get("rank"))
    away_rank = finite(away.get("rank"))
    home_level = finite(home.get("level"))
    away_level = finite(away.get("level"))
    both = home_available and away_available
    difference = home_rating - away_rating if both else 0.0
    implied_home = 1.0 / (1.0 + 10.0 ** (-(difference + 100.0) / 400.0)) if both else 0.5
    source_kind = str(home.get("source_kind") or "") if both else ""
    return [
        float(home_available),
        float(away_available),
        float(both),
        (home_rating - 1500.0) / 400.0 if home_available else 0.0,
        (away_rating - 1500.0) / 400.0 if away_available else 0.0,
        difference / 400.0,
        abs(difference) / 400.0,
        math.log1p(home_rank) / 6.0 if home_available else 0.0,
        math.log1p(away_rank) / 6.0 if away_available else 0.0,
        (away_rank - home_rank) / 100.0 if both else 0.0,
        home_level / 5.0,
        away_level / 5.0,
        (home_level - away_level) / 5.0,
        implied_home,
        float(source_kind == "clubelo"),
        float(source_kind == "national_elo"),
        float(bool(home.get("country")) and home.get("country") == away.get("country")),
    ]


def load_rows_elo() -> list[dict[str, Any]]:
    rows = complete.load_rows_complete_league()
    artifact = json.loads(ELO_PATH.read_text(encoding="utf-8"))
    entries = {str(entry["match_id"]): entry for entry in artifact.get("entries") or []}
    for row in rows:
        entry = entries.get(str(row["match_id"])) or {}
        row["market_vector"].extend(build_elo_vector(entry))
        row["elo_feature_meta"] = {
            "decision_cutoff": str(entry.get("decision_cutoff") or ""),
            "rating_date": str(entry.get("rating_date") or ""),
            "home_available": (entry.get("home") or {}).get("rating") is not None,
            "away_available": (entry.get("away") or {}).get("rating") is not None,
            "home_source_kind": str((entry.get("home") or {}).get("source_kind") or ""),
            "away_source_kind": str((entry.get("away") or {}).get("source_kind") or ""),
            "home_source_available_from": (entry.get("home") or {}).get("source_available_from"),
            "away_source_available_from": (entry.get("away") or {}).get("source_available_from"),
            "home_source_available_to": (entry.get("home") or {}).get("source_available_to"),
            "away_source_available_to": (entry.get("away") or {}).get("source_available_to"),
        }
    return rows


def feature_audit(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    issue_cutoffs: dict[str, set[str]] = {}
    violations: list[str] = []
    for row in rows:
        meta = row["elo_feature_meta"]
        issue_cutoffs.setdefault(str(row["issue"]), set()).add(str(meta["decision_cutoff"]))
        for side in ("home", "away"):
            available_from = str(meta.get(f"{side}_source_available_from") or "")
            available_to = str(meta.get(f"{side}_source_available_to") or "")
            source_kind = str(meta.get(f"{side}_source_kind") or "")
            rating_date = str(meta["rating_date"])
            national_violation = source_kind == "national_elo" and available_from and available_from >= rating_date
            club_violation = source_kind == "clubelo" and available_from and not (
                available_from <= rating_date <= available_to
            )
            if national_violation or club_violation:
                violations.append(str(row["match_id"]))
                break
    return {
        "rows": len(rows),
        "home_rating_available": sum(row["elo_feature_meta"]["home_available"] for row in rows),
        "away_rating_available": sum(row["elo_feature_meta"]["away_available"] for row in rows),
        "both_ratings_available": sum(
            row["elo_feature_meta"]["home_available"] and row["elo_feature_meta"]["away_available"]
            for row in rows
        ),
        "clubelo_pair_available": sum(
            row["elo_feature_meta"]["home_available"]
            and row["elo_feature_meta"]["away_available"]
            and row["elo_feature_meta"]["home_source_kind"] == "clubelo"
            and row["elo_feature_meta"]["away_source_kind"] == "clubelo"
            for row in rows
        ),
        "national_pair_available": sum(
            row["elo_feature_meta"]["home_available"]
            and row["elo_feature_meta"]["away_available"]
            and row["elo_feature_meta"]["home_source_kind"] == "national_elo"
            and row["elo_feature_meta"]["away_source_kind"] == "national_elo"
            for row in rows
        ),
        "issues_with_single_frozen_cutoff": sum(len(values) == 1 for values in issue_cutoffs.values()),
        "issue_count": len(issue_cutoffs),
        "source_date_violations": sorted(set(violations)),
    }


def fit_binary_scoped(train: list[Mapping[str, Any]], kind: str) -> Any | None:
    return BASE_FIT_BINARY(train, kind) if kind in FITTED_BINARY_MODELS else None


def fit_margin_scoped(train: list[Mapping[str, Any]], kind: str) -> tuple[Any, float] | None:
    return BASE_FIT_MARGIN(train, kind) if kind in FITTED_MARGIN_MODELS else None


if __name__ == "__main__":
    search.TRAJECTORY_PATHS = multimarket.ASIAN_TRAJECTORY_PATHS
    search.EUROPEAN_TRAJECTORY_PATH = multimarket.EUROPEAN_TRAJECTORY_PATHS["3"]
    search.REPORT_PATH = REPORT_PATH
    search.DECISION_PATH = DECISION_PATH
    search.load_rows = load_rows_elo
    search.fit_binary = fit_binary_scoped
    search.fit_margin = fit_margin_scoped
    exit_code = search.main()

    rows = load_rows_elo()
    audit = feature_audit(rows)
    artifact_hash = hashlib.sha256(ELO_PATH.read_bytes()).hexdigest()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["method"] += (
        " ClubElo daily club ratings and eloratings.net national-team ratings are added from a "
        "conservative UTC prior-day snapshot, independently for every match."
    )
    report["elo_extension"] = {
        "artifact": str(ELO_PATH),
        "artifact_sha256": artifact_hash,
        "fitted_binary_models": sorted(FITTED_BINARY_MODELS),
        "fitted_margin_models": sorted(FITTED_MARGIN_MODELS),
        "unfitted_model_names_fall_back_to_market_probability": True,
        "feature_audit": audit,
    }
    report["leakage_guards"].extend(
        [
            "Every issue uses its earliest decision cutoff converted to UTC and then steps back one full calendar day for Elo lookup.",
            "ClubElo mapping reads only reviewed team identities; national mapping reads only the competition class and reviewed country code.",
            "National ratings use only source matches strictly before the conservative rating date; target scores and settlements are absent from the Elo artifact.",
        ]
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    decisions["elo_artifact_sha256"] = artifact_hash
    decisions["elo_feature_audit"] = audit
    DECISION_PATH.write_text(json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(exit_code)
