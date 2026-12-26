"""Strict issue-forward handicap search over market and pre-cutoff Elo only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import strict_independent_65pct_strategy_search as search
import strict_independent_elo_strategy_search as elo
import strict_independent_multimarket_strategy_search as multimarket


ROOT = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "strict_independent_elo_market_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_elo_market_decisions_latest.json"


def load_rows_elo_market() -> list[dict[str, Any]]:
    rows = multimarket.load_rows_multimarket()
    artifact = json.loads(elo.ELO_PATH.read_text(encoding="utf-8"))
    entries = {str(entry["match_id"]): entry for entry in artifact.get("entries") or []}
    for row in rows:
        entry = entries.get(str(row["match_id"])) or {}
        row["market_vector"].extend(elo.build_elo_vector(entry))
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


if __name__ == "__main__":
    search.TRAJECTORY_PATHS = multimarket.ASIAN_TRAJECTORY_PATHS
    search.EUROPEAN_TRAJECTORY_PATH = multimarket.EUROPEAN_TRAJECTORY_PATHS["3"]
    search.REPORT_PATH = REPORT_PATH
    search.DECISION_PATH = DECISION_PATH
    search.load_rows = load_rows_elo_market
    exit_code = search.main()

    rows = load_rows_elo_market()
    audit = elo.feature_audit(rows)
    artifact_hash = hashlib.sha256(elo.ELO_PATH.read_bytes()).hexdigest()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["method"] += (
        " Low-dimensional ClubElo and national-team Elo features are appended directly to the "
        "multi-market vector; no Football-Data or Understat history features are loaded, and all "
        "base tree and linear models retain their original prior-issue-only fitting rules."
    )
    report["elo_market_extension"] = {
        "artifact": str(elo.ELO_PATH),
        "artifact_sha256": artifact_hash,
        "complete_league_features_loaded": False,
        "all_base_model_families_fitted": True,
        "feature_audit": audit,
    }
    report["leakage_guards"].extend(
        [
            "Every issue uses its earliest decision cutoff converted to UTC and then steps back one full calendar day for Elo lookup.",
            "National ratings use only source matches strictly before the rating date; ClubElo rows must contain the rating date inside their published validity interval.",
            "The Elo artifact contains no target score, settlement, hit, ROI, WDL, score-model, final recommendation, or match-id direction fields.",
        ]
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    decisions["elo_artifact_sha256"] = artifact_hash
    decisions["elo_feature_audit"] = audit
    DECISION_PATH.write_text(json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(exit_code)
