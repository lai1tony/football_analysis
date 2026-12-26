from __future__ import annotations

"""Auditable per-match quote strategy over the strict one-minute artifact."""

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from asian_handicap_math import settlement_state


ROOT = Path(__file__).resolve().parent
MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
DECISIONS_PATH = ROOT / "strict_independent_quote_consensus_decisions_latest.json"
REPORT_PATH = ROOT / "strict_independent_quote_consensus_probe_latest.json"
BOOKMAKER_PRIORITY = ("2", "3", "9", "6", "280", "5", "4", "14")
MIN_AGREEMENT = 0.70


def finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def issue_key(value: Any) -> tuple[int, str]:
    text = str(value or "").strip()
    try:
        return (0, f"{int(text):012d}")
    except ValueError:
        return (1, text)


def strict_quotes(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    quotes: list[dict[str, Any]] = []
    for company in row.get("companies", []):
        if not isinstance(company, Mapping) or not company.get("strict_pre_cutoff"):
            continue
        quote = company.get("latest_pre_cutoff")
        if not isinstance(quote, Mapping):
            continue
        home_odds = finite(quote.get("home_odds"))
        away_odds = finite(quote.get("away_odds"))
        quotes.append(
            {
                "bookmaker_id": str(company.get("bookmaker_id") or ""),
                "line": finite(quote.get("line_value")),
                "home_odds": home_odds,
                "away_odds": away_odds,
                "lower_water_side": "home" if home_odds <= away_odds else "away",
                "changed_at": str(quote.get("changed_at") or ""),
            }
        )
    return quotes


def select_quote(quotes: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    for bookmaker_id in BOOKMAKER_PRIORITY:
        selected = next(
            (quote for quote in quotes if quote.get("bookmaker_id") == bookmaker_id),
            None,
        )
        if selected is not None:
            return selected
    return quotes[0] if quotes else None


def build_decisions() -> dict[str, Any]:
    artifact = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    decisions: list[dict[str, Any]] = []
    for row in artifact.get("matches", []):
        quotes = strict_quotes(row)
        home_votes = sum(quote["lower_water_side"] == "home" for quote in quotes)
        away_votes = len(quotes) - home_votes
        agreement = max(home_votes, away_votes) / len(quotes) if quotes else 0.0
        selected = select_quote(quotes)
        action = bool(selected is not None and agreement >= MIN_AGREEMENT)
        decisions.append(
            {
                "match_id": str(row.get("match_id") or ""),
                "issue": str(row.get("issue") or ""),
                "match_no": str(row.get("match_no") or ""),
                "decision_cutoff": str(row.get("decision_cutoff") or ""),
                "strict_quote_count": len(quotes),
                "home_lower_water_votes": home_votes,
                "away_lower_water_votes": away_votes,
                "agreement": agreement,
                "action": action,
                "side": str(selected.get("lower_water_side") or "") if action else "",
                "bookmaker_id": str(selected.get("bookmaker_id") or "") if action else "",
                "handicap_line": finite(selected.get("line")) if action else None,
                "home_odds": finite(selected.get("home_odds")) if action else None,
                "away_odds": finite(selected.get("away_odds")) if action else None,
                "quote_changed_at": str(selected.get("changed_at") or "") if action else "",
            }
        )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": "priority_quote_lower_water_with_cross_book_agreement",
        "bookmaker_priority": list(BOOKMAKER_PRIORITY),
        "minimum_agreement": MIN_AGREEMENT,
        "contains_settlement_labels": False,
        "market_artifact_sha256": hashlib.sha256(MARKET_PATH.read_bytes()).hexdigest(),
        "decision_count": len(decisions),
        "decisions": decisions,
    }
    DECISIONS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    sample_count = len(rows)
    action_count = sum(bool(row.get("action")) for row in rows)
    hit_count = sum(bool(row.get("hit")) for row in rows)
    push_count = sum(bool(row.get("action")) and row.get("settlement_state") == "push" for row in rows)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "coverage_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "push_count": push_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
        "hits_required_for_70_pct": math.ceil(action_count * 0.70),
        "additional_hits_needed": max(math.ceil(action_count * 0.70) - hit_count, 0),
    }


def evaluate(decision_payload: Mapping[str, Any]) -> dict[str, Any]:
    decisions = [dict(row) for row in decision_payload.get("decisions", [])]
    conn = sqlite3.connect(ROOT / "football_data.db")
    conn.row_factory = sqlite3.Row
    try:
        settled = {
            str(row["match_id"]): str(row["actual_score"] or "")
            for row in conn.execute(
                "SELECT match_id, actual_score FROM matches "
                "WHERE result_status='settled' AND actual_score<>''"
            )
        }
    finally:
        conn.close()
    for decision in decisions:
        decision["hit"] = False
        decision["settlement_state"] = ""
        if not decision.get("action"):
            continue
        goals = [int(value) for value in re.findall(r"\d+", settled.get(decision["match_id"], ""))[:2]]
        if len(goals) != 2:
            continue
        state = settlement_state(
            goals[0], goals[1], decision.get("handicap_line"), str(decision.get("side") or "")
        )
        decision["settlement_state"] = state
        decision["hit"] = state in {"full_win", "half_win"}

    issues = sorted({row["issue"] for row in decisions}, key=issue_key)
    first46 = set(issues[:46])
    last46 = set(issues[46:])
    last20 = set(issues[-20:])
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": decision_payload.get("strategy"),
        "decision_artifact": str(DECISIONS_PATH),
        "all_history": metrics(decisions),
        "first_46_issues": metrics([row for row in decisions if row["issue"] in first46]),
        "last_46_issues": metrics([row for row in decisions if row["issue"] in last46]),
        "last_20_issues": metrics([row for row in decisions if row["issue"] in last20]),
        "qualified_double70": False,
        "leakage_guards": [
            "The decision artifact is written before the database is opened for settlement.",
            "The decision artifact contains no score, result, hit, ROI, or settlement field.",
            "Every action is a fixed function of that match's strict one-minute quotes only.",
            "No current-issue ranking, quota, warmup, freeze block, Exact Block Walk, or prior result is used.",
        ],
    }
    all_metrics = report["all_history"]
    report["qualified_double70"] = bool(
        all_metrics["coverage_pct"] >= 70.0 and all_metrics["hit_rate_pct"] >= 70.0
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    decisions = build_decisions()
    report = evaluate(decisions)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
