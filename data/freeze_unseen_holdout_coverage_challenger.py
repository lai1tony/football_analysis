from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from freeze_historical_unseen_market_holdout import forbidden_row_paths
from freeze_unseen_holdout_decisions import latest_asian_quotes


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "historical_unseen_holdout_coverage_challenger_manifest.json"
DEFAULT_MARKET = ROOT / "historical_unseen_holdout_26094_26096_market.json"
DEFAULT_OUTPUT = ROOT / "historical_unseen_holdout_26094_26096_coverage_challenger.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decimal_odds(value: Any) -> float:
    odds = float(value or 0.0)
    return odds + 1.0 if 0.0 < odds < 1.5 else odds


def _selected_probability(quote: Mapping[str, Any], side: str) -> float:
    home = _decimal_odds(quote.get("handicap_home_odds"))
    away = _decimal_odds(quote.get("handicap_away_odds"))
    if home <= 1.0 or away <= 1.0:
        return 0.5
    home_weight = 1.0 / home
    away_weight = 1.0 / away
    home_probability = home_weight / (home_weight + away_weight)
    return home_probability if side == "home" else 1.0 - home_probability


def select_side(quotes: list[Mapping[str, Any]], threshold: float) -> dict[str, Any]:
    valid = [
        dict(quote)
        for quote in quotes
        if float(quote.get("handicap_home_odds", 0.0) or 0.0) > 0.0
        and float(quote.get("handicap_away_odds", 0.0) or 0.0) > 0.0
    ]
    lower_sides = [
        "home"
        if float(quote["handicap_home_odds"]) <= float(quote["handicap_away_odds"])
        else "away"
        for quote in valid
    ]
    home_votes = sum(side == "home" for side in lower_sides)
    agreement = max(home_votes, len(valid) - home_votes) / len(valid) if valid else 0.0
    target = next((quote for quote in valid if quote.get("bookmaker_id") == "2"), None)
    action = len(valid) >= 6 and target is not None and agreement >= float(threshold)
    side = ""
    if action:
        side = (
            "home"
            if float(target["handicap_home_odds"]) <= float(target["handicap_away_odds"])
            else "away"
        )
    return {
        "side": side,
        "quote_count": len(valid),
        "agreement": agreement,
        "target_quote": dict(target or {}),
        "selected_probability": _selected_probability(target or {}, side) if side else 0.0,
    }


def decision_for_match(row: Mapping[str, Any], threshold: float) -> dict[str, Any]:
    selected = select_side(latest_asian_quotes(row), threshold)
    target = selected["target_quote"]
    return {
        "issue": str(row.get("issue", "") or ""),
        "match_id": str(row.get("match_id", "") or ""),
        "match_no": str(row.get("match_no", "") or ""),
        "league": str(row.get("league", "") or ""),
        "home_team": str(row.get("home_team", "") or ""),
        "away_team": str(row.get("away_team", "") or ""),
        "authoritative_kickoff": str(row.get("authoritative_kickoff", "") or ""),
        "decision_cutoff": str(row.get("decision_cutoff", "") or ""),
        "agreement_threshold": float(threshold),
        "side": selected["side"],
        "quote_count": selected["quote_count"],
        "agreement": selected["agreement"],
        "selected_probability": selected["selected_probability"],
        "target_bookmaker_id": "2",
        "target_quote_captured_at": str(target.get("captured_at", "") or ""),
        "target_handicap_line": float(target.get("handicap_line", 0.0) or 0.0),
        "target_home_odds": float(target.get("handicap_home_odds", 0.0) or 0.0),
        "target_away_odds": float(target.get("handicap_away_odds", 0.0) or 0.0),
    }


def build_challenger(
    manifest: Mapping[str, Any],
    market: Mapping[str, Any],
) -> dict[str, Any]:
    rows = list(market.get("rows", []))
    thresholds = sorted(
        (float(value) for value in manifest.get("candidate_agreement_thresholds", [])),
        reverse=True,
    )
    coverage_table = []
    decisions_by_threshold: dict[float, list[dict[str, Any]]] = {}
    for threshold in thresholds:
        decisions = [decision_for_match(row, threshold) for row in rows]
        decisions_by_threshold[threshold] = decisions
        actions = sum(bool(row["side"]) for row in decisions)
        coverage_table.append(
            {
                "agreement_threshold": threshold,
                "actions": actions,
                "coverage": actions / len(decisions) if decisions else 0.0,
            }
        )
    eligible = [
        row
        for row in coverage_table
        if row["coverage"] >= float(manifest.get("target_coverage", 0.65))
    ]
    if not eligible:
        raise ValueError("no predeclared threshold reaches target coverage")
    selected = max(eligible, key=lambda row: row["agreement_threshold"])
    decisions = decisions_by_threshold[selected["agreement_threshold"]]
    forbidden = forbidden_row_paths(decisions, path="decisions")
    if forbidden:
        raise ValueError(f"forbidden settlement fields: {forbidden[:5]}")
    return {
        "classification": "label_free_coverage_selected_holdout_challenger",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "selection_manifest_sha256": sha256_file(DEFAULT_MANIFEST),
        "market_artifact_sha256": sha256_file(DEFAULT_MARKET),
        "selection_rule": str(manifest.get("selection_rule", "")),
        "contains_settlement_labels": False,
        "coverage_table": coverage_table,
        "selected_agreement_threshold": selected["agreement_threshold"],
        "decision_count": len(decisions),
        "action_count": selected["actions"],
        "action_share": selected["coverage"],
        "forbidden_decision_fields": forbidden,
        "decisions": decisions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze the highest label-free agreement threshold reaching 65% coverage."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--market", type=Path, default=DEFAULT_MARKET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("coverage challenger already exists; refusing to overwrite")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    market = json.loads(args.market.read_text(encoding="utf-8"))
    if sha256_file(args.market) != str(manifest.get("market_artifact_sha256", "")):
        raise ValueError("market artifact hash does not match frozen challenger manifest")
    artifact = build_challenger(manifest, market)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "coverage_table": artifact["coverage_table"],
                "selected_agreement_threshold": artifact["selected_agreement_threshold"],
                "action_count": artifact["action_count"],
                "action_share": artifact["action_share"],
                "contains_settlement_labels": artifact["contains_settlement_labels"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(str(args.output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
