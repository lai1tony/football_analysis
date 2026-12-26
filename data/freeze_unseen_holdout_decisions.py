from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from freeze_historical_unseen_market_holdout import forbidden_row_paths
from handicap_transparent_market_strategy import (
    STRATEGY_KEY,
    STRATEGY_NAME,
    select_transparent_market_side,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_MARKET = ROOT / "historical_unseen_holdout_26094_26096_market.json"
DEFAULT_OUTPUT = ROOT / "historical_unseen_holdout_26094_26096_decisions.json"
TARGET_BOOKMAKER_ID = "2"
BOOKMAKER_NAMES = {TARGET_BOOKMAKER_ID: "立博"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_asian_quotes(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    quotes: list[dict[str, Any]] = []
    for bookmaker_id, company in sorted(row.get("asian", {}).items()):
        history = company.get("history", []) if isinstance(company, Mapping) else []
        if not history:
            continue
        latest = history[-1]
        quotes.append(
            {
                "bookmaker": BOOKMAKER_NAMES.get(str(bookmaker_id), f"bid{bookmaker_id}"),
                "bookmaker_id": str(bookmaker_id),
                "captured_at": str(latest.get("changed_at", "") or ""),
                "handicap_line": float(latest.get("line_value", 0.0) or 0.0),
                "handicap_home_odds": float(latest.get("home_odds", 0.0) or 0.0),
                "handicap_away_odds": float(latest.get("away_odds", 0.0) or 0.0),
            }
        )
    return quotes


def decision_for_match(row: Mapping[str, Any]) -> dict[str, Any]:
    quotes = latest_asian_quotes(row)
    selected = select_transparent_market_side(quotes)
    target = selected.get("target_quote", {})
    return {
        "issue": str(row.get("issue", "") or ""),
        "match_id": str(row.get("match_id", "") or ""),
        "match_no": str(row.get("match_no", "") or ""),
        "league": str(row.get("league", "") or ""),
        "home_team": str(row.get("home_team", "") or ""),
        "away_team": str(row.get("away_team", "") or ""),
        "authoritative_kickoff": str(row.get("authoritative_kickoff", "") or ""),
        "decision_cutoff": str(row.get("decision_cutoff", "") or ""),
        "strategy_key": STRATEGY_KEY,
        "strategy_name": STRATEGY_NAME,
        "side": str(selected.get("side", "") or ""),
        "recommendation": str(selected.get("recommendation", "") or ""),
        "action_tier": str(selected.get("action_tier", "") or ""),
        "reason_code": str(selected.get("reason_code", "") or ""),
        "quote_count": int(selected.get("quote_count", 0) or 0),
        "agreement": float(selected.get("agreement", 0.0) or 0.0),
        "selected_probability": float(selected.get("selected_probability", 0.0) or 0.0),
        "target_bookmaker_id": TARGET_BOOKMAKER_ID,
        "target_quote_captured_at": str(target.get("captured_at", "") or ""),
        "target_handicap_line": float(target.get("handicap_line", 0.0) or 0.0),
        "target_home_odds": float(target.get("handicap_home_odds", 0.0) or 0.0),
        "target_away_odds": float(target.get("handicap_away_odds", 0.0) or 0.0),
    }


def build_decision_artifact(
    market: Mapping[str, Any],
    *,
    market_sha256: str,
) -> dict[str, Any]:
    if market.get("contains_settlement_labels") is not False:
        raise ValueError("market artifact must explicitly exclude settlement labels")
    rows = [decision_for_match(row) for row in market.get("rows", [])]
    forbidden = forbidden_row_paths(rows, path="decisions")
    duplicate_count = len(rows) - len({row["match_id"] for row in rows})
    if forbidden:
        raise ValueError(f"forbidden settlement fields: {forbidden[:5]}")
    if duplicate_count:
        raise ValueError(f"duplicate decision match ids: {duplicate_count}")
    actions = sum(bool(row["side"]) for row in rows)
    return {
        "classification": "strict_unseen_chronological_holdout_decisions",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "market_artifact_path": str(DEFAULT_MARKET),
        "market_artifact_sha256": market_sha256,
        "strategy_key": STRATEGY_KEY,
        "strategy_name": STRATEGY_NAME,
        "contains_settlement_labels": False,
        "decision_count": len(rows),
        "action_count": actions,
        "action_share": actions / len(rows) if rows else 0.0,
        "duplicate_match_ids": duplicate_count,
        "forbidden_decision_fields": forbidden,
        "decisions": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze label-free transparent-market decisions for the unseen holdout."
    )
    parser.add_argument("--market", type=Path, default=DEFAULT_MARKET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("decision artifact already exists; refusing to overwrite")
    market = json.loads(args.market.read_text(encoding="utf-8"))
    artifact = build_decision_artifact(market, market_sha256=sha256_file(args.market))
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "decision_count": artifact["decision_count"],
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
