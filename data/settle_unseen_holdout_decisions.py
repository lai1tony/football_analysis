from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from asian_handicap_math import settle_bet


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "football_data.db"
DEFAULT_PRODUCTION = ROOT / "historical_unseen_holdout_26094_26096_decisions.json"
DEFAULT_CHALLENGER = ROOT / "historical_unseen_holdout_26094_26096_coverage_challenger.json"
DEFAULT_OUTPUT = ROOT / "historical_unseen_holdout_26094_26096_settlement_v2.json"
HIT_STATES = {"full_win", "half_win"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_score(value: Any) -> tuple[int, int] | None:
    numbers = re.findall(r"\d+", str(value or ""))[:2]
    return (int(numbers[0]), int(numbers[1])) if len(numbers) == 2 else None


def load_scores(db_path: Path, match_ids: list[str]) -> dict[str, str]:
    if not match_ids:
        return {}
    connection = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" for _ in match_ids)
        rows = connection.execute(
            f"SELECT match_id, actual_score FROM matches WHERE match_id IN ({placeholders})",
            match_ids,
        ).fetchall()
    finally:
        connection.close()
    return {str(match_id): str(score or "") for match_id, score in rows}


def settle_decisions(
    decisions: list[Mapping[str, Any]],
    scores: Mapping[str, str],
) -> dict[str, Any]:
    settled_rows: list[dict[str, Any]] = []
    states: Counter[str] = Counter()
    actions = 0
    settled_actions = 0
    hits = 0
    profit = 0.0
    for decision in decisions:
        side = str(decision.get("side", "") or "")
        action = side in {"home", "away"}
        actions += int(action)
        score_text = str(scores.get(str(decision.get("match_id", "")), "") or "")
        score = _parse_score(score_text)
        state = ""
        payoff = 0.0
        if action and score is not None:
            odds = (
                decision.get("target_home_odds")
                if side == "home"
                else decision.get("target_away_odds")
            )
            state, payoff = settle_bet(
                score[0],
                score[1],
                decision.get("target_handicap_line"),
                side,
                odds,
            )
            settled_actions += 1
            hits += int(state in HIT_STATES)
            profit += payoff
            states[state] += 1
        settled_rows.append(
            {
                "issue": str(decision.get("issue", "") or ""),
                "match_id": str(decision.get("match_id", "") or ""),
                "side": side,
                "target_handicap_line": float(
                    decision.get("target_handicap_line", 0.0) or 0.0
                ),
                "actual_score": (
                    f"{score[0]}-{score[1]}" if score is not None else ""
                ),
                "settlement_state": state,
                "hit": int(state in HIT_STATES) if state else None,
                "payoff": payoff if state else None,
            }
        )
    universe = len(decisions)
    pending_actions = actions - settled_actions
    coverage = actions / universe if universe else 0.0
    hit_rate = hits / settled_actions if settled_actions else 0.0
    max_possible_hits = hits + pending_actions
    max_possible_hit_rate = max_possible_hits / actions if actions else 0.0
    complete = pending_actions == 0
    gates = {
        "coverage": coverage >= 0.65,
        "hit_rate": hit_rate >= 0.70,
        "all_actions_settled": complete,
    }
    return {
        "universe_count": universe,
        "action_count": actions,
        "coverage": coverage,
        "settled_action_count": settled_actions,
        "pending_action_count": pending_actions,
        "hits": hits,
        "hit_rate": hit_rate,
        "max_possible_hits": max_possible_hits,
        "max_possible_hit_rate": max_possible_hit_rate,
        "can_still_reach_70pct_hit_rate": max_possible_hit_rate >= 0.70,
        "state_counts": dict(sorted(states.items())),
        "profit_units": profit,
        "roi": profit / settled_actions if settled_actions else 0.0,
        "gates": gates,
        "passes_65_70_goal": bool(all(gates.values())),
        "rows": settled_rows,
    }


def build_settlement_report(
    production: Mapping[str, Any],
    challenger: Mapping[str, Any],
    scores: Mapping[str, str],
    *,
    production_sha256: str,
    challenger_sha256: str,
) -> dict[str, Any]:
    if production.get("contains_settlement_labels") is not False:
        raise ValueError("production decisions were not frozen label-free")
    if challenger.get("contains_settlement_labels") is not False:
        raise ValueError("challenger decisions were not frozen label-free")
    production_result = settle_decisions(list(production.get("decisions", [])), scores)
    challenger_result = settle_decisions(list(challenger.get("decisions", [])), scores)
    match_ids = {
        str(row.get("match_id", ""))
        for row in production.get("decisions", [])
        if row.get("match_id")
    }
    settled_universe = sum(_parse_score(scores.get(match_id)) is not None for match_id in match_ids)
    return {
        "classification": "strict_unseen_chronological_holdout_settlement",
        "generated_at": datetime.now().astimezone().isoformat(),
        "production_decisions_sha256": production_sha256,
        "challenger_decisions_sha256": challenger_sha256,
        "contains_settlement_labels": True,
        "universe_count": len(match_ids),
        "settled_universe_count": settled_universe,
        "pending_universe_count": len(match_ids) - settled_universe,
        "strict_hit_states": sorted(HIT_STATES),
        "push_is_hit": False,
        "production": production_result,
        "coverage_challenger": challenger_result,
        "goal_status": (
            "passed"
            if challenger_result["passes_65_70_goal"]
            else "failed_upper_bound"
            if not challenger_result["can_still_reach_70pct_hit_rate"]
            else "incomplete"
            if challenger_result["pending_action_count"]
            else "failed"
        ),
        "production_strategy_changed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Settle already-frozen unseen holdout decisions from the read-only project database."
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--production", type=Path, default=DEFAULT_PRODUCTION)
    parser.add_argument("--challenger", type=Path, default=DEFAULT_CHALLENGER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("settlement report already exists; refusing to overwrite")
    production = json.loads(args.production.read_text(encoding="utf-8"))
    challenger = json.loads(args.challenger.read_text(encoding="utf-8"))
    match_ids = sorted(
        {
            str(row.get("match_id", ""))
            for row in production.get("decisions", [])
            if row.get("match_id")
        }
    )
    scores = load_scores(args.database, match_ids)
    report = build_settlement_report(
        production,
        challenger,
        scores,
        production_sha256=sha256_file(args.production),
        challenger_sha256=sha256_file(args.challenger),
    )
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "universe_count": report["universe_count"],
                "settled_universe_count": report["settled_universe_count"],
                "production": {
                    key: report["production"][key]
                    for key in ("action_count", "coverage", "settled_action_count", "hits", "hit_rate", "max_possible_hit_rate", "roi", "passes_65_70_goal")
                },
                "coverage_challenger": {
                    key: report["coverage_challenger"][key]
                    for key in ("action_count", "coverage", "settled_action_count", "hits", "hit_rate", "max_possible_hit_rate", "roi", "passes_65_70_goal")
                },
                "goal_status": report["goal_status"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(str(args.output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
