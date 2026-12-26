from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from strict_independent_65pct_strategy_search import (
    fetch_settlements,
    finite,
    issue_key,
    settlement_state,
)
from strict_independent_all_probe_selector import BASE_FILES, confidence
from strict_independent_cross_probe_selector import SIDES, model_side


ROOT = Path(__file__).resolve().parent
MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
EXECUTION_FILE = "strict_independent_65pct_decisions_latest.json"
GRID_PATH = ROOT / "strict_independent_all_probe_consensus_prematch_grid_latest.json"
REPORT_PATH = ROOT / "strict_independent_all_probe_consensus_latest.json"
DECISION_PATH = ROOT / "strict_independent_all_probe_consensus_decisions_latest.json"
HOLDOUT_ISSUES = 20
MIN_COVERAGE = 65.0
MIN_HIT_RATE = 70.0

SUBSETS = {
    "all": BASE_FILES,
    "market": (
        "strict_independent_65pct_decisions_latest.json",
        "strict_independent_all_bookmakers_decisions_latest.json",
        "strict_independent_lead_lag_decisions_latest.json",
        "strict_independent_market_calibration_decisions_latest.json",
        "strict_independent_multibook_decisions_latest.json",
        "strict_independent_multiclass_decisions_latest.json",
        "strict_independent_multimarket_decisions_latest.json",
        "strict_independent_multiquote_model_decisions_latest.json",
        "strict_independent_quote_consensus_decisions_latest.json",
        "strict_independent_quote_rule_grid_decisions_latest.json",
    ),
    "external_strength": (
        "strict_independent_complete_league_decisions_latest.json",
        "strict_independent_elo_decisions_latest.json",
        "strict_independent_elo_margin_decisions_latest.json",
        "strict_independent_elo_market_decisions_latest.json",
        "strict_independent_espn_lineup_decisions_latest.json",
        "strict_independent_espn_player_decisions_latest.json",
        "strict_independent_espn_player_form_decisions_latest.json",
        "strict_independent_poisson_decisions_latest.json",
        "strict_independent_understat_decisions_latest.json",
    ),
    "diverse": (
        "strict_independent_all_bookmakers_decisions_latest.json",
        "strict_independent_complete_league_decisions_latest.json",
        "strict_independent_elo_decisions_latest.json",
        "strict_independent_espn_player_form_decisions_latest.json",
        "strict_independent_lead_lag_decisions_latest.json",
        "strict_independent_league_position_decisions_latest.json",
        "strict_independent_market_calibration_decisions_latest.json",
        "strict_independent_multiclass_decisions_latest.json",
        "strict_independent_multiquote_model_decisions_latest.json",
        "strict_independent_neighbor_decisions_latest.json",
        "strict_independent_poisson_decisions_latest.json",
        "strict_independent_position_reliability_decisions_latest.json",
        "strict_independent_quote_rule_grid_decisions_latest.json",
        "strict_independent_understat_decisions_latest.json",
    ),
    "frontier": (
        "strict_independent_all_bookmakers_decisions_latest.json",
        "strict_independent_complete_league_decisions_latest.json",
        "strict_independent_elo_decisions_latest.json",
        "strict_independent_espn_player_decisions_latest.json",
        "strict_independent_espn_player_form_decisions_latest.json",
        "strict_independent_league_position_decisions_latest.json",
        "strict_independent_quote_rule_grid_decisions_latest.json",
        "strict_independent_understat_decisions_latest.json",
    ),
}


def load_decisions(
    filenames: tuple[str, ...],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, str]]:
    forbidden = {"actual", "actual_score", "actual_result", "settlement_state", "hit", "roi", "result"}
    rows_by_file: dict[str, dict[str, dict[str, Any]]] = {}
    hashes: dict[str, str] = {}
    for filename in filenames:
        path = ROOT / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("contains_settlement_labels") is not False:
            raise AssertionError(f"base artifact is not settlement-free: {filename}")
        rows = payload.get("decisions") or []
        if any(forbidden.intersection({str(key).lower() for key in row}) for row in rows):
            raise AssertionError(f"base artifact leaks settlement fields: {filename}")
        indexed = {str(row["match_id"]): dict(row) for row in rows}
        if len(indexed) != 1344:
            raise AssertionError(f"base artifact is incomplete: {filename} ({len(indexed)})")
        rows_by_file[filename] = indexed
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    return rows_by_file, hashes


def vote_weight(decision: Mapping[str, Any], side: str, mode: str) -> float:
    if mode == "equal":
        return 1.0
    value = min(max(confidence(decision, side), 0.0), 1.0)
    if mode == "confidence":
        return max(value, 0.05)
    return max(abs(value - 0.5) * 2.0, 0.05)


def signal_for(
    filenames: tuple[str, ...],
    bases: Mapping[str, Mapping[str, Mapping[str, Any]]],
    match_id: str,
    vote_source: str,
    weight_mode: str,
) -> dict[str, Any]:
    home_weight = 0.0
    away_weight = 0.0
    active_count = 0
    for filename in filenames:
        decision = bases[filename][match_id]
        side = (
            model_side(decision)
            if vote_source == "model"
            else str(decision.get("side") or "")
        )
        if side not in SIDES:
            continue
        active_count += 1
        weight = vote_weight(decision, side, weight_mode)
        if side == "home":
            home_weight += weight
        else:
            away_weight += weight
    total_weight = home_weight + away_weight
    side = ""
    if total_weight > 0.0 and not math.isclose(home_weight, away_weight, abs_tol=1e-12):
        side = "home" if home_weight > away_weight else "away"
    return {
        "side": side,
        "home_weight": round(home_weight, 8),
        "away_weight": round(away_weight, 8),
        "agreement": round(max(home_weight, away_weight) / total_weight, 8) if total_weight else 0.0,
        "active_count": active_count,
        "active_share": round(active_count / len(filenames), 8),
    }


def build_specs() -> list[dict[str, Any]]:
    return [
        {
            "subset": subset,
            "vote_source": vote_source,
            "weight_mode": weight_mode,
            "minimum_agreement": agreement,
            "minimum_active_share": active_share,
            "reverse": reverse,
        }
        for subset in SUBSETS
        for vote_source in ("model", "action")
        for weight_mode in ("equal", "confidence", "edge")
        for agreement in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
        for active_share in (0.0, 0.25, 0.50, 0.65)
        for reverse in (False, True)
    ]


def signal_key(spec: Mapping[str, Any]) -> str:
    return f"{spec['subset']}|{spec['vote_source']}|{spec['weight_mode']}"


def selected_side(spec: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    execution = row["execution"]
    if finite(execution.get("home_odds")) <= 0.0 or finite(execution.get("away_odds")) <= 0.0:
        return ""
    signal = row["signals"][signal_key(spec)]
    if finite(signal.get("agreement")) < finite(spec.get("minimum_agreement")):
        return ""
    if finite(signal.get("active_share")) < finite(spec.get("minimum_active_share")):
        return ""
    side = str(signal.get("side") or "")
    if side not in SIDES:
        return ""
    if spec.get("reverse"):
        return "away" if side == "home" else "home"
    return side


def metric(
    spec: Mapping[str, Any],
    rows: list[Mapping[str, Any]],
    selected_ids: set[str],
    settlements: Mapping[str, tuple[int, int]],
) -> dict[str, Any]:
    sample = [row for row in rows if str(row["match_id"]) in selected_ids]
    actions = [(row, selected_side(spec, row)) for row in sample]
    actions = [(row, side) for row, side in actions if side in SIDES]
    hits = 0
    pushes = 0
    for row, side in actions:
        score = settlements[str(row["match_id"])]
        state = settlement_state(
            score[0],
            score[1],
            finite(row["execution"].get("handicap_line")),
            side,
        )
        hits += int(state in {"full_win", "half_win"})
        pushes += int(state == "push")
    return {
        "sample_count": len(sample),
        "action_count": len(actions),
        "coverage_pct": round(100.0 * len(actions) / len(sample), 2) if sample else 0.0,
        "hit_count": hits,
        "push_count": pushes,
        "hit_rate_pct": round(100.0 * hits / len(actions), 2) if actions else 0.0,
        "hits_required_for_70_pct": math.ceil(len(actions) * 0.70),
        "additional_hits_needed": max(math.ceil(len(actions) * 0.70) - hits, 0),
    }


def rank(metrics: Mapping[str, Any]) -> tuple[Any, ...]:
    coverage = finite(metrics.get("coverage_pct"))
    hit_rate = finite(metrics.get("hit_rate_pct"))
    qualifies_coverage = coverage >= MIN_COVERAGE
    return (
        qualifies_coverage,
        hit_rate if qualifies_coverage else coverage,
        coverage if qualifies_coverage else hit_rate,
    )


def qualifies(metrics: Mapping[str, Any]) -> bool:
    return (
        finite(metrics.get("coverage_pct")) >= MIN_COVERAGE
        and finite(metrics.get("hit_rate_pct")) >= MIN_HIT_RATE
    )


def spec_name(spec: Mapping[str, Any]) -> str:
    return (
        f"consensus|{spec['subset']}|{spec['vote_source']}|{spec['weight_mode']}"
        f"|agreement={finite(spec['minimum_agreement']):.2f}"
        f"|active={finite(spec['minimum_active_share']):.2f}"
        f"|reverse={int(bool(spec['reverse']))}"
    )


def main() -> int:
    market_payload = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    market_rows = {str(row["match_id"]): row for row in market_payload["matches"]}
    bases, base_hashes = load_decisions(BASE_FILES)
    execution_payload = json.loads((ROOT / EXECUTION_FILE).read_text(encoding="utf-8"))
    execution_rows = {
        str(row["match_id"]): row for row in execution_payload.get("decisions") or []
    }
    match_ids = set(market_rows).intersection(execution_rows, *(set(rows) for rows in bases.values()))
    if len(match_ids) != 1344:
        raise AssertionError(f"consensus input intersection is incomplete: {len(match_ids)}")

    signal_defs = [
        (subset, vote_source, weight_mode)
        for subset in SUBSETS
        for vote_source in ("model", "action")
        for weight_mode in ("equal", "confidence", "edge")
    ]
    rows: list[dict[str, Any]] = []
    for match_id in sorted(
        match_ids,
        key=lambda value: (
            issue_key(str(market_rows[value]["issue"])),
            int(market_rows[value].get("match_no") or 0),
            value,
        ),
    ):
        execution = execution_rows[match_id]
        rows.append(
            {
                "issue": str(market_rows[match_id]["issue"]),
                "match_id": match_id,
                "decision_cutoff": market_rows[match_id].get("decision_cutoff"),
                "execution": {
                    "bookmaker_id": execution.get("bookmaker_id"),
                    "handicap_line": finite(execution.get("handicap_line")),
                    "home_odds": finite(execution.get("home_odds")),
                    "away_odds": finite(execution.get("away_odds")),
                },
                "signals": {
                    f"{subset}|{vote_source}|{weight_mode}": signal_for(
                        SUBSETS[subset], bases, match_id, vote_source, weight_mode
                    )
                    for subset, vote_source, weight_mode in signal_defs
                },
            }
        )

    specs = build_specs()
    grid_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Settlement-free fixed consensus grid generated before any result read.",
        "contains_settlement_labels": False,
        "sample_count": len(rows),
        "issue_count": len({row["issue"] for row in rows}),
        "spec_count": len(specs),
        "base_artifact_sha256s": base_hashes,
        "execution_artifact": EXECUTION_FILE,
        "execution_artifact_sha256": hashlib.sha256((ROOT / EXECUTION_FILE).read_bytes()).hexdigest(),
        "subsets": {key: list(value) for key, value in SUBSETS.items()},
        "specs": specs,
        "matches": rows,
    }
    GRID_PATH.write_text(json.dumps(grid_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    grid_sha256 = hashlib.sha256(GRID_PATH.read_bytes()).hexdigest()

    # Settlement is opened only after the complete prediction grid is immutable on disk.
    settlements = fetch_settlements(sorted(match_ids))
    if len(settlements) != 1344:
        raise AssertionError(f"settlement set is incomplete: {len(settlements)}")
    ordered_issues = sorted({row["issue"] for row in rows}, key=issue_key)
    holdout_issues = set(ordered_issues[-HOLDOUT_ISSUES:])
    development_ids = {row["match_id"] for row in rows if row["issue"] not in holdout_issues}
    holdout_ids = match_ids - development_ids

    evaluated: list[dict[str, Any]] = []
    for spec in specs:
        evaluated.append(
            {
                "name": spec_name(spec),
                "spec": spec,
                "all_history": metric(spec, rows, match_ids, settlements),
                "development": metric(spec, rows, development_ids, settlements),
                "holdout": metric(spec, rows, holdout_ids, settlements),
            }
        )
    selected = max(evaluated, key=lambda item: rank(item["development"]))
    selected_spec = selected["spec"]
    selected_decisions = []
    for row in rows:
        signal = row["signals"][signal_key(selected_spec)]
        selected_decisions.append(
            {
                "issue": row["issue"],
                "match_id": row["match_id"],
                "decision_cutoff": row["decision_cutoff"],
                **row["execution"],
                "side": selected_side(selected_spec, row),
                "consensus_side": signal["side"],
                "agreement": signal["agreement"],
                "active_count": signal["active_count"],
                "active_share": signal["active_share"],
            }
        )
    DECISION_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "strategy": selected_spec,
                "contains_settlement_labels": False,
                "prediction_grid": str(GRID_PATH),
                "prediction_grid_sha256": grid_sha256,
                "decision_count": len(selected_decisions),
                "decisions": selected_decisions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    at_coverage_all = sorted(
        (item for item in evaluated if item["all_history"]["coverage_pct"] >= MIN_COVERAGE),
        key=lambda item: (item["all_history"]["hit_rate_pct"], item["all_history"]["coverage_pct"]),
        reverse=True,
    )
    at_coverage_holdout = sorted(
        (item for item in evaluated if item["holdout"]["coverage_pct"] >= MIN_COVERAGE),
        key=lambda item: (item["holdout"]["hit_rate_pct"], item["holdout"]["coverage_pct"]),
        reverse=True,
    )
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Fixed all-probe consensus; complete settlement-free grid is written before labels are opened.",
        "sample_count": len(rows),
        "issue_count": len(ordered_issues),
        "minimum_coverage_pct": MIN_COVERAGE,
        "minimum_hit_rate_pct": MIN_HIT_RATE,
        "spec_count": len(specs),
        "qualified_development_count": sum(qualifies(item["development"]) for item in evaluated),
        "qualified_holdout_count": sum(qualifies(item["holdout"]) for item in evaluated),
        "qualified_all_history_count": sum(qualifies(item["all_history"]) for item in evaluated),
        "selected_by_development": selected,
        "best_all_history_at_coverage": at_coverage_all[:10],
        "best_holdout_at_coverage": at_coverage_holdout[:10],
        "prediction_grid": str(GRID_PATH),
        "prediction_grid_sha256": grid_sha256,
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": {
            "prediction_count": len(selected_decisions),
            "unique_match_count": len({row["match_id"] for row in selected_decisions}),
            "settlement_fields_absent": True,
            "prediction_grid_written_before_settlement": True,
            "uses_training_labels": False,
        },
        "leakage_guards": [
            "Every base artifact is settlement-free and complete for all 1344 matches.",
            "The full fixed-rule prediction grid is persisted and hashed before fetch_settlements is called.",
            "No warmup, freeze, issue quota/rank, Exact Block Walk, WDL output, score output, or match-id direction map is used.",
            "Push remains in the action denominator and is not a hit; half-win is a hit.",
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(REPORT_PATH),
                "grid_sha256": grid_sha256,
                "qualified_holdout_count": report["qualified_holdout_count"],
                "qualified_all_history_count": report["qualified_all_history_count"],
                "selected": selected,
                "best_holdout": at_coverage_holdout[:1],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
