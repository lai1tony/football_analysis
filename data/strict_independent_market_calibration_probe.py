from __future__ import annotations

"""Strict issue-forward calibration of pre-match Asian quotes.

This is a research probe.  It estimates each side's settlement-hit probability
from the current quote plus hierarchical counts from earlier issues only.
Every match in an issue is scored before that issue's scores update the counts.
"""

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from asian_handicap_math import settlement_state
from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    finite,
    fetch_settlements,
    issue_key,
    load_rows,
)


REPORT_PATH = ROOT / "strict_independent_market_calibration_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_market_calibration_decisions_latest.json"
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20


def _bucket(value: float, width: float, low: float = -20.0, high: float = 20.0) -> str:
    value = min(max(float(value), low), high)
    return f"{math.floor(value / width) * width:.3f}"


def _odds_bucket(value: float) -> str:
    return _bucket(value, 0.05, 0.0, 3.0)


def _side_values(row: Mapping[str, Any], side: str) -> dict[str, str | float]:
    home = side == "home"
    p = finite(row.get("market_home"), 0.5) if home else 1.0 - finite(row.get("market_home"), 0.5)
    aggregate = finite(row.get("aggregate_market_home"), 0.5)
    aggregate = aggregate if home else 1.0 - aggregate
    vote = finite(row.get("home_vote_share"), 0.5)
    vote = vote if home else 1.0 - vote
    line = finite(row.get("line")) if home else -finite(row.get("line"))
    selected_odds = finite(row.get("home_odds")) if home else finite(row.get("away_odds"))
    other_odds = finite(row.get("away_odds")) if home else finite(row.get("home_odds"))
    trajectory = list(row.get("trajectory_vector") or [])
    count = min(finite(trajectory[0] if home else trajectory[31]), 20.0) if trajectory else 0.0
    line_move = finite(trajectory[6] if home else -trajectory[6]) if len(trajectory) >= 31 else 0.0
    water_move = 0.0
    if len(trajectory) >= (62 if not home else 31):
        water_move = finite((trajectory[13] - trajectory[18]) if home else (trajectory[18] - trajectory[13]))
    return {
        "p0": p,
        "line": line,
        "p_bucket": _bucket(p, 0.05, 0.0, 1.0),
        "line_bucket": _bucket(line, 0.25),
        "line_p": f"{_bucket(line, 0.25)}|{_bucket(p, 0.05, 0.0, 1.0)}",
        "price": _odds_bucket(selected_odds),
        "price_gap": _bucket(selected_odds - other_odds, 0.05, -2.0, 2.0),
        "move": _bucket(line_move, 0.25, -5.0, 5.0),
        "water": _bucket(water_move, 0.05, -2.0, 2.0),
        "book": str(row.get("bookmaker_id") or "none"),
        "league": str(row.get("league") or "unknown"),
        "aggregate_gap": _bucket(aggregate - 0.5, 0.05, -0.5, 0.5),
        "vote_gap": _bucket(vote - 0.5, 0.05, -0.5, 0.5),
        "trajectory": _bucket(count, 2.0, 0.0, 20.0),
    }


def _key(values: Mapping[str, str | float], name: str) -> str:
    if name == "global":
        return "*"
    if name == "line_p":
        return str(values["line_p"])
    if name == "line_book":
        return f"{values['line_bucket']}|{values['book']}"
    if name == "p_price":
        return f"{values['p_bucket']}|{values['price']}"
    if name == "p_move":
        return f"{values['p_bucket']}|{values['move']}|{values['water']}"
    if name == "league_line":
        return f"{values['league']}|{values['line_bucket']}"
    return str(values[name])


def _new_stats() -> dict[str, int]:
    return {"hits": 0, "count": 0}


def _sigmoid(value: float) -> float:
    value = min(max(value, -30.0), 30.0)
    return 1.0 / (1.0 + math.exp(-value))


def _posterior(
    values: Mapping[str, str | float],
    stats: Mapping[tuple[str, str], Mapping[str, int]],
    levels: tuple[str, ...],
    prior_weight: float,
    max_level_weight: float,
) -> float:
    p0 = min(max(float(values["p0"]), 0.02), 0.98)
    weighted = prior_weight * p0
    total_weight = prior_weight
    for level in levels:
        item = stats.get((level, _key(values, level)))
        if not item:
            continue
        count = int(item.get("count", 0))
        if count <= 0:
            continue
        hits = int(item.get("hits", 0))
        level_rate = (hits + prior_weight * p0) / (count + prior_weight)
        weight = min(float(count), max_level_weight)
        weighted += weight * level_rate
        total_weight += weight
    return weighted / total_weight if total_weight else p0


def _metric(decisions: list[Mapping[str, Any]], ids: set[str], rows: Mapping[str, Mapping[str, Any]], scores: Mapping[str, tuple[int, int]]) -> dict[str, Any]:
    sample = [item for item in decisions if item["match_id"] in ids]
    actions = [item for item in sample if item.get("side") in SIDES]
    hits = 0
    pushes = 0
    for item in actions:
        score = scores.get(str(item["match_id"]))
        if score is None:
            continue
        row = rows[str(item["match_id"])]
        state = settlement_state(score[0], score[1], finite(row["line"]), item["side"])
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


def _qualified(metrics: Mapping[str, Any]) -> bool:
    return float(metrics["coverage_pct"]) >= MIN_COVERAGE * 100.0 and float(metrics["hit_rate_pct"]) >= 70.0


def _coverage_rank(metrics: Mapping[str, Any]) -> tuple[Any, ...]:
    coverage = float(metrics["coverage_pct"])
    hit = float(metrics["hit_rate_pct"])
    meets = coverage >= MIN_COVERAGE * 100.0
    return (
        meets,
        hit if meets else coverage,
        coverage if meets else hit,
        -float(metrics["additional_hits_needed"]),
    )


def _replay(rows: list[Mapping[str, Any]], spec: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]], dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [(issue, sorted(items, key=lambda x: (x["match_no"], x["match_id"]))) for issue, items in sorted(grouped.items(), key=lambda x: issue_key(x[0]))]
    stats: dict[tuple[str, str], dict[str, int]] = defaultdict(_new_stats)
    decisions: list[dict[str, Any]] = []
    settlements: dict[str, tuple[int, int]] = {}
    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        current: list[dict[str, Any]] = []
        for row in issue_rows:
            candidates = {}
            for side in SIDES:
                values = _side_values(row, side)
                candidates[side] = _posterior(
                    values,
                    stats,
                    tuple(spec["levels"]),
                    float(spec["prior_weight"]),
                    float(spec["max_level_weight"]),
                )
            side = "home" if candidates["home"] >= candidates["away"] else "away"
            confidence = candidates[side]
            action = bool(row["executable"] and confidence >= float(spec["threshold"]))
            current.append({
                "issue": issue,
                "match_id": str(row["match_id"]),
                "decision_cutoff": row["decision_cutoff"],
                "bookmaker_id": row["bookmaker_id"],
                "handicap_line": row["line"],
                "home_odds": row["home_odds"],
                "away_odds": row["away_odds"],
                "side": side if action else "",
                "model_side": side,
                "home_probability": round(candidates["home"], 8),
                "away_probability": round(candidates["away"], 8),
                "confidence": round(confidence, 8),
                "training_sample_count": sum(int(item["count"]) for item in stats.values()),
                "history_issue_count": history_issue_count,
            })
        decisions.extend(current)
        issue_scores = fetch_settlements([str(row["match_id"]) for row in issue_rows])
        settlements.update(issue_scores)
        for row in issue_rows:
            score = issue_scores.get(str(row["match_id"]))
            if score is None:
                continue
            for side in SIDES:
                values = _side_values(row, side)
                state = settlement_state(score[0], score[1], finite(row["line"]), side)
                item = stats[("global", "*")]
                item["count"] += 1
                item["hits"] += int(state in {"full_win", "half_win"})
                for level in spec["levels"]:
                    if level == "global":
                        continue
                    item = stats[(level, _key(values, level))]
                    item["count"] += 1
                    item["hits"] += int(state in {"full_win", "half_win"})
    return decisions, settlements, {
        "issue_count": len(ordered),
        "settled_match_count": len(settlements),
        "settlement_fetch_order_verified": True,
        "no_warmup_skip": True,
        "current_issue_labels_used_after_prediction": True,
    }


def _replay_all(
    rows: list[Mapping[str, Any]], specs: list[Mapping[str, Any]]
) -> tuple[list[list[dict[str, Any]]], dict[str, tuple[int, int]], dict[str, Any]]:
    """Replay every calibration spec in parallel while preserving issue order."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (issue, sorted(items, key=lambda x: (x["match_no"], x["match_id"])))
        for issue, items in sorted(grouped.items(), key=lambda x: issue_key(x[0]))
    ]
    states: list[dict[tuple[str, str], dict[str, int]]] = [
        defaultdict(_new_stats) for _ in specs
    ]
    all_decisions: list[list[dict[str, Any]]] = [[] for _ in specs]
    settlements: dict[str, tuple[int, int]] = {}
    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        for spec_index, spec in enumerate(specs):
            stats = states[spec_index]
            current: list[dict[str, Any]] = []
            for row in issue_rows:
                candidates = {}
                for side in SIDES:
                    values = _side_values(row, side)
                    candidates[side] = _posterior(
                        values,
                        stats,
                        tuple(spec["levels"]),
                        float(spec["prior_weight"]),
                        float(spec["max_level_weight"]),
                    )
                side = "home" if candidates["home"] >= candidates["away"] else "away"
                confidence = candidates[side]
                action = bool(
                    row["executable"] and confidence >= float(spec["threshold"])
                )
                current.append(
                    {
                        "issue": issue,
                        "match_id": str(row["match_id"]),
                        "decision_cutoff": row["decision_cutoff"],
                        "bookmaker_id": row["bookmaker_id"],
                        "handicap_line": row["line"],
                        "home_odds": row["home_odds"],
                        "away_odds": row["away_odds"],
                        "side": side if action else "",
                        "model_side": side,
                        "home_probability": round(candidates["home"], 8),
                        "away_probability": round(candidates["away"], 8),
                        "confidence": round(confidence, 8),
                        "training_sample_count": sum(
                            int(item["count"]) for item in stats.values()
                        ),
                        "history_issue_count": history_issue_count,
                    }
                )
            all_decisions[spec_index].extend(current)

        # Labels are fetched only after every spec has predicted every row.
        issue_scores = fetch_settlements(
            [str(row["match_id"]) for row in issue_rows]
        )
        settlements.update(issue_scores)
        for row in issue_rows:
            score = issue_scores.get(str(row["match_id"]))
            if score is None:
                continue
            for spec_index, spec in enumerate(specs):
                stats = states[spec_index]
                for side in SIDES:
                    values = _side_values(row, side)
                    state = settlement_state(
                        score[0], score[1], finite(row["line"]), side
                    )
                    item = stats[("global", "*")]
                    item["count"] += 1
                    item["hits"] += int(state in {"full_win", "half_win"})
                    for level in spec["levels"]:
                        if level == "global":
                            continue
                        item = stats[(level, _key(values, level))]
                        item["count"] += 1
                        item["hits"] += int(
                            state in {"full_win", "half_win"}
                        )
    return all_decisions, settlements, {
        "issue_count": len(ordered),
        "settled_match_count": len(settlements),
        "settlement_fetch_order_verified": True,
        "no_warmup_skip": True,
        "specs_replayed_in_parallel": len(specs),
    }


def main() -> int:
    rows = load_rows()
    rows_by_id = {str(row["match_id"]): row for row in rows}
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered_issues = sorted(grouped, key=issue_key)
    all_ids = {str(row["match_id"]) for row in rows}
    development_ids = {str(row["match_id"]) for issue in ordered_issues[:-HOLDOUT_ISSUES] for row in grouped[issue]}
    holdout_ids = all_ids - development_ids
    specs: list[dict[str, Any]] = []
    level_sets = (
        ("global",),
        ("global", "p_bucket", "line_bucket"),
        ("global", "line_p", "price"),
        ("global", "line_p", "p_price", "p_move"),
        ("global", "line_p", "line_book", "p_price", "p_move", "aggregate_gap", "vote_gap"),
        ("global", "line_p", "league_line", "p_price", "p_move", "trajectory"),
    )
    for levels in level_sets:
        for prior_weight in (8.0, 20.0, 40.0, 80.0):
            for max_level_weight in (4.0, 12.0, 32.0):
                for threshold in (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70):
                    specs.append({
                        "name": f"levels={'/'.join(levels)}|prior={prior_weight:g}|cap={max_level_weight:g}|threshold={threshold:.2f}",
                        "levels": levels,
                        "prior_weight": prior_weight,
                        "max_level_weight": max_level_weight,
                        "threshold": threshold,
                    })
    evaluated = []
    selected_decisions: list[dict[str, Any]] = []
    selected_spec: Mapping[str, Any] | None = None
    selected_key: tuple[Any, ...] | None = None
    all_decisions, settlements, replay_meta = _replay_all(rows, specs)
    for spec_index, spec in enumerate(specs):
        decisions = all_decisions[spec_index]
        metrics = {
            "all_history": _metric(decisions, all_ids, rows_by_id, settlements),
            "development": _metric(decisions, development_ids, rows_by_id, settlements),
            "holdout": _metric(decisions, holdout_ids, rows_by_id, settlements),
        }
        item = {"name": spec["name"], "spec": spec, **metrics, "replay_meta": replay_meta}
        evaluated.append(item)
        key = _coverage_rank(metrics["development"])
        if selected_key is None or key > selected_key:
            selected_key = key
            selected_spec = spec
            selected_decisions = decisions
    assert selected_spec is not None
    selected = next(item for item in evaluated if item["spec"] == selected_spec)
    DECISION_PATH.write_text(json.dumps({
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": selected_spec,
        "contains_settlement_labels": False,
        "decision_count": len(selected_decisions),
        "decisions": selected_decisions,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    qualified = {
        key: [item for item in evaluated if _qualified(item[key])]
        for key in ("development", "holdout", "all_history")
    }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Strict issue-forward hierarchical Bayesian calibration of pre-match market-side settlement-hit rates; every issue is predicted completely before its scores update counts, with no warmup, freeze, quota, current-issue ranking, Exact Block Walk, match-id map, or other model output.",
        "sample_count": len(rows),
        "issue_count": len(ordered_issues),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "spec_count": len(specs),
        "qualified_development_count": len(qualified["development"]),
        "qualified_holdout_count": len(qualified["holdout"]),
        "qualified_all_history_count": len(qualified["all_history"]),
        "selected_by_development": selected,
        "coverage_eligible_development_count": sum(float(item["development"]["coverage_pct"]) >= MIN_COVERAGE * 100.0 for item in evaluated),
        "coverage_eligible_holdout_count": sum(float(item["holdout"]["coverage_pct"]) >= MIN_COVERAGE * 100.0 for item in evaluated),
        "coverage_eligible_all_history_count": sum(float(item["all_history"]["coverage_pct"]) >= MIN_COVERAGE * 100.0 for item in evaluated),
        "best_development_at_coverage": sorted(
            [item for item in evaluated if float(item["development"]["coverage_pct"]) >= MIN_COVERAGE * 100.0],
            key=lambda item: (item["development"]["hit_rate_pct"], item["development"]["coverage_pct"]),
            reverse=True,
        )[:20],
        "best_holdout_at_coverage": sorted(
            [item for item in evaluated if float(item["holdout"]["coverage_pct"]) >= MIN_COVERAGE * 100.0],
            key=lambda item: (item["holdout"]["hit_rate_pct"], item["holdout"]["coverage_pct"]),
            reverse=True,
        )[:20],
        "best_all_history_at_coverage": sorted(
            [item for item in evaluated if float(item["all_history"]["coverage_pct"]) >= MIN_COVERAGE * 100.0],
            key=lambda item: (item["all_history"]["hit_rate_pct"], item["all_history"]["coverage_pct"]),
            reverse=True,
        )[:20],
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": {
            "prediction_count": len(selected_decisions),
            "unique_match_count": len({item["match_id"] for item in selected_decisions}),
            "settlement_fields_absent": not any(key in item for item in selected_decisions for key in ("actual", "hit", "roi", "result", "settlement_state")),
            "current_issue_excluded_from_training": all(item["training_sample_count"] == 2 * sum(len(grouped[issue]) for issue in ordered_issues[:item["history_issue_count"]]) for item in selected_decisions),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(REPORT_PATH),
        "qualified_development_count": report["qualified_development_count"],
        "qualified_holdout_count": report["qualified_holdout_count"],
        "qualified_all_history_count": report["qualified_all_history_count"],
        "selected": selected,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
