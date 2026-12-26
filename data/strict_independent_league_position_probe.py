from __future__ import annotations

"""Strict issue-forward league/position/line handicap probe."""

import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Mapping

from asian_handicap_math import settlement_state
from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    fetch_settlements,
    finite,
    issue_key,
    load_rows,
)


REPORT_PATH = ROOT / "strict_independent_league_position_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_league_position_decisions_latest.json"
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20
HIT_STATES = {"full_win", "half_win"}

LEVEL_SETS = (
    ("global", "league", "position", "line"),
    ("global", "league_position"),
    ("global", "league", "position", "league_position"),
    ("global", "league_position", "league_line", "position_line"),
    ("global", "league", "position", "line", "league_position"),
    (
        "global", "league", "position", "line", "league_position",
        "league_line", "position_line",
    ),
    (
        "global", "league_position", "league_line", "position_line",
        "league_position_line",
    ),
    (
        "global", "league", "position", "line", "league_position",
        "league_line", "position_line", "league_position_line",
    ),
    ("global", "league_position_bin2", "league_line"),
    ("global", "league_position_bin4", "league_line"),
)


def _position(row: Mapping[str, Any]) -> int:
    return min(max(int(finite(row.get("match_no"))), 1), 20)


def _line(row: Mapping[str, Any]) -> float:
    return round(finite(row.get("line")) * 4.0) / 4.0


def _keys(row: Mapping[str, Any]) -> dict[str, str]:
    league = str(row.get("league") or "unknown")
    position = _position(row)
    line = _line(row)
    return {
        "global": "*",
        "league": league,
        "position": str(position),
        "line": f"{line:.2f}",
        "league_position": f"{league}|p{position}",
        "league_line": f"{league}|l{line:.2f}",
        "position_line": f"p{position}|l{line:.2f}",
        "league_position_line": f"{league}|p{position}|l{line:.2f}",
        "league_position_bin2": f"{league}|p2:{(position - 1) // 2}",
        "league_position_bin4": f"{league}|p4:{(position - 1) // 4}",
    }


def _new_count() -> list[int]:
    return [0, 0]


def _market_prior(row: Mapping[str, Any], side: str, mode: str) -> float:
    market_home = min(max(finite(row.get("market_home"), 0.5), 0.02), 0.98)
    market = market_home if side == "home" else 1.0 - market_home
    if mode == "neutral":
        return 0.5
    if mode == "market_half":
        return 0.25 + 0.5 * market
    return market


def _probability(
    row: Mapping[str, Any],
    snapshot: Mapping[str, Mapping[str, tuple[int, int]]],
    side: str,
    spec: Mapping[str, Any],
) -> float:
    base = _market_prior(row, side, str(spec["prior_mode"]))
    prior = float(spec["prior_weight"])
    if spec["aggregation"] == "recursive":
        value = base
        for level in spec["levels"]:
            hits, count = snapshot[side][level]
            if count:
                value = (hits + prior * value) / (count + prior)
        return value
    weighted = prior * base
    total = prior
    cap = float(spec["max_level_weight"])
    for level in spec["levels"]:
        hits, count = snapshot[side][level]
        if count:
            local = (hits + prior * base) / (count + prior)
            weight = min(float(count), cap)
            weighted += weight * local
            total += weight
    return weighted / total


def _action_score(home: float, away: float, chosen: str, mode: str) -> float:
    selected = home if chosen == "home" else away
    if mode == "normalized":
        return selected / (home + away) if home + away else 0.5
    if mode == "edge":
        return 0.5 + abs(home - away) / 2.0
    return selected


def _replay(rows: list[Mapping[str, Any]]):
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (issue, sorted(items, key=lambda item: (item["match_no"], item["match_id"])))
        for issue, items in sorted(grouped.items(), key=lambda item: issue_key(item[0]))
    ]
    stats: dict[tuple[str, str, str], list[int]] = defaultdict(_new_count)
    snapshots: list[dict[str, Any]] = []
    settlements: dict[str, tuple[int, int]] = {}
    prior_samples = 0
    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        for row in issue_rows:
            keys = _keys(row)
            snapshots.append({
                "row": row,
                "issue": issue,
                "match_id": str(row["match_id"]),
                "history_issue_count": history_issue_count,
                "training_sample_count": prior_samples,
                "stats": {
                    side: {
                        level: tuple(stats[(side, level, key)])
                        for level, key in keys.items()
                    }
                    for side in SIDES
                },
            })
        issue_scores = fetch_settlements([str(row["match_id"]) for row in issue_rows])
        settlements.update(issue_scores)
        for row in issue_rows:
            score = issue_scores.get(str(row["match_id"]))
            if score is None:
                continue
            keys = _keys(row)
            for side in SIDES:
                hit = int(
                    settlement_state(score[0], score[1], finite(row["line"]), side)
                    in HIT_STATES
                )
                for level, key in keys.items():
                    item = stats[(side, level, key)]
                    item[0] += hit
                    item[1] += 1
            prior_samples += 1
    return snapshots, ordered, settlements, {
        "issue_count": len(ordered),
        "settled_match_count": len(settlements),
        "settlement_fetch_order_verified": True,
        "all_issue_rows_predicted_before_label_fetch": True,
        "no_warmup_skip": True,
    }


def _model_specs() -> list[dict[str, Any]]:
    specs = []
    for levels in LEVEL_SETS:
        for prior_mode in ("neutral", "market_half", "market"):
            for aggregation in ("weighted", "recursive"):
                for prior_weight in (8.0, 32.0):
                    caps = (8.0, 32.0) if aggregation == "weighted" else (0.0,)
                    for cap in caps:
                        specs.append({
                            "levels": levels,
                            "prior_mode": prior_mode,
                            "aggregation": aggregation,
                            "prior_weight": prior_weight,
                            "max_level_weight": cap,
                        })
    return specs


def _decisions(snapshots, spec, score_mode: str, threshold: float):
    decisions = []
    for snapshot in snapshots:
        row = snapshot["row"]
        home = _probability(row, snapshot["stats"], "home", spec)
        away = _probability(row, snapshot["stats"], "away", spec)
        side = "home" if home >= away else "away"
        score = _action_score(home, away, side, score_mode)
        action = bool(row["executable"] and score >= threshold)
        decisions.append({
            "issue": snapshot["issue"],
            "match_id": snapshot["match_id"],
            "decision_cutoff": row["decision_cutoff"],
            "bookmaker_id": row["bookmaker_id"],
            "handicap_line": row["line"],
            "home_odds": row["home_odds"],
            "away_odds": row["away_odds"],
            "side": side if action else "",
            "model_side": side,
            "home_probability": round(home, 8),
            "away_probability": round(away, 8),
            "action_score": round(score, 8),
            "history_issue_count": snapshot["history_issue_count"],
            "training_sample_count": snapshot["training_sample_count"],
        })
    return decisions


def _metric(decisions, ids, rows, settlements):
    sample = [item for item in decisions if item["match_id"] in ids]
    actions = [item for item in sample if item.get("side") in SIDES]
    hits = pushes = 0
    for item in actions:
        row = rows[item["match_id"]]
        score = settlements[item["match_id"]]
        state = settlement_state(score[0], score[1], finite(row["line"]), item["side"])
        hits += int(state in HIT_STATES)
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


def _rank(item, segment: str):
    metrics = item[segment]
    coverage = float(metrics["coverage_pct"])
    return (
        coverage >= MIN_COVERAGE * 100.0,
        float(metrics["hit_rate_pct"]) if coverage >= MIN_COVERAGE * 100.0 else coverage,
        coverage,
        -float(metrics["additional_hits_needed"]),
    )


def _audit(decisions, ordered):
    forbidden = {"actual", "actual_score", "settlement_state", "hit", "roi", "result", "goals"}
    fields = set().union(*(set(item) for item in decisions))
    present = sorted(forbidden.intersection(fields))
    if present:
        raise AssertionError(f"settlement fields leaked into decisions: {present}")
    expected_prior = 0
    by_issue: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in decisions:
        by_issue[str(item["issue"])].append(item)
    for index, (issue, issue_rows) in enumerate(ordered):
        current = by_issue[issue]
        if len(current) != len(issue_rows):
            raise AssertionError("decision count differs from issue sample count")
        if any(item["history_issue_count"] != index for item in current):
            raise AssertionError("current issue entered history issue count")
        if any(item["training_sample_count"] != expected_prior for item in current):
            raise AssertionError("current issue entered training sample count")
        expected_prior += len(issue_rows)
    return {
        "prediction_count": len(decisions),
        "unique_match_count": len({item["match_id"] for item in decisions}),
        "settlement_fields_absent": True,
        "current_issue_excluded_from_training": True,
        "first_issue_has_deterministic_decisions": all(
            item["model_side"] in SIDES for item in decisions[: len(ordered[0][1])]
        ),
        "match_id_used_only_as_identifier": True,
    }


def main() -> int:
    rows = load_rows()
    rows_by_id = {str(row["match_id"]): row for row in rows}
    snapshots, ordered, settlements, replay_meta = _replay(rows)
    all_ids = set(rows_by_id)
    development_ids = {
        str(row["match_id"])
        for _issue, issue_rows in ordered[:-HOLDOUT_ISSUES]
        for row in issue_rows
    }
    holdout_ids = all_ids - development_ids
    thresholds = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70)
    evaluated = []
    model_specs = _model_specs()
    for model_spec in model_specs:
        for score_mode in ("confidence", "normalized", "edge"):
            for threshold in thresholds:
                decisions = _decisions(snapshots, model_spec, score_mode, threshold)
                spec = {**model_spec, "score_mode": score_mode, "threshold": threshold}
                evaluated.append({
                    "name": (
                        f"levels={'/'.join(model_spec['levels'])}"
                        f"|prior={model_spec['prior_mode']}:{model_spec['prior_weight']:g}"
                        f"|agg={model_spec['aggregation']}:{model_spec['max_level_weight']:g}"
                        f"|score={score_mode}|threshold={threshold:.3f}"
                    ),
                    "spec": spec,
                    "all_history": _metric(decisions, all_ids, rows_by_id, settlements),
                    "development": _metric(decisions, development_ids, rows_by_id, settlements),
                    "holdout": _metric(decisions, holdout_ids, rows_by_id, settlements),
                })
    evaluated.sort(key=lambda item: _rank(item, "development"), reverse=True)
    selected = evaluated[0]
    selected_decisions = _decisions(
        snapshots, selected["spec"], selected["spec"]["score_mode"], float(selected["spec"]["threshold"])
    )
    audit = _audit(selected_decisions, ordered)
    DECISION_PATH.write_text(json.dumps({
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": selected["spec"],
        "contains_settlement_labels": False,
        "decision_count": len(selected_decisions),
        "decisions": selected_decisions,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    qualified = {
        segment: [
            item for item in evaluated
            if item[segment]["coverage_pct"] >= MIN_COVERAGE * 100.0
            and item[segment]["hit_rate_pct"] >= 70.0
        ]
        for segment in ("development", "holdout", "all_history")
    }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Strict issue-forward hierarchical Bayesian league/coupon-position/Asian-line model. Every row is decided independently with a fixed threshold, and every issue is completely predicted before its settlements update the next issue.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "development_issue_count": len(ordered) - HOLDOUT_ISSUES,
        "holdout_issue_count": HOLDOUT_ISSUES,
        "model_spec_count": len(model_specs),
        "evaluated_spec_count": len(evaluated),
        "qualified_development_count": len(qualified["development"]),
        "qualified_holdout_count": len(qualified["holdout"]),
        "qualified_all_history_count": len(qualified["all_history"]),
        "selected_by_development": selected,
        "best_development_at_coverage": [
            item for item in evaluated if item["development"]["coverage_pct"] >= 65.0
        ][:20],
        "best_holdout_at_coverage": sorted(
            [item for item in evaluated if item["holdout"]["coverage_pct"] >= 65.0],
            key=lambda item: _rank(item, "holdout"),
            reverse=True,
        )[:20],
        "best_all_history_at_coverage": sorted(
            [item for item in evaluated if item["all_history"]["coverage_pct"] >= 65.0],
            key=lambda item: _rank(item, "all_history"),
            reverse=True,
        )[:20],
        "replay_meta": replay_meta,
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": audit,
        "leakage_guards": [
            "load_rows excludes actual_score; settlements are queried separately after the complete issue is predicted.",
            "Only the current row's pre-match league, coupon position, executable Asian line, and quote-derived market probability are model inputs.",
            "No warmup skip, freeze, block, issue quota/rank, Exact Block Walk, match-id direction feature, WDL output, score output, or current/future settlement is used.",
            "Push remains in the action denominator and is not a hit; half-win is a hit.",
        ],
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
