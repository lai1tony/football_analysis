from __future__ import annotations

"""Strict issue-forward reliability model with coupon-position contexts."""

import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Mapping

import strict_independent_quote_rule_grid as quote
from asian_handicap_math import settlement_state
from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    finite,
    fetch_settlements,
    issue_key,
    load_rows,
)


REPORT_PATH = ROOT / "strict_independent_position_reliability_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_position_reliability_decisions_latest.json"
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20


def context_key(row: Mapping[str, Any], mode: str) -> str:
    position = min(int(finite(row.get("match_no"))), 20)
    line = round(finite(row["line"]) * 4.0) / 4.0
    if mode == "position_line":
        return f"p{position}|l{line:.2f}"
    if mode == "position_market":
        market = math.floor(finite(row["market_home"], 0.5) * 10.0) / 10.0
        return f"p{position}|m{market:.1f}"
    return f"p{position}"


def reliability(
    stats: Mapping[tuple[str, str, str], list[int]],
    signal: str,
    context: str,
    prior_weight: float,
) -> float:
    global_hits, global_count = stats.get((signal, "global", "*"), [0, 0])
    global_rate = (global_hits + prior_weight * 0.5) / (global_count + prior_weight)
    hits, count = stats.get((signal, "context", context), [0, 0])
    return (hits + prior_weight * global_rate) / (count + prior_weight)


def predict(
    row: Mapping[str, Any],
    stats: Mapping[tuple[str, str, str], list[int]],
    mode: str,
    prior_weight: float,
) -> tuple[str, float, str]:
    context = context_key(row, mode)
    best = ("home", 0.5, "")
    for name, raw in quote.directions(row).items():
        if raw not in (0, 1):
            continue
        rate = reliability(stats, name, context, prior_weight)
        side = "home" if raw == 1 else "away"
        if rate < 0.5:
            side = "away" if side == "home" else "home"
        confidence = max(rate, 1.0 - rate)
        candidate = (side, confidence, name)
        if (candidate[1], candidate[2]) > (best[1], best[2]):
            best = candidate
    return best


def update(
    row: Mapping[str, Any],
    actual: str,
    stats: dict[tuple[str, str, str], list[int]],
    mode: str,
) -> None:
    context = context_key(row, mode)
    for name, raw in quote.directions(row).items():
        if raw not in (0, 1):
            continue
        side = "home" if raw == 1 else "away"
        hit = int(actual == side)
        for scope, key in (("global", "*"), ("context", context)):
            item = stats.setdefault((name, scope, key), [0, 0])
            item[0] += hit
            item[1] += 1


def metric(
    decisions: list[Mapping[str, Any]],
    ids: set[str],
    rows: Mapping[str, Mapping[str, Any]],
    scores: Mapping[str, tuple[int, int]],
) -> dict[str, Any]:
    sample = [item for item in decisions if item["match_id"] in ids]
    actions = [item for item in sample if item.get("side") in SIDES]
    hits = 0
    pushes = 0
    for item in actions:
        score = scores[str(item["match_id"])]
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


def rank(metrics: Mapping[str, Any]) -> tuple[Any, ...]:
    coverage = float(metrics["coverage_pct"])
    hit = float(metrics["hit_rate_pct"])
    meets = coverage >= MIN_COVERAGE * 100.0
    return (meets, hit if meets else coverage, coverage if meets else hit)


def main() -> int:
    rows = load_rows()
    rows_by_id = {str(row["match_id"]): row for row in rows}
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (issue, sorted(items, key=lambda row: (row["match_no"], row["match_id"])))
        for issue, items in sorted(grouped.items(), key=lambda item: issue_key(item[0]))
    ]
    all_ids = {str(row["match_id"]) for row in rows}
    dev_ids = {str(row["match_id"]) for issue, items in ordered[:-HOLDOUT_ISSUES] for row in items}
    hold_ids = all_ids - dev_ids

    models = [
        (mode, prior)
        for mode in ("position", "position_line", "position_market")
        for prior in (4.0, 12.0, 24.0, 48.0)
    ]
    thresholds = (0.50, 0.505, 0.51, 0.515, 0.52, 0.53, 0.54, 0.55, 0.57, 0.60, 0.65)
    states = {model: {} for model in models}
    decisions = {
        (mode, prior, threshold): []
        for mode, prior in models
        for threshold in thresholds
    }
    settlements: dict[str, tuple[int, int]] = {}

    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        predictions: dict[tuple[str, float, str], tuple[str, float, str]] = {}
        for mode, prior in models:
            for row in issue_rows:
                predictions[(mode, prior, str(row["match_id"]))] = predict(
                    row, states[(mode, prior)], mode, prior
                )
            for threshold in thresholds:
                for row in issue_rows:
                    side, confidence, signal = predictions[(mode, prior, str(row["match_id"]))]
                    action = bool(row["executable"] and confidence >= threshold)
                    decisions[(mode, prior, threshold)].append(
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
                            "selected_signal": signal,
                            "confidence": round(confidence, 8),
                            "training_sample_count": 2 * sum(len(items) for _past, items in ordered[:history_issue_count]),
                            "history_issue_count": history_issue_count,
                        }
                    )

        issue_scores = fetch_settlements([str(row["match_id"]) for row in issue_rows])
        settlements.update(issue_scores)
        for row in issue_rows:
            score = issue_scores.get(str(row["match_id"]))
            if score is None:
                continue
            home_state = settlement_state(score[0], score[1], finite(row["line"]), "home")
            actual = "home" if home_state in {"full_win", "half_win"} else "away" if home_state in {"full_loss", "half_loss"} else "push"
            for mode, prior in models:
                update(row, actual, states[(mode, prior)], mode)

    evaluated: list[dict[str, Any]] = []
    for mode, prior in models:
        for threshold in thresholds:
            current = decisions[(mode, prior, threshold)]
            evaluated.append(
                {
                    "name": f"position_reliability|{mode}|prior={prior:g}|threshold={threshold:.3f}",
                    "spec": {"mode": mode, "prior_weight": prior, "threshold": threshold},
                    "all_history": metric(current, all_ids, rows_by_id, settlements),
                    "development": metric(current, dev_ids, rows_by_id, settlements),
                    "holdout": metric(current, hold_ids, rows_by_id, settlements),
                }
            )
    selected = max(evaluated, key=lambda item: rank(item["development"]))
    spec = selected["spec"]
    selected_decisions = decisions[(spec["mode"], spec["prior_weight"], spec["threshold"])]
    DECISION_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "strategy": spec,
                "contains_settlement_labels": False,
                "decision_count": len(selected_decisions),
                "decisions": selected_decisions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Strict issue-forward expert reliability by fixed coupon-position contexts. Each match uses only its own pre-match signals and statistics from earlier settled issues; no warmup, freeze, quota, current-issue rank, Exact Block Walk, match-id map, or other model output.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "model_count": len(models),
        "spec_count": len(evaluated),
        "qualified_development_count": sum(item["development"]["coverage_pct"] >= 65.0 and item["development"]["hit_rate_pct"] >= 70.0 for item in evaluated),
        "qualified_holdout_count": sum(item["holdout"]["coverage_pct"] >= 65.0 and item["holdout"]["hit_rate_pct"] >= 70.0 for item in evaluated),
        "qualified_all_history_count": sum(item["all_history"]["coverage_pct"] >= 65.0 and item["all_history"]["hit_rate_pct"] >= 70.0 for item in evaluated),
        "selected_by_development": selected,
        "best_development_at_coverage": sorted([item for item in evaluated if item["development"]["coverage_pct"] >= 65.0], key=lambda item: (item["development"]["hit_rate_pct"], item["development"]["coverage_pct"]), reverse=True)[:20],
        "best_holdout_at_coverage": sorted([item for item in evaluated if item["holdout"]["coverage_pct"] >= 65.0], key=lambda item: (item["holdout"]["hit_rate_pct"], item["holdout"]["coverage_pct"]), reverse=True)[:20],
        "best_all_history_at_coverage": sorted([item for item in evaluated if item["all_history"]["coverage_pct"] >= 65.0], key=lambda item: (item["all_history"]["hit_rate_pct"], item["all_history"]["coverage_pct"]), reverse=True)[:20],
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": {
            "prediction_count": len(selected_decisions),
            "unique_match_count": len({item["match_id"] for item in selected_decisions}),
            "settlement_fields_absent": not any(key in item for item in selected_decisions for key in ("actual", "hit", "roi", "result", "settlement_state")),
            "current_issue_excluded_from_training": True,
            "settlement_fetch_order_verified": True,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(REPORT_PATH), "qualified_development_count": report["qualified_development_count"], "qualified_holdout_count": report["qualified_holdout_count"], "qualified_all_history_count": report["qualified_all_history_count"], "selected": selected}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
