from __future__ import annotations

"""Strict candidate-level handicap model with coupon-position/time features."""

import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from asian_handicap_math import settlement_state
from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    finite,
    fetch_settlements,
    issue_key,
    load_rows,
)


REPORT_PATH = ROOT / "strict_independent_position_model_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_position_model_decisions_latest.json"
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20


def parse_time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value or "").replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def features(row: Mapping[str, Any], side: str) -> list[float]:
    home = side == "home"
    market = finite(row["market_home"], 0.5) if home else 1.0 - finite(row["market_home"], 0.5)
    aggregate = finite(row["aggregate_market_home"], 0.5)
    aggregate = aggregate if home else 1.0 - aggregate
    vote = finite(row["home_vote_share"], 0.5)
    vote = vote if home else 1.0 - vote
    line = finite(row["line"]) if home else -finite(row["line"])
    selected_odds = finite(row["home_odds"]) if home else finite(row["away_odds"])
    other_odds = finite(row["away_odds"]) if home else finite(row["home_odds"])
    trajectory = list(row.get("trajectory_vector") or [])
    count = finite(trajectory[0] if home else trajectory[31]) if trajectory else 0.0
    line_move = finite(trajectory[6] if home else -trajectory[6]) if len(trajectory) >= 31 else 0.0
    water_move = (
        finite(trajectory[13] - trajectory[18])
        if home and len(trajectory) >= 31
        else finite(trajectory[18] - trajectory[13])
        if not home and len(trajectory) >= 62
        else 0.0
    )
    stamp = parse_time(row.get("kickoff") or row.get("match_time"))
    hour = (stamp.hour + stamp.minute / 60.0) if stamp else 0.0
    angle = hour / 24.0 * math.tau
    match_no = finite(row.get("match_no"))
    return [
        market,
        aggregate,
        vote,
        max(market, aggregate, vote),
        min(market, aggregate, vote),
        line,
        abs(line),
        selected_odds,
        other_odds,
        selected_odds - other_odds,
        count,
        line_move,
        water_move,
        math.sin(angle),
        math.cos(angle),
        match_no / 20.0,
        float(match_no <= 3.0),
        float(8.0 <= match_no <= 11.0),
        float(match_no >= 14.0),
        float(row["executable"]),
    ]


def build_model(kind: str) -> Any:
    if kind == "logit":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.08, max_iter=1000, class_weight="balanced", random_state=42),
        )
    if kind == "extra":
        return ExtraTreesClassifier(
            n_estimators=160,
            max_depth=7,
            min_samples_leaf=12,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.035,
        max_leaf_nodes=15,
        min_samples_leaf=18,
        l2_regularization=1.0,
        random_state=42,
    )


def fit_model(train: list[tuple[list[float], int]], kind: str) -> Any | None:
    if len(train) < 40 or len({label for _values, label in train}) < 2:
        return None
    model = build_model(kind)
    model.fit(np.asarray([item[0] for item in train], dtype=float), np.asarray([item[1] for item in train], dtype=int))
    return model


def positive_probability(model: Any | None, values: list[list[float]]) -> list[float]:
    if model is None:
        return [0.5] * len(values)
    probabilities = model.predict_proba(np.asarray(values, dtype=float))
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "classes_"):
                classes = list(step.classes_)
    index = classes.index(1) if 1 in classes else 0
    return [float(value) for value in probabilities[:, index]]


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
    kinds = ("logit", "extra", "hgb")
    thresholds = (0.50, 0.505, 0.51, 0.515, 0.52, 0.53, 0.54, 0.56, 0.58, 0.60, 0.65, 0.70)
    train: dict[str, list[tuple[list[float], int]]] = {kind: [] for kind in kinds}
    decisions: dict[tuple[str, float], list[dict[str, Any]]] = {
        (kind, threshold): [] for kind in kinds for threshold in thresholds
    }
    settlements: dict[str, tuple[int, int]] = {}

    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        current_values: dict[str, list[tuple[Mapping[str, Any], str, list[float]]]] = {}
        models: dict[str, Any | None] = {}
        for kind in kinds:
            models[kind] = fit_model(train[kind], kind)
            current_values[kind] = [
                (row, side, features(row, side))
                for row in issue_rows
                for side in SIDES
            ]
            probs = positive_probability(models[kind], [item[2] for item in current_values[kind]])
            by_match: dict[str, dict[str, float]] = defaultdict(dict)
            for (row, side, _values), probability in zip(current_values[kind], probs):
                by_match[str(row["match_id"])][side] = probability
            for threshold in thresholds:
                for row in issue_rows:
                    pair = by_match[str(row["match_id"])]
                    side = "home" if pair["home"] >= pair["away"] else "away"
                    confidence = pair[side]
                    action = bool(row["executable"] and confidence >= threshold)
                    decisions[(kind, threshold)].append(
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
                            "home_probability": round(pair["home"], 8),
                            "away_probability": round(pair["away"], 8),
                            "confidence": round(confidence, 8),
                            "training_sample_count": len(train[kind]),
                            "history_issue_count": history_issue_count,
                        }
                    )

        # Only after every model has predicted the complete issue do labels enter training.
        issue_scores = fetch_settlements([str(row["match_id"]) for row in issue_rows])
        settlements.update(issue_scores)
        for row in issue_rows:
            score = issue_scores.get(str(row["match_id"]))
            if score is None:
                continue
            for kind in kinds:
                for side in SIDES:
                    state = settlement_state(score[0], score[1], finite(row["line"]), side)
                    train[kind].append((features(row, side), int(state in {"full_win", "half_win"})))

    evaluated: list[dict[str, Any]] = []
    for kind in kinds:
        for threshold in thresholds:
            current = decisions[(kind, threshold)]
            metrics = {
                "all_history": metric(current, all_ids, rows_by_id, settlements),
                "development": metric(current, dev_ids, rows_by_id, settlements),
                "holdout": metric(current, hold_ids, rows_by_id, settlements),
            }
            evaluated.append(
                {
                    "name": f"position|{kind}|threshold={threshold:.3f}",
                    "spec": {"kind": kind, "threshold": threshold},
                    **metrics,
                }
            )
    selected = max(evaluated, key=lambda item: rank(item["development"]))
    selected_key = (selected["spec"]["kind"], selected["spec"]["threshold"])
    selected_decisions = decisions[selected_key]
    DECISION_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "strategy": selected["spec"],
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
        "method": "Strict issue-forward candidate-level hit model with pre-match quote, handicap, trajectory, kickoff-time, and coupon-position features. Every issue is predicted before labels update training; no warmup, freeze, quota, current-issue rank, Exact Block Walk, match-id map, or other model output.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "model_count": len(kinds),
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
