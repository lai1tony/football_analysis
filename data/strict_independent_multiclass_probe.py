from __future__ import annotations

"""Strict issue-forward three-class handicap settlement probe."""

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
    normalized_three_way,
)


REPORT_PATH = ROOT / "strict_independent_multiclass_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_multiclass_decisions_latest.json"
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20


def numeric_tokens(value: Any, limit: int) -> list[float]:
    numbers = [finite(item) for item in re.findall(r"[-+]?\d+(?:\.\d+)?", str(value or ""))]
    return (numbers + [0.0] * limit)[:limit]


def parse_time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value or "").replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def feature_vector(row: Mapping[str, Any]) -> list[float]:
    market = finite(row["market_home"], 0.5)
    aggregate = finite(row["aggregate_market_home"], 0.5)
    vote = finite(row["home_vote_share"], 0.5)
    line = finite(row["line"])
    euro = numeric_tokens(row.get("european_odds_movement_summary"), 9)
    euro_initial = normalized_three_way(euro[:3])
    euro_latest = normalized_three_way(euro[3:6])
    asian = numeric_tokens(row.get("asian_handicap_summary"), 6)
    betting = numeric_tokens(row.get("betting_ratio_summary"), 3)
    trajectory = list(row.get("trajectory_vector") or [])
    traj = (trajectory + [0.0] * 62)[:62]
    stamp = parse_time(row.get("kickoff") or row.get("match_time"))
    hour = (stamp.hour + stamp.minute / 60.0) if stamp else 0.0
    angle = hour / 24.0 * math.tau
    values = [
        market,
        aggregate,
        vote,
        max(market, aggregate, vote),
        min(market, aggregate, vote),
        line,
        abs(line),
        finite(row["home_odds"]),
        finite(row["away_odds"]),
        finite(row["home_odds"]) - finite(row["away_odds"]),
        *euro_initial,
        *euro_latest,
        euro_latest[0] - euro_latest[2],
        *asian,
        *betting,
        *traj,
        math.sin(angle),
        math.cos(angle),
        finite(row["match_no"]) / 20.0,
        float(row["executable"]),
    ]
    return values


def build_model(kind: str) -> Any:
    if kind == "logit":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.08,
                max_iter=1200,
                class_weight="balanced",
                random_state=42,
            ),
        )
    if kind == "extra":
        return ExtraTreesClassifier(
            n_estimators=180,
            max_depth=8,
            min_samples_leaf=12,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    return HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.035,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )


def fit_model(train: list[tuple[list[float], int]], kind: str) -> Any | None:
    if len(train) < 60 or len({label for _values, label in train}) < 3:
        return None
    model = build_model(kind)
    model.fit(
        np.asarray([item[0] for item in train], dtype=float),
        np.asarray([item[1] for item in train], dtype=int),
    )
    return model


def probabilities(model: Any | None, values: list[list[float]]) -> list[dict[int, float]]:
    if model is None:
        return [{0: 0.5, 1: 0.0, 2: 0.5} for _ in values]
    raw = model.predict_proba(np.asarray(values, dtype=float))
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "classes_"):
                classes = list(step.classes_)
    return [
        {int(cls): float(prob) for cls, prob in zip(classes, row)}
        for row in raw
    ]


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
    thresholds = (0.34, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.60, 0.65)
    train: dict[str, list[tuple[list[float], int]]] = {kind: [] for kind in kinds}
    decisions: dict[tuple[str, float], list[dict[str, Any]]] = {
        (kind, threshold): [] for kind in kinds for threshold in thresholds
    }
    settlements: dict[str, tuple[int, int]] = {}

    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        models = {kind: fit_model(train[kind], kind) for kind in kinds}
        current_values = [feature_vector(row) for row in issue_rows]
        model_probs = {kind: probabilities(models[kind], current_values) for kind in kinds}
        for kind in kinds:
            for threshold in thresholds:
                for row, prob in zip(issue_rows, model_probs[kind]):
                    home_probability = prob.get(2, 0.5)
                    away_probability = prob.get(0, 0.5)
                    side = "home" if home_probability >= away_probability else "away"
                    confidence = max(home_probability, away_probability)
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
                            "home_probability": round(home_probability, 8),
                            "away_probability": round(away_probability, 8),
                            "push_probability": round(prob.get(1, 0.0), 8),
                            "confidence": round(confidence, 8),
                            "training_sample_count": len(train[kind]),
                            "history_issue_count": history_issue_count,
                        }
                    )

        # No label enters any model before every current row has been scored.
        issue_scores = fetch_settlements([str(row["match_id"]) for row in issue_rows])
        settlements.update(issue_scores)
        for row in issue_rows:
            score = issue_scores.get(str(row["match_id"]))
            if score is None:
                continue
            state = settlement_state(score[0], score[1], finite(row["line"]), "home")
            label = 2 if state in {"full_win", "half_win"} else 1 if state == "push" else 0
            values = feature_vector(row)
            for kind in kinds:
                train[kind].append((values, label))

    evaluated: list[dict[str, Any]] = []
    for kind in kinds:
        for threshold in thresholds:
            current = decisions[(kind, threshold)]
            evaluated.append(
                {
                    "name": f"multiclass|{kind}|threshold={threshold:.3f}",
                    "spec": {"kind": kind, "threshold": threshold},
                    "all_history": metric(current, all_ids, rows_by_id, settlements),
                    "development": metric(current, dev_ids, rows_by_id, settlements),
                    "holdout": metric(current, hold_ids, rows_by_id, settlements),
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
        "method": "Strict issue-forward three-class model for home-hit, push, and away-hit labels; each issue is fully scored before settlement labels update training. No warmup, freeze, quota, current-issue rank, Exact Block Walk, match-id map, or other model output.",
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
