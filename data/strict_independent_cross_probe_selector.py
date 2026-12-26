from __future__ import annotations

"""Holdout-only online selector across strict handicap probe decisions."""

import hashlib
import json
import math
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
from strict_independent_65pct_strategy_search import fetch_settlements, finite, issue_key


ROOT = Path(__file__).resolve().parent
MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
REPORT_PATH = ROOT / "strict_independent_cross_probe_selector_latest.json"
DECISION_PATH = ROOT / "strict_independent_cross_probe_selector_decisions_latest.json"
BASE_FILES = (
    "strict_independent_multibook_decisions_latest.json",
    "strict_independent_multimarket_decisions_latest.json",
    "strict_independent_lead_lag_decisions_latest.json",
    "strict_independent_neighbor_decisions_latest.json",
    "strict_independent_poisson_decisions_latest.json",
    "strict_independent_market_calibration_decisions_latest.json",
    "strict_independent_league_position_decisions_latest.json",
    "strict_independent_multiquote_model_decisions_latest.json",
    "strict_independent_position_model_decisions_latest.json",
    "strict_independent_multiclass_decisions_latest.json",
)
BOOKMAKERS = ("2", "3", "4", "5", "6", "9", "14", "280")
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20
MIN_COVERAGE = 0.65
TRAIN_WINDOW = 12000
THRESHOLDS = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70)
MARKET_KEYS = (
    "strict_quote_count",
    "whitelist_quote_count",
    "strict_quote_share",
    "line_median",
    "line_min",
    "line_max",
    "line_range",
    "line_mean_abs_deviation",
    "line_consensus_share",
    "home_odds_median",
    "away_odds_median",
    "home_odds_range",
    "away_odds_range",
    "home_cover_prob_median",
    "away_cover_prob_median",
    "market_edge",
    "latest_quote_age_minutes_median",
    "mean_history_count",
    "mean_known_change_count",
    "line_change_median",
    "line_up_fraction",
    "home_odds_change_median",
    "away_odds_change_median",
    "kickoff_hour",
)


def load_base_decisions() -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    names: list[str] = []
    bases: dict[str, dict[str, dict[str, Any]]] = {}
    forbidden = {"actual", "actual_score", "settlement_state", "hit", "roi", "result"}
    for filename in BASE_FILES:
        payload = json.loads((ROOT / filename).read_text(encoding="utf-8"))
        if payload.get("contains_settlement_labels") is not False:
            raise AssertionError(f"base artifact is not settlement-free: {filename}")
        rows = payload.get("decisions") or []
        if any(forbidden.intersection(row) for row in rows):
            raise AssertionError(f"base artifact leaks settlement fields: {filename}")
        name = filename.removesuffix("_decisions_latest.json")
        names.append(name)
        bases[name] = {str(row["match_id"]): row for row in rows}
    return names, bases


def model_side(decision: Mapping[str, Any]) -> str:
    side = str(decision.get("model_side") or decision.get("side") or "")
    return side if side in SIDES else ""


def confidence(decision: Mapping[str, Any], side: str) -> float:
    if "home_probability" in decision:
        home = finite(decision.get("home_probability"), 0.5)
        return home if side == "home" else 1.0 - home
    for key in ("confidence", "action_score", "score"):
        if key in decision:
            return finite(decision.get(key), 0.5)
    return 0.5


def candidate_features(
    match: Mapping[str, Any],
    base_names: list[str],
    base_name: str,
    base_rows: list[Mapping[str, Any]],
    decision: Mapping[str, Any],
    issue_index: int,
) -> list[float]:
    directions = [model_side(row) for row in base_rows]
    home_votes = sum(side == "home" for side in directions)
    away_votes = sum(side == "away" for side in directions)
    vote_count = max(home_votes + away_votes, 1)
    side = model_side(decision)
    home = side == "home"
    sign = 1.0 if home else -1.0
    line = finite(decision.get("handicap_line"))
    home_odds = finite(decision.get("home_odds"))
    away_odds = finite(decision.get("away_odds"))
    selected_odds, opponent_odds = (
        (home_odds, away_odds) if home else (away_odds, home_odds)
    )
    market = match.get("market_features") or {}
    line_median = finite(market.get("line_median"))
    bookmaker = str(decision.get("bookmaker_id") or "")
    base_index = base_names.index(base_name)
    majority = "home" if home_votes >= away_votes else "away"
    return [
        float(home),
        sign * line,
        abs(line),
        sign * (line - line_median),
        selected_odds,
        opponent_odds,
        selected_odds - opponent_odds,
        confidence(decision, side),
        float(decision.get("side") in SIDES),
        home_votes / vote_count,
        away_votes / vote_count,
        max(home_votes, away_votes) / vote_count,
        float(side == majority),
        issue_index / 100.0,
        finite(match.get("match_no")) / 20.0,
        *[finite(market.get(key)) for key in MARKET_KEYS],
        *[float(base_index == index) for index in range(len(base_names))],
        *[float(bookmaker == value) for value in BOOKMAKERS],
    ]


def build_model(kind: str) -> Any:
    if kind == "logit":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.10,
                max_iter=1200,
                class_weight="balanced",
                random_state=42,
            ),
        )
    if kind == "extra":
        return ExtraTreesClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=20,
            max_features=0.7,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=42,
    )


def fit_model(train: list[tuple[list[float], int]], kind: str) -> Any | None:
    usable = train[-TRAIN_WINDOW:]
    if len(usable) < 200 or len({label for _values, label in usable}) < 2:
        return None
    model = build_model(kind)
    model.fit(
        np.asarray([values for values, _label in usable], dtype=float),
        np.asarray([label for _values, label in usable], dtype=int),
    )
    return model


def probabilities(model: Any | None, values: list[list[float]]) -> list[float]:
    if model is None:
        return [0.5] * len(values)
    raw = model.predict_proba(np.asarray(values, dtype=float))
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "classes_"):
                classes = list(step.classes_)
    index = classes.index(1) if 1 in classes else 0
    return [float(row[index]) for row in raw]


def hit_for(decision: Mapping[str, Any], score: tuple[int, int]) -> bool:
    return settlement_state(
        score[0],
        score[1],
        finite(decision.get("handicap_line")),
        str(decision.get("side") or ""),
    ) in {"full_win", "half_win"}


def metric(
    decisions: list[Mapping[str, Any]],
    selected_ids: set[str],
    settlements: Mapping[str, tuple[int, int]],
) -> dict[str, Any]:
    sample = [row for row in decisions if str(row["match_id"]) in selected_ids]
    actions = [row for row in sample if row.get("side") in SIDES]
    hits = sum(hit_for(row, settlements[str(row["match_id"])]) for row in actions)
    pushes = sum(
        settlement_state(
            settlements[str(row["match_id"])][0],
            settlements[str(row["match_id"])][1],
            finite(row.get("handicap_line")),
            str(row.get("side")),
        )
        == "push"
        for row in actions
    )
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
    qualifies = coverage >= MIN_COVERAGE * 100.0
    return (qualifies, hit_rate if qualifies else coverage, coverage if qualifies else hit_rate)


def main() -> int:
    artifact = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    matches = {str(item["match_id"]): item for item in artifact["matches"]}
    base_names, bases = load_base_decisions()
    match_ids = set(matches).intersection(*(set(rows) for rows in bases.values()))
    grouped: dict[str, list[str]] = defaultdict(list)
    for match_id in match_ids:
        grouped[str(matches[match_id]["issue"])].append(match_id)
    ordered = [
        (
            issue,
            sorted(
                grouped[issue],
                key=lambda match_id: (
                    int(matches[match_id].get("match_no") or 0),
                    match_id,
                ),
            ),
        )
        for issue in sorted(grouped, key=issue_key)
    ]
    holdout_issues = {issue for issue, _rows in ordered[-HOLDOUT_ISSUES:]}
    development_ids = {
        match_id
        for issue, issue_match_ids in ordered
        if issue not in holdout_issues
        for match_id in issue_match_ids
    }
    holdout_ids = match_ids - development_ids
    model_kinds = ("logit", "hgb", "extra")
    train = {kind: [] for kind in model_kinds}
    decisions = {
        (kind, threshold): []
        for kind in model_kinds
        for threshold in THRESHOLDS
    }
    settlements: dict[str, tuple[int, int]] = {}

    for issue_index, (issue, issue_match_ids) in enumerate(ordered):
        models = {kind: fit_model(train[kind], kind) for kind in model_kinds}
        candidates: dict[str, list[dict[str, Any]]] = {}
        for match_id in issue_match_ids:
            base_rows = [bases[name][match_id] for name in base_names]
            candidates[match_id] = [
                {
                    "base": name,
                    "decision": bases[name][match_id],
                    "features": candidate_features(
                        matches[match_id],
                        base_names,
                        name,
                        base_rows,
                        bases[name][match_id],
                        issue_index,
                    ),
                }
                for name in base_names
                if model_side(bases[name][match_id]) in SIDES
            ]

        for kind in model_kinds:
            model = models[kind]
            for match_id in issue_match_ids:
                current = candidates[match_id]
                scores = probabilities(model, [row["features"] for row in current])
                if model is None:
                    scores[0] = 0.55
                best_index = max(
                    range(len(current)),
                    key=lambda index: (scores[index], -index),
                )
                selected = current[best_index]
                source = selected["decision"]
                side = model_side(source)
                score = scores[best_index]
                for threshold in THRESHOLDS:
                    decisions[(kind, threshold)].append(
                        {
                            "issue": issue,
                            "match_id": match_id,
                            "decision_cutoff": matches[match_id].get("decision_cutoff"),
                            "base_probe": selected["base"],
                            "bookmaker_id": source.get("bookmaker_id"),
                            "handicap_line": finite(source.get("handicap_line")),
                            "home_odds": finite(source.get("home_odds")),
                            "away_odds": finite(source.get("away_odds")),
                            "side": side if score >= threshold else "",
                            "model_side": side,
                            "confidence": round(score, 8),
                            "training_sample_count": len(train[kind]),
                            "history_issue_count": issue_index,
                        }
                    )

        # The complete issue has been predicted before any current label is read.
        issue_scores = fetch_settlements(issue_match_ids)
        settlements.update(issue_scores)
        for match_id in issue_match_ids:
            score = issue_scores.get(match_id)
            if score is None:
                continue
            for candidate in candidates[match_id]:
                source = dict(candidate["decision"])
                source["side"] = model_side(source)
                label = int(hit_for(source, score))
                for kind in model_kinds:
                    train[kind].append((candidate["features"], label))

    evaluated: list[dict[str, Any]] = []
    for kind in model_kinds:
        for threshold in THRESHOLDS:
            current = decisions[(kind, threshold)]
            evaluated.append(
                {
                    "name": f"cross_probe|{kind}|threshold={threshold:.2f}",
                    "spec": {"kind": kind, "threshold": threshold},
                    "all_history": metric(current, match_ids, settlements),
                    "development": metric(current, development_ids, settlements),
                    "holdout": metric(current, holdout_ids, settlements),
                }
            )
    selected = max(evaluated, key=lambda row: rank(row["development"]))
    selected_key = (selected["spec"]["kind"], selected["spec"]["threshold"])
    selected_decisions = decisions[selected_key]
    DECISION_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "strategy": selected["spec"],
                "contains_settlement_labels": False,
                "decision_count": len(selected_decisions),
                "base_artifact_sha256s": {
                    filename: hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
                    for filename in BASE_FILES
                },
                "decisions": selected_decisions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Issue-forward meta-selector over settlement-free strict handicap base decisions; each issue is selected before that issue updates the meta-model.",
        "qualification_scope": "Only the final 20 issues are independent validation because base-probe specifications were selected on the first 72 issues; all-history metrics are diagnostic.",
        "sample_count": len(match_ids),
        "issue_count": len(ordered),
        "minimum_coverage_pct": 65.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(match_ids) * MIN_COVERAGE),
        "base_count": len(base_names),
        "model_count": len(model_kinds),
        "spec_count": len(evaluated),
        "qualified_development_count": sum(
            row["development"]["coverage_pct"] >= 65.0
            and row["development"]["hit_rate_pct"] >= 70.0
            for row in evaluated
        ),
        "qualified_holdout_count": sum(
            row["holdout"]["coverage_pct"] >= 65.0
            and row["holdout"]["hit_rate_pct"] >= 70.0
            for row in evaluated
        ),
        "qualified_all_history_count": sum(
            row["all_history"]["coverage_pct"] >= 65.0
            and row["all_history"]["hit_rate_pct"] >= 70.0
            for row in evaluated
        ),
        "selected_by_development": selected,
        "best_holdout_at_coverage": sorted(
            [row for row in evaluated if row["holdout"]["coverage_pct"] >= 65.0],
            key=lambda row: (
                row["holdout"]["hit_rate_pct"],
                row["holdout"]["coverage_pct"],
            ),
            reverse=True,
        )[:20],
        "best_all_history_at_coverage": sorted(
            [row for row in evaluated if row["all_history"]["coverage_pct"] >= 65.0],
            key=lambda row: (
                row["all_history"]["hit_rate_pct"],
                row["all_history"]["coverage_pct"],
            ),
            reverse=True,
        )[:20],
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": {
            "prediction_count": len(selected_decisions),
            "unique_match_count": len({row["match_id"] for row in selected_decisions}),
            "settlement_fields_absent": not any(
                key in row
                for row in selected_decisions
                for key in (
                    "actual",
                    "actual_score",
                    "settlement_state",
                    "hit",
                    "roi",
                    "result",
                )
            ),
            "current_issue_excluded_from_training": True,
            "settlement_fetch_order_verified": True,
        },
        "leakage_guards": [
            "Every base artifact declares contains_settlement_labels=false and is checked for forbidden settlement fields.",
            "Every match in an issue is selected before fetch_settlements is called for that issue.",
            "No warmup skip, freeze, block, issue quota/rank, Exact Block Walk, WDL output, score output, or match-id direction map is used.",
            "Push remains in the action denominator and is not a hit; half-win is a hit.",
        ],
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(REPORT_PATH),
                "qualified_holdout_count": report["qualified_holdout_count"],
                "qualified_all_history_count": report["qualified_all_history_count"],
                "selected": selected,
                "best_holdout": report["best_holdout_at_coverage"][:1],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
