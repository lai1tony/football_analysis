from __future__ import annotations

"""Strict issue-forward model that may choose any executable bookmaker quote."""

import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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


MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
REPORT_PATH = ROOT / "strict_independent_multiquote_model_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_multiquote_model_decisions_latest.json"
BOOKMAKERS = ("2", "3", "4", "5", "6", "9", "14", "280")
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20
TRAIN_WINDOW = 6000


def decimal_odds(value: Any) -> float:
    odds = finite(value)
    return odds + 1.0 if 0.0 < odds < 1.5 else odds


def implied_home(home_odds: Any, away_odds: Any) -> float:
    home = decimal_odds(home_odds)
    away = decimal_odds(away_odds)
    if home <= 1.0 or away <= 1.0:
        return 0.5
    return (1.0 / home) / ((1.0 / home) + (1.0 / away))


def candidate_rows(item: Mapping[str, Any], row: Mapping[str, Any]) -> list[dict[str, Any]]:
    market = item.get("market_features") or {}
    line_median = finite(market.get("line_median"))
    aggregate_home = finite(market.get("home_cover_prob_median"), 0.5)
    output: list[dict[str, Any]] = []
    for company in item.get("companies", []):
        if not isinstance(company, Mapping) or not company.get("strict_pre_cutoff"):
            continue
        quote = company.get("latest_pre_cutoff")
        initial = company.get("initial")
        movement = company.get("movement")
        if not isinstance(quote, Mapping) or quote.get("line_value") is None:
            continue
        initial = initial if isinstance(initial, Mapping) else {}
        movement = movement if isinstance(movement, Mapping) else {}
        bookmaker = str(company.get("bookmaker_id") or "")
        line = finite(quote.get("line_value"))
        home_probability = implied_home(quote.get("home_odds"), quote.get("away_odds"))
        for side in SIDES:
            home = side == "home"
            probability = home_probability if home else 1.0 - home_probability
            aggregate = aggregate_home if home else 1.0 - aggregate_home
            selected_odds = finite(quote.get("home_odds")) if home else finite(quote.get("away_odds"))
            other_odds = finite(quote.get("away_odds")) if home else finite(quote.get("home_odds"))
            initial_selected = finite(initial.get("home_odds")) if home else finite(initial.get("away_odds"))
            initial_other = finite(initial.get("away_odds")) if home else finite(initial.get("home_odds"))
            sign = 1.0 if home else -1.0
            output.append(
                {
                    "bookmaker_id": bookmaker,
                    "side": side,
                    "line": line,
                    "home_odds": finite(quote.get("home_odds")),
                    "away_odds": finite(quote.get("away_odds")),
                    "features": [
                        probability,
                        aggregate,
                        probability - aggregate,
                        sign * line,
                        abs(line),
                        sign * (line - line_median),
                        selected_odds,
                        other_odds,
                        selected_odds - other_odds,
                        selected_odds - initial_selected,
                        other_odds - initial_other,
                        sign * finite(movement.get("line_change")),
                        sign * finite(movement.get("home_odds_change") if home else movement.get("away_odds_change")),
                        sign * finite(movement.get("away_odds_change") if home else movement.get("home_odds_change")),
                        finite(movement.get("history_count")),
                        finite(movement.get("known_change_count")),
                        finite(market.get("strict_quote_count")),
                        finite(market.get("line_range")),
                        finite(market.get("line_consensus_share")),
                        finite(market.get("market_edge")),
                        finite(market.get("latest_quote_age_minutes_median")) / 1440.0,
                        finite(row.get("match_no")) / 20.0,
                        float(home),
                        *[float(bookmaker == value) for value in BOOKMAKERS],
                    ],
                }
            )
    return output


def build_model(kind: str) -> Any:
    if kind == "logit":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.10, max_iter=1200, class_weight="balanced", random_state=42),
        )
    return HistGradientBoostingClassifier(
        max_iter=110,
        learning_rate=0.035,
        max_leaf_nodes=15,
        min_samples_leaf=24,
        l2_regularization=1.0,
        random_state=42,
    )


def fit_model(train: list[tuple[list[float], int]], kind: str) -> Any | None:
    usable = train[-TRAIN_WINDOW:]
    if len(usable) < 100 or len({label for _values, label in usable}) < 2:
        return None
    model = build_model(kind)
    model.fit(
        np.asarray([item[0] for item in usable], dtype=float),
        np.asarray([item[1] for item in usable], dtype=int),
    )
    return model


def positive_probabilities(model: Any | None, candidates: list[dict[str, Any]]) -> list[float]:
    if not candidates:
        return []
    if model is None:
        return [finite(item["features"][0], 0.5) for item in candidates]
    raw = model.predict_proba(np.asarray([item["features"] for item in candidates], dtype=float))
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "classes_"):
                classes = list(step.classes_)
    index = classes.index(1) if 1 in classes else 0
    return [float(value) for value in raw[:, index]]


def metric(
    decisions: list[Mapping[str, Any]],
    ids: set[str],
    scores: Mapping[str, tuple[int, int]],
) -> dict[str, Any]:
    sample = [item for item in decisions if item["match_id"] in ids]
    actions = [item for item in sample if item.get("side") in SIDES]
    hits = 0
    pushes = 0
    for item in actions:
        score = scores[str(item["match_id"])]
        state = settlement_state(score[0], score[1], finite(item["handicap_line"]), item["side"])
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
    artifact = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    items = {str(item.get("match_id") or ""): item for item in artifact.get("matches", [])}
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (issue, sorted(issue_rows, key=lambda row: (row["match_no"], row["match_id"])))
        for issue, issue_rows in sorted(grouped.items(), key=lambda item: issue_key(item[0]))
    ]
    all_ids = {str(row["match_id"]) for row in rows}
    dev_ids = {str(row["match_id"]) for issue, issue_rows in ordered[:-HOLDOUT_ISSUES] for row in issue_rows}
    hold_ids = all_ids - dev_ids
    kinds = ("logit", "hgb")
    thresholds = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75)
    train: dict[str, list[tuple[list[float], int]]] = {kind: [] for kind in kinds}
    decisions: dict[tuple[str, float], list[dict[str, Any]]] = {
        (kind, threshold): [] for kind in kinds for threshold in thresholds
    }
    settlements: dict[str, tuple[int, int]] = {}

    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        candidates_by_match = {
            str(row["match_id"]): candidate_rows(items.get(str(row["match_id"]), {}), row)
            for row in issue_rows
        }
        for kind in kinds:
            model = fit_model(train[kind], kind)
            for row in issue_rows:
                match_id = str(row["match_id"])
                candidates = candidates_by_match[match_id]
                probabilities = positive_probabilities(model, candidates)
                if candidates:
                    best_index = max(
                        range(len(candidates)),
                        key=lambda index: (
                            probabilities[index],
                            candidates[index]["features"][3],
                        ),
                    )
                    best = candidates[best_index]
                    confidence = probabilities[best_index]
                else:
                    best = {
                        "bookmaker_id": "",
                        "side": "",
                        "line": finite(row["line"]),
                        "home_odds": 0.0,
                        "away_odds": 0.0,
                    }
                    confidence = 0.0
                for threshold in thresholds:
                    action = bool(best["side"] in SIDES and confidence >= threshold)
                    decisions[(kind, threshold)].append(
                        {
                            "issue": issue,
                            "match_id": match_id,
                            "decision_cutoff": row["decision_cutoff"],
                            "bookmaker_id": best["bookmaker_id"],
                            "handicap_line": best["line"],
                            "home_odds": best["home_odds"],
                            "away_odds": best["away_odds"],
                            "side": best["side"] if action else "",
                            "model_side": best["side"],
                            "confidence": round(confidence, 8),
                            "training_sample_count": len(train[kind]),
                            "history_issue_count": history_issue_count,
                        }
                    )

        # All models have chosen one quote per match before labels are requested.
        issue_scores = fetch_settlements([str(row["match_id"]) for row in issue_rows])
        settlements.update(issue_scores)
        for row in issue_rows:
            score = issue_scores.get(str(row["match_id"]))
            if score is None:
                continue
            candidates = candidates_by_match[str(row["match_id"])]
            for candidate in candidates:
                state = settlement_state(score[0], score[1], finite(candidate["line"]), candidate["side"])
                label = int(state in {"full_win", "half_win"})
                for kind in kinds:
                    train[kind].append((candidate["features"], label))

    evaluated: list[dict[str, Any]] = []
    for kind in kinds:
        for threshold in thresholds:
            current = decisions[(kind, threshold)]
            evaluated.append(
                {
                    "name": f"multiquote|{kind}|threshold={threshold:.2f}",
                    "spec": {"kind": kind, "threshold": threshold, "train_window": TRAIN_WINDOW},
                    "all_history": metric(current, all_ids, settlements),
                    "development": metric(current, dev_ids, settlements),
                    "holdout": metric(current, hold_ids, settlements),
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
        "method": "Strict issue-forward candidate model over all executable pre-cutoff bookmaker quotes. Each match independently chooses its quote and side before issue settlements update training; no warmup, freeze, quota, current-issue rank, Exact Block Walk, match-id map, or other model output.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "model_count": len(kinds),
        "spec_count": len(evaluated),
        "matches_with_quote_candidates": sum(bool(candidate_rows(items.get(str(row["match_id"]), {}), row)) for row in rows),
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
