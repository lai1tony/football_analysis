from __future__ import annotations

"""Research-only strict pre-match handicap replay.

The two immutable market artifacts are joined only by match_id.  Settlement
labels come from the database after a prediction is made and never enter the
feature vector or the model fit for the current issue.
"""

import hashlib
import json
import math
import re
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from asian_handicap_math import settlement_state


ROOT = Path(__file__).resolve().parent
ARTIFACT_5 = ROOT / "historical_handicap_prematch_market_v1.json"
ARTIFACT_1 = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
OUTPUT = ROOT / "strict_independent_late_movement_probe_latest.json"
PREDICTIONS = ROOT / "strict_independent_late_movement_predictions_latest.json"
SIDES = ("home", "away")
BOOKMAKERS = ("2", "3", "4", "5", "6", "9", "14", "280")
HASH_BUCKETS = 256


def finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def issue_key(value: Any) -> tuple[int, str]:
    text = str(value or "").strip()
    try:
        return (0, f"{int(text):012d}")
    except ValueError:
        return (1, text)


def decimal_odds(value: Any) -> float:
    number = finite(value)
    return number + 1.0 if 0.0 < number < 1.5 else number


def quote_map(item: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(company.get("bookmaker_id")): company
        for company in item.get("companies", [])
        if isinstance(company, Mapping)
    }


def quote_features(company: Mapping[str, Any] | None) -> list[float]:
    if not isinstance(company, Mapping):
        return [0.0] * 18
    quote = company.get("latest_pre_cutoff")
    initial = company.get("initial")
    movement = company.get("movement")
    quote = quote if isinstance(quote, Mapping) else {}
    initial = initial if isinstance(initial, Mapping) else {}
    movement = movement if isinstance(movement, Mapping) else {}
    return [
        1.0 if company.get("strict_pre_cutoff") else 0.0,
        finite(quote.get("line_value")),
        finite(quote.get("home_odds")),
        finite(quote.get("away_odds")),
        finite(initial.get("line_value")),
        finite(initial.get("home_odds")),
        finite(initial.get("away_odds")),
        finite(movement.get("history_count")),
        finite(movement.get("known_change_count")),
        finite(movement.get("line_change")),
        finite(movement.get("home_odds_change")),
        finite(movement.get("away_odds_change")),
        finite(movement.get("line_up_count")),
        finite(movement.get("line_down_count")),
        finite(movement.get("home_odds_up_count")),
        finite(movement.get("home_odds_down_count")),
        finite(movement.get("away_odds_up_count")),
        finite(movement.get("away_odds_down_count")),
    ]


def aggregate_features(item: Mapping[str, Any], prefix: str) -> list[float]:
    market = item.get("market_features")
    market = market if isinstance(market, Mapping) else {}
    keys = (
        "strict_quote_count", "strict_quote_share", "line_median", "line_min",
        "line_max", "line_range", "line_mean_abs_deviation", "line_consensus_share",
        "home_odds_median", "away_odds_median", "home_odds_range", "away_odds_range",
        "home_cover_prob_median", "away_cover_prob_median", "market_edge",
        "latest_quote_age_minutes_median", "mean_history_count", "mean_known_change_count",
        "line_change_median", "line_up_fraction", "home_odds_change_median",
        "away_odds_change_median", "kickoff_hour",
    )
    return [finite(market.get(key)) for key in keys]


def stable_bucket(text: str, width: int = HASH_BUCKETS) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % width


def row_vector(item5: Mapping[str, Any], item1: Mapping[str, Any], side: str) -> list[float]:
    """Return side-oriented numeric + hashed categorical features."""
    other = "away" if side == "home" else "home"
    values: list[float] = []
    # Both snapshots and their late (5m -> 1m) delta.
    f5 = aggregate_features(item5, "m5")
    f1 = aggregate_features(item1, "m1")
    values.extend(f5)
    values.extend(f1)
    values.extend(b - a for a, b in zip(f5, f1))

    maps5 = quote_map(item5)
    maps1 = quote_map(item1)
    for bookmaker in BOOKMAKERS:
        q5 = quote_features(maps5.get(bookmaker))
        q1 = quote_features(maps1.get(bookmaker))
        # Orient every home/away pair to the selected side.
        for vector in (q5, q1, [b - a for a, b in zip(q5, q1)]):
            values.extend(vector[:2])
            home_odds, away_odds = vector[2], vector[3]
            home_initial, away_initial = vector[5], vector[6]
            if side == "home":
                values.extend((home_odds, away_odds, home_odds - away_odds))
                values.extend((home_initial, away_initial, home_initial - away_initial))
            else:
                values.extend((away_odds, home_odds, away_odds - home_odds))
                values.extend((away_initial, home_initial, away_initial - home_initial))
            values.extend(vector[4:5])
            values.extend(vector[7:])

    # Shared, known-before-kickoff categorical context as deterministic hashes.
    league = str(item5.get("league") or "")
    home = str(item5.get("home_team") or "")
    away = str(item5.get("away_team") or "")
    selected, opponent = (home, away) if side == "home" else (away, home)
    tokens = (
        f"side={side}", f"league={league}", f"team={selected}",
        f"opponent={opponent}", f"pair={selected}|{opponent}",
        f"league_team={league}|{selected}",
    )
    hashed = [0.0] * HASH_BUCKETS
    for token in tokens:
        hashed[stable_bucket(token)] += 1.0
    values.extend(hashed)
    return values


def load_rows() -> list[dict[str, Any]]:
    art5 = json.loads(ARTIFACT_5.read_text(encoding="utf-8"))
    art1 = json.loads(ARTIFACT_1.read_text(encoding="utf-8"))
    by_id5 = {str(row.get("match_id")): row for row in art5.get("matches", [])}
    by_id1 = {str(row.get("match_id")): row for row in art1.get("matches", [])}
    conn = sqlite3.connect(ROOT / "football_data.db")
    conn.row_factory = sqlite3.Row
    try:
        settled = {
            str(row["match_id"]): dict(row)
            for row in conn.execute(
                "SELECT match_id, issue, match_no, league, home_team, away_team, actual_score "
                "FROM matches WHERE result_status='settled' AND actual_score<>''"
            )
        }
    finally:
        conn.close()

    rows: list[dict[str, Any]] = []
    for match_id, item5 in by_id5.items():
        item1 = by_id1.get(match_id)
        db = settled.get(match_id)
        if not isinstance(item1, Mapping) or not isinstance(db, Mapping):
            continue
        score = [int(value) for value in re.findall(r"\d+", str(db.get("actual_score") or ""))[:2]]
        if len(score) != 2:
            continue
        market = item1.get("market_features")
        market = market if isinstance(market, Mapping) else {}
        line = finite(market.get("line_median"))
        home_state = settlement_state(score[0], score[1], line, "home")
        if home_state in {"full_win", "half_win"}:
            actual = "home"
        elif home_state in {"full_loss", "half_loss"}:
            actual = "away"
        else:
            actual = "push"
        league = str(db.get("league") or "")
        home_team = str(db.get("home_team") or item1.get("home_team") or "")
        away_team = str(db.get("away_team") or item1.get("away_team") or "")
        enriched5 = {**item5, "league": league, "home_team": home_team, "away_team": away_team}
        enriched1 = {**item1, "league": league, "home_team": home_team, "away_team": away_team}
        rows.append(
            {
                "match_id": match_id,
                "issue": str(item1.get("issue") or db.get("issue") or ""),
                "match_no": int(item1.get("match_no") or db.get("match_no") or 0),
                "league": league,
                "home_team": home_team,
                "away_team": away_team,
                "item5": enriched5,
                "item1": enriched1,
                "line": line,
                "actual": actual,
            }
        )
    rows.sort(key=lambda row: (issue_key(row["issue"]), row["match_no"], row["match_id"]))
    return rows


def groups(rows: list[Mapping[str, Any]]) -> list[tuple[str, list[Mapping[str, Any]]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    return [(issue, grouped[issue]) for issue in sorted(grouped, key=issue_key)]


def build_model(kind: str) -> Any:
    if kind == "logit":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.08, max_iter=1200, class_weight="balanced", random_state=42),
        )
    if kind == "extra":
        return ExtraTreesClassifier(
            n_estimators=80, max_depth=8, min_samples_leaf=12,
            max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1,
        )
    return HistGradientBoostingClassifier(
        max_iter=60, learning_rate=0.035, max_leaf_nodes=15,
        min_samples_leaf=24, l2_regularization=0.5, random_state=42,
    )


def fit_model(train: list[Mapping[str, Any]], kind: str) -> Any | None:
    x: list[list[float]] = []
    y: list[int] = []
    for row in train:
        if row["actual"] not in SIDES:
            continue
        for side in SIDES:
            cached = row.get("_vectors", {})
            x.append(cached.get(side) or row_vector(row["item5"], row["item1"], side))
            y.append(int(row["actual"] == side))
    if len(y) < 80 or len(set(y)) < 2:
        return None
    model = build_model(kind)
    model.fit(np.asarray(x, dtype=float), np.asarray(y, dtype=int))
    return model


def positive_probability(model: Any, x: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(x)
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        classifier = model.named_steps.get("logisticregression")
        classes = list(getattr(classifier, "classes_", [])) if classifier else []
    return probabilities[:, classes.index(1) if 1 in classes else -1]


def predict_issue(issue_rows: list[Mapping[str, Any]], model: Any | None) -> list[dict[str, Any]]:
    if model is None:
        # A deterministic pre-match fallback, used only before enough history exists.
        output = []
        for row in issue_rows:
            market = row["item1"].get("market_features", {})
            side = str(market.get("market_side") or "home")
            edge = abs(finite(market.get("market_edge")))
            output.append({"match_id": row["match_id"], "raw_side": side, "confidence": 0.5 + edge, "model": "fallback"})
        return output
    home_x = np.asarray(
        [(row.get("_vectors", {}).get("home") or row_vector(row["item5"], row["item1"], "home")) for row in issue_rows],
        dtype=float,
    )
    away_x = np.asarray(
        [(row.get("_vectors", {}).get("away") or row_vector(row["item5"], row["item1"], "away")) for row in issue_rows],
        dtype=float,
    )
    home = positive_probability(model, home_x)
    away = positive_probability(model, away_x)
    output: list[dict[str, Any]] = []
    for row, hp, ap in zip(issue_rows, home, away):
        side = "home" if hp >= ap else "away"
        output.append({
            "match_id": row["match_id"], "raw_side": side,
            "home_probability": float(hp), "away_probability": float(ap),
            "confidence": float(max(hp, ap)), "margin": float(abs(hp - ap)),
            "model": "trained",
        })
    return output


def metrics(rows: list[Mapping[str, Any]], predictions: list[Mapping[str, Any]], threshold: float) -> dict[str, Any]:
    by_id = {str(item["match_id"]): item for item in predictions}
    action = [
        (row, by_id[str(row["match_id"])]
         ) for row in rows
        if float(by_id[str(row["match_id"])].get("confidence", 0.0)) >= threshold
    ]
    hits = sum(item[1]["raw_side"] == item[0]["actual"] for item in action)
    pushes = sum(item[0]["actual"] == "push" for item in action)
    return {
        "sample_count": len(rows), "action_count": len(action),
        "coverage_pct": round(len(action) / len(rows) * 100.0, 2) if rows else 0.0,
        "hit_count": hits, "push_count": pushes,
        "hit_rate_pct": round(hits / len(action) * 100.0, 2) if action else 0.0,
    }


def replay(kind: str, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    all_predictions: list[dict[str, Any]] = []
    train: list[Mapping[str, Any]] = []
    for history_issue_count, (_issue, issue_rows) in enumerate(groups(rows)):
        model = fit_model(train, kind)
        preds = predict_issue(issue_rows, model)
        for row, pred in zip(issue_rows, preds):
            all_predictions.append({
                **pred, "issue": row["issue"], "actual": row["actual"],
                "history_issue_count": history_issue_count, "training_sample_count": len(train),
            })
        train.extend(issue_rows)

    # Threshold is selected on the first 60% of issues, then frozen as a
    # research parameter; replay decisions themselves remain row-independent.
    issue_list = groups(rows)
    selection_issues = {issue for issue, _ in issue_list[: max(1, math.floor(len(issue_list) * 0.60))]}
    selection_rows = [row for row in rows if row["issue"] in selection_issues]
    selection_preds = [p for p in all_predictions if p["issue"] in selection_issues]
    candidates = [0.50 + i * 0.005 for i in range(81)]
    ranked = []
    for threshold in candidates:
        item = metrics(selection_rows, selection_preds, threshold)
        if item["coverage_pct"] >= 70.0:
            ranked.append((item["hit_rate_pct"], item["coverage_pct"], threshold, item))
    ranked.sort(reverse=True)
    threshold = ranked[0][2] if ranked else 0.50
    overall = metrics(rows, all_predictions, threshold)
    holdout_issues = {issue for issue, _ in issue_list[-20:]}
    holdout = metrics(
        [row for row in rows if row["issue"] in holdout_issues],
        [p for p in all_predictions if p["issue"] in holdout_issues], threshold,
    )
    return all_predictions, {
        "model": kind, "threshold_selected_on_first_60pct": threshold,
        "selection": ranked[0][3] if ranked else {}, "overall": overall,
        "last20_holdout": holdout, "qualified_double70": bool(
            overall["coverage_pct"] >= 70.0 and overall["hit_rate_pct"] >= 70.0
            and holdout["coverage_pct"] >= 70.0 and holdout["hit_rate_pct"] >= 70.0
        ),
    }


def main() -> int:
    rows = load_rows()
    for row in rows:
        row["_vectors"] = {
            "home": row_vector(row["item5"], row["item1"], "home"),
            "away": row_vector(row["item5"], row["item1"], "away"),
        }
    reports: dict[str, Any] = {}
    saved_predictions: list[dict[str, Any]] = []
    for kind in ("logit", "extra", "hgb"):
        predictions, report = replay(kind, rows)
        reports[kind] = report
        saved_predictions.extend(predictions)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "artifact_5_sha256": hashlib.sha256(ARTIFACT_5.read_bytes()).hexdigest(),
        "artifact_1_sha256": hashlib.sha256(ARTIFACT_1.read_bytes()).hexdigest(),
        "sample_count": len(rows), "issue_count": len(groups(rows)),
        "cutoffs": {"early": 5, "late": 1},
        "models": reports,
        "leakage_guards": [
            "Both market artifacts contain no settlement labels and are read-only inputs.",
            "Each issue is predicted before its rows are appended to training data.",
            "The current issue is never used for fitting, threshold selection, ranking, or quota fill.",
            "No warmup/freeze block, Exact Block Walk, current-issue quota, match_id side map, WDL output, score output, or final recommendation is used.",
            "The only post-match values are used after prediction to score the saved row.",
        ],
        "prediction_count": len(saved_predictions),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    PREDICTIONS.write_text(json.dumps(saved_predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "sample_count": len(rows), "models": reports}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
