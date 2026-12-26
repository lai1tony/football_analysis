"""Strict issue-forward handicap search using pre-match market and known-at values."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from asian_handicap_math import settlement_state
from historical_transfermarkt_value_coverage import find_forbidden_field
from strict_independent_65pct_strategy_search import (
    execution_quote,
    finite,
    issue_key,
    market_vector,
    normalized_probability,
)


ROOT = Path(__file__).resolve().parent
MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
VALUE_PATH = ROOT / "historical_transfermarkt_value_coverage_v1.json"
DB_PATH = ROOT / "football_data.db"
DECISION_PATH = ROOT / "strict_independent_market_value_decisions_latest.json"
REPORT_PATH = ROOT / "strict_independent_market_value_strategy_search_latest.json"
HOLDOUT_ISSUES = 20
MIN_COVERAGE = 0.65
TARGET_HIT_RATE = 0.70
MODEL_NAMES = (
    "market",
    "value",
    "market_value25",
    "market_value50",
    "logit",
    "extra",
    "hist",
    "logit_market50",
    "extra_market50",
    "hist_market50",
)
TRAINED_MODEL_NAMES = ("logit", "extra", "hist")
TARGET_SHARES = (0.65, 0.70, 0.75, 0.85, 1.0)


def parse_score(value: Any) -> tuple[int, int] | None:
    parts = str(value or "").strip().split("-")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clamp_probability(value: float) -> float:
    return min(0.999, max(0.001, float(value)))


def _value_probability(home_value: int, away_value: int) -> float:
    total = home_value + away_value
    return home_value / total if total > 0 else 0.5


def load_rows(
    market_path: Path = MARKET_PATH,
    value_path: Path = VALUE_PATH,
) -> list[dict[str, Any]]:
    market = json.loads(market_path.read_text(encoding="utf-8"))
    values = json.loads(value_path.read_text(encoding="utf-8"))
    if market.get("contains_settlement_labels") is not False:
        raise AssertionError("market artifact is not label-free")
    if values.get("contains_settlement_labels") is not False:
        raise AssertionError("value artifact is not label-free")
    forbidden = find_forbidden_field(values)
    if forbidden:
        raise AssertionError(f"value artifact contains forbidden field: {forbidden}")
    value_rows = {str(row["match_id"]): row for row in values.get("rows", [])}
    rows: list[dict[str, Any]] = []
    for item in market.get("matches", []):
        match_id = str(item.get("match_id") or "")
        value_row = value_rows.get(match_id)
        if value_row is None:
            raise ValueError(f"missing value row for match {match_id}")
        vector, aggregate_home, home_vote_share = market_vector(item)
        bookmaker_id, quote = execution_quote(item)
        quote = quote if isinstance(quote, Mapping) else {}
        executable = bool(bookmaker_id)
        market_home = (
            normalized_probability(quote.get("home_odds"), quote.get("away_odds"))
            if executable
            else aggregate_home
        )
        value_features = value_row.get("value_features") or {}
        home_value = int(value_features.get("home_top18_value_eur") or 0)
        away_value = int(value_features.get("away_top18_value_eur") or 0)
        value_available = bool(value_features.get("available"))
        value_home = _value_probability(home_value, away_value) if value_available else market_home
        home_count = int(value_features.get("home_player_count") or 0)
        away_count = int(value_features.get("away_player_count") or 0)
        home_top1 = int(value_features.get("home_top1_value_eur") or 0)
        away_top1 = int(value_features.get("away_top1_value_eur") or 0)
        home_top3 = int(value_features.get("home_top3_value_eur") or 0)
        away_top3 = int(value_features.get("away_top3_value_eur") or 0)
        home_top5 = int(value_features.get("home_top5_value_eur") or 0)
        away_top5 = int(value_features.get("away_top5_value_eur") or 0)
        home_mean = int(value_features.get("home_mean_value_eur") or 0)
        away_mean = int(value_features.get("away_mean_value_eur") or 0)
        home_median = int(value_features.get("home_median_value_eur") or 0)
        away_median = int(value_features.get("away_median_value_eur") or 0)
        home_prior_count = int(value_features.get("home_prior180_player_count") or 0)
        away_prior_count = int(value_features.get("away_prior180_player_count") or 0)
        home_change = float(value_features.get("home_value_change_180d") or 0.0)
        away_change = float(value_features.get("away_value_change_180d") or 0.0)
        home_rising = float(value_features.get("home_rising_player_share_180d") or 0.0)
        away_rising = float(value_features.get("away_rising_player_share_180d") or 0.0)
        home_falling = float(value_features.get("home_falling_player_share_180d") or 0.0)
        away_falling = float(value_features.get("away_falling_player_share_180d") or 0.0)
        home_mean_age = float(value_features.get("home_mean_valuation_age_days") or 0.0)
        away_mean_age = float(value_features.get("away_mean_valuation_age_days") or 0.0)
        home_max_age = float(value_features.get("home_max_valuation_age_days") or 0.0)
        away_max_age = float(value_features.get("away_max_valuation_age_days") or 0.0)
        line = finite(quote.get("line_value")) if executable else finite(
            (item.get("market_features") or {}).get("line_median")
        )
        log_ratio = math.log((home_value + 1.0) / (away_value + 1.0)) if value_available else 0.0
        features = [
            *vector,
            line,
            finite(quote.get("home_odds")),
            finite(quote.get("away_odds")),
            market_home,
            aggregate_home,
            home_vote_share,
            max(home_vote_share, 1.0 - home_vote_share),
            float(value_available),
            max(-5.0, min(5.0, log_ratio)),
            value_home,
            math.log1p(home_value + away_value) / 20.0,
            min(home_count, 18) / 18.0,
            min(away_count, 18) / 18.0,
            max(-1.0, min(1.0, (home_count - away_count) / 18.0)),
            max(-5.0, min(5.0, math.log((home_top1 + 1.0) / (away_top1 + 1.0))))
            if value_available
            else 0.0,
            max(-5.0, min(5.0, math.log((home_top3 + 1.0) / (away_top3 + 1.0))))
            if value_available
            else 0.0,
            max(-5.0, min(5.0, math.log((home_top5 + 1.0) / (away_top5 + 1.0))))
            if value_available
            else 0.0,
            max(-5.0, min(5.0, math.log((home_mean + 1.0) / (away_mean + 1.0))))
            if value_available
            else 0.0,
            max(-5.0, min(5.0, math.log((home_median + 1.0) / (away_median + 1.0))))
            if value_available
            else 0.0,
            home_top1 / home_value if home_value > 0 else 0.0,
            away_top1 / away_value if away_value > 0 else 0.0,
            home_top3 / home_value if home_value > 0 else 0.0,
            away_top3 / away_value if away_value > 0 else 0.0,
            min(home_prior_count, 18) / 18.0,
            min(away_prior_count, 18) / 18.0,
            max(-2.0, min(5.0, home_change)),
            max(-2.0, min(5.0, away_change)),
            max(-4.0, min(4.0, home_change - away_change)),
            home_rising,
            away_rising,
            home_rising - away_rising,
            home_falling,
            away_falling,
            home_falling - away_falling,
            min(home_mean_age, 1095.0) / 1095.0,
            min(away_mean_age, 1095.0) / 1095.0,
            max(-1.0, min(1.0, (home_mean_age - away_mean_age) / 1095.0)),
            min(home_max_age, 1095.0) / 1095.0,
            min(away_max_age, 1095.0) / 1095.0,
            float(str(value_row.get("competition_class")) == "national"),
        ]
        rows.append(
            {
                "match_id": match_id,
                "issue": str(item.get("issue") or value_row.get("issue") or ""),
                "match_no": int(item.get("match_no") or value_row.get("match_no") or 0),
                "league": str(value_row.get("league") or ""),
                "home_team": str(value_row.get("home_team") or item.get("home_team") or ""),
                "away_team": str(value_row.get("away_team") or item.get("away_team") or ""),
                "decision_cutoff": str(item.get("decision_cutoff") or ""),
                "bookmaker_id": bookmaker_id,
                "line": line,
                "executable": executable,
                "market_home": _clamp_probability(market_home),
                "value_home": _clamp_probability(value_home),
                "value_available": value_available,
                "home_value_eur": home_value,
                "away_value_eur": away_value,
                "home_player_count": home_count,
                "away_player_count": away_count,
                "features": features,
            }
        )
    if len(rows) != 1344 or len({row["match_id"] for row in rows}) != 1344:
        raise AssertionError("expected 1344 unique target rows")
    if sum(row["value_available"] for row in rows) != int(
        values["coverage_audit"]["selected_value_feature_matches"]
    ):
        raise AssertionError("value availability does not match the audited artifact")
    rows.sort(key=lambda row: (issue_key(row["issue"]), row["match_no"], row["match_id"]))
    return rows


def build_specs(model_names: Iterable[str] = MODEL_NAMES) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for model in model_names:
        for target_share in TARGET_SHARES:
            specs.append(
                {
                    "name": f"market_value|{model}|all|share{target_share:.2f}",
                    "model": model,
                    "gate": "all",
                    "target_share": target_share,
                }
            )
        specs.append(
            {
                "name": f"market_value|{model}|value_only|share1.00",
                "model": model,
                "gate": "value_only",
                "target_share": 1.0,
            }
        )
    return specs


def prior_threshold(scores: list[float], target_share: float) -> float:
    if target_share >= 1.0 or not scores:
        return 0.0
    ordered = sorted(scores)
    index = max(0, min(len(ordered) - 1, int((1.0 - target_share) * len(ordered))))
    return ordered[index]


def _fit_models(
    train_x: list[list[float]],
    train_y: list[int],
    names: Iterable[str],
) -> dict[str, Any]:
    if len(train_y) < 40 or len(set(train_y)) < 2:
        return {}
    x = np.asarray(train_x, dtype=float)
    y = np.asarray(train_y, dtype=int)
    fitted: dict[str, Any] = {}
    for name in names:
        if name == "logit":
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.35, max_iter=1000, random_state=20260727),
            )
        elif name == "extra" and len(train_y) >= 80:
            model = ExtraTreesClassifier(
                n_estimators=80,
                max_depth=8,
                min_samples_leaf=12,
                max_features="sqrt",
                random_state=20260727,
                n_jobs=-1,
            )
        elif name == "hist" and len(train_y) >= 80:
            model = HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=20260727,
            )
        else:
            continue
        model.fit(x, y)
        fitted[name] = model
    return fitted


def _trained_probability(model: Any, rows: list[Mapping[str, Any]]) -> list[float]:
    if model is None:
        return [float(row["market_home"]) for row in rows]
    probabilities = model.predict_proba(np.asarray([row["features"] for row in rows], dtype=float))
    classes = list(model.classes_ if hasattr(model, "classes_") else model[-1].classes_)
    home_index = classes.index(1)
    return [_clamp_probability(float(row[home_index])) for row in probabilities]


def _issue_probabilities(
    rows: list[Mapping[str, Any]],
    train_x: list[list[float]],
    train_y: list[int],
    trained_model_names: Iterable[str],
) -> dict[str, list[float]]:
    fitted = _fit_models(train_x, train_y, trained_model_names)
    market = [float(row["market_home"]) for row in rows]
    value = [float(row["value_home"]) for row in rows]
    form = [float(row.get("form_home", row["market_home"])) for row in rows]
    elo = [float(row.get("elo_home", row["market_home"])) for row in rows]
    output = {
        "market": market,
        "value": value,
        "form": form,
        "elo": elo,
        "market_value25": [_clamp_probability(0.75 * m + 0.25 * v) for m, v in zip(market, value)],
        "market_value50": [_clamp_probability(0.50 * m + 0.50 * v) for m, v in zip(market, value)],
        "market_form25": [_clamp_probability(0.75 * m + 0.25 * f) for m, f in zip(market, form)],
        "market_form50": [_clamp_probability(0.50 * m + 0.50 * f) for m, f in zip(market, form)],
        "market_elo50": [_clamp_probability(0.50 * m + 0.50 * e) for m, e in zip(market, elo)],
        "market_value_form": [
            _clamp_probability(0.50 * m + 0.25 * v + 0.25 * f)
            for m, v, f in zip(market, value, form)
        ],
        "market_value_elo": [
            _clamp_probability(0.50 * m + 0.25 * v + 0.25 * e)
            for m, v, e in zip(market, value, elo)
        ],
        "market_form_elo": [
            _clamp_probability(0.50 * m + 0.25 * f + 0.25 * e)
            for m, f, e in zip(market, form, elo)
        ],
        "market_value_form_elo": [
            _clamp_probability(0.40 * m + 0.20 * v + 0.20 * f + 0.20 * e)
            for m, v, f, e in zip(market, value, form, elo)
        ],
    }
    for name in TRAINED_MODEL_NAMES:
        trained = _trained_probability(fitted.get(name), rows)
        output[name] = trained
        output[f"{name}_market50"] = [
            _clamp_probability(0.50 * m + 0.50 * p) for m, p in zip(market, trained)
        ]
    return output


def _home_training_label(row: Mapping[str, Any], score: tuple[int, int]) -> int | None:
    state = settlement_state(score[0], score[1], row["line"], "home")
    if state in {"full_win", "half_win"}:
        return 1
    if state in {"full_loss", "half_loss"}:
        return 0
    return None


SettlementProvider = Callable[[str, list[str]], dict[str, tuple[int, int]]]
CheckpointWriter = Callable[[str, list[dict[str, Any]], dict[str, Any]], None]


def walk_forward_predict(
    rows: list[Mapping[str, Any]],
    specs: list[Mapping[str, Any]],
    settlement_provider: SettlementProvider,
    checkpoint_writer: CheckpointWriter,
    *,
    trained_model_names: Iterable[str] = TRAINED_MODEL_NAMES,
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered_issues = sorted(grouped, key=issue_key)
    train_x: list[list[float]] = []
    train_y: list[int] = []
    prior_scores: dict[str, list[float]] = defaultdict(list)
    decisions: list[dict[str, Any]] = []
    settlements: dict[str, tuple[int, int]] = {}
    for issue in ordered_issues:
        issue_rows = sorted(
            grouped[issue], key=lambda row: (int(row["match_no"]), str(row["match_id"]))
        )
        probabilities = _issue_probabilities(
            issue_rows, train_x, train_y, trained_model_names
        )
        thresholds = {
            str(spec["name"]): prior_threshold(
                prior_scores[str(spec["name"])], float(spec["target_share"])
            )
            for spec in specs
        }
        issue_decisions: list[dict[str, Any]] = []
        for index, row in enumerate(issue_rows):
            actions: dict[str, str] = {}
            probability_payload = {
                name: round(float(values[index]), 8) for name, values in probabilities.items()
            }
            for spec in specs:
                name = str(spec["name"])
                probability = float(probabilities[str(spec["model"])][index])
                confidence = abs(probability - 0.5) * 2.0
                allowed = bool(row["executable"])
                if spec["gate"] == "value_only":
                    allowed = allowed and bool(row["value_available"])
                actions[name] = (
                    "home"
                    if allowed and confidence >= thresholds[name] and probability >= 0.5
                    else "away"
                    if allowed and confidence >= thresholds[name]
                    else ""
                )
                prior_scores[name].append(confidence)
            issue_decisions.append(
                {
                    "match_id": str(row["match_id"]),
                    "issue": issue,
                    "match_no": int(row["match_no"]),
                    "decision_cutoff": str(row.get("decision_cutoff") or ""),
                    "bookmaker_id": str(row.get("bookmaker_id") or ""),
                    "handicap_line": float(row["line"]),
                    "executable": bool(row["executable"]),
                    "value_available": bool(row["value_available"]),
                    "home_value_eur": int(row.get("home_value_eur") or 0),
                    "away_value_eur": int(row.get("away_value_eur") or 0),
                    "training_examples": len(train_y),
                    "probabilities": probability_payload,
                    "thresholds": {
                        name: round(float(value), 8) for name, value in thresholds.items()
                    },
                    "actions": actions,
                }
            )
        decisions.extend(issue_decisions)
        checkpoint_writer(issue, decisions, {"issue": issue, "thresholds": thresholds})
        current = settlement_provider(issue, [str(row["match_id"]) for row in issue_rows])
        settlements.update(current)
        for row in issue_rows:
            score = current.get(str(row["match_id"]))
            label = _home_training_label(row, score) if score is not None else None
            if label is not None:
                train_x.append(list(row["features"]))
                train_y.append(label)
    return decisions, settlements


def fetch_issue_settlements(
    _issue: str, match_ids: list[str], db_path: Path = DB_PATH
) -> dict[str, tuple[int, int]]:
    if not match_ids:
        return {}
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        placeholders = ",".join("?" for _ in match_ids)
        return {
            str(match_id): score
            for match_id, actual_score in conn.execute(
                f"SELECT match_id, actual_score FROM matches WHERE match_id IN ({placeholders})",
                match_ids,
            )
            if (score := parse_score(actual_score)) is not None
        }
    finally:
        conn.close()


def metric(
    decisions: list[Mapping[str, Any]],
    settlements: Mapping[str, tuple[int, int]],
    rows_by_id: Mapping[str, Mapping[str, Any]],
    *,
    universe_count: int,
    selected_ids: set[str] | None = None,
) -> dict[str, Any]:
    actions = 0
    hits = 0
    for decision in decisions:
        match_id = str(decision["match_id"])
        if selected_ids is not None and match_id not in selected_ids:
            continue
        side = str(decision.get("side") or "")
        score = settlements.get(match_id)
        row = rows_by_id.get(match_id)
        if side not in {"home", "away"} or score is None or row is None:
            continue
        actions += 1
        if settlement_state(score[0], score[1], row["line"], side) in {
            "full_win",
            "half_win",
        }:
            hits += 1
    return {
        "universe": universe_count,
        "actions": actions,
        "coverage": round(actions / universe_count, 6) if universe_count else 0.0,
        "hits": hits,
        "hit_rate": round(hits / actions, 6) if actions else 0.0,
    }


def _write_decision_artifact(
    path: Path,
    decisions: list[Mapping[str, Any]],
    completed_issue: str,
    issue_thresholds: Mapping[str, Any],
    specs: list[Mapping[str, Any]],
) -> None:
    artifact = {
        "artifact_version": "strict_independent_market_value_decisions_v1",
        "research_only": True,
        "contains_settlement_labels": False,
        "decision_order_rule": "each issue is fully written here before that issue settlement is queried",
        "forbidden_rules": [
            "warmup skip",
            "freeze block",
            "current-issue rank or quota",
            "Exact Block Walk",
            "settlement-derived direction",
            "WDL or score-model final output",
        ],
        "market_artifact_sha256": _sha256(MARKET_PATH),
        "value_artifact_sha256": _sha256(VALUE_PATH),
        "completed_issue": completed_issue,
        "declared_specs": specs,
        "latest_issue_thresholds": issue_thresholds,
        "rows": decisions,
    }
    forbidden = find_forbidden_field(artifact)
    if forbidden:
        raise AssertionError(f"decision artifact contains forbidden field: {forbidden}")
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")


def build_report(
    rows: list[Mapping[str, Any]],
    decisions: list[Mapping[str, Any]],
    settlements: Mapping[str, tuple[int, int]],
    specs: list[Mapping[str, Any]],
) -> dict[str, Any]:
    rows_by_id = {str(row["match_id"]): row for row in rows}
    issues = sorted({str(row["issue"]) for row in rows}, key=issue_key)
    holdout = set(issues[-HOLDOUT_ISSUES:])
    development_ids = {str(row["match_id"]) for row in rows if str(row["issue"]) not in holdout}
    holdout_ids = {str(row["match_id"]) for row in rows if str(row["issue"]) in holdout}
    candidates: list[dict[str, Any]] = []
    for spec in specs:
        name = str(spec["name"])
        flat = [
            {"match_id": row["match_id"], "side": (row.get("actions") or {}).get(name, "")}
            for row in decisions
        ]
        candidates.append(
            {
                "name": name,
                "spec": dict(spec),
                "development": metric(
                    flat,
                    settlements,
                    rows_by_id,
                    universe_count=len(development_ids),
                    selected_ids=development_ids,
                ),
                "holdout": metric(
                    flat,
                    settlements,
                    rows_by_id,
                    universe_count=len(holdout_ids),
                    selected_ids=holdout_ids,
                ),
                "full_history": metric(
                    flat, settlements, rows_by_id, universe_count=len(rows)
                ),
            }
        )

    def rank(candidate: Mapping[str, Any], key: str) -> tuple[int, float, float, int]:
        result = candidate[key]
        return (
            int(result["coverage"] >= MIN_COVERAGE),
            float(result["hit_rate"]),
            float(result["coverage"]),
            int(result["actions"]),
        )

    selected = max(candidates, key=lambda candidate: rank(candidate, "development"))
    best_full = max(candidates, key=lambda candidate: rank(candidate, "full_history"))
    best_holdout = max(candidates, key=lambda candidate: rank(candidate, "holdout"))
    return {
        "artifact_version": "strict_independent_market_value_strategy_search_v1",
        "research_only": True,
        "requirements": {
            "universe": len(rows),
            "minimum_actions": math.ceil(len(rows) * MIN_COVERAGE),
            "minimum_coverage": MIN_COVERAGE,
            "minimum_hit_rate": TARGET_HIT_RATE,
            "push_counts_as_action_not_hit": True,
        },
        "process_audit": {
            "issues": len(issues),
            "development_issues": len(issues) - HOLDOUT_ISSUES,
            "holdout_issues": HOLDOUT_ISSUES,
            "settled_matches": len(settlements),
            "specs_declared_before_settlements": True,
            "issue_checkpoint_before_settlement": True,
            "current_issue_rank_or_quota": False,
            "warmup_or_freeze": False,
            "exact_block_walk": False,
        },
        "candidate_count": len(candidates),
        "qualified_counts": {
            "development": sum(
                item["development"]["coverage"] >= MIN_COVERAGE
                and item["development"]["hit_rate"] >= TARGET_HIT_RATE
                for item in candidates
            ),
            "holdout": sum(
                item["holdout"]["coverage"] >= MIN_COVERAGE
                and item["holdout"]["hit_rate"] >= TARGET_HIT_RATE
                for item in candidates
            ),
            "full_history": sum(
                item["full_history"]["coverage"] >= MIN_COVERAGE
                and item["full_history"]["hit_rate"] >= TARGET_HIT_RATE
                for item in candidates
            ),
        },
        "selected_by_development": selected,
        "best_full_history_posthoc": best_full,
        "best_holdout_posthoc": best_holdout,
        "candidates": candidates,
    }


def main() -> int:
    rows = load_rows()
    specs = build_specs()

    def checkpoint(issue: str, decisions: list[dict[str, Any]], thresholds: dict[str, Any]) -> None:
        _write_decision_artifact(DECISION_PATH, decisions, issue, thresholds, specs)

    decisions, settlements = walk_forward_predict(
        rows, specs, fetch_issue_settlements, checkpoint
    )
    last_issue = max((str(row["issue"]) for row in rows), key=issue_key)
    _write_decision_artifact(
        DECISION_PATH,
        decisions,
        last_issue,
        {"issue": last_issue, "complete": True},
        specs,
    )
    report = build_report(rows, decisions, settlements, specs)
    report["market_artifact_sha256"] = _sha256(MARKET_PATH)
    report["value_artifact_sha256"] = _sha256(VALUE_PATH)
    report["decision_artifact_sha256"] = _sha256(DECISION_PATH)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT_PATH),
                "decisions": str(DECISION_PATH),
                "candidate_count": report["candidate_count"],
                "qualified_counts": report["qualified_counts"],
                "selected_by_development": report["selected_by_development"],
                "best_full_history_posthoc": report["best_full_history_posthoc"],
                "decision_artifact_sha256": report["decision_artifact_sha256"],
            },
            ensure_ascii=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
