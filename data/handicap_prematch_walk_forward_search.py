from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asian_handicap_math import settlement_state


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "football_data.db"
MARKET_PATH = BASE_DIR / "historical_handicap_prematch_market_v1.json"
OUTPUT_PATH = BASE_DIR / "handicap_prematch_walk_forward_search_latest.json"
PREDICTIONS_PATH = BASE_DIR / "handicap_prematch_walk_forward_predictions_latest.json"
WIN_STATES = {"full_win", "half_win"}
SIDES = ("home", "away")
BOOKMAKER_ORDER = ("2", "3", "4", "5", "6", "9", "14", "280")
FORBIDDEN_MARKET_KEYS = {
    "actual_score",
    "actual_result",
    "handicap_actual_result",
    "settlement_state",
    "hit",
    "roi",
    "feedback",
}
FEATURE_NAMES = (
    "strict_quote_count",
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
PRIOR_FEATURE_NAMES = (
    "global_home_rate",
    "global_away_rate",
    "recent_home_rate",
    "recent_away_rate",
    "home_team_cover_rate",
    "away_team_cover_rate",
    "home_team_sample_log",
    "away_team_sample_log",
    "league_home_rate",
    "league_away_rate",
    "league_sample_log",
    "line_home_rate",
    "line_away_rate",
    "line_sample_log",
)


@dataclass(frozen=True)
class Candidate:
    model_kind: str
    score_threshold: float
    min_quotes: int
    max_line_range: float
    min_consensus: float
    min_edge: float
    require_market_agreement: bool

    @property
    def name(self) -> str:
        range_name = "any" if self.max_line_range >= 99 else f"{self.max_line_range:.2f}"
        return (
            f"prematch|{self.model_kind}|p{self.score_threshold:.3f}"
            f"|q{self.min_quotes}|range{range_name}|cons{self.min_consensus:.2f}"
            f"|edge{self.min_edge:.3f}|agree{int(self.require_market_agreement)}"
        )


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _issue_key(value: Any) -> tuple[int, str]:
    text = str(value or "").strip()
    return (int(text), text) if text.isdigit() else (10**12, text)


def _match_key(row: dict[str, Any]) -> tuple[Any, ...]:
    match_no = str(row.get("match_no") or "")
    return (
        _issue_key(row.get("issue")),
        int(match_no) if match_no.isdigit() else 10**9,
        str(row.get("match_id") or ""),
    )


def _contains_forbidden(value: Any) -> str | None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in FORBIDDEN_MARKET_KEYS:
                return str(key)
            found = _contains_forbidden(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _contains_forbidden(child)
            if found:
                return found
    return None


def load_market_rows(path: Path = MARKET_PATH) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contains_settlement_labels"):
        raise AssertionError("market artifact declares settlement labels")
    found = _contains_forbidden(payload.get("matches", []))
    if found:
        raise AssertionError(f"market artifact contains forbidden key: {found}")
    rows = [dict(row) for row in payload.get("matches", [])]
    rows.sort(key=_match_key)
    ids = [str(row.get("match_id") or "") for row in rows]
    if not ids or len(ids) != len(set(ids)) or "" in ids:
        raise AssertionError("market artifact has missing or duplicate match_id")
    return payload, rows


def load_labels() -> dict[str, dict[str, str]]:
    connection = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT m.match_id, m.issue, m.match_no, m.actual_score
              FROM matches AS m
             WHERE IFNULL(m.actual_score, '') <> ''
               AND EXISTS (
                     SELECT 1
                       FROM feedback_logs AS f
                      WHERE f.match_id = m.match_id
                        AND IFNULL(f.actual_score, '') <> ''
                   )
            """
        ).fetchall()
    finally:
        connection.close()
    return {
        str(row["match_id"]): {
            "issue": str(row["issue"] or ""),
            "match_no": str(row["match_no"] or ""),
            "actual_score": str(row["actual_score"] or ""),
        }
        for row in rows
    }


def _score_parts(score: str) -> tuple[int, int] | None:
    values = [int(item) for item in re.findall(r"\d+", str(score or ""))[:2]]
    return (values[0], values[1]) if len(values) == 2 else None


def _line(row: dict[str, Any]) -> float:
    features = row.get("market_features", {})
    return round(_finite(features.get("line_median")) * 4.0) / 4.0


def _settled_state(label: dict[str, str], line: float, side: str) -> str:
    score = _score_parts(label.get("actual_score", ""))
    if score is None:
        return ""
    return settlement_state(score[0], score[1], line, side)


def _hit(label: dict[str, str], line: float, side: str) -> int:
    return int(_settled_state(label, line, side) in WIN_STATES)


def _history_rate(actions: int, hits: int) -> float:
    return hits / actions if actions else 0.5


def augment_prior_history_features(
    rows: list[dict[str, Any]], labels: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    team_stats: dict[str, list[int]] = {}
    league_stats: dict[str, list[int]] = {}
    line_stats: dict[float, list[int]] = {}
    global_stats = [0, 0, 0, 0]
    recent: list[tuple[int, int]] = []
    augmented: list[dict[str, Any]] = []
    for _issue, issue_rows in _groups(rows):
        current_rows: list[dict[str, Any]] = []
        for row in issue_rows:
            home_team = str(row.get("home_team") or "")
            away_team = str(row.get("away_team") or "")
            league = str(row.get("league") or "")
            line_bucket = round(_line(row) * 4.0) / 4.0
            home_team_actions, home_team_hits = team_stats.get(home_team, [0, 0])
            away_team_actions, away_team_hits = team_stats.get(away_team, [0, 0])
            league_values = league_stats.get(league, [0, 0, 0, 0])
            line_values = line_stats.get(line_bucket, [0, 0, 0, 0])
            recent_rows = recent[-84:]
            prior = {
                "global_home_rate": _history_rate(global_stats[0], global_stats[1]),
                "global_away_rate": _history_rate(global_stats[2], global_stats[3]),
                "recent_home_rate": (
                    sum(item[0] for item in recent_rows) / len(recent_rows)
                    if recent_rows
                    else 0.5
                ),
                "recent_away_rate": (
                    sum(item[1] for item in recent_rows) / len(recent_rows)
                    if recent_rows
                    else 0.5
                ),
                "home_team_cover_rate": _history_rate(home_team_actions, home_team_hits),
                "away_team_cover_rate": _history_rate(away_team_actions, away_team_hits),
                "home_team_sample_log": math.log1p(home_team_actions),
                "away_team_sample_log": math.log1p(away_team_actions),
                "league_home_rate": _history_rate(league_values[0], league_values[1]),
                "league_away_rate": _history_rate(league_values[2], league_values[3]),
                "league_sample_log": math.log1p(league_values[0] + league_values[2]),
                "line_home_rate": _history_rate(line_values[0], line_values[1]),
                "line_away_rate": _history_rate(line_values[2], line_values[3]),
                "line_sample_log": math.log1p(line_values[0] + line_values[2]),
            }
            current_rows.append({**row, "_prior_features": prior})
        augmented.extend(current_rows)
        for row in issue_rows:
            label = labels.get(str(row.get("match_id") or ""))
            if not label or not row.get("strict_pre_match"):
                continue
            line = _line(row)
            home_hit = _hit(label, line, "home")
            away_hit = _hit(label, line, "away")
            home_team = str(row.get("home_team") or "")
            away_team = str(row.get("away_team") or "")
            league = str(row.get("league") or "")
            line_bucket = round(line * 4.0) / 4.0
            for team, hit in ((home_team, home_hit), (away_team, away_hit)):
                values = team_stats.setdefault(team, [0, 0])
                values[0] += 1
                values[1] += hit
            league_values = league_stats.setdefault(league, [0, 0, 0, 0])
            league_values[0] += 1
            league_values[1] += home_hit
            league_values[2] += 1
            league_values[3] += away_hit
            line_values = line_stats.setdefault(line_bucket, [0, 0, 0, 0])
            line_values[0] += 1
            line_values[1] += home_hit
            line_values[2] += 1
            line_values[3] += away_hit
            global_stats[0] += 1
            global_stats[1] += home_hit
            global_stats[2] += 1
            global_stats[3] += away_hit
            recent.append((home_hit, away_hit))
    return augmented


def _side_features(row: dict[str, Any], side: str) -> list[float]:
    features = row.get("market_features", {})
    values = [_finite(features.get(name)) for name in FEATURE_NAMES]
    prior = row.get("_prior_features", {})
    prior_values = [_finite(prior.get(name), 0.5 if name.endswith("_rate") else 0.0) for name in PRIOR_FEATURE_NAMES]
    home = side == "home"
    line = _finite(features.get("line_median"))
    selected_odds = _finite(
        features.get("home_odds_median" if home else "away_odds_median")
    )
    selected_prob = _finite(
        features.get("home_cover_prob_median" if home else "away_cover_prob_median"),
        0.5,
    )
    edge = _finite(features.get("market_edge"))
    movement = _finite(features.get("line_change_median"))
    team_rate = _finite(
        prior.get("home_team_cover_rate" if home else "away_team_cover_rate"), 0.5
    )
    opponent_rate = _finite(
        prior.get("away_team_cover_rate" if home else "home_team_cover_rate"), 0.5
    )
    league_rate = _finite(
        prior.get("league_home_rate" if home else "league_away_rate"), 0.5
    )
    line_rate = _finite(
        prior.get("line_home_rate" if home else "line_away_rate"), 0.5
    )
    recent_rate = _finite(
        prior.get("recent_home_rate" if home else "recent_away_rate"), 0.5
    )
    provider_values: list[float] = []
    companies = {
        str(company.get("bookmaker_id") or ""): company
        for company in row.get("companies", [])
    }
    for bookmaker_id in BOOKMAKER_ORDER:
        company = companies.get(bookmaker_id, {})
        latest = company.get("latest_pre_cutoff") or {}
        initial = company.get("initial") or {}
        movement_data = company.get("movement") or {}
        latest_line = _finite(latest.get("line_value"))
        initial_line = _finite(initial.get("line_value"))
        selected_latest_line = latest_line if home else -latest_line
        selected_initial_line = initial_line if home else -initial_line
        selected_odds = _finite(latest.get("home_odds" if home else "away_odds"))
        opponent_odds = _finite(latest.get("away_odds" if home else "home_odds"))
        selected_odds_change = _finite(
            movement_data.get("home_odds_change" if home else "away_odds_change")
        )
        opponent_odds_change = _finite(
            movement_data.get("away_odds_change" if home else "home_odds_change")
        )
        provider_values.extend(
            [
                float(bool(company.get("strict_pre_cutoff"))),
                selected_latest_line,
                selected_initial_line,
                selected_odds,
                opponent_odds,
                selected_latest_line - selected_initial_line,
                selected_odds_change,
                opponent_odds_change,
                math.log1p(_finite(movement_data.get("history_count"))),
            ]
        )
    return [
        *values,
        *prior_values,
        *provider_values,
        1.0 if home else -1.0,
        line if home else -line,
        selected_odds,
        selected_prob,
        edge if home else -edge,
        movement if home else -movement,
        team_rate,
        opponent_rate,
        team_rate - opponent_rate,
        league_rate,
        line_rate,
        recent_rate,
    ]


def _market_prediction(row: dict[str, Any]) -> tuple[str, float]:
    features = row.get("market_features", {})
    home = _finite(features.get("home_cover_prob_median"), 0.5)
    away = _finite(features.get("away_cover_prob_median"), 0.5)
    if home >= away:
        return "home", home
    return "away", away


def _fit_model(
    rows: list[dict[str, Any]],
    labels: dict[str, dict[str, str]],
    model_kind: str,
) -> Any | None:
    if model_kind == "market":
        return None
    x: list[list[float]] = []
    y: list[int] = []
    for row in rows:
        label = labels.get(str(row.get("match_id") or ""))
        if not label or not row.get("strict_pre_match"):
            continue
        line = _line(row)
        for side in SIDES:
            x.append(_side_features(row, side))
            y.append(_hit(label, line, side))
    if len(x) < 40 or len(set(y)) < 2:
        return None
    if model_kind == "logistic":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.35, max_iter=500, random_state=17),
        )
    elif model_kind == "rf":
        model = RandomForestClassifier(
            n_estimators=120,
            max_depth=5,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=17,
            n_jobs=1,
        )
    elif model_kind == "extra":
        model = ExtraTreesClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=17,
            n_jobs=1,
        )
    elif model_kind == "hgb":
        model = HistGradientBoostingClassifier(
            max_iter=120,
            max_leaf_nodes=9,
            learning_rate=0.04,
            l2_regularization=2.0,
            random_state=17,
        )
    elif model_kind == "lda":
        model = make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        )
    elif model_kind == "gnb":
        model = make_pipeline(StandardScaler(), GaussianNB(var_smoothing=1e-7))
    elif model_kind == "knn":
        model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=31, weights="distance"),
        )
    elif model_kind == "gb":
        model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.035,
            max_depth=2,
            min_samples_leaf=10,
            random_state=17,
        )
    elif model_kind == "ada":
        model = AdaBoostClassifier(
            n_estimators=100,
            learning_rate=0.035,
            random_state=17,
        )
    elif model_kind == "svc":
        model = make_pipeline(
            StandardScaler(),
            SVC(C=0.35, gamma="scale", probability=True, class_weight="balanced", random_state=17),
        )
    elif model_kind == "sgd":
        model = make_pipeline(
            StandardScaler(),
            SGDClassifier(
                loss="log_loss",
                alpha=0.01,
                max_iter=1000,
                class_weight="balanced",
                random_state=17,
            ),
        )
    else:
        raise ValueError(f"unknown model kind: {model_kind}")
    model.fit(np.asarray(x, dtype=float), np.asarray(y, dtype=int))
    return model


def _model_prediction(
    row: dict[str, Any], model: Any | None, model_kind: str
) -> tuple[str, float]:
    if model is None or model_kind == "market":
        return _market_prediction(row)
    features = np.asarray(
        [_side_features(row, "home"), _side_features(row, "away")], dtype=float
    )
    probabilities = model.predict_proba(features)[:, 1]
    if probabilities[0] >= probabilities[1]:
        return "home", float(probabilities[0])
    return "away", float(probabilities[1])


def _groups(rows: Iterable[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("issue") or ""), []).append(row)
    return list(grouped.items())


def walk_forward_predictions(
    rows: list[dict[str, Any]],
    labels: dict[str, dict[str, str]],
    model_kind: str,
) -> list[dict[str, Any]]:
    train_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for issue, issue_rows in _groups(rows):
        model = _fit_model(train_rows, labels, model_kind)
        for row in issue_rows:
            side, probability = _model_prediction(row, model, model_kind)
            market_side, market_probability = _market_prediction(row)
            features = row.get("market_features", {})
            predictions.append(
                {
                    "issue": issue,
                    "match_no": str(row.get("match_no") or ""),
                    "match_id": str(row.get("match_id") or ""),
                    "model_kind": model_kind,
                    "raw_side": side,
                    "raw_probability": probability,
                    "market_side": market_side,
                    "market_probability": market_probability,
                    "strict_pre_match": bool(row.get("strict_pre_match")),
                    "strict_quote_count": int(_finite(features.get("strict_quote_count"))),
                    "line_range": _finite(features.get("line_range")),
                    "line_consensus_share": _finite(features.get("line_consensus_share")),
                    "market_edge_abs": abs(_finite(features.get("market_edge"))),
                    "line": _line(row),
                    "training_match_count": len(train_rows),
                    "model_fitted": model is not None,
                }
            )
        # Labels from this issue are intentionally unavailable until every decision above is made.
        train_rows.extend(issue_rows)
    return predictions


def candidate_grid(model_kinds: Iterable[str]) -> list[Candidate]:
    candidates: list[Candidate] = []
    for model_kind in model_kinds:
        for threshold in (0.0, 0.45, 0.48, 0.50, 0.51, 0.52, 0.54, 0.58, 0.65):
            for min_quotes in (1, 5, 7):
                for max_range in (0.50, 1.50, 99.0):
                    for min_consensus in (0.0, 0.75, 0.875):
                        for min_edge in (0.0, 0.02, 0.04):
                            for agreement in (False, True):
                                candidates.append(
                                    Candidate(
                                        model_kind,
                                        threshold,
                                        min_quotes,
                                        max_range,
                                        min_consensus,
                                        min_edge,
                                        agreement,
                                    )
                                )
    return candidates


def evaluate_candidate(
    predictions: list[dict[str, Any]],
    labels: dict[str, dict[str, str]],
    candidate: Candidate,
    issue_set: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sample_count = action_count = hit_count = push_count = 0
    prediction_rows: list[dict[str, Any]] = []
    for prediction in predictions:
        if prediction["issue"] not in issue_set:
            continue
        sample_count += 1
        eligible = (
            prediction["strict_pre_match"]
            and prediction["strict_quote_count"] >= candidate.min_quotes
            and prediction["line_range"] <= candidate.max_line_range
            and prediction["line_consensus_share"] >= candidate.min_consensus
            and prediction["market_edge_abs"] >= candidate.min_edge
            and prediction["raw_probability"] >= candidate.score_threshold
            and (
                not candidate.require_market_agreement
                or prediction["raw_side"] == prediction["market_side"]
            )
        )
        side = prediction["raw_side"] if eligible else ""
        label = labels.get(prediction["match_id"], {})
        state = _settled_state(label, prediction["line"], side) if side else ""
        hit = int(state in WIN_STATES) if side else 0
        action_count += int(bool(side))
        hit_count += hit
        push_count += int(state == "push")
        prediction_rows.append(
            {
                **prediction,
                "selection": side,
                "settlement_state": state,
                "hit": hit,
            }
        )
    return (
        {
            "candidate": candidate.name,
            "model_kind": candidate.model_kind,
            "sample_count": sample_count,
            "action_count": action_count,
            "hit_count": hit_count,
            "push_count": push_count,
            "coverage": action_count / sample_count if sample_count else 0.0,
            "hit_rate": hit_count / action_count if action_count else 0.0,
            "qualifies_double70": bool(
                sample_count
                and action_count / sample_count >= 0.70
                and action_count
                and hit_count / action_count >= 0.70
            ),
        },
        prediction_rows,
    )


def _rank_key(metrics: dict[str, Any]) -> tuple[float, ...]:
    coverage = _finite(metrics.get("coverage"))
    hit_rate = _finite(metrics.get("hit_rate"))
    actions = int(metrics.get("action_count", 0) or 0)
    return (
        int(bool(metrics.get("qualifies_double70"))),
        int(coverage >= 0.70),
        hit_rate if coverage >= 0.70 else min(coverage, hit_rate),
        hit_rate,
        coverage,
        float(actions),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Leakage-audited per-match prematch handicap walk-forward search.")
    parser.add_argument("--market", type=Path, default=MARKET_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_PATH)
    args = parser.parse_args()
    artifact, rows = load_market_rows(args.market)
    labels = load_labels()
    if len(rows) != len(labels):
        raise AssertionError(f"market rows {len(rows)} != settled score labels {len(labels)}")
    if set(row["match_id"] for row in rows) != set(labels):
        raise AssertionError("market and score-label match sets differ")
    rows = augment_prior_history_features(rows, labels)
    issues = [issue for issue, _rows in _groups(rows)]
    holdout_issue_count = min(20, max(len(issues) // 4, 1))
    selection_issues = set(issues[:-holdout_issue_count] or issues)
    holdout_issues = set(issues[-holdout_issue_count:])
    model_kinds = ("market", "logistic", "rf", "extra", "hgb")
    all_predictions: dict[str, list[dict[str, Any]]] = {
        kind: walk_forward_predictions(rows, labels, kind) for kind in model_kinds
    }
    candidates = candidate_grid(model_kinds)
    selection_metrics: list[dict[str, Any]] = []
    holdout_metrics: dict[str, dict[str, Any]] = {}
    selected_predictions: list[dict[str, Any]] = []
    for candidate in candidates:
        metrics, _details = evaluate_candidate(
            all_predictions[candidate.model_kind], labels, candidate, selection_issues
        )
        selection_metrics.append(metrics)
    selection_metrics.sort(key=_rank_key, reverse=True)
    selected_name = selection_metrics[0]["candidate"] if selection_metrics else ""
    selected_candidate = next(
        (candidate for candidate in candidates if candidate.name == selected_name), None
    )
    if selected_candidate is not None:
        selected_all, selected_predictions = evaluate_candidate(
            all_predictions[selected_candidate.model_kind],
            labels,
            selected_candidate,
            set(issues),
        )
        selected_selection, _ = evaluate_candidate(
            all_predictions[selected_candidate.model_kind],
            labels,
            selected_candidate,
            selection_issues,
        )
        selected_holdout, _ = evaluate_candidate(
            all_predictions[selected_candidate.model_kind],
            labels,
            selected_candidate,
            holdout_issues,
        )
        holdout_metrics = {
            "selected_selection": selected_selection,
            "selected_holdout": selected_holdout,
            "selected_all": selected_all,
        }
    predictions_payload = {
        "artifact_version": artifact.get("artifact_version"),
        "generated_at": datetime_now(),
        "contains_predecision_labels": False,
        "contains_postdecision_settlement_labels": True,
        "labels_added_after_issue_predictions": True,
        "selected_candidate": selected_name,
        "predictions": selected_predictions,
    }
    args.predictions.write_text(
        json.dumps(predictions_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = {
        "generated_at": datetime_now(),
        "market_artifact": str(args.market.resolve()),
        "market_artifact_sha256": hashlib.sha256(args.market.read_bytes()).hexdigest(),
        "market_artifact_version": artifact.get("artifact_version"),
        "sample_count": len(rows),
        "issue_count": len(issues),
        "strict_pre_match_count": sum(bool(row.get("strict_pre_match")) for row in rows),
        "strict_pre_match_coverage": sum(bool(row.get("strict_pre_match")) for row in rows) / len(rows),
        "selection_issue_count": len(selection_issues),
        "holdout_issue_count": len(holdout_issues),
        "holdout_issues": issues[-holdout_issue_count:],
        "leakage_audit": {
            "market_artifact_contains_no_settlement_labels": True,
            "model_training_uses_only_prior_issues": True,
            "team_league_line_history_uses_only_prior_issues": True,
            "current_issue_predictions_complete_before_labels_added": True,
            "no_issue_rank_or_quota_gate": True,
            "no_warmup_skip_or_frozen_block": True,
            "decision_line_source": "pre-match median whitelist quote line",
            "settlement_source": "actual_score paired only after each issue is predicted",
            "forbidden_model_inputs": sorted(FORBIDDEN_MARKET_KEYS),
        },
        "candidate_count": len(candidates),
        "qualifying_selection_candidates": sum(
            bool(metrics["qualifies_double70"]) for metrics in selection_metrics
        ),
        "best_selection": selection_metrics[:25],
        "selected_candidate": selected_name,
        "selected_metrics": holdout_metrics,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "selected_candidate": selected_name,
        "qualifying_selection_candidates": report["qualifying_selection_candidates"],
        "selected_metrics": holdout_metrics,
        "report": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0 if report["qualifying_selection_candidates"] else 2


def datetime_now() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    raise SystemExit(main())
