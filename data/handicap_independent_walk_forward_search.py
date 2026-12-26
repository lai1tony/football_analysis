from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name(
    "handicap_independent_walk_forward_search_latest.json"
)
PREDICTIONS_PATH = Path(__file__).resolve().with_name(
    "handicap_independent_walk_forward_predictions_latest.json"
)
SIDES = ("home", "away")
HASH_FEATURES = 4096
INDEPENDENT_SHADOW_STRATEGY_VERSION = (
    "independent_market_logit_prob_share100_window120_ev-020_shadow_v2"
)


@dataclass(frozen=True)
class Spec:
    name: str
    model_kind: str
    score_mode: str
    target_share: float
    history_window: int
    min_ev: float
    max_abs_line: float
    training_window: int = 0


INDEPENDENT_SHADOW_SPEC = Spec(
    INDEPENDENT_SHADOW_STRATEGY_VERSION,
    "market_logit",
    "prob",
    1.00,
    120,
    -0.20,
    5.0,
)


def specs() -> list[Spec]:
    items: list[Spec] = []
    for model_kind in (
        "market_logit",
        "market_hgb",
        "market_rf",
        "broad_logit",
        "broad_hgb",
        "broad_rf",
        "history_logit",
        "history_hgb",
        "outcome_market_logit",
        "outcome_market_hgb",
        "outcome_market_rf",
        "outcome_broad_logit",
        "outcome_broad_hgb",
        "outcome_broad_rf",
        "outcome_history_logit",
        "outcome_history_hgb",
        "hashed_l2",
        "hashed_elastic",
    ):
        training_windows = (
            (0, 84, 120, 168, 240, 336, 480, 720)
            if model_kind == "broad_logit"
            else (0,)
        )
        for training_window in training_windows:
            model_name = (
                f"{model_kind}_train{training_window}"
                if training_window
                else model_kind
            )
            for score_mode in ("prob", "prob_ev", "prob_cover"):
                for target_share in (0.70, 0.72, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
                    for history_window in (120, 240, 480, 0):
                        min_ev_values = (-9.0, -0.20, -0.10, 0.00)
                        for min_ev in min_ev_values:
                            ev_name = "none" if min_ev <= -9.0 else f"{min_ev:.2f}"
                            name = (
                                f"independent|{model_name}|{score_mode}|share{target_share:.2f}"
                                f"|window{history_window or 'all'}|ev{ev_name}"
                            )
                            items.append(
                                Spec(
                                    name,
                                    model_kind,
                                    score_mode,
                                    target_share,
                                    history_window,
                                    min_ev,
                                    5.0,
                                    training_window,
                                )
                            )
    return items


def finite(value: Any) -> float:
    number = base.safe_float(value)
    return number if math.isfinite(number) else 0.0


def payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = str(base.row_value(row, "feature_payload", "") or "")
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, Mapping) else {}


def payload_number(data: Mapping[str, Any], section: str, key: str) -> float:
    child = data.get(section, {})
    return finite(child.get(key)) if isinstance(child, Mapping) else 0.0


def side_pair(home: float, away: float, side: str) -> list[float]:
    selected, other = (home, away) if side == "home" else (away, home)
    return [selected, other, selected - other]


def numeric_tokens(value: Any, limit: int) -> list[float]:
    numbers = [finite(item) for item in re.findall(r"[-+]?\d+(?:\.\d+)?", str(value or ""))]
    return (numbers + [0.0] * limit)[:limit]


def settlement_state_vector(row: Mapping[str, Any], side: str) -> list[float]:
    raw = base.row_value(row, "handicap_settlement_probs", "")
    try:
        data = json.loads(raw) if isinstance(raw, str) and raw else raw
    except json.JSONDecodeError:
        data = {}
    data = data if isinstance(data, Mapping) else {}
    other = "away" if side == "home" else "home"
    keys = ("full_win", "half_win", "push", "half_loss", "full_loss")
    selected = data.get(side, {}) if isinstance(data.get(side), Mapping) else {}
    opposite = data.get(other, {}) if isinstance(data.get(other), Mapping) else {}
    selected_values = [finite(selected.get(key)) for key in keys]
    opposite_values = [finite(opposite.get(key)) for key in keys]
    return [
        *selected_values,
        *opposite_values,
        *(left - right for left, right in zip(selected_values, opposite_values)),
    ]


def _history_rates(rows: list[Mapping[str, Any]]) -> list[float]:
    if not rows:
        return [0.0] * 7
    total = len(rows)
    home = sum(base.actual_side(row) == "home" for row in rows)
    away = sum(base.actual_side(row) == "away" for row in rows)
    push = total - home - away
    cover_hits = sum(
        base.hit_for(row, base.provider_side(row, "cover_best")) for row in rows
    )
    ev_hits = sum(base.hit_for(row, base.provider_side(row, "ev_best")) for row in rows)
    return [
        math.log1p(total) / 8.0,
        home / total,
        away / total,
        push / total,
        cover_hits / total,
        ev_hits / total,
        (home - away) / total,
    ]


def history_feature_vector(
    train_rows: list[Mapping[str, Any]], row: Mapping[str, Any]
) -> list[float]:
    values: list[float] = []
    for window in (28, 84, 280, 0):
        history = train_rows[-window:] if window else train_rows
        values.extend(_history_rates(history))

    league = str(base.row_value(row, "league", "") or "")
    line = round(finite(base.row_value(row, "handicap_line", 0.0)) * 4.0) / 4.0
    initial_line = round(
        finite(base.row_value(row, "handicap_initial_line", 0.0)) * 4.0
    ) / 4.0
    grouped = (
        [item for item in train_rows if str(base.row_value(item, "league", "") or "") == league],
        [
            item
            for item in train_rows
            if round(finite(base.row_value(item, "handicap_line", 0.0)) * 4.0) / 4.0
            == line
        ],
        [
            item
            for item in train_rows
            if round(finite(base.row_value(item, "handicap_initial_line", 0.0)) * 4.0)
            / 4.0
            == initial_line
        ],
    )
    for history in grouped:
        values.extend(_history_rates(history[-280:]))
    return values


def augment_issue_rows(
    train_rows: list[Mapping[str, Any]], issue_rows: list[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    return [
        {**dict(row), "_strict_history_features": history_feature_vector(train_rows, row)}
        for row in issue_rows
    ]


def _hash_token(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _hash_bucket(value: Any, width: float) -> float:
    number = finite(value)
    return math.floor(number / width) * width if width > 0.0 else number


def hashed_feature_dict(row: Mapping[str, Any], side: str) -> dict[str, float]:
    other = "away" if side == "home" else "home"
    features: dict[str, float] = defaultdict(float)
    for index, value in enumerate(feature_vector(row, side, "history")):
        if value:
            features[f"num:{index}"] += finite(value)

    league = _hash_token(base.row_value(row, "league", ""))
    team = _hash_token(base.row_value(row, f"{side}_team", ""))
    opponent = _hash_token(base.row_value(row, f"{other}_team", ""))
    line = _hash_bucket(base.row_value(row, "handicap_line", 0.0), 0.25)
    initial_line = _hash_bucket(base.row_value(row, "handicap_initial_line", 0.0), 0.25)
    side_values = base.side_features(row, side)
    tokens = (
        f"side={side}",
        f"league={league}",
        f"team={team}",
        f"opponent={opponent}",
        f"league_team={league}|{team}",
        f"league_opponent={league}|{opponent}",
        f"line={line:.2f}|side={side}",
        f"initial_line={initial_line:.2f}|side={side}",
        f"league_line={league}|{line:.2f}|side={side}",
        f"cover={_hash_bucket(side_values['cover'], 0.05):.2f}|side={side}",
        f"ev={_hash_bucket(side_values['ev'], 0.10):.2f}|side={side}",
        f"quality={_hash_bucket(side_values['quality'], 0.10):.2f}",
        f"confidence={_hash_bucket(side_values['confidence'], 0.10):.2f}",
    )
    for token in tokens:
        if token.split("=", 1)[-1]:
            features[f"tok:{token}"] += 1.0

    for field in (
        "european_odds_movement_summary",
        "asian_handicap_summary",
        "betting_ratio_summary",
    ):
        text = _hash_token(base.row_value(row, field, ""))
        for token in re.findall(r"[\w\u4e00-\u9fff]+", text)[:50]:
            if len(token) > 1:
                features[f"text:{field}:{token[:24]}"] += 0.25
    return dict(features)


def feature_vector(row: Mapping[str, Any], side: str, family: str) -> list[float]:
    data = payload(row)
    sign = 1.0 if side == "home" else -1.0
    line = finite(base.row_value(row, "handicap_line", 0.0))
    initial_line = finite(base.row_value(row, "handicap_initial_line", 0.0))
    home_odds = base.side_odds(row, "home")
    away_odds = base.side_odds(row, "away")
    initial_home_odds = finite(base.row_value(row, "handicap_initial_home_odds", 0.0))
    initial_away_odds = finite(base.row_value(row, "handicap_initial_away_odds", 0.0))
    betting_ratio = numeric_tokens(base.row_value(row, "betting_ratio_summary", ""), 3)
    european_movement = numeric_tokens(
        base.row_value(row, "european_odds_movement_summary", ""), 9
    )
    handicap_movement = numeric_tokens(base.row_value(row, "asian_handicap_summary", ""), 6)
    values = [
        sign,
        sign * line,
        sign * initial_line,
        sign * (line - initial_line),
        *side_pair(home_odds, away_odds, side),
        *side_pair(initial_home_odds, initial_away_odds, side),
        *side_pair(base.cover_prob(row, "home"), base.cover_prob(row, "away"), side),
        *side_pair(base.side_ev(row, "home"), base.side_ev(row, "away"), side),
        *side_pair(
            finite(base.row_value(row, "list_odds_win", 0.0)),
            finite(base.row_value(row, "list_odds_loss", 0.0)),
            side,
        ),
        *side_pair(
            finite(base.row_value(row, "list_heat_win", 0.0)),
            finite(base.row_value(row, "list_heat_loss", 0.0)),
            side,
        ),
        finite(base.row_value(row, "list_odds_draw", 0.0)),
        finite(base.row_value(row, "list_heat_draw", 0.0)),
        finite(base.row_value(row, "quality_score", 0.0)),
        finite(base.row_value(row, "handicap_confidence", 0.0)),
        *side_pair(betting_ratio[0], betting_ratio[2], side),
        betting_ratio[1],
        *side_pair(european_movement[0], european_movement[2], side),
        european_movement[1],
        *side_pair(european_movement[3], european_movement[5], side),
        european_movement[4],
        *side_pair(european_movement[6], european_movement[8], side),
        european_movement[7],
        *side_pair(handicap_movement[0], handicap_movement[2], side),
        handicap_movement[1],
        *side_pair(handicap_movement[3], handicap_movement[5], side),
        handicap_movement[4],
        *settlement_state_vector(row, side),
    ]
    if family == "market":
        return values
    if family == "history":
        history = base.row_value(row, "_strict_history_features", [])
        values.extend(finite(item) for item in history if isinstance(history, list))
        return values

    pair_fields = (
        ("home_rating", "away_rating"),
        ("recent_home_ppg", "recent_away_ppg"),
        ("recent_home_gf_pg", "recent_away_gf_pg"),
        ("recent_home_ga_pg", "recent_away_ga_pg"),
        ("home_split_ppg", "away_split_ppg"),
        ("home_absent_count", "away_absent_count"),
        ("home_absence_impact", "away_absence_impact"),
        ("lineup_home_availability", "lineup_away_availability"),
        ("rest_days_home", "rest_days_away"),
        ("schedule_load_home", "schedule_load_away"),
    )
    for home_key, away_key in pair_fields:
        values.extend(
            side_pair(
                finite(base.row_value(row, home_key, 0.0)),
                finite(base.row_value(row, away_key, 0.0)),
                side,
            )
        )
    values.append(sign * finite(base.row_value(row, "h2h_edge", 0.0)))
    payload_pairs = (
        ("recent_home", "points_per_game", "recent_away", "points_per_game"),
        ("recent_home", "goal_diff_per_game", "recent_away", "goal_diff_per_game"),
        ("recent_home", "handicap_rate", "recent_away", "handicap_rate"),
        ("split", "home_ppg", "split", "away_ppg"),
        ("split", "home_goal_diff_pg", "split", "away_goal_diff_pg"),
        ("strength_home", "rating", "strength_away", "rating"),
        ("strength_home", "rank", "strength_away", "rank"),
        ("market_value", "home_value_eur_m", "market_value", "away_value_eur_m"),
        ("lineup", "home_availability", "lineup", "away_availability"),
        ("schedule", "home_rest_days", "schedule", "away_rest_days"),
        ("schedule", "home_load_14", "schedule", "away_load_14"),
    )
    for home_section, home_key, away_section, away_key in payload_pairs:
        values.extend(
            side_pair(
                payload_number(data, home_section, home_key),
                payload_number(data, away_section, away_key),
                side,
            )
        )
    values.append(sign * payload_number(data, "h2h", "edge"))
    return values


def build_model(model_kind: str) -> Any:
    if model_kind.startswith("hashed_"):
        penalty = "elasticnet" if model_kind == "hashed_elastic" else "l2"
        return make_pipeline(
            FeatureHasher(
                n_features=HASH_FEATURES, input_type="dict", alternate_sign=False
            ),
            MaxAbsScaler(),
            SGDClassifier(
                loss="log_loss",
                penalty=penalty,
                alpha=0.001,
                l1_ratio=0.25,
                max_iter=2000,
                tol=1e-4,
                class_weight="balanced",
                random_state=42,
            ),
        )
    if model_kind.endswith("_hgb"):
        return HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.04,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            l2_regularization=0.25,
            random_state=42,
        )
    if model_kind.endswith("_rf"):
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_leaf=18,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.25, max_iter=1200, class_weight="balanced", random_state=42),
    )


def fit_model(train_rows: list[Mapping[str, Any]], model_kind: str) -> Any | None:
    if model_kind.startswith("hashed_"):
        features: list[dict[str, float]] = []
        labels: list[int] = []
        for row in train_rows:
            actual = base.actual_side(row)
            if actual not in SIDES:
                continue
            for side in SIDES:
                features.append(hashed_feature_dict(row, side))
                labels.append(1 if side == actual else 0)
        if len(labels) < 40 or len(set(labels)) < 2:
            return None
        model = build_model(model_kind)
        model.fit(features, np.asarray(labels, dtype=int))
        return model

    outcome_mode = model_kind.startswith("outcome_")
    family = model_kind.split("_")[1] if outcome_mode else model_kind.split("_", 1)[0]
    features: list[list[float]] = []
    labels: list[int] = []
    for row in train_rows:
        actual = base.actual_side(row)
        if actual not in SIDES:
            continue
        if outcome_mode:
            features.append(feature_vector(row, "home", family))
            labels.append(1 if actual == "home" else 0)
        else:
            for side in SIDES:
                features.append(feature_vector(row, side, family))
                labels.append(1 if side == actual else 0)
    if len(labels) < 40 or len(set(labels)) < 2:
        return None
    model = build_model(model_kind)
    model.fit(np.asarray(features, dtype=float), np.asarray(labels, dtype=int))
    return model


def model_training_rows(
    train_rows: list[Mapping[str, Any]], training_window: int
) -> list[Mapping[str, Any]]:
    return train_rows[-training_window:] if training_window > 0 else train_rows


def positive_probabilities(model: Any, values: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(values)
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        classifier = model.named_steps.get("logisticregression") or model.named_steps.get(
            "sgdclassifier"
        )
        classes = list(getattr(classifier, "classes_", []))
    index = classes.index(1) if 1 in classes else -1
    return probabilities[:, index]


def issue_predictions(
    rows: list[Mapping[str, Any]], model: Any, model_kind: str
) -> dict[int, tuple[str, float]]:
    if model_kind.startswith("hashed_"):
        home = positive_probabilities(
            model, [hashed_feature_dict(row, "home") for row in rows]
        )
        away = positive_probabilities(
            model, [hashed_feature_dict(row, "away") for row in rows]
        )
        return {
            id(row): ("home", float(home_prob))
            if home_prob >= away_prob
            else ("away", float(away_prob))
            for row, home_prob, away_prob in zip(rows, home, away)
        }

    outcome_mode = model_kind.startswith("outcome_")
    family = model_kind.split("_")[1] if outcome_mode else model_kind.split("_", 1)[0]
    if outcome_mode:
        home = positive_probabilities(
            model,
            np.asarray([feature_vector(row, "home", family) for row in rows], dtype=float),
        )
        return {
            id(row): ("home", float(probability))
            if probability >= 0.5
            else ("away", float(1.0 - probability))
            for row, probability in zip(rows, home)
        }
    home = positive_probabilities(
        model, np.asarray([feature_vector(row, "home", family) for row in rows], dtype=float)
    )
    away = positive_probabilities(
        model, np.asarray([feature_vector(row, "away", family) for row in rows], dtype=float)
    )
    return {
        id(row): ("home", float(home_prob))
        if home_prob >= away_prob
        else ("away", float(away_prob))
        for row, home_prob, away_prob in zip(rows, home, away)
    }


def fallback_prediction(row: Mapping[str, Any]) -> tuple[str, float]:
    home_cover = base.cover_prob(row, "home")
    away_cover = base.cover_prob(row, "away")
    if home_cover >= away_cover:
        return "home", max(home_cover, 0.5)
    return "away", max(away_cover, 0.5)


def score(row: Mapping[str, Any], side: str, probability: float, mode: str) -> float:
    features = base.side_features(row, side)
    if mode == "prob_ev":
        return probability * 0.65 + max(features["ev"], -0.8) * 0.25 + features["margin"] * 0.10
    if mode == "prob_cover":
        return probability * 0.65 + features["cover"] * 0.25 + features["margin"] * 0.10
    return probability


def historical_threshold(scores: list[float], target_share: float, window: int) -> float:
    history = scores[-window:] if window > 0 else scores
    if not history:
        return -math.inf
    ordered = sorted(history)
    watch_share = max(1.0 - target_share, 0.0)
    index = min(max(math.floor(len(ordered) * watch_share), 0), len(ordered) - 1)
    return ordered[index]


def empty_stats() -> dict[str, float | int]:
    return {"sample_count": 0, "action_count": 0, "hit_count": 0, "total_roi": 0.0}


def add_result(
    stats: dict[str, float | int], row: Mapping[str, Any], side: str
) -> None:
    stats["sample_count"] = int(stats["sample_count"]) + 1
    if side not in SIDES:
        return
    stats["action_count"] = int(stats["action_count"]) + 1
    stats["hit_count"] = int(stats["hit_count"]) + base.hit_for(row, side)
    stats["total_roi"] = float(stats["total_roi"]) + base.roi_for(row, side)


def replay_predictions(
    rows: list[Mapping[str, Any]], spec: Spec
) -> list[dict[str, Any]]:
    groups = base.rows_by_issue(rows)
    train_rows: list[Mapping[str, Any]] = []
    score_history: list[float] = []
    predictions: list[dict[str, Any]] = []
    for history_issue_count, (issue, raw_issue_rows) in enumerate(groups):
        issue_rows = augment_issue_rows(train_rows, raw_issue_rows)
        fit_rows = model_training_rows(train_rows, spec.training_window)
        model = fit_model(fit_rows, spec.model_kind)
        raw = (
            issue_predictions(issue_rows, model, spec.model_kind)
            if model is not None
            else {id(row): fallback_prediction(row) for row in issue_rows}
        )
        threshold = historical_threshold(
            score_history, spec.target_share, spec.history_window
        )
        current_scores: list[float] = []
        for row in issue_rows:
            side, probability = raw[id(row)]
            current_score = score(row, side, probability, spec.score_mode)
            current_scores.append(current_score)
            side_features = base.side_features(row, side)
            eligible = (
                current_score >= threshold
                and side_features["ev"] >= spec.min_ev
                and side_features["odds"] > 1.0
                and side_features["abs_line"] <= spec.max_abs_line
            )
            action_side = side if eligible else ""
            predictions.append(
                {
                    "issue": issue,
                    "match_id": str(base.row_value(row, "match_id", "") or ""),
                    "side": action_side,
                    "raw_side": side,
                    "probability": probability,
                    "score": current_score,
                    "threshold_from_prior_rows": (
                        threshold if math.isfinite(threshold) else None
                    ),
                    "training_sample_count": len(train_rows),
                    "model_training_sample_count": len(fit_rows),
                    "history_issue_count": history_issue_count,
                    "actual": base.actual_side(row),
                    "hit": base.hit_for(row, action_side),
                }
            )
        score_history.extend(current_scores)
        train_rows.extend(issue_rows)
    return predictions


def predict_live_rows(
    train_rows: list[Mapping[str, Any]],
    raw_rows: list[Mapping[str, Any]],
    spec: Spec = INDEPENDENT_SHADOW_SPEC,
) -> list[dict[str, Any]]:
    prior_predictions = replay_predictions(train_rows, spec)
    prior_scores = [float(item.get("score", 0.0) or 0.0) for item in prior_predictions]
    threshold = historical_threshold(prior_scores, spec.target_share, spec.history_window)
    prepared_train_rows: list[Mapping[str, Any]] = []
    for _issue, issue_rows in base.rows_by_issue(train_rows):
        prepared_train_rows.extend(augment_issue_rows(prepared_train_rows, issue_rows))
    rows = augment_issue_rows(prepared_train_rows, raw_rows)
    fit_rows = model_training_rows(prepared_train_rows, spec.training_window)
    model = fit_model(fit_rows, spec.model_kind)
    raw = (
        issue_predictions(rows, model, spec.model_kind)
        if model is not None
        else {id(row): fallback_prediction(row) for row in rows}
    )
    results: list[dict[str, Any]] = []
    for row in rows:
        side, probability = raw[id(row)]
        current_score = score(row, side, probability, spec.score_mode)
        side_features = base.side_features(row, side)
        action = (
            current_score >= threshold
            and side_features["ev"] >= spec.min_ev
            and side_features["odds"] > 1.0
            and side_features["abs_line"] <= spec.max_abs_line
        )
        results.append(
            {
                "match_id": str(base.row_value(row, "match_id", "") or ""),
                "side": side if action else "",
                "raw_side": side,
                "probability": probability,
                "score": current_score,
                "threshold_from_prior_rows": threshold if math.isfinite(threshold) else None,
                "training_sample_count": len(prepared_train_rows),
                "model_training_sample_count": len(fit_rows),
                "history_issue_count": len(base.rows_by_issue(prepared_train_rows)),
            }
        )
    return results


def audit_prediction_artifact(
    rows: list[Mapping[str, Any]], predictions: list[Mapping[str, Any]], spec: Spec
) -> dict[str, Any]:
    expected_ids = [str(base.row_value(row, "match_id", "") or "") for row in rows]
    prediction_ids = [str(item.get("match_id", "") or "") for item in predictions]
    if len(predictions) != len(rows):
        raise AssertionError("prediction row count does not match settled sample count")
    if len(set(prediction_ids)) != len(prediction_ids):
        raise AssertionError("prediction artifact contains duplicate match_id values")
    if set(prediction_ids) != set(expected_ids):
        raise AssertionError("prediction artifact does not cover the settled match set")

    prior_scores: list[float] = []
    prior_samples = 0
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for item in predictions:
        grouped.setdefault(str(item.get("issue", "") or ""), []).append(item)
    ordered_issues = [issue for issue, _issue_rows in base.rows_by_issue(rows)]
    for history_issue_count, issue in enumerate(ordered_issues):
        issue_predictions_rows = grouped.get(issue, [])
        expected_threshold = historical_threshold(
            prior_scores, spec.target_share, spec.history_window
        )
        for item in issue_predictions_rows:
            actual_threshold = item.get("threshold_from_prior_rows")
            if math.isfinite(expected_threshold):
                if actual_threshold is None or not math.isclose(
                    float(actual_threshold), expected_threshold, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise AssertionError("threshold uses data outside the prior score history")
            elif actual_threshold is not None:
                raise AssertionError("first issue threshold must have no prior value")
            if int(item.get("training_sample_count", -1)) != prior_samples:
                raise AssertionError("training sample count includes current-issue rows")
            expected_model_samples = (
                min(prior_samples, spec.training_window)
                if spec.training_window > 0
                else prior_samples
            )
            if "model_training_sample_count" in item and int(
                item.get("model_training_sample_count", -1)
            ) != expected_model_samples:
                raise AssertionError("model training window includes disallowed rows")
            if int(item.get("history_issue_count", -1)) != history_issue_count:
                raise AssertionError("history issue count is inconsistent")
        prior_scores.extend(float(item.get("score", 0.0) or 0.0) for item in issue_predictions_rows)
        prior_samples += len(issue_predictions_rows)
    return {
        "prediction_count": len(predictions),
        "unique_match_count": len(set(prediction_ids)),
        "issue_count": len(ordered_issues),
        "threshold_provenance_verified": True,
        "current_issue_excluded_from_training": True,
    }


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    by_model: dict[tuple[str, int], list[Spec]] = {}
    for spec in all_specs:
        by_model.setdefault((spec.model_kind, spec.training_window), []).append(spec)
    stats = {spec.name: empty_stats() for spec in all_specs}
    score_history = {spec.name: [] for spec in all_specs}
    action_history = {spec.name: [] for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []

    for issue, raw_issue_rows in groups:
        issue_rows = augment_issue_rows(train_rows, raw_issue_rows)
        models = {
            model_key: fit_model(
                model_training_rows(train_rows, model_key[1]), model_key[0]
            )
            for model_key in by_model
        }
        raw_by_model: dict[tuple[str, int], dict[int, tuple[str, float]]] = {}
        for model_key, model in models.items():
            model_kind, _training_window = model_key
            if model is None:
                raw_by_model[model_key] = {
                    id(row): fallback_prediction(row) for row in issue_rows
                }
            else:
                raw_by_model[model_key] = issue_predictions(issue_rows, model, model_kind)

        for spec in all_specs:
            threshold = historical_threshold(
                score_history[spec.name], spec.target_share, spec.history_window
            )
            current_scores: list[float] = []
            current_actions = 0
            for row in issue_rows:
                model_key = (spec.model_kind, spec.training_window)
                side, probability = raw_by_model[model_key][id(row)]
                current_score = score(row, side, probability, spec.score_mode)
                current_scores.append(current_score)
                side_features = base.side_features(row, side)
                eligible = (
                    current_score >= threshold
                    and side_features["ev"] >= spec.min_ev
                    and side_features["odds"] > 1.0
                    and side_features["abs_line"] <= spec.max_abs_line
                )
                action_side = side if eligible else ""
                add_result(stats[spec.name], row, action_side)
                current_actions += int(action_side in SIDES)
            score_history[spec.name].extend(current_scores)
            action_history[spec.name].append(current_actions)
        train_rows.extend(issue_rows)

    ranked: list[dict[str, Any]] = []
    spec_by_name = {spec.name: spec for spec in all_specs}
    for name, raw_stats in stats.items():
        metrics = base.metrics_from_stats(raw_stats)
        rolling = []
        counts = action_history[name]
        issue_sizes = [len(issue_rows) for _issue, issue_rows in groups]
        for index in range(max(len(counts) - 10 + 1, 0)):
            actions = sum(counts[index : index + 10])
            samples = sum(issue_sizes[index : index + 10])
            rolling.append(actions / samples if samples else 0.0)
        ranked.append(
            {
                "name": name,
                "spec": asdict(spec_by_name[name]),
                "metrics": {
                    **metrics,
                    "rolling_10_min_action_share": min(rolling) if rolling else 0.0,
                },
            }
        )
    ranked.sort(
        key=lambda item: (
            float(item["metrics"]["action_share"]) >= 0.70,
            float(item["metrics"]["hit_rate"]),
            float(item["metrics"]["action_share"]),
            float(item["metrics"]["roi_on_stake"]),
        ),
        reverse=True,
    )
    qualified = [
        item
        for item in ranked
        if float(item["metrics"]["action_share"]) >= 0.70
        and float(item["metrics"]["hit_rate"]) >= 0.70
    ]
    best = next(
        (item for item in ranked if float(item["metrics"]["action_share"]) >= 0.70),
        ranked[0] if ranked else {},
    )
    best_by_model_kind: dict[str, Any] = {}
    for model_kind in sorted({spec.model_kind for spec in all_specs}):
        candidates = [
            item for item in ranked if item["spec"]["model_kind"] == model_kind
        ]
        coverage_candidates = [
            item
            for item in candidates
            if float(item["metrics"]["action_share"]) >= 0.70
        ]
        selected = coverage_candidates[0] if coverage_candidates else (candidates[0] if candidates else {})
        if selected:
            best_by_model_kind[model_kind] = {
                **selected,
                "meets_action_share": bool(coverage_candidates),
            }
    best_spec = spec_by_name.get(str(best.get("name", "")))
    best_predictions = replay_predictions(rows, best_spec) if best_spec is not None else []
    artifact_audit = (
        audit_prediction_artifact(rows, best_predictions, best_spec)
        if best_spec is not None
        else {}
    )
    best_metrics = best.get("metrics", {}) if isinstance(best, Mapping) else {}
    best_actions = int(best_metrics.get("action_count", 0) or 0)
    best_hits = int(best_metrics.get("hit_count", 0) or 0)
    hits_needed = math.ceil(best_actions * 0.70)
    PREDICTIONS_PATH.write_text(
        json.dumps(best_predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Expanding and rolling-window walk-forward numeric and hashed models with per-row thresholds and history-state features computed only from earlier settled issues. No current-issue ranking, quota fill, warmup skip, frozen block, Exact Block Walk, match-id mapping, or current/future result input.",
        "proxy_warning": "Stored historical predictions were replay-created after kickoff. The test uses stored pre-match proxy fields; it is not evidence of contemporaneously logged live predictions.",
        "sample_count": len(rows),
        "issue_count": len(groups),
        "spec_count": len(all_specs),
        "qualified_count": len(qualified),
        "qualified": qualified[:20],
        "best_at_or_above_70_share": best,
        "target_gap": {
            "hits_needed_for_70_pct": hits_needed,
            "additional_hits_needed": max(hits_needed - best_hits, 0),
        },
        "best_by_model_kind": best_by_model_kind,
        "top_at_or_above_70_share": [
            item for item in ranked if float(item["metrics"]["action_share"]) >= 0.70
        ][:30],
        "leakage_guards": [
            "Every issue is predicted before that issue is appended to training data.",
            "Each row action is decided from that row score and a threshold derived only from earlier rows.",
            "No action count or ranking from the current issue affects another row.",
            "Settlement labels, ROI, final recommendations, WDL model outputs, score predictions, match_id and current/future labels are excluded.",
            "Handicap five-state probabilities are model estimates produced inside the isolated handicap path; they are not settlement labels.",
        ],
        "feature_policy": {
            "market": "Handicap-native probability outputs plus line, odds, movement and betting proxies.",
            "history": "Market family plus state rates computed only from rows settled before the current issue.",
            "broad": "Research-only replay proxies; some source pages were collected after kickoff and are not production-valid snapshots.",
            "hashed": "History family plus league/team and market buckets; result, WDL, score, final-decision and match-id fields are excluded.",
            "training_window": "Broad logistic candidates additionally test rolling model-fit windows; every historical row remains in the evaluation denominator.",
        },
        "artifact_audit": artifact_audit,
        "predictions_path": str(PREDICTIONS_PATH),
    }


def main() -> int:
    report = evaluate()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report.get("best_at_or_above_70_share", {})
    print(json.dumps({"output": str(OUTPUT_PATH), "qualified_count": report["qualified_count"], "best": best}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
