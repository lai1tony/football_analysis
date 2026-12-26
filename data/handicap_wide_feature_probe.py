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
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_wide_feature_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
HASH_FEATURES = 8192

TEXT_FIELDS = (
    "market_value_summary",
    "analysis_recent_form_home",
    "analysis_recent_form_away",
    "analysis_home_away_form",
    "analysis_head_to_head_summary",
    "injury_or_lineup_notes",
    "motivation_or_schedule_notes",
    "european_odds_movement_summary",
    "asian_handicap_summary",
    "betting_ratio_summary",
    "betting_heat_summary",
    "collected_sources",
    "collection_quality_summary",
    "predicted_score",
    "predicted_score_reason",
    "predicted_score_status",
    "predicted_score_model_name",
    "quant_score_candidates",
)

BLOCKED_FIELDS = {
    "actual_result",
    "actual_score",
    "settled_at",
    "hit_recommendation",
    "roi_delta",
    "roi_source",
    "handicap_actual_result",
    "handicap_hit",
    "handicap_roi_delta",
    "notes",
    "recommendation",
    "recommended_outcome",
    "risk_level",
    "suggested_stake_pct",
    "algo_recommendation",
    "algo_recommended_outcome",
    "algo_risk_level",
    "algo_suggested_stake_pct",
    "effective_recommendation",
    "effective_stake_pct",
    "effective_action_source",
    "manual_review_status",
    "manual_review_reason",
    "manual_review_requested_at",
    "manual_review_resolved_at",
    "manual_review_notes",
    "llm_review_enabled",
    "llm_review_status",
    "llm_review_decision",
    "llm_review_target_action",
    "llm_review_reason",
    "arbiter_review_enabled",
    "arbiter_review_status",
    "arbiter_review_decision",
    "arbiter_review_target_action",
    "arbiter_review_reason",
    "final_resolution_reason",
    "handicap_recommendation",
    "handicap_recommended_side",
    "handicap_reason",
    "match_id",
    "prediction_run_id",
    "feedback_id",
}


@dataclass(frozen=True)
class WideSpec:
    name: str
    alpha: float
    penalty: str
    l1_ratio: float
    quota_share: float
    score_mode: str


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def clean_token(value: Any) -> str:
    return str(value or "").strip().lower()


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


def scaled_number(value: Any) -> float:
    number = base.safe_float(value)
    if not math.isfinite(number):
        return 0.0
    if abs(number) > 12.0:
        return math.copysign(math.log1p(abs(number)) / 4.0, number)
    return max(min(number, 12.0), -12.0)


def add_numeric(features: dict[str, float], name: str, value: Any, scale: float = 1.0) -> None:
    number = scaled_number(value)
    if number:
        features[f"num:{name}"] += number / scale


def add_token(features: dict[str, float], token: str, value: float = 1.0) -> None:
    token = token.strip().lower()
    if token:
        features[f"tok:{token}"] += value


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in re.findall(r"[\w\u4e00-\u9fff]+", text.lower()):
        if len(token) > 18:
            tokens.extend(token[index : index + 6] for index in range(0, len(token), 3))
        elif len(token) > 1:
            tokens.append(token)
    return tokens[:80]


def flatten_payload(value: Any, prefix: str = "") -> tuple[dict[str, float], dict[str, str]]:
    numeric: dict[str, float] = {}
    categorical: dict[str, str] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_key = f"{prefix}.{key}" if prefix else str(key)
            child_numeric, child_categorical = flatten_payload(child, child_key)
            numeric.update(child_numeric)
            categorical.update(child_categorical)
    elif isinstance(value, list):
        categorical[f"{prefix}.count"] = str(len(value))
        for index, item in enumerate(value[:6]):
            if isinstance(item, (str, int, float)) or item is None:
                categorical[f"{prefix}.{index}"] = str(item or "")
            else:
                child_numeric, child_categorical = flatten_payload(item, f"{prefix}.{index}")
                numeric.update(child_numeric)
                categorical.update(child_categorical)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric[prefix] = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if text:
            categorical[prefix] = text[:80]
    return numeric, categorical


def parsed_payload(row: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    if isinstance(row, dict) and "_wide_payload" in row:
        cached = row["_wide_payload"]
        if isinstance(cached, tuple):
            return cached
    try:
        payload = json.loads(str(base.row_value(row, "feature_payload", "") or "{}"))
    except json.JSONDecodeError:
        payload = {}
    result = flatten_payload(payload)
    if isinstance(row, dict):
        row["_wide_payload"] = result
    return result


def marker_side(path: str) -> str:
    parts = re.split(r"([._])", path)
    words = [part for part in parts if part not in {".", "_"}]
    for word in words:
        if word == "home" or word.startswith("home_") or word.endswith("_home"):
            return "home"
        if word == "away" or word.startswith("away_") or word.endswith("_away"):
            return "away"
    if ".home" in path or "_home" in path or "home_" in path:
        return "home"
    if ".away" in path or "_away" in path or "away_" in path:
        return "away"
    return ""


def normalize_side_path(path: str) -> str:
    value = path
    value = value.replace("recent_home", "recent_SIDE").replace("recent_away", "recent_SIDE")
    value = value.replace("strength_home", "strength_SIDE").replace("strength_away", "strength_SIDE")
    value = value.replace("_home", "_SIDE").replace("_away", "_SIDE")
    value = value.replace("home_", "SIDE_").replace("away_", "SIDE_")
    value = value.replace(".home", ".SIDE").replace(".away", ".SIDE")
    return value


def swapped_side_path(path: str, side: str) -> str:
    other = other_side(side)
    swaps = (
        (f"recent_{side}", f"recent_{other}"),
        (f"strength_{side}", f"strength_{other}"),
        (f"_{side}", f"_{other}"),
        (f"{side}_", f"{other}_"),
        (f".{side}", f".{other}"),
    )
    value = path
    for old, new in swaps:
        value = value.replace(old, new)
    return value


def add_payload_features(features: dict[str, float], row: Mapping[str, Any], side: str) -> None:
    numeric, categorical = parsed_payload(row)
    for path, value in numeric.items():
        side_marker = marker_side(path)
        if side_marker == side:
            generic = normalize_side_path(path)
            other_value = numeric.get(swapped_side_path(path, side), 0.0)
            add_numeric(features, f"payload:self:{generic}", value)
            add_numeric(features, f"payload:other:{generic}", other_value)
            add_numeric(features, f"payload:diff:{generic}", value - other_value)
        elif not side_marker:
            add_numeric(features, f"payload:neutral:{path}", value)
    for path, value in categorical.items():
        side_marker = marker_side(path)
        if side_marker and side_marker != side:
            continue
        generic = normalize_side_path(path) if side_marker else path
        for token in tokenize(value):
            add_token(features, f"payload:{generic}:{token}", 0.25)


def add_row_numeric_features(features: dict[str, float], row: Mapping[str, Any], side: str) -> None:
    other = other_side(side)
    side_sign = 1.0 if side == "home" else -1.0
    named_values = dict(zip([f"base_{index}" for index in range(28)], base.side_success_numeric_vector(row, side)))
    for name, value in named_values.items():
        add_numeric(features, name, value)
    for key, value in row.items():
        if key in BLOCKED_FIELDS or key.startswith("_"):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            side_marker = marker_side(key)
            if side_marker == side:
                other_key = swapped_side_path(key, side)
                other_value = row.get(other_key, 0.0)
                generic = normalize_side_path(key)
                add_numeric(features, f"row:self:{generic}", value)
                add_numeric(features, f"row:other:{generic}", other_value)
                add_numeric(features, f"row:diff:{generic}", base.safe_float(value) - base.safe_float(other_value))
            elif not side_marker:
                add_numeric(features, f"row:neutral:{key}", value)
    add_numeric(features, "line_side_signed", side_sign * base.safe_float(base.row_value(row, "handicap_line", 0.0)))
    add_numeric(
        features,
        "line_move_side_signed",
        side_sign
        * (
            base.safe_float(base.row_value(row, "handicap_line", 0.0))
            - base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
        ),
    )
    add_numeric(
        features,
        "market_side_diff",
        base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"market_{other}_prob", 0.0)),
    )
    add_numeric(
        features,
        "final_side_diff",
        base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"final_{other}_prob", 0.0)),
    )


def add_categorical_features(features: dict[str, float], row: Mapping[str, Any], side: str) -> None:
    other = other_side(side)
    league = clean_token(base.row_value(row, "league", ""))
    team = clean_token(base.row_value(row, f"{side}_team", ""))
    opponent = clean_token(base.row_value(row, f"{other}_team", ""))
    line = floor_bucket(base.row_value(row, "handicap_line", 0.0), 0.25, 5.0)
    abs_line = floor_bucket(abs(base.safe_float(base.row_value(row, "handicap_line", 0.0))), 0.25)
    confidence = floor_bucket(base.row_value(row, "handicap_confidence", 0.0), 0.10)
    quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    features_for_side = base.side_features(row, side)
    cover = floor_bucket(features_for_side["cover"], 0.05)
    margin = floor_bucket(features_for_side["margin"], 0.05, 2.0)
    ev = floor_bucket(features_for_side["ev"], 0.10, 5.0)
    for token in (
        f"side={side}",
        f"league={league}",
        f"team={team}",
        f"opponent={opponent}",
        f"league_team={league}|{team}",
        f"league_opponent={league}|{opponent}",
        f"line={line:.2f}|side={side}",
        f"absline={abs_line:.2f}|side={side}",
        f"league_line={league}|{line:.2f}|side={side}",
        f"cover={cover:.2f}|side={side}",
        f"margin={margin:.2f}|side={side}",
        f"ev={ev:.2f}|side={side}",
        f"conf={confidence:.2f}|side={side}",
        f"quality={quality:.2f}|side={side}",
        f"line_cover={line:.2f}|{cover:.2f}|side={side}",
        f"line_ev={line:.2f}|{ev:.2f}|side={side}",
    ):
        add_token(features, token)
    match_time = str(base.row_value(row, "match_time", "") or "").strip().replace("/", "-")
    if match_time:
        try:
            dt = datetime.fromisoformat(match_time)
            add_token(features, f"month={dt.month:02d}")
            add_token(features, f"weekday={dt.weekday()}")
            add_token(features, f"hour={dt.hour:02d}")
        except ValueError:
            add_token(features, f"match_time_prefix={match_time[:7].lower()}")


def add_text_features(features: dict[str, float], row: Mapping[str, Any], side: str) -> None:
    for field in TEXT_FIELDS:
        raw = str(base.row_value(row, field, "") or "").strip()
        if not raw:
            continue
        marker = marker_side(field)
        if marker and marker != side:
            continue
        prefix = normalize_side_path(field) if marker else field
        for token in tokenize(raw):
            add_token(features, f"text:{prefix}:{token}", 0.35)


def side_feature_dict(row: Mapping[str, Any], side: str) -> dict[str, float]:
    if isinstance(row, dict):
        cache_key = f"_wide_features_{side}"
        cached = row.get(cache_key)
        if isinstance(cached, dict):
            return cached
    features: dict[str, float] = defaultdict(float)
    add_row_numeric_features(features, row, side)
    add_payload_features(features, row, side)
    add_categorical_features(features, row, side)
    add_text_features(features, row, side)
    result = dict(features)
    if isinstance(row, dict):
        row[cache_key] = result
    return result


def build_examples(rows: list[Mapping[str, Any]]) -> tuple[list[dict[str, float]], list[int]]:
    features: list[dict[str, float]] = []
    labels: list[int] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in SIDES:
            continue
        for side in SIDES:
            features.append(side_feature_dict(row, side))
            labels.append(1 if actual == side else 0)
    return features, labels


def model_key(spec: WideSpec) -> tuple[float, str, float]:
    return spec.alpha, spec.penalty, spec.l1_ratio


def specs() -> list[WideSpec]:
    items: list[WideSpec] = []
    for alpha in (0.0001, 0.0003, 0.001, 0.003):
        for penalty, l1_ratio in (("l2", 0.15), ("elasticnet", 0.15), ("elasticnet", 0.50)):
            for quota in (0.70, 0.71, 0.72):
                for score_mode in ("prob", "gap", "prob_cover", "prob_ev", "prob_quality"):
                    name = (
                        f"wide_sgd|a{alpha:g}|{penalty}|l1{l1_ratio:.2f}"
                        f"|q{quota:.2f}|{score_mode}"
                    )
                    items.append(WideSpec(name, alpha, penalty, l1_ratio, quota, score_mode))
    return items


def fit_model(train_features: list[dict[str, float]], train_labels: list[int], spec: WideSpec) -> Any | None:
    if len(train_labels) < 40 or len(set(train_labels)) < 2:
        return None
    hasher = FeatureHasher(n_features=HASH_FEATURES, input_type="dict", alternate_sign=False)
    classifier = SGDClassifier(
        loss="log_loss",
        penalty=spec.penalty,
        alpha=spec.alpha,
        l1_ratio=spec.l1_ratio,
        max_iter=2000,
        tol=1e-4,
        random_state=42,
    )
    model = make_pipeline(hasher, MaxAbsScaler(), classifier)
    model.fit(train_features, np.asarray(train_labels, dtype=int))
    return model


def positive_index(model: Any) -> int:
    classifier = model.named_steps["sgdclassifier"]
    classes = list(getattr(classifier, "classes_", []))
    return classes.index(1) if 1 in classes else len(classes) - 1


def predict_side_probs(model: Any, issue_rows: list[Mapping[str, Any]]) -> dict[int, dict[str, float]]:
    side_features: list[dict[str, float]] = []
    index: list[tuple[int, str]] = []
    for row in issue_rows:
        for side in SIDES:
            side_features.append(side_feature_dict(row, side))
            index.append((id(row), side))
    probs = model.predict_proba(side_features)[:, positive_index(model)]
    output: dict[int, dict[str, float]] = defaultdict(dict)
    for (row_id, side), probability in zip(index, probs):
        output[row_id][side] = float(probability)
    return output


def row_score(row: Mapping[str, Any], side: str, probability: float, gap: float, spec: WideSpec) -> float:
    side_features_local = base.side_features(row, side)
    if spec.score_mode == "gap":
        return probability + 0.45 * gap
    if spec.score_mode == "prob_cover":
        return probability * 0.62 + side_features_local["cover"] * 0.25 + side_features_local["margin"] * 0.13
    if spec.score_mode == "prob_ev":
        return probability * 0.62 + max(side_features_local["ev"], -0.80) * 0.23 + side_features_local["margin"] * 0.15
    if spec.score_mode == "prob_quality":
        return probability * 0.62 + side_features_local["quality"] * 0.20 + side_features_local["confidence"] * 0.18
    return probability


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
    }


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    spec_by_name = {spec.name: spec for spec in all_specs}
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            continue
        train_features, train_labels = build_examples(train_rows)
        models: dict[tuple[float, str, float], Any] = {}
        for key in sorted({model_key(spec) for spec in all_specs}):
            template = next(spec for spec in all_specs if model_key(spec) == key)
            model = fit_model(train_features, train_labels, template)
            if model is not None:
                models[key] = model
        predictions: dict[tuple[float, str, float], dict[int, dict[str, float]]] = {
            key: predict_side_probs(model, issue_rows) for key, model in models.items()
        }
        for spec in all_specs:
            spec_stats = stats[spec.name]
            probs_by_row = predictions.get(model_key(spec))
            if probs_by_row is None:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                side_probs = probs_by_row[id(row)]
                home_prob = float(side_probs.get("home", 0.5))
                away_prob = float(side_probs.get("away", 0.5))
                if home_prob >= away_prob:
                    side = "home"
                    probability = home_prob
                else:
                    side = "away"
                    probability = away_prob
                score = row_score(row, side, probability, abs(home_prob - away_prob), spec)
                scored.append((score, -row_index, row, side))
            scored.sort(reverse=True)
            selected = {
                id(row): side
                for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * spec.quota_share)]
            }
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": name, "spec": asdict(spec_by_name[name]), "metrics": summarize(values)}
        for name, values in stats.items()
    ]
    ranked_ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "hash_features": HASH_FEATURES,
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ranked_ge70[0] if ranked_ge70 else {},
        "top_with_action_share_ge_70": ranked_ge70[:25],
        "leakage_guards": [
            "Models train only on issues before the scored issue.",
            "Each match is represented as home-side and away-side candidate examples.",
            "Feature extraction excludes settlement, ROI, final recommendation, review, match_id, and handicap_reason fields.",
            "Current issue labels are used only for metrics after side selection.",
            "No match_id side map or current/future settlement result is used for side selection.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({"best_ge70": report["best_with_action_share_ge_70"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
