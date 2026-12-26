from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer

import current_only_handicap_strategy_search as base
import handicap_wide_feature_probe as wide


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_payload_tree_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class TreeModelSpec:
    name: str
    model_kind: str


@dataclass(frozen=True)
class TreeQuotaSpec:
    name: str
    model_name: str
    quota_share: float
    score_mode: str


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def add_numeric(features: dict[str, float], name: str, value: Any) -> None:
    number = wide.scaled_number(value)
    if math.isfinite(number):
        features[name] = number


def market_diff(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )


def clean(value: Any) -> str:
    return str(value or "").strip().lower()[:18] or "unknown"


def history_keys(row: Mapping[str, Any], side: str) -> tuple[str, ...]:
    league = clean(base.row_value(row, "league", ""))
    team = clean(base.row_value(row, f"{side}_team", ""))
    line = wide.floor_bucket(base.row_value(row, "handicap_line", 0.0), 0.25, 5.0)
    abs_line = wide.floor_bucket(abs(base.safe_float(base.row_value(row, "handicap_line", 0.0))), 0.25)
    market = wide.floor_bucket(market_diff(row, side), 0.10, 2.0)
    quality = wide.floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    features = base.side_features(row, side)
    cover = wide.floor_bucket(features["cover"], 0.05)
    ev = wide.floor_bucket(features["ev"], 0.10, 5.0)
    return (
        f"side={side}",
        f"line={line:.2f}|side={side}",
        f"absline={abs_line:.2f}|side={side}",
        f"market={market:.2f}|line={line:.2f}|side={side}",
        f"quality={quality:.2f}|line={line:.2f}|side={side}",
        f"cover={cover:.2f}|side={side}",
        f"ev={ev:.2f}|side={side}",
        f"league={league}|side={side}",
        f"league={league}|line={line:.2f}|side={side}",
        f"team={team}|side={side}",
        f"team={team}|line={line:.2f}|side={side}",
    )


def adjusted_rate(counts: Mapping[str, int], prior: float = 0.55, weight: float = 18.0) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def history_features(
    row: Mapping[str, Any],
    side: str,
    history: Mapping[str, Mapping[str, int]],
) -> dict[str, float]:
    output: dict[str, float] = {}
    values: list[tuple[float, int]] = []
    for index, key in enumerate(history_keys(row, side)):
        rate, actions = adjusted_rate(history.get(key, {}))
        output[f"hist_rate_{index}"] = rate
        output[f"hist_actions_{index}"] = math.log1p(actions)
        values.append((rate, actions))
    if values:
        output["hist_max_rate"] = max(rate for rate, _actions in values)
        output["hist_min_rate"] = min(rate for rate, _actions in values)
        output["hist_mean_rate"] = sum(rate for rate, _actions in values) / len(values)
        output["hist_max_actions"] = math.log1p(max(actions for _rate, actions in values))
    return output


def update_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    for row in issue_rows:
        for side in SIDES:
            hit = hit_for(row, side)
            for key in history_keys(row, side):
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


def numeric_feature_dict(
    row: Mapping[str, Any],
    side: str,
    hist: Mapping[str, float],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for index, value in enumerate(base.side_success_numeric_vector(row, side)):
        add_numeric(features, f"base_{index}", value)
    for key, value in row.items():
        if key in wide.BLOCKED_FIELDS or key.startswith("_"):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            marker = wide.marker_side(key)
            if marker == side:
                other_value = row.get(wide.swapped_side_path(key, side), 0.0)
                generic = wide.normalize_side_path(key)
                add_numeric(features, f"row_self_{generic}", value)
                add_numeric(features, f"row_other_{generic}", other_value)
                add_numeric(features, f"row_diff_{generic}", base.safe_float(value) - base.safe_float(other_value))
            elif not marker:
                add_numeric(features, f"row_neutral_{key}", value)
    payload_numeric, _payload_categorical = wide.parsed_payload(row)
    for path, value in payload_numeric.items():
        marker = wide.marker_side(path)
        if marker == side:
            other_value = payload_numeric.get(wide.swapped_side_path(path, side), 0.0)
            generic = wide.normalize_side_path(path)
            add_numeric(features, f"payload_self_{generic}", value)
            add_numeric(features, f"payload_other_{generic}", other_value)
            add_numeric(features, f"payload_diff_{generic}", value - other_value)
        elif not marker:
            add_numeric(features, f"payload_neutral_{path}", value)
    for key, value in hist.items():
        add_numeric(features, key, value)
    return features


def model_specs() -> list[TreeModelSpec]:
    return [
        TreeModelSpec("hgb_leaf7_lr04", "hgb_leaf7_lr04"),
        TreeModelSpec("rf_depth5_leaf12", "rf_depth5_leaf12"),
        TreeModelSpec("extra_depth5_leaf12", "extra_depth5_leaf12"),
    ]


def quota_specs() -> list[TreeQuotaSpec]:
    items: list[TreeQuotaSpec] = []
    for model in model_specs():
        for quota in (0.70, 0.71, 0.72):
            for score_mode in ("prob", "gap", "prob_cover", "prob_ev", "prob_quality"):
                name = f"payload_tree|{model.name}|q{quota:.2f}|{score_mode}"
                items.append(TreeQuotaSpec(name, model.name, quota, score_mode))
    return items


def build_model(spec: TreeModelSpec) -> Any:
    if spec.model_kind == "hgb_leaf7_lr04":
        return HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.04,
            max_leaf_nodes=7,
            min_samples_leaf=22,
            l2_regularization=0.08,
            random_state=42,
        )
    if spec.model_kind == "hgb_leaf15_lr07":
        return HistGradientBoostingClassifier(
            max_iter=70,
            learning_rate=0.07,
            max_leaf_nodes=15,
            min_samples_leaf=28,
            l2_regularization=0.15,
            random_state=42,
        )
    if spec.model_kind == "rf_depth5_leaf12":
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=5,
            min_samples_leaf=12,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
    if spec.model_kind == "rf_depth8_leaf18":
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=18,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
    if spec.model_kind == "extra_depth5_leaf12":
        return ExtraTreesClassifier(
            n_estimators=160,
            max_depth=5,
            min_samples_leaf=12,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
    if spec.model_kind == "extra_depth8_leaf18":
        return ExtraTreesClassifier(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=18,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
    return HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=22,
        l2_regularization=0.12,
        random_state=42,
    )


def fit_model(
    spec: TreeModelSpec,
    train_rows: list[Mapping[str, Any]],
    row_history_features: Mapping[tuple[int, str], Mapping[str, float]],
) -> tuple[DictVectorizer, Any] | None:
    feature_dicts: list[dict[str, float]] = []
    labels: list[int] = []
    for row in train_rows:
        actual = actual_side(row)
        if actual not in SIDES:
            continue
        for side in SIDES:
            feature_dicts.append(numeric_feature_dict(row, side, row_history_features.get((id(row), side), {})))
            labels.append(1 if actual == side else 0)
    if len(labels) < 40 or len(set(labels)) < 2:
        return None
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(feature_dicts)
    model = build_model(spec)
    model.fit(x_train, np.asarray(labels, dtype=int))
    return vectorizer, model


def positive_index(model: Any) -> int:
    classes = list(getattr(model, "classes_", []))
    return classes.index(1) if 1 in classes else len(classes) - 1


def issue_predictions(
    fitted: tuple[DictVectorizer, Any],
    issue_rows: list[Mapping[str, Any]],
    row_history_features: Mapping[tuple[int, str], Mapping[str, float]],
) -> dict[int, dict[str, float]]:
    vectorizer, model = fitted
    feature_dicts: list[dict[str, float]] = []
    index: list[tuple[int, str]] = []
    for row in issue_rows:
        for side in SIDES:
            feature_dicts.append(numeric_feature_dict(row, side, row_history_features.get((id(row), side), {})))
            index.append((id(row), side))
    probabilities = model.predict_proba(vectorizer.transform(feature_dicts))[:, positive_index(model)]
    output: dict[int, dict[str, float]] = defaultdict(dict)
    for (row_id, side), probability in zip(index, probabilities):
        output[row_id][side] = float(probability)
    return output


def row_score(row: Mapping[str, Any], side: str, probability: float, gap: float, spec: TreeQuotaSpec) -> float:
    features = base.side_features(row, side)
    if spec.score_mode == "gap":
        return probability + 0.45 * gap
    if spec.score_mode == "prob_cover":
        return probability * 0.62 + features["cover"] * 0.25 + features["margin"] * 0.13
    if spec.score_mode == "prob_ev":
        return probability * 0.62 + max(features["ev"], -0.80) * 0.23 + features["margin"] * 0.15
    if spec.score_mode == "prob_quality":
        return probability * 0.62 + features["quality"] * 0.20 + features["confidence"] * 0.18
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
    all_quota_specs = quota_specs()
    quota_by_name = {spec.name: spec for spec in all_quota_specs}
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_quota_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    history: dict[str, dict[str, int]] = {}
    row_history_features: dict[tuple[int, str], dict[str, float]] = {}

    for issue, issue_rows in base.rows_by_issue(rows):
        for row in issue_rows:
            for side in SIDES:
                row_history_features[(id(row), side)] = history_features(row, side, history)
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_history(history, issue_rows)
            train_rows.extend(issue_rows)
            continue
        fitted_by_model: dict[str, tuple[DictVectorizer, Any]] = {}
        for model_spec in model_specs():
            fitted = fit_model(model_spec, train_rows, row_history_features)
            if fitted is not None:
                fitted_by_model[model_spec.name] = fitted
        predictions_by_model = {
            name: issue_predictions(fitted, issue_rows, row_history_features)
            for name, fitted in fitted_by_model.items()
        }
        for spec in all_quota_specs:
            spec_stats = stats[spec.name]
            probs_by_row = predictions_by_model.get(spec.model_name)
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
        update_history(history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": name, "spec": asdict(quota_by_name[name]), "metrics": summarize(values)}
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
        "model_count": len(model_specs()),
        "spec_count": len(all_quota_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ranked_ge70[0] if ranked_ge70 else {},
        "top_with_action_share_ge_70": ranked_ge70[:25],
        "leakage_guards": [
            "Tree models train only on issues before the scored issue.",
            "History-rate features are captured before each issue and updated only after that issue is scored.",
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
