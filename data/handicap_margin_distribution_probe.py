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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base
import handicap_wide_feature_probe as wide


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_margin_distribution_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
BLOCKED_FIELDS = set(wide.BLOCKED_FIELDS) | {
    "actual_result",
    "actual_score",
    "result_status",
    "handicap_actual_result",
    "handicap_hit",
    "handicap_roi_delta",
}


@dataclass(frozen=True)
class MarginModelSpec:
    name: str
    model_kind: str
    window: int


@dataclass(frozen=True)
class MarginQuotaSpec:
    name: str
    model_name: str
    quota_share: float
    residual_scope: str
    min_residuals: int
    score_mode: str


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def actual_margin(row: Mapping[str, Any]) -> float | None:
    parts = [int(item) for item in re.findall(r"\d+", str(base.row_value(row, "actual_score", "") or ""))[:2]]
    return float(parts[0] - parts[1]) if len(parts) == 2 else None


def parse_score_margin(value: Any) -> float:
    parts = [int(item) for item in re.findall(r"\d+", str(value or ""))[:2]]
    return float(parts[0] - parts[1]) if len(parts) == 2 else 0.0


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


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


def add_numeric(features: dict[str, float], key: str, value: Any) -> None:
    number = wide.scaled_number(value)
    if math.isfinite(number):
        features[key] = number


def add_categorical(features: dict[str, float], key: str, value: Any) -> None:
    text = str(value or "").strip().lower()
    if text:
        features[f"{key}={text[:24]}"] = 1.0


def score_candidate_features(row: Mapping[str, Any]) -> dict[str, float]:
    output: dict[str, float] = {}
    predicted_margin = parse_score_margin(base.row_value(row, "predicted_score", ""))
    add_numeric(output, "score_predicted_margin", predicted_margin)
    add_numeric(output, "score_predicted_confidence", base.row_value(row, "predicted_score_confidence", 0.0))
    try:
        candidates = json.loads(str(base.row_value(row, "quant_score_candidates", "") or "[]"))
    except json.JSONDecodeError:
        candidates = []
    if isinstance(candidates, list):
        total_weight = 0.0
        weighted_margin = 0.0
        home_cover_like = 0.0
        away_cover_like = 0.0
        line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
        for item in candidates[:8]:
            if not isinstance(item, Mapping):
                continue
            probability = max(base.safe_float(item.get("probability", 0.0)), 0.0)
            margin = parse_score_margin(item.get("score", ""))
            total_weight += probability
            weighted_margin += probability * margin
            if margin + line > 0:
                home_cover_like += probability
            elif margin + line < 0:
                away_cover_like += probability
        if total_weight > 0.0:
            add_numeric(output, "score_candidate_margin", weighted_margin / total_weight)
            add_numeric(output, "score_candidate_home_cover", home_cover_like / total_weight)
            add_numeric(output, "score_candidate_away_cover", away_cover_like / total_weight)
            add_numeric(output, "score_candidate_cover_gap", (home_cover_like - away_cover_like) / total_weight)
    return output


def feature_dict(row: Mapping[str, Any]) -> dict[str, float]:
    if isinstance(row, dict):
        cached = row.get("_margin_distribution_features")
        if isinstance(cached, dict):
            return cached
    features: dict[str, float] = {}
    for key, value in row.items():
        if key in BLOCKED_FIELDS or key.startswith("_"):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            marker = wide.marker_side(key)
            if marker == "home":
                other_value = row.get(wide.swapped_side_path(key, "home"), 0.0)
                generic = wide.normalize_side_path(key)
                add_numeric(features, f"row_home_{generic}", value)
                add_numeric(features, f"row_away_{generic}", other_value)
                add_numeric(features, f"row_diff_{generic}", base.safe_float(value) - base.safe_float(other_value))
            elif marker == "away":
                continue
            else:
                add_numeric(features, f"row_neutral_{key}", value)

    payload_numeric, payload_categorical = wide.parsed_payload(row)
    for path, value in payload_numeric.items():
        marker = wide.marker_side(path)
        if marker == "home":
            other_value = payload_numeric.get(wide.swapped_side_path(path, "home"), 0.0)
            generic = wide.normalize_side_path(path)
            add_numeric(features, f"payload_home_{generic}", value)
            add_numeric(features, f"payload_away_{generic}", other_value)
            add_numeric(features, f"payload_diff_{generic}", value - other_value)
        elif marker == "away":
            continue
        else:
            add_numeric(features, f"payload_neutral_{path}", value)

    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    add_numeric(features, "line", line)
    add_numeric(features, "initial_line", initial_line)
    add_numeric(features, "line_move", line - initial_line)
    add_numeric(features, "market_home_minus_away", base.safe_float(base.row_value(row, "market_home_prob", 0.0)) - base.safe_float(base.row_value(row, "market_away_prob", 0.0)))
    add_numeric(features, "final_home_minus_away", base.safe_float(base.row_value(row, "final_home_prob", 0.0)) - base.safe_float(base.row_value(row, "final_away_prob", 0.0)))
    add_numeric(features, "handicap_cover_gap", base.cover_prob(row, "home") - base.cover_prob(row, "away"))
    add_numeric(features, "handicap_ev_gap", base.side_ev(row, "home") - base.side_ev(row, "away"))
    features.update(score_candidate_features(row))

    add_categorical(features, "league", base.row_value(row, "league", ""))
    add_categorical(features, "line_bucket", f"{floor_bucket(line, 0.25, 5.0):.2f}")
    add_categorical(features, "abs_line_bucket", f"{floor_bucket(abs(line), 0.25):.2f}")
    add_categorical(features, "quality_bucket", f"{floor_bucket(base.row_value(row, 'quality_score', 0.0), 0.10):.2f}")
    for path, value in payload_categorical.items():
        if wide.marker_side(path):
            continue
        text = str(value or "").strip()
        if text and len(features) < 420:
            add_categorical(features, f"payload_{path[:40]}", text[:32])

    if isinstance(row, dict):
        row["_margin_distribution_features"] = features
    return features


def residual_keys(row: Mapping[str, Any]) -> dict[str, str]:
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
    quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    return {
        "global": "global",
        "line": f"line={floor_bucket(line, 0.25, 5.0):.2f}",
        "abs_line": f"abs_line={floor_bucket(abs(line), 0.25):.2f}",
        "league": f"league={league}",
        "league_line": f"league={league}|line={floor_bucket(line, 0.25, 5.0):.2f}",
        "quality_line": f"quality={quality:.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}",
    }


def model_specs() -> list[MarginModelSpec]:
    items: list[MarginModelSpec] = []
    for window in (320, 0):
        label = window if window else "all"
        for model_kind in ("ridge", "hgb"):
            items.append(MarginModelSpec(f"margin_{model_kind}|w{label}", model_kind, window))
    return items


def quota_specs() -> list[MarginQuotaSpec]:
    items: list[MarginQuotaSpec] = []
    for model in model_specs():
        for quota in (0.70, 0.71):
            for residual_scope in ("global", "line", "quality_line"):
                for min_residuals in (16,):
                    for score_mode in ("prob", "prob_ev", "prob_market"):
                        name = (
                            f"margin_dist|{model.name}|q{quota:.2f}|res={residual_scope}"
                            f"|n{min_residuals}|{score_mode}"
                        )
                        items.append(MarginQuotaSpec(name, model.name, quota, residual_scope, min_residuals, score_mode))
    return items


def build_model(kind: str) -> Any:
    if kind == "ridge":
        return make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=4.0))
    return HistGradientBoostingRegressor(
        max_iter=90,
        learning_rate=0.045,
        max_leaf_nodes=9,
        min_samples_leaf=18,
        l2_regularization=0.08,
        random_state=42,
    )


def fit_model(spec: MarginModelSpec, train_rows: list[Mapping[str, Any]]) -> tuple[DictVectorizer, Any, np.ndarray, list[Mapping[str, Any]]] | None:
    model_rows = train_rows[-spec.window :] if spec.window else train_rows
    features: list[dict[str, float]] = []
    labels: list[float] = []
    usable_rows: list[Mapping[str, Any]] = []
    for row in model_rows:
        margin = actual_margin(row)
        if margin is None:
            continue
        features.append(feature_dict(row))
        labels.append(margin)
        usable_rows.append(row)
    if len(labels) < 60:
        return None
    vectorizer = DictVectorizer(sparse=spec.model_kind in {"ridge", "huber"})
    x_train = vectorizer.fit_transform(features)
    model = build_model(spec.model_kind)
    model.fit(x_train, np.asarray(labels, dtype=float))
    train_pred = np.asarray(model.predict(x_train), dtype=float)
    residuals = np.asarray(labels, dtype=float) - train_pred
    return vectorizer, model, residuals, usable_rows


def residual_pool(
    row: Mapping[str, Any],
    residuals: np.ndarray,
    residual_rows: list[Mapping[str, Any]],
    spec: MarginQuotaSpec,
) -> np.ndarray:
    keys = residual_keys(row)
    target = keys.get(spec.residual_scope, "global")
    selected = [
        residual
        for residual, residual_row in zip(residuals, residual_rows)
        if residual_keys(residual_row).get(spec.residual_scope, "global") == target
    ]
    if len(selected) >= spec.min_residuals:
        return np.asarray(selected, dtype=float)
    return residuals


def cover_probabilities(mu: float, line: float, residuals: np.ndarray) -> tuple[float, float]:
    adjusted = mu + residuals + line
    home = float(np.mean(adjusted > 0.0)) if len(adjusted) else 0.0
    away = float(np.mean(adjusted < 0.0)) if len(adjusted) else 0.0
    return home, away


def row_score(row: Mapping[str, Any], side: str, probability: float, gap: float, spec: MarginQuotaSpec) -> float:
    features = base.side_features(row, side)
    if spec.score_mode == "prob_gap":
        return probability + 0.35 * gap
    if spec.score_mode == "prob_ev":
        return probability * 0.72 + max(features["ev"], -0.80) * 0.18 + features["margin"] * 0.10
    if spec.score_mode == "prob_market":
        market_gap = base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
            base.row_value(row, f"market_{'away' if side == 'home' else 'home'}_prob", 0.0)
        )
        return probability * 0.76 + market_gap * 0.16 + features["margin"] * 0.08
    return probability


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_model_specs = model_specs()
    all_quota_specs = quota_specs()
    quota_by_name = {spec.name: spec for spec in all_quota_specs}
    model_by_name = {spec.name: spec for spec in all_model_specs}
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_quota_specs}
    skipped: list[dict[str, Any]] = []
    train_rows: list[Mapping[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            continue

        fitted_by_name: dict[str, tuple[DictVectorizer, Any, np.ndarray, list[Mapping[str, Any]]]] = {}
        for model_spec in all_model_specs:
            fitted = fit_model(model_spec, train_rows)
            if fitted is not None:
                fitted_by_name[model_spec.name] = fitted

        predicted_margins: dict[str, dict[int, float]] = {}
        for name, (vectorizer, model, _residuals, _residual_rows) in fitted_by_name.items():
            x_issue = vectorizer.transform([feature_dict(row) for row in issue_rows])
            values = np.asarray(model.predict(x_issue), dtype=float)
            predicted_margins[name] = {id(row): float(value) for row, value in zip(issue_rows, values)}

        for spec in all_quota_specs:
            spec_stats = stats[spec.name]
            fitted = fitted_by_name.get(spec.model_name)
            margins = predicted_margins.get(spec.model_name)
            if fitted is None or margins is None:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            _vectorizer, _model, residuals, residual_rows = fitted
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                mu = margins[id(row)]
                pool = residual_pool(row, residuals, residual_rows, spec)
                home_prob, away_prob = cover_probabilities(mu, base.safe_float(base.row_value(row, "handicap_line", 0.0)), pool)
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
        {"name": name, "spec": asdict(quota_by_name[name]), "model": asdict(model_by_name[quota_by_name[name].model_name]), "metrics": summarize(values)}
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
        "model_count": len(all_model_specs),
        "spec_count": len(all_quota_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ranked_ge70[0] if ranked_ge70 else {},
        "top_with_action_share_ge_70": ranked_ge70[:25],
        "leakage_guards": [
            "Margin models train only on issues before the scored issue.",
            "Empirical residual distributions are built only from the fitted training window.",
            "Current issue actual_score and handicap_actual_result are used only after selection for metrics.",
            "Feature extraction blocks settlement, ROI, final recommendation, review, match_id, and handicap result fields.",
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
