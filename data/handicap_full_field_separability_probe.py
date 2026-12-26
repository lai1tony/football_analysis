from __future__ import annotations

import hashlib
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.exceptions import ConvergenceWarning

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_full_field_separability_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_TRAIN_EXAMPLES = 160
SIDES = ("home", "away")
TEXT_HASH_BUCKETS = 384
CAT_HASH_BUCKETS = 512
HASH_FEATURE_DIM = 2048


EXCLUDED_FIELDS = {
    "feedback_id",
    "prediction_run_id",
    "match_id",
    "feature_snapshot_id",
    "learning_profile_id",
    "issue",
    "created_at",
    "settled_at",
    "actual_result",
    "actual_score",
    "hit_recommendation",
    "roi_delta",
    "handicap_actual_result",
    "handicap_hit",
    "handicap_roi_delta",
    "roi_source",
    "notes",
    "result_status",
    "recommendation",
    "recommended_outcome",
    "risk_level",
    "suggested_stake_pct",
    "handicap_recommendation",
    "handicap_recommended_side",
    "effective_recommendation",
    "effective_stake_pct",
    "effective_action_source",
    "algo_recommendation",
    "algo_recommended_outcome",
    "algo_risk_level",
    "algo_suggested_stake_pct",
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
    "manual_review_status",
    "manual_review_reason",
    "manual_review_requested_at",
    "manual_review_resolved_at",
    "manual_review_notes",
    "final_resolution_reason",
}

TEXT_FIELDS = {
    "predicted_score_reason",
    "handicap_reason",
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
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_kind: str
    train_window: int
    quota_share: float
    score_mode: str


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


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


def stable_bucket(value: str, buckets: int) -> int:
    digest = hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
    return int(digest, 16) % buckets


def is_number(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def number_value(value: Any) -> float:
    number = base.safe_float(value)
    if abs(number) > 1000.0:
        return math.copysign(math.log1p(abs(number)), number)
    return number


def add_numeric(features: dict[str, float], key: str, value: Any) -> None:
    if is_number(value):
        features[f"num:{key}"] = number_value(value)


def text_tokens(text: str) -> Iterable[str]:
    lowered = text.lower()
    for token in re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", lowered):
        yield token[:24]
        if re.search(r"[\u4e00-\u9fff]", token) and len(token) > 4:
            for index in range(min(len(token) - 1, 30)):
                yield token[index : index + 2]


def add_text_features(features: dict[str, float], field: str, value: Any) -> None:
    text = str(value or "").strip()
    if not text:
        return
    features[f"text_len:{field}"] = min(len(text), 4000) / 4000.0
    counts: Counter[int] = Counter()
    for token in text_tokens(text):
        counts[stable_bucket(f"{field}:{token}", TEXT_HASH_BUCKETS)] += 1
        if sum(counts.values()) >= 25:
            break
    for bucket, count in counts.items():
        features[f"txt:{field}:{bucket}"] = min(count, 5) / 5.0


def flatten_json(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_key = str(key).strip().replace(" ", "_")[:40]
            next_prefix = f"{prefix}.{child_key}" if prefix else child_key
            yield from flatten_json(child, next_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value[:8]):
            yield from flatten_json(child, f"{prefix}.{index}")
    else:
        yield prefix, value


def add_categorical(features: dict[str, float], key: str, value: Any) -> None:
    text = str(value or "").strip()
    if not text:
        return
    bucket = stable_bucket(f"{key}:{text[:80]}", CAT_HASH_BUCKETS)
    features[f"cat:{key}:{bucket}"] = 1.0


def side_aligned_keys(row: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    keys = set(row.keys())
    pairs: list[tuple[str, str, str]] = []
    for key in keys:
        if "home" in key:
            other = key.replace("home", "away")
        elif "away" in key:
            other = key.replace("away", "home")
        else:
            continue
        if other in keys and key < other:
            base_name = key.replace("home", "team").replace("away", "team")
            pairs.append((base_name, key, other))
    return pairs


def side_aligned_payload(flat_payload: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    keys = set(flat_payload.keys())
    pairs: list[tuple[str, str, str]] = []
    for key in keys:
        variants = []
        if "home" in key:
            variants.append(key.replace("home", "away"))
        if "away" in key:
            variants.append(key.replace("away", "home"))
        for other in variants:
            if other in keys and key < other:
                base_name = key.replace("home", "team").replace("away", "team")
                pairs.append((base_name, key, other))
    return pairs


def raw_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    text = str(base.row_value(row, "feature_payload", "") or "").strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, Mapping):
        return {}
    return dict(flatten_json(payload))


def base_candidate_features(row: Mapping[str, Any], side: str) -> dict[str, float]:
    other = other_side(side)
    features: dict[str, float] = {
        f"side={side}": 1.0,
        "side_is_home": 1.0 if side == "home" else 0.0,
    }
    features["side_cover_prob"] = base.cover_prob(row, side)
    features["opp_cover_prob"] = base.cover_prob(row, other)
    features["side_cover_margin"] = base.cover_prob(row, side) - base.cover_prob(row, other)
    features["side_ev"] = base.side_ev(row, side)
    features["opp_ev"] = base.side_ev(row, other)
    features["side_ev_margin"] = base.side_ev(row, side) - base.side_ev(row, other)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    features["side_favorite"] = float((side == "home" and line < 0.0) or (side == "away" and line > 0.0))
    features["side_line"] = line if side == "home" else -line
    features["side_line_move"] = (line - initial_line) if side == "home" else (initial_line - line)
    for index, value in enumerate(base.side_success_numeric_vector(row, side)):
        features[f"base_side_success_{index}"] = number_value(value)
    return features


def row_features(row: Mapping[str, Any], side: str) -> dict[str, float]:
    features = base_candidate_features(row, side)
    paired = {(left, right) for _name, left, right in side_aligned_keys(row)}
    paired.update((right, left) for _name, left, right in side_aligned_keys(row))
    for key, value in row.items():
        if key in EXCLUDED_FIELDS or key == "feature_payload":
            continue
        if key in TEXT_FIELDS:
            add_text_features(features, key, value)
        elif is_number(value):
            add_numeric(features, key, value)
        else:
            add_categorical(features, key, value)
    for base_name, left, right in side_aligned_keys(row):
        if not (is_number(row.get(left)) and is_number(row.get(right))):
            continue
        home_key, away_key = (left, right) if "home" in left else (right, left)
        home = number_value(row.get(home_key))
        away = number_value(row.get(away_key))
        side_value = home if side == "home" else away
        opp_value = away if side == "home" else home
        features[f"aligned:{base_name}:side"] = side_value
        features[f"aligned:{base_name}:opp"] = opp_value
        features[f"aligned:{base_name}:diff"] = side_value - opp_value

    payload = raw_payload(row)
    for key, value in payload.items():
        payload_key = f"payload:{key}"
        if is_number(value):
            add_numeric(features, payload_key, value)
        elif len(str(value or "").strip()) <= 120:
            add_categorical(features, payload_key, value)
        else:
            add_text_features(features, payload_key, value)
    for base_name, left, right in side_aligned_payload(payload):
        if not (is_number(payload.get(left)) and is_number(payload.get(right))):
            continue
        home_key, away_key = (left, right) if "home" in left else (right, left)
        home = number_value(payload.get(home_key))
        away = number_value(payload.get(away_key))
        side_value = home if side == "home" else away
        opp_value = away if side == "home" else home
        features[f"payload_aligned:{base_name}:side"] = side_value
        features[f"payload_aligned:{base_name}:opp"] = opp_value
        features[f"payload_aligned:{base_name}:diff"] = side_value - opp_value
    return features


def candidate_examples(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        for side in SIDES:
            examples.append(
                {
                    "row": row,
                    "row_index": row_index,
                    "side": side,
                    "features": row_features(row, side),
                    "label": hit_for(row, side),
                }
            )
    return examples


def specs() -> list[ModelSpec]:
    items: list[ModelSpec] = []
    for model_kind in ("sgd_l2", "sgd_elastic"):
        for train_window in (0, 900):
            for quota_share in (0.70, 0.71):
                for score_mode in ("prob", "prob_market", "prob_conf"):
                    label = train_window if train_window else "all"
                    items.append(
                        ModelSpec(
                            f"full_field|{model_kind}|w{label}|q{quota_share:.2f}|{score_mode}",
                            model_kind,
                            train_window,
                            quota_share,
                            score_mode,
                        )
                    )
    return items


def fit_model(model_kind: str, train_examples: list[Mapping[str, Any]]) -> tuple[Any, Any] | None:
    if len(train_examples) < MIN_TRAIN_EXAMPLES:
        return None
    labels = [int(example["label"]) for example in train_examples]
    if len(set(labels)) < 2:
        return None
    vectorizer = FeatureHasher(n_features=HASH_FEATURE_DIM, input_type="dict", alternate_sign=False)
    x_train = vectorizer.transform([example["features"] for example in train_examples])
    if hasattr(x_train, "indices"):
        x_train.indices = x_train.indices.astype(np.int32, copy=False)
        x_train.indptr = x_train.indptr.astype(np.int32, copy=False)
    y_train = np.asarray(labels, dtype=int)
    if model_kind.startswith("sgd"):
        model = SGDClassifier(
            loss="log_loss",
            penalty="elasticnet" if model_kind == "sgd_elastic" else "l2",
            alpha=0.0015 if model_kind == "sgd_elastic" else 0.0025,
            l1_ratio=0.35,
            max_iter=120,
            tol=1e-2,
            class_weight="balanced",
            random_state=42,
        )
    elif model_kind.startswith("logit"):
        c_value = {"logit_c03": 0.03, "logit_c08": 0.08, "logit_c20": 0.20}.get(model_kind, 0.08)
        model = LogisticRegression(
            C=c_value,
            max_iter=500,
            solver="liblinear",
            class_weight="balanced",
            random_state=42,
        )
    elif model_kind == "extra":
        model = ExtraTreesClassifier(
            n_estimators=80,
            max_depth=6,
            min_samples_leaf=8,
            max_features=0.55,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    else:
        if hasattr(x_train, "toarray"):
            x_train = x_train.toarray()
        model = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.035,
            max_leaf_nodes=11,
            min_samples_leaf=18,
            l2_regularization=0.10,
            random_state=42,
        )
    model.fit(x_train, y_train)
    return vectorizer, model


def positive_index(model: Any) -> int:
    classes = list(getattr(model, "classes_", []))
    return classes.index(1) if 1 in classes else len(classes) - 1


def predict_probabilities(fitted: tuple[Any, Any], examples: list[Mapping[str, Any]]) -> list[float]:
    vectorizer, model = fitted
    x_current = vectorizer.transform([example["features"] for example in examples])
    if hasattr(x_current, "indices"):
        x_current.indices = x_current.indices.astype(np.int32, copy=False)
        x_current.indptr = x_current.indptr.astype(np.int32, copy=False)
    if isinstance(model, HistGradientBoostingClassifier) and hasattr(x_current, "toarray"):
        x_current = x_current.toarray()
    probabilities = model.predict_proba(x_current)[:, positive_index(model)]
    return [float(value) for value in probabilities]


def score_candidate(example: Mapping[str, Any], probability: float, score_mode: str) -> float:
    row = example["row"]
    side = str(example["side"])
    if score_mode == "prob_market":
        features = base.side_features(row, side)
        return probability + 0.07 * max(features["ev"], -0.80) + 0.08 * features["margin"]
    if score_mode == "prob_conf":
        confidence = base.safe_float(base.row_value(row, "handicap_confidence", 0.0))
        quality = base.safe_float(base.row_value(row, "quality_score", 0.0))
        return probability + 0.015 * confidence + 0.025 * quality
    return probability


def select_issue(
    issue_rows: list[Mapping[str, Any]],
    examples: list[Mapping[str, Any]],
    probabilities: list[float],
    spec: ModelSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for example, probability in zip(examples, probabilities):
        scored.append(
            (
                score_candidate(example, probability, spec.score_mode),
                -int(example["row_index"]),
                example["row"],
                str(example["side"]),
            )
        )
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.quota_share)
    for _score, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    train_examples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            train_examples.extend(candidate_examples(issue_rows))
            continue

        issue_examples = candidate_examples(issue_rows)
        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window)
            if key not in model_cache:
                model_examples = train_examples[-spec.train_window :] if spec.train_window else train_examples
                if spec.model_kind == "blend":
                    probs_by_model = []
                    for kind in ("logit", "extra"):
                        fitted = fit_model(kind, model_examples)
                        if fitted is not None:
                            probs_by_model.append(predict_probabilities(fitted, issue_examples))
                    if probs_by_model:
                        model_cache[key] = [
                            sum(values) / len(values) for values in zip(*probs_by_model)
                        ]
                    else:
                        model_cache[key] = None
                else:
                    fitted = fit_model(spec.model_kind, model_examples)
                    model_cache[key] = predict_probabilities(fitted, issue_examples) if fitted is not None else None
            probabilities = model_cache[key]
            spec_stats = stats[spec.name]
            if probabilities is None:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            selected = select_issue(issue_rows, issue_examples, probabilities, spec)
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit

        train_rows.extend(issue_rows)
        train_examples.extend(issue_examples)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    top_overall = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": top_overall[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "feature_policy": {
            "excluded_fields": sorted(EXCLUDED_FIELDS),
            "text_hash_buckets": TEXT_HASH_BUCKETS,
            "categorical_hash_buckets": CAT_HASH_BUCKETS,
            "hashed_model_feature_dim": HASH_FEATURE_DIM,
            "uses_feature_payload": True,
        },
        "leakage_guards": [
            "Rows are grouped by issue and each issue is predicted before its labels enter training.",
            "Feature extraction excludes feedback, settled result, ROI, final strategy decisions, review outcomes, IDs, and issue identity.",
            "Home/away candidates are generated from pre-match row fields and feature_payload only.",
            "Current issue labels are used only for metrics and post-issue training updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used as a feature.",
        ],
    }


def main() -> int:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_side_stats": report["best_side_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
