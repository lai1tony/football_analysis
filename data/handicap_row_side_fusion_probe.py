from __future__ import annotations

import json
import math
import warnings
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression, SGDClassifier

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_meta_selector_probe as meta
import handicap_issue_quality_quota_probe as issue_quality
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio
import handicap_wide_feature_probe as wide


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_row_side_fusion_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_TRAIN_EXAMPLES = 160
TARGET_SHARE = 0.70
HASH_FEATURES = 8192
SIDES = ("home", "away")


@dataclass(frozen=True)
class FusionSpec:
    name: str
    model_kind: str
    train_window: int
    quota_share: float
    score_mode: str


def specs() -> list[FusionSpec]:
    items: list[FusionSpec] = []
    for model_kind in ("sgd_l2", "sgd_elastic"):
        for train_window in (0, 900):
            for quota_share in (0.70,):
                for score_mode in ("prob", "prob_risk"):
                    label = train_window if train_window else "all"
                    items.append(
                        FusionSpec(
                            f"row_side_fusion|{model_kind}|w{label}|q{quota_share:.2f}|{score_mode}",
                            model_kind,
                            train_window,
                            quota_share,
                            score_mode,
                        )
                    )
    return items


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


def fit_model(model_kind: str, examples: list[Mapping[str, Any]]) -> tuple[Any, Any] | None:
    if len(examples) < MIN_TRAIN_EXAMPLES:
        return None
    labels = [int(example["label"]) for example in examples]
    if len(set(labels)) < 2:
        return None
    vectorizer = FeatureHasher(n_features=HASH_FEATURES, input_type="dict", alternate_sign=False)
    x_train = vectorizer.transform([example["features"] for example in examples])
    if hasattr(x_train, "indices"):
        x_train.indices = x_train.indices.astype(np.int32, copy=False)
        x_train.indptr = x_train.indptr.astype(np.int32, copy=False)
    y_train = np.asarray(labels, dtype=int)
    if model_kind.startswith("sgd"):
        model = SGDClassifier(
            loss="log_loss",
            penalty="elasticnet" if model_kind == "sgd_elastic" else "l2",
            alpha=0.0018 if model_kind == "sgd_elastic" else 0.0030,
            l1_ratio=0.30,
            max_iter=160,
            tol=1e-2,
            class_weight="balanced",
            random_state=42,
        )
    else:
        c_value = 0.06 if model_kind == "logit_c06" else 0.15
        model = LogisticRegression(
            C=c_value,
            max_iter=500,
            solver="liblinear",
            class_weight="balanced",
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
    return [float(value) for value in model.predict_proba(x_current)[:, positive_index(model)]]


def add_token_features(features: dict[str, float], candidate: Mapping[str, Any]) -> None:
    for token in candidate.get("tokens", [])[:40]:
        text = str(token or "").strip()
        if text:
            features[f"risk_token:{text}"] = 0.35
    source = str(candidate.get("source", "") or "")
    strategy = str(candidate.get("strategy", "") or "")
    base_side = str(candidate.get("base_side", "") or "")
    side = str(candidate.get("side", "") or "")
    for token in (
        f"source={source}",
        f"strategy={strategy}",
        f"base_side={base_side}",
        f"side_matches_base={int(side == base_side)}",
        f"side_matches_guard={int(source in {'guard_base', 'guard_flip'})}",
    ):
        features[token] = 1.0


def candidate_features(
    candidate: Mapping[str, Any],
    risk_score: float,
    risk_actions: int,
    score_gap: float,
    row_rank: int,
    issue_size: int,
    issue_features: Mapping[str, float],
) -> dict[str, float]:
    row = candidate["row"]
    side = str(candidate["side"])
    other = other_side(side)
    features = dict(wide.side_feature_dict(row, side))
    side_values = base.side_features(row, side)
    other_values = base.side_features(row, other)
    features.update(
        {
            "fusion:risk_score": risk_score,
            "fusion:risk_actions_log": math.log1p(max(risk_actions, 0)),
            "fusion:score_gap": score_gap,
            "fusion:rank_pct": row_rank / max(issue_size, 1),
            "fusion:rank_inv": 1.0 / (row_rank + 1.0),
            "fusion:side_ev": side_values["ev"],
            "fusion:side_cover": side_values["cover"],
            "fusion:side_margin": side_values["margin"],
            "fusion:other_ev": other_values["ev"],
            "fusion:other_cover": other_values["cover"],
            "fusion:line_abs": abs(base.safe_float(base.row_value(row, "handicap_line", 0.0))),
            "fusion:issue_risk_top70": float(issue_features.get("risk_score_top70_mean", 0.0)),
            "fusion:issue_hist_rate3": float(issue_features.get("hist_fixed70_rate_3_max", 0.0)),
            "fusion:issue_hist_rate8": float(issue_features.get("hist_fixed70_rate_8_mean", 0.0)),
            "fusion:issue_flip_adv": float(issue_features.get("hist_fixed70_flip_advantage_8_min", 0.0)),
        }
    )
    add_token_features(features, candidate)
    return features


def build_examples(
    issue_rows: list[Mapping[str, Any]],
    pool_candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    issue_features: Mapping[str, float],
) -> list[dict[str, Any]]:
    raw_scored: list[tuple[float, int, int, Mapping[str, Any]]] = []
    score_by_row_side: dict[tuple[int, str], tuple[float, int]] = {}
    for candidate in pool_candidates:
        score, actions = risk_fill.candidate_score(candidate, side_history, guard_history, dynamic.BASE_RISK_SPEC)
        row_id = id(candidate["row"])
        side = str(candidate["side"])
        score_by_row_side[(row_id, side)] = (score, actions)
        raw_scored.append((score, actions, -int(candidate["row_index"]), candidate))
    raw_scored.sort(reverse=True)
    best_rank: dict[int, int] = {}
    for rank, (_score, _actions, _neg_index, candidate) in enumerate(raw_scored):
        best_rank.setdefault(id(candidate["row"]), rank)

    examples: list[dict[str, Any]] = []
    for candidate in pool_candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        score, actions = score_by_row_side[(id(row), side)]
        other_score = score_by_row_side.get((id(row), other_side(side)), (0.0, 0))[0]
        features = candidate_features(
            candidate,
            score,
            actions,
            score - other_score,
            best_rank.get(id(row), len(issue_rows)),
            len(issue_rows),
            issue_features,
        )
        examples.append(
            {
                "row": row,
                "row_index": int(candidate["row_index"]),
                "side": side,
                "risk_score": score,
                "score_gap": score - other_score,
                "features": features,
                "label": guard.hit_for(row, side),
            }
        )
    return examples


def score_example(example: Mapping[str, Any], probability: float, spec: FusionSpec) -> float:
    row = example["row"]
    side = str(example["side"])
    side_values = base.side_features(row, side)
    risk_score = base.safe_float(example.get("risk_score", 0.0))
    score_gap = base.safe_float(example.get("score_gap", 0.0))
    if spec.score_mode == "prob_risk":
        return probability + 0.18 * risk_score + 0.05 * score_gap
    if spec.score_mode == "prob_market":
        return probability + 0.08 * side_values["margin"] + 0.05 * max(side_values["ev"], -0.8)
    if spec.score_mode == "prob_all":
        return probability + 0.12 * risk_score + 0.04 * score_gap + 0.05 * side_values["margin"]
    return probability


def select_issue(
    issue_rows: list[Mapping[str, Any]],
    examples: list[Mapping[str, Any]],
    probabilities: list[float],
    spec: FusionSpec,
    stats: Mapping[str, int],
) -> dict[int, str]:
    scored = [
        (score_example(example, probability, spec), -int(example["row_index"]), example["row"], str(example["side"]))
        for example, probability in zip(examples, probabilities)
    ]
    scored.sort(reverse=True)
    quota_count = math.ceil(len(issue_rows) * spec.quota_share)
    debt_count = dynamic.select_count(len(issue_rows), stats, spec.quota_share, TARGET_SHARE)
    target = max(quota_count, debt_count)
    selected: dict[int, str] = {}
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
    half_stats = {
        spec.name: {
            "first": {"sample_count": 0, "action_count": 0, "hit_count": 0},
            "second": {"sample_count": 0, "action_count": 0, "hit_count": 0},
        }
        for spec in all_specs
    }
    side_stats = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    train_examples: list[dict[str, Any]] = []
    issue_examples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    groups = base.rows_by_issue(rows)
    evaluated_issue_index = 0
    prior_rows = 0
    evaluated_issue_count = 0
    for _issue, issue_rows in groups:
        if prior_rows >= MIN_TRAIN_SAMPLES:
            evaluated_issue_count += 1
        prior_rows += len(issue_rows)

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_meta_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_meta_features,
            strategy_names,
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        risk_scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)
        current_features = issue_quality.issue_quality_features(issue_rows, risk_scored, current_meta_features, strategy_name)
        current_features.update(flip_probe.rolling_features(issue_examples))
        current_examples = build_examples(issue_rows, pool_candidates, side_history, selected_guard_history, current_features)

        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window)
            if key not in model_cache:
                model_examples = train_examples[-spec.train_window :] if spec.train_window else train_examples
                fitted = fit_model(spec.model_kind, model_examples)
                model_cache[key] = predict_probabilities(fitted, current_examples) if fitted is not None else None
            probabilities = model_cache[key]
            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            half_key = "first" if evaluated_issue_index < evaluated_issue_count / 2 else "second"
            half_stats[spec.name][half_key]["sample_count"] += len(issue_rows)
            if probabilities is None:
                continue
            selected = select_issue(issue_rows, current_examples, probabilities, spec, spec_stats)
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side not in SIDES:
                    continue
                hit = guard.hit_for(row, side)
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                half_stats[spec.name][half_key]["action_count"] += 1
                half_stats[spec.name][half_key]["hit_count"] += hit
                side_stats[spec.name][side] += 1
                side_stats[spec.name][f"{side}_hits"] += hit

        labels = flip_probe.issue_labels(issue_rows, risk_scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        train_examples.extend(current_examples)

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_meta_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)
        evaluated_issue_index += 1

    ranked = [
        {
            "name": spec.name,
            "spec": asdict(spec),
            "metrics": summarize(stats[spec.name]),
            "halves": {key: summarize(value) for key, value in half_stats[spec.name].items()},
        }
        for spec in all_specs
    ]
    ranked.sort(
        key=lambda item: (
            float(item["metrics"]["action_share_pct"]) >= 70.0,
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    ge70 = [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0]
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "evaluated_sample_count": int(ge70[0]["metrics"]["sample_count"]) if ge70 else 0,
        "evaluated_issue_count": evaluated_issue_count,
        "spec_count": len(all_specs),
        "train_example_count": len(train_examples),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": ranked[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "leakage_guards": [
            "Rows are grouped by issue; every issue is scored before its labels enter model training.",
            "Model examples use current pre-match row fields, feature_payload, dynamic candidate source, and prior-only risk histories.",
            "Risk, segment, residual, and strategy histories are updated only after the current issue is scored.",
            "Current issue labels are used only for metrics and post-issue training updates.",
            "Feature extraction excludes match_id, settlement, ROI, final strategy decisions, review fields, and handicap_reason.",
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
