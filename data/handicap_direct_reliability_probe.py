from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
from handicap_clean_dual_coverage_strategy import league_bucket


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_direct_reliability_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = {"home", "away"}


@dataclass(frozen=True)
class ReliabilitySpec:
    name: str
    model_kind: str
    l2: float
    share: float
    score_mode: str
    bucket_mode: str
    reliability_weight: float
    min_bucket_actions: int


def empty_stats() -> dict[str, float | int]:
    return {"sample_count": 0, "action_count": 0, "hit_count": 0, "total_roi": 0.0}


def add_prediction(stats: dict[str, float | int], row: Mapping[str, Any], side: str) -> None:
    stats["sample_count"] = int(stats["sample_count"]) + 1
    if side not in SIDES:
        return
    stats["action_count"] = int(stats["action_count"]) + 1
    stats["hit_count"] = int(stats["hit_count"]) + base.hit_for(row, side)
    stats["total_roi"] = float(stats["total_roi"]) + base.roi_for(row, side)


def metric_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    metrics = base.metrics_from_stats(stats)
    return {
        "sample_count": metrics["sample_count"],
        "action_count": metrics["action_count"],
        "action_share_pct": metrics["action_share_pct"],
        "hit_count": metrics["hit_count"],
        "hit_rate_pct": metrics["hit_rate_pct"],
        "roi_on_stake": metrics["roi_on_stake"],
    }


def floor_bucket(value: float, width: float) -> float:
    return math.floor(value / width) * width if width > 0.0 else value


def specs() -> list[ReliabilitySpec]:
    items: list[ReliabilitySpec] = []
    model_kinds = (
        "side_success",
        "numeric",
        "poly",
        "tree3",
        "tree4",
    )
    for model_kind in model_kinds:
        l2_values = (0.0,) if model_kind.startswith("tree") else (0.03, 0.08)
        for l2 in l2_values:
            for share in (0.70, 0.74, 0.78):
                for score_mode in ("prob", "prob_cover", "prob_ev"):
                    for bucket_mode in (
                        "none",
                        "side",
                        "league_side",
                        "line_side",
                        "ev_side",
                        "cover_side",
                        "margin_side",
                        "prob_side",
                        "line_prob_side",
                    ):
                        for reliability_weight in (0.0, 0.35, 0.70):
                            for min_bucket_actions in (0, 8, 16):
                                if bucket_mode == "none" and (reliability_weight > 0.0 or min_bucket_actions > 0):
                                    continue
                                name = (
                                    f"rel|{model_kind}|l2{l2:.2f}|q{share:.2f}|{score_mode}"
                                    f"|bucket={bucket_mode}|rw{reliability_weight:.2f}|a{min_bucket_actions}"
                                )
                                items.append(
                                    ReliabilitySpec(
                                        name,
                                        model_kind,
                                        l2,
                                        share,
                                        score_mode,
                                        bucket_mode,
                                        reliability_weight,
                                        min_bucket_actions,
                                    )
                                )
    return items


def fit_numeric(train_rows: list[Mapping[str, Any]], l2: float) -> Mapping[str, Any] | None:
    x, y = base.logistic_training_arrays(train_rows)
    return base.fit_binary_logistic(x, y, l2=l2)


def fit_from_arrays(train_rows: list[Mapping[str, Any]], model_kind: str, l2: float) -> Mapping[str, Any] | None:
    if model_kind == "poly":
        x, y = base.poly_training_arrays(train_rows)
    elif model_kind == "text":
        x, y = base.text_training_arrays(train_rows)
    elif model_kind == "categorical_aug":
        x, y = base.categorical_training_arrays(train_rows)
    elif model_kind == "categorical_plain":
        x, y = base.categorical_plain_training_arrays(train_rows)
    elif model_kind == "categorical_only":
        x, y = base.categorical_only_training_arrays(train_rows)
    else:
        x, y = base.logistic_training_arrays(train_rows)
    return base.fit_binary_logistic(x, y, l2=l2)


def model_predictions(
    issue_rows: list[Mapping[str, Any]],
    train_rows: list[Mapping[str, Any]],
    model_kind: str,
    l2: float,
) -> dict[int, tuple[float, float]]:
    if model_kind.startswith("tree"):
        max_depth = int(model_kind[-1])
        model = base.fit_tree_model(train_rows, max_depth=max_depth, min_leaf=18)
        if model is None:
            return {}
        return {id(row): (base.tree_predict_home(row, model), 0.0) for row in issue_rows}
    if model_kind == "numeric":
        model = fit_numeric(train_rows, l2)
        if model is None:
            return {}
        return {id(row): (base.logistic_predict_home(row, model), 0.0) for row in issue_rows}
    if model_kind == "poly":
        model = fit_from_arrays(train_rows, model_kind, l2)
        if model is None:
            return {}
        return {id(row): (base.poly_predict_home(row, model), 0.0) for row in issue_rows}
    if model_kind == "text":
        model = fit_from_arrays(train_rows, model_kind, l2)
        if model is None:
            return {}
        return {id(row): (base.text_predict_home(row, model), 0.0) for row in issue_rows}
    if model_kind == "categorical_aug":
        model = fit_from_arrays(train_rows, model_kind, l2)
        if model is None:
            return {}
        return {id(row): (base.categorical_predict_home(row, model), 0.0) for row in issue_rows}
    if model_kind == "categorical_plain":
        model = fit_from_arrays(train_rows, model_kind, l2)
        if model is None:
            return {}
        return {id(row): (base.categorical_plain_predict_home(row, model), 0.0) for row in issue_rows}
    if model_kind == "categorical_only":
        model = fit_from_arrays(train_rows, model_kind, l2)
        if model is None:
            return {}
        return {id(row): (base.categorical_only_predict_home(row, model), 0.0) for row in issue_rows}
    model = base.fit_side_success_logistic_model(train_rows, l2=l2)
    if model is None:
        return {}
    return {
        id(row): (
            base.side_success_predict(row, "home", model),
            base.side_success_predict(row, "away", model),
        )
        for row in issue_rows
    }


def candidate_side(row: Mapping[str, Any], spec: ReliabilitySpec, probs: tuple[float, float]) -> tuple[str, float]:
    if spec.model_kind == "side_success":
        return ("home", probs[0]) if probs[0] >= probs[1] else ("away", probs[1])
    return ("home", probs[0]) if probs[0] >= 0.5 else ("away", 1.0 - probs[0])


def bucket_key(row: Mapping[str, Any], side: str, side_prob: float, mode: str) -> str:
    if mode == "none":
        return "none"
    features = base.side_features(row, side)
    line = floor_bucket(base.safe_float(base.row_value(row, "handicap_line", 0.0)), 0.25)
    ev = floor_bucket(features["ev"], 0.20)
    cover = floor_bucket(features["cover"], 0.10)
    margin = floor_bucket(features["margin"], 0.10)
    prob = floor_bucket(side_prob, 0.05)
    if mode == "side":
        return f"side={side}"
    if mode == "league_side":
        return f"league={league_bucket(row)}|side={side}"
    if mode == "line_side":
        return f"line={line:.2f}|side={side}"
    if mode == "ev_side":
        return f"ev={ev:.2f}|side={side}"
    if mode == "cover_side":
        return f"cover={cover:.2f}|side={side}"
    if mode == "margin_side":
        return f"margin={margin:.2f}|side={side}"
    if mode == "prob_side":
        return f"prob={prob:.2f}|side={side}"
    if mode == "line_prob_side":
        return f"line={line:.2f}|prob={prob:.2f}|side={side}"
    return f"side={side}"


def adjusted_hit(history: Mapping[str, int]) -> tuple[float, int]:
    actions = int(history.get("actions", 0) or 0)
    hits = int(history.get("hits", 0) or 0)
    return (hits + 0.58 * 24.0) / (actions + 24.0), actions


def row_score(row: Mapping[str, Any], side: str, side_prob: float, spec: ReliabilitySpec, history: Mapping[str, int]) -> float:
    features = base.side_features(row, side)
    if spec.score_mode == "prob_cover":
        score = side_prob * 0.55 + features["cover"] * 0.30 + features["margin"] * 0.15
    elif spec.score_mode == "prob_ev":
        score = side_prob * 0.50 + features["cover"] * 0.30 + max(features["ev"], -0.80) * 0.20
    else:
        score = side_prob
    if spec.reliability_weight <= 0.0 or spec.bucket_mode == "none":
        return score
    rate, actions = adjusted_hit(history)
    if actions < spec.min_bucket_actions:
        return score
    support = min(actions / 48.0, 1.0)
    return score + spec.reliability_weight * (rate - 0.50) * support


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    bucket_history = {spec.name: {} for spec in all_specs}
    model_keys = {(spec.model_kind, spec.l2) for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        predictions = {
            key: model_predictions(issue_rows, train_rows, key[0], key[1])
            for key in model_keys
        }
        pending_updates: dict[str, list[tuple[str, int]]] = {spec.name: [] for spec in all_specs}
        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str, str]] = []
            model_probs = predictions.get((spec.model_kind, spec.l2), {})
            history = bucket_history[spec.name]
            for row_index, row in enumerate(issue_rows):
                probs = model_probs.get(id(row))
                if probs is None:
                    continue
                side, side_prob = candidate_side(row, spec, probs)
                key = bucket_key(row, side, side_prob, spec.bucket_mode)
                score = row_score(row, side, side_prob, spec, history.get(key, {}))
                scored.append((score, -row_index, row, side, key))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.share)
            selected = {id(row): (side, key) for _score, _neg, row, side, key in scored[:target_count]}
            for row in issue_rows:
                side, key = selected.get(id(row), ("", ""))
                add_prediction(stats_by_name[spec.name], row, side)
                if side in SIDES:
                    pending_updates[spec.name].append((key, base.hit_for(row, side)))
        for spec in all_specs:
            history = bucket_history[spec.name]
            for key, hit in pending_updates[spec.name]:
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit
        train_rows.extend(issue_rows)

    ranked = []
    spec_by_name = {spec.name: spec for spec in all_specs}
    for name, stats in stats_by_name.items():
        metrics = metric_summary(stats)
        ranked.append({"name": name, "spec": asdict(spec_by_name[name]), "metrics": metrics})
    ge70 = [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0]
    ge70_by_hit = sorted(
        ge70,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            float(item["metrics"]["roi_on_stake"]),
        ),
        reverse=True,
    )
    ranked_by_goal = sorted(ranked, key=lambda item: base.candidate_score(item["metrics"], 0.70, 0.70), reverse=True)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Direct quota with prior-issue reliability reranking. Bucket hit histories are updated only after each issue is scored.",
        "sample_count": int(ranked[0]["metrics"]["sample_count"]) if ranked else 0,
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "best_by_goal": ranked_by_goal[:20],
        "top_by_action_share": sorted(
            ranked,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
            ),
            reverse=True,
        )[:20],
        "leakage_guards": [
            "Model training uses only issues before the scored issue.",
            "Reliability buckets are updated only after all rows in the issue are predicted.",
            "No match_id side map or current-issue settled result is used for side selection.",
        ],
    }


def main() -> int:
    report = evaluate()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_with_action_share_ge_70"] or report["best_by_goal"][0]
    metrics = best["metrics"]
    print(f"wrote {OUTPUT_PATH}")
    print(
        "best_ge70_or_goal",
        metrics["sample_count"],
        metrics["action_count"],
        f"{metrics['action_share_pct']}%",
        metrics["hit_count"],
        f"{metrics['hit_rate_pct']}%",
    )
    print(best["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
