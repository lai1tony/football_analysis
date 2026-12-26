from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_meta_selector_probe as meta
import handicap_issue_quality_quota_probe as issue_quality
import handicap_lowdim_risk_model_probe as lowdim
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_selected_rank_model_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")


@dataclass(frozen=True)
class RankSpec:
    name: str
    model_kind: str
    train_window: int
    score_mode: str


def specs() -> list[RankSpec]:
    items: list[RankSpec] = []
    for model_kind in ("logit",):
        for train_window in (0, 720, 1200):
            for score_mode in ("prob", "prob_risk", "prob_rank", "prob_issue"):
                label = train_window if train_window else "all"
                name = f"selected_rank_model|{model_kind}|w{label}|{score_mode}"
                items.append(RankSpec(name, model_kind, train_window, score_mode))
    return items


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


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


def quota_for(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> float:
    key = "hist_fixed70_rate_3_max"
    history = feature_histories.get(key, [])
    if len(history) < 10:
        return 0.66
    value = float(current_features.get(key, 0.0))
    low = quantile(history, 0.30)
    high = quantile(history, 0.70)
    if value <= low:
        return 0.86
    if value >= high:
        return 0.45
    return 0.66


def flip_for(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> bool:
    key = "hist_fixed70_flip_advantage_8_min"
    history = feature_histories.get(key, [])
    if len(history) < 6:
        return False
    value = float(current_features.get(key, 0.0))
    low = quantile(history, 0.30)
    high = quantile(history, 0.70)
    return low < value < high


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def best_selected_examples(
    issue_rows: list[Mapping[str, Any]],
    pool_candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    issue_features: Mapping[str, float],
) -> list[dict[str, Any]]:
    scored_by_row_side: dict[tuple[int, str], tuple[float, int]] = {}
    raw_items: list[tuple[float, int, int, Mapping[str, Any]]] = []
    for candidate in pool_candidates:
        score, actions = risk_fill.candidate_score(candidate, side_history, guard_history, lowdim.RISK_SPEC)
        side = str(candidate["side"])
        row_id = id(candidate["row"])
        scored_by_row_side[(row_id, side)] = (score, actions)
        raw_items.append((score, actions, -int(candidate["row_index"]), candidate))
    raw_items.sort(reverse=True)
    best_by_row: dict[int, tuple[float, int, int, Mapping[str, Any]]] = {}
    for item in raw_items:
        row_id = id(item[3]["row"])
        if row_id not in best_by_row:
            best_by_row[row_id] = item
    selected_items = sorted(best_by_row.values(), reverse=True)

    issue_size = max(len(issue_rows), 1)
    examples: list[dict[str, Any]] = []
    hist_values = [
        float(issue_features.get("hist_fixed70_rate_3_max", 0.0)),
        float(issue_features.get("hist_fixed70_rate_8_mean", 0.0)),
        float(issue_features.get("hist_fixed70_flip_advantage_8_min", 0.0)),
        float(issue_features.get("risk_score_top70_mean", 0.0)),
    ]
    for rank, (score, actions, neg_index, candidate) in enumerate(selected_items):
        row = candidate["row"]
        side = str(candidate["side"])
        other = other_side(side)
        other_score = scored_by_row_side.get((id(row), other), (0.0, 0))[0]
        item = dict(candidate)
        item["risk_score"] = score
        item["risk_actions"] = actions
        score_gap = score - other_score
        features = lowdim.lowdim_features(item, score_gap, side)
        features.extend(
            [
                score,
                math.log1p(max(actions, 0)),
                score_gap,
                rank / issue_size,
                1.0 / (rank + 1.0),
                *hist_values,
            ]
        )
        examples.append(
            {
                "row": row,
                "side": side,
                "rank": rank,
                "risk_score": score,
                "features": features,
                "label": guard.hit_for(row, side),
            }
        )
    return examples


def score_example(example: Mapping[str, Any], probability: float, spec: RankSpec) -> float:
    if spec.score_mode == "prob_risk":
        return probability + 0.25 * base.safe_float(example.get("risk_score", 0.0))
    if spec.score_mode == "prob_rank":
        return probability - 0.02 * float(example.get("rank", 0.0))
    if spec.score_mode == "prob_issue":
        return probability + 0.12 * base.safe_float(example.get("risk_score", 0.0)) - 0.01 * float(example.get("rank", 0.0))
    return probability


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    quota_counts = {spec.name: Counter() for spec in all_specs}
    flip_counts = {spec.name: Counter() for spec in all_specs}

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
    feature_histories: dict[str, list[float]] = defaultdict(list)
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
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
        current_examples = best_selected_examples(issue_rows, pool_candidates, side_history, selected_guard_history, current_features)
        quota = quota_for(current_features, feature_histories)
        flip = flip_for(current_features, feature_histories)

        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window)
            if key not in model_cache:
                examples = train_examples[-spec.train_window :] if spec.train_window else train_examples
                fitted = lowdim.fit_model(spec.model_kind, examples)
                model_cache[key] = lowdim.predict_probabilities(fitted, current_examples) if fitted is not None else None
            probabilities = model_cache[key]
            ranked_examples = current_examples
            if probabilities is not None:
                ranked_examples = [
                    example
                    for _score, _index, example in sorted(
                        (
                            (score_example(example, probability, spec), -index, example)
                            for index, (example, probability) in enumerate(zip(current_examples, probabilities))
                        ),
                        key=lambda item: (item[0], item[1]),
                        reverse=True,
                    )
                ]
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            flip_counts[spec.name]["flip" if flip else "normal"] += 1
            for example in ranked_examples[:count]:
                side = str(example["side"])
                final_side = other_side(side) if flip else side
                hit = guard.hit_for(example["row"], final_side)
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                side_stats[spec.name][final_side] += 1
                side_stats[spec.name][f"{final_side}_hits"] += hit

        labels = flip_probe.issue_labels(issue_rows, risk_scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        train_examples.extend(current_examples)
        for key in flip_probe.history_feature_keys():
            feature_histories[key].append(float(current_features.get(key, 0.0)))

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

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    top_overall = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    ge70 = [item for item in top_overall if float(item["metrics"]["action_share_pct"]) >= 70.0]
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "train_example_count": len(train_examples),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": top_overall[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "best_flip_counts": dict(flip_counts.get(best_name, {})),
        "leakage_guards": [
            "Selected-row rank models train only on prior issue selected-side examples.",
            "Current issue labels are appended only after all specs score the current issue.",
            "Risk-fill score order, quota, and flip features are generated from prior histories only.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_side_stats": report["best_side_stats"],
                "best_quota_counts": report["best_quota_counts"],
                "best_flip_counts": report["best_flip_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
