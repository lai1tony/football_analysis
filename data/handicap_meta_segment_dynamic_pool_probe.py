from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_segment_stability_probe as segment
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_meta_segment_dynamic_pool_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")

META_SPEC = guard.META_SPEC
GUARD_BASE = guard.GuardSpec(
    "dynamic_pool_guard_base",
    0.70,
    "context",
    0.58,
    4,
    0.40,
    "max_lcb",
    1.40,
    0.00,
    0.08,
)


@dataclass(frozen=True)
class DynamicSpec:
    name: str
    target_share: float
    low_quota: float
    mid_quota: float
    high_quota: float
    low_quantile: float
    high_quantile: float
    quality_lookback: int
    meta_bonus: float
    nonmeta_penalty: float
    model_weight: float
    market_weight: float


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


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


def specs() -> list[DynamicSpec]:
    items: list[DynamicSpec] = []
    quota_sets = (
        (0.56, 0.64, 0.70),
        (0.58, 0.66, 0.70),
        (0.60, 0.66, 0.70),
        (0.62, 0.68, 0.70),
    )
    for low_quota, mid_quota, high_quota in quota_sets:
        for low_q, high_q in ((0.30, 0.70), (0.25, 0.75), (0.40, 0.70)):
            for lookback in (12, 24, 0):
                for meta_bonus in (0.04, 0.07, 0.10):
                    for nonmeta_penalty in (0.08, 0.12, 0.18):
                        for model_weight in (0.05, 0.10):
                            for market_weight in (0.00, 0.04):
                                label = lookback if lookback else "all"
                                name = (
                                    f"dynamic_pool|q{low_quota:.2f}-{mid_quota:.2f}-{high_quota:.2f}"
                                    f"|t{low_q:.2f}-{high_q:.2f}|lb{label}"
                                    f"|mb{meta_bonus:.2f}|np{nonmeta_penalty:.2f}"
                                    f"|mw{model_weight:.2f}|kw{market_weight:.2f}"
                                )
                                items.append(
                                    DynamicSpec(
                                        name,
                                        0.70,
                                        low_quota,
                                        mid_quota,
                                        high_quota,
                                        low_q,
                                        high_q,
                                        lookback,
                                        meta_bonus,
                                        nonmeta_penalty,
                                        model_weight,
                                        market_weight,
                                    )
                                )
    return items


def guard_segment_spec() -> segment.SegmentSpec:
    return guard.segment_spec(GUARD_BASE)


def update_segment_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    guard.update_segment_history(history, issue_rows)


def selected_meta_strategy(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_histories: Mapping[str, deque[int]],
    issue_feature_history: list[dict[str, float]],
    label_history: list[str],
    metric_history: list[dict[str, dict[str, float | int]]],
) -> str:
    strategy_names = sorted(predictions)
    current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
    strategy_name = meta.choose_strategy(
        issue_feature_history,
        label_history,
        metric_history,
        current_features,
        strategy_names,
        META_SPEC,
    )
    if strategy_name not in predictions:
        strategy_name = META_SPEC.fallback if META_SPEC.fallback in predictions else strategy_names[0]
    return strategy_name


def side_market_component(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return segment.clamp(base.cover_prob(row, side) - base.cover_prob(row, other), -1.0, 1.0) + segment.clamp(
        base.side_ev(row, side),
        -0.8,
        0.8,
    )


def build_pool_candidates(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    meta_selected: Mapping[int, str],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str]] = set()

    def add_candidate(
        row_index: int,
        row: Mapping[str, Any],
        side: str,
        base_side: str,
        source: str,
        prob: float,
    ) -> None:
        identity = (id(row), side, source)
        if identity in seen:
            return
        seen.add(identity)
        candidates.append(
            {
                "row": row,
                "row_index": row_index,
                "side": side,
                "base_side": base_side,
                "source": source,
                "keys": segment.candidate_keys(row, side, base_side, prob, 0),
                "prob": prob,
                "market_component": side_market_component(row, side),
            }
        )

    for row_index, row in enumerate(issue_rows):
        meta_side = meta_selected.get(id(row), "")
        if meta_side in SIDES:
            add_candidate(row_index, row, meta_side, meta_side, "meta", 0.60)
            add_candidate(row_index, row, other_side(meta_side), meta_side, "meta_flip", 0.40)

    repair_base = repair.base_candidates(train_rows, issue_rows, {350}).get(350, [])
    for row_index, row, base_side, side_prob in repair_base:
        if base_side not in SIDES:
            continue
        for side in SIDES:
            prob = side_prob if side == base_side else 1.0 - side_prob
            add_candidate(row_index, row, side, base_side, "repair", prob)

    for row_index, row in enumerate(issue_rows):
        ev_side = base.provider_side(row, "ev_best")
        cover_side = base.provider_side(row, "cover_best")
        if ev_side in SIDES:
            add_candidate(row_index, row, ev_side, ev_side, "ev", 0.55)
        if cover_side in SIDES:
            add_candidate(row_index, row, cover_side, cover_side, "cover", 0.55)
    return candidates


def score_candidate(
    candidate: Mapping[str, Any],
    history: Mapping[str, Mapping[str, int]],
    spec: DynamicSpec,
) -> tuple[float, int]:
    seg_value, actions = segment.history_score(history, candidate["keys"], guard_segment_spec())
    support = min(actions / 80.0, 1.0)
    source = str(candidate["source"])
    side = str(candidate["side"])
    base_side = str(candidate["base_side"])
    score = GUARD_BASE.history_weight * (seg_value - GUARD_BASE.prior) * support
    score += spec.model_weight * (float(candidate["prob"]) - 0.5)
    score += spec.market_weight * float(candidate["market_component"])
    if source == "meta":
        score += spec.meta_bonus
    elif source == "meta_flip":
        score += spec.meta_bonus - GUARD_BASE.flip_penalty
    else:
        score -= spec.nonmeta_penalty
    if side != base_side and source != "meta_flip":
        score -= GUARD_BASE.flip_penalty
    score += 0.0005 * actions
    return score, actions


def best_rows(
    candidates: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
    spec: DynamicSpec,
) -> list[tuple[float, int, int, Mapping[str, Any], str, str]]:
    best_by_row: dict[int, tuple[float, int, int, Mapping[str, Any], str, str]] = {}
    for candidate in candidates:
        row = candidate["row"]
        score, actions = score_candidate(candidate, history, spec)
        item = (score, actions, -int(candidate["row_index"]), row, str(candidate["side"]), str(candidate["source"]))
        row_id = id(row)
        if row_id not in best_by_row or item > best_by_row[row_id]:
            best_by_row[row_id] = item
    return sorted(best_by_row.values(), reverse=True)


def issue_quality(scored_rows: list[tuple[float, int, int, Mapping[str, Any], str, str]], issue_size: int) -> float:
    if not scored_rows:
        return 0.0
    count = min(len(scored_rows), max(1, math.ceil(issue_size * 0.70)))
    return sum(score for score, _actions, _neg, _row, _side, _source in scored_rows[:count]) / count


def desired_quota(quality: float, history: list[float], spec: DynamicSpec) -> float:
    values = history[-spec.quality_lookback :] if spec.quality_lookback else history
    if len(values) < 8:
        return spec.mid_quota
    low = quantile(values, spec.low_quantile)
    high = quantile(values, spec.high_quantile)
    if quality <= low:
        return spec.low_quota
    if quality >= high:
        return spec.high_quota
    return spec.mid_quota


def select_count(issue_size: int, stats: Mapping[str, int], quota: float, target_share: float) -> int:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    desired = math.ceil(issue_size * quota)
    debt = math.ceil((sample_count + issue_size) * target_share) - action_count
    return max(0, min(issue_size, max(desired, debt)))


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {
        spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0, "nonmeta_count": 0}
        for spec in all_specs
    }
    side_stats = {spec.name: {"home": 0, "home_hits": 0, "away": 0, "away_hits": 0} for spec in all_specs}
    quota_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}
    quality_histories: dict[str, list[float]] = {spec.name: [] for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    selected_strategy_counts: Counter[str] = Counter()

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        strategy_name = selected_meta_strategy(
            issue_rows,
            predictions,
            strategy_histories,
            issue_feature_history,
            label_history,
            metric_history,
        )
        selected_strategy_counts[strategy_name] += 1
        meta_selected = predictions[strategy_name]
        pool_candidates = build_pool_candidates(train_rows, issue_rows, meta_selected)

        for spec in all_specs:
            scored = best_rows(pool_candidates, segment_history, spec)
            quality = issue_quality(scored, len(issue_rows))
            quota = desired_quota(quality, quality_histories[spec.name], spec)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            count = select_count(len(issue_rows), stats[spec.name], quota, spec.target_share)
            selected = scored[:count]
            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            for _score, _actions, _neg, row, side, source in selected:
                hit = hit_for(row, side)
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                spec_stats["nonmeta_count"] += int(not str(source).startswith("meta"))
                side_stats[spec.name][side] += 1
                side_stats[spec.name][f"{side}_hits"] += hit
            quality_histories[spec.name].append(quality)

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(hit_for(row, side))
        update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {
            "name": spec.name,
            "spec": asdict(spec),
            "metrics": summarize(stats[spec.name]) | {"nonmeta_count": stats[spec.name]["nonmeta_count"]},
        }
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
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": side_stats.get(best_name, {}),
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "selected_strategy_counts": dict(selected_strategy_counts),
        "leakage_guards": [
            "Issue quality thresholds are based only on prior issue candidate-score history.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "Meta strategy, repair candidates, and segment histories are trained only on completed prior issues.",
            "Current issue labels are used only for metrics and post-issue history updates.",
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
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
