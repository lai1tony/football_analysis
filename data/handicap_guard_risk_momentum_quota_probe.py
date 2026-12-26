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
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_risk_momentum_quota_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class MomentumSpec:
    name: str
    target_share: float
    low_quota: float
    mid_quota: float
    high_quota: float
    lookback_issues: int
    low_hit_rate: float
    high_hit_rate: float
    mode: str


def specs() -> list[MomentumSpec]:
    items: list[MomentumSpec] = []
    quota_sets = (
        (0.35, 0.64, 0.95),
        (0.40, 0.64, 0.90),
        (0.45, 0.66, 0.90),
        (0.50, 0.66, 0.82),
        (0.56, 0.66, 0.78),
        (0.60, 0.68, 0.76),
    )
    for low_quota, mid_quota, high_quota in quota_sets:
        for lookback in (2, 3, 4, 5, 6, 8, 12):
            for low_hit, high_hit in (
                (0.45, 0.68),
                (0.50, 0.65),
                (0.50, 0.70),
                (0.55, 0.68),
                (0.58, 0.66),
                (0.60, 0.72),
            ):
                for mode in ("trend", "fade"):
                    name = (
                        f"guard_risk_momentum|q{low_quota:.2f}-{mid_quota:.2f}-{high_quota:.2f}"
                        f"|lb{lookback}|h{low_hit:.2f}-{high_hit:.2f}|{mode}"
                    )
                    items.append(
                        MomentumSpec(
                            name,
                            0.70,
                            low_quota,
                            mid_quota,
                            high_quota,
                            lookback,
                            low_hit,
                            high_hit,
                            mode,
                        )
                    )
    return items


def quota_for(history: deque[tuple[int, int]], spec: MomentumSpec) -> float:
    if len(history) < spec.lookback_issues:
        return spec.mid_quota
    recent = list(history)[-spec.lookback_issues :]
    actions = sum(action_count for action_count, _hits in recent)
    hits = sum(hits for _action_count, hits in recent)
    rate = hits / actions if actions else 0.0
    if spec.mode == "fade":
        if rate <= spec.low_hit_rate:
            return spec.high_quota
        if rate >= spec.high_hit_rate:
            return spec.low_quota
        return spec.mid_quota
    if rate <= spec.low_hit_rate:
        return spec.low_quota
    if rate >= spec.high_hit_rate:
        return spec.high_quota
    return spec.mid_quota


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
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    issue_histories = {spec.name: deque(maxlen=24) for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    quota_counts = {spec.name: Counter() for spec in all_specs}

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
        current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_features,
            strategy_names,
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)

        for spec in all_specs:
            quota = quota_for(issue_histories[spec.name], spec)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            count = dynamic.select_count(len(issue_rows), stats[spec.name], quota, spec.target_share)
            selected = scored[:count]
            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            issue_actions = 0
            issue_hits = 0
            for _score, _actions, _neg, row, side, _source in selected:
                hit = guard.hit_for(row, side)
                issue_actions += 1
                issue_hits += hit
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                side_stats[spec.name][side] += 1
                side_stats[spec.name][f"{side}_hits"] += hit
            issue_histories[spec.name].append((issue_actions, issue_hits))

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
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
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "leakage_guards": [
            "Quota decisions use only prior settled issue performance for the same spec.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "Candidate scores use the existing strict walk-forward risk-fill pipeline.",
            "Current issue labels are used only for metrics and post-issue momentum updates.",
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
