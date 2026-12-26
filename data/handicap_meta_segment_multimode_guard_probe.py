from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_meta_segment_multimode_guard_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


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


def specs() -> list[guard.GuardSpec]:
    items: list[guard.GuardSpec] = []
    for key_mode in ("core", "market", "form", "context", "payload", "wide"):
        for prior in (0.56, 0.58, 0.60):
            for min_actions in (0, 2, 4, 8):
                for z_value in (0.0, 0.4, 0.7):
                    for merge in ("max_rate", "max_lcb", "top2_lcb"):
                        for history_weight in (0.8, 1.2, 1.6):
                            for flip_penalty in (0.02, 0.04, 0.06, 0.08):
                                name = (
                                    f"meta_segment_multimode_guard|q0.66|{key_mode}|p{prior:.3f}"
                                    f"|a{min_actions}|z{z_value:.2f}|{merge}|hw{history_weight:.1f}"
                                    f"|bb0.00|fp{flip_penalty:.2f}"
                                )
                                items.append(
                                    guard.GuardSpec(
                                        name,
                                        0.66,
                                        key_mode,
                                        prior,
                                        min_actions,
                                        z_value,
                                        merge,
                                        history_weight,
                                        0.0,
                                        flip_penalty,
                                    )
                                )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0, "flip_count": 0} for spec in all_specs}
    side_stats = {spec.name: {"home": 0, "home_hits": 0, "away": 0, "away_hits": 0} for spec in all_specs}
    selected_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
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

        for spec in all_specs:
            selected_counts[spec.name][strategy_name] += 1
            selected, flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, spec)
            spec_stats = stats[spec.name]
            spec_stats["flip_count"] += flip_count
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = guard.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {
            "name": spec.name,
            "spec": asdict(spec),
            "metrics": summarize(stats[spec.name]) | {"flip_count": stats[spec.name]["flip_count"]},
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
        "best_selected_strategy_counts": dict(selected_counts.get(best_name, {})),
        "leakage_guards": [
            "Issue-meta strategy selection is trained only on completed prior issues.",
            "Segment histories are updated only after the current issue is scored.",
            "Guard compares the issue-meta side with the opposite side using only pre-match segment keys.",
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
                "best_selected_strategy_counts": report["best_selected_strategy_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
