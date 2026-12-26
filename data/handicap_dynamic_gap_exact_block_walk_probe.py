from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as diagnostic
import handicap_dynamic_gap_holdout_validation_probe as holdout


OUTPUT_PATH = Path(__file__).resolve().with_name(
    "handicap_dynamic_gap_exact_block_walk_probe_latest.json"
)
TARGET_HIT_RATE = 70.0
TARGET_ACTION_SHARE = 70.0
START_RATIOS = (0.10, 0.11, 0.13, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
BLOCK_ISSUE_COUNTS = (6, 8, 10, 12)
MAX_EXACT_STAGE_LIMITS = (1, 2, 4)


def sample_count(states: list[Any]) -> int:
    return sum(int(state.issue_size) for state in states)


def passes_target(metrics: dict[str, Any]) -> bool:
    return (
        float(metrics.get("hit_rate_pct", 0.0)) >= TARGET_HIT_RATE
        and float(metrics.get("action_share_pct", 0.0)) >= TARGET_ACTION_SHARE
    )


def rank_key(item: dict[str, Any]) -> tuple[float, float, int, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
        int(metrics["action_count"]),
    )


def evaluate_predicted_blocks(blocks: list[list[Any]]) -> dict[str, Any]:
    predicted_states = [state for block in blocks for state in block]
    return holdout.evaluate_states(predicted_states)


def training_at(
    states: list[Any],
    block_start: int,
    max_exact_stages: int,
    cache: dict[tuple[int, int], tuple[list[Any], dict[str, Any], list[dict[str, Any]]]],
) -> tuple[list[Any], dict[str, Any], list[dict[str, Any]]]:
    cache_key = (max_exact_stages, block_start)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    previous_max_stages = holdout.MAX_EXACT_STAGES
    holdout.MAX_EXACT_STAGES = max_exact_stages
    try:
        exact_rules, train_after_exact, exact_chain = holdout.train_exact_rules(list(states[:block_start]))
    finally:
        holdout.MAX_EXACT_STAGES = previous_max_stages
    cached = (exact_rules, holdout.evaluate_states(train_after_exact), exact_chain)
    cache[cache_key] = cached
    return cached


def run_block_walk(
    states: list[Any],
    start_ratio: float,
    block_issue_count: int,
    max_exact_stages: int,
    cache: dict[tuple[int, int], tuple[list[Any], dict[str, Any], list[dict[str, Any]]]],
) -> dict[str, Any]:
    start_index = int(len(states) * start_ratio)
    predicted_blocks: list[list[Any]] = []
    block_reports: list[dict[str, Any]] = []

    for block_start in range(start_index, len(states), block_issue_count):
        block_end = min(block_start + block_issue_count, len(states))
        train_states = list(states[:block_start])
        validation_states = list(states[block_start:block_end])
        exact_rules, train_metrics, exact_chain = training_at(states, block_start, max_exact_stages, cache)
        predicted_states = holdout.apply_exact_rules(validation_states, exact_rules)
        predicted_blocks.append(predicted_states)
        block_metrics = holdout.evaluate_states(predicted_states)
        block_reports.append(
            {
                "block_start_index": block_start,
                "block_end_index": block_end,
                "first_issue": validation_states[0].issue if validation_states else "",
                "last_issue": validation_states[-1].issue if validation_states else "",
                "train_issue_count": len(train_states),
                "train_sample_count": sample_count(train_states),
                "validation_issue_count": len(validation_states),
                "validation_sample_count": sample_count(validation_states),
                "train_metrics": train_metrics,
                "block_metrics_reset_debt": block_metrics,
                "exact_stage_count": len(exact_chain),
                "exact_chain": exact_chain,
            }
        )

    metrics = evaluate_predicted_blocks(predicted_blocks)
    return {
        "start_ratio": start_ratio,
        "start_issue_index": start_index,
        "block_issue_count": block_issue_count,
        "max_exact_stages": max_exact_stages,
        "validation_issue_count": sum(len(block) for block in predicted_blocks),
        "validation_sample_count": sample_count([state for block in predicted_blocks for state in block]),
        "metrics": metrics,
        "passes_target": passes_target(metrics),
        "block_reports": block_reports,
        "note": "Each validation block trains only on earlier issues, then freezes exact rules for the block.",
    }


def replay() -> dict[str, Any]:
    states, skipped, raw_sample_count = diagnostic.build_states()
    reports: list[dict[str, Any]] = []
    cache: dict[tuple[int, int], tuple[list[Any], dict[str, Any], list[dict[str, Any]]]] = {}
    for max_exact_stages in MAX_EXACT_STAGE_LIMITS:
        for start_ratio in START_RATIOS:
            for block_issue_count in BLOCK_ISSUE_COUNTS:
                reports.append(run_block_walk(states, start_ratio, block_issue_count, max_exact_stages, cache))

    passing = [item for item in reports if item["passes_target"]]
    passing.sort(key=rank_key, reverse=True)
    coverage_passing = sorted(
        passing,
        key=lambda item: (
            int(item["metrics"]["sample_count"]),
            int(item["metrics"]["action_count"]),
            float(item["metrics"]["hit_rate_pct"]),
        ),
        reverse=True,
    )
    reports.sort(key=rank_key, reverse=True)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_sample_count": raw_sample_count,
        "evaluated_sample_count": sample_count(states),
        "evaluated_issue_count": len(states),
        "skipped_issues": skipped,
        "target": {
            "hit_rate_pct": TARGET_HIT_RATE,
            "action_share_pct": TARGET_ACTION_SHARE,
        },
        "best_passing_block_walk": passing[0] if passing else {},
        "best_coverage_passing_block_walk": coverage_passing[0] if coverage_passing else {},
        "passing_block_walk_count": len(passing),
        "top_block_walks": reports[:10],
        "all_block_walks": reports,
        "leakage_guards": [
            "For each block, exact predicates are selected only from issues before the block.",
            "Rules are frozen for every match in the validation block.",
            "The block's settled labels are used only after prediction for metrics and later retraining.",
            "Runtime inputs are current collected dimensions, pre-match ranked side state, and cumulative coverage debt.",
            "No match_id side map, final strategy field, or current/future settlement result is a runtime input.",
        ],
        "caveat": (
            "The start segment is still calibration history. This probe validates periodic retraining "
            "after the chosen start point, not the earliest calibration segment itself."
        ),
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_passing_block_walk": {
                    "start_ratio": report.get("best_passing_block_walk", {}).get("start_ratio"),
                    "start_issue_index": report.get("best_passing_block_walk", {}).get("start_issue_index"),
                    "block_issue_count": report.get("best_passing_block_walk", {}).get("block_issue_count"),
                    "max_exact_stages": report.get("best_passing_block_walk", {}).get("max_exact_stages"),
                    "metrics": report.get("best_passing_block_walk", {}).get("metrics"),
                },
                "best_coverage_passing_block_walk": {
                    "start_ratio": report.get("best_coverage_passing_block_walk", {}).get("start_ratio"),
                    "start_issue_index": report.get("best_coverage_passing_block_walk", {}).get("start_issue_index"),
                    "block_issue_count": report.get("best_coverage_passing_block_walk", {}).get("block_issue_count"),
                    "max_exact_stages": report.get("best_coverage_passing_block_walk", {}).get("max_exact_stages"),
                    "metrics": report.get("best_coverage_passing_block_walk", {}).get("metrics"),
                },
                "passing_block_walk_count": report["passing_block_walk_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
