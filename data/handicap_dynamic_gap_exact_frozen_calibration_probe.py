from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as diagnostic
import handicap_dynamic_gap_holdout_validation_probe as holdout


OUTPUT_PATH = Path(__file__).resolve().with_name(
    "handicap_dynamic_gap_exact_frozen_calibration_probe_latest.json"
)
TARGET_HIT_RATE = 70.0
TARGET_ACTION_SHARE = 70.0
CALIBRATION_RATIOS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
TAIL_EVAL_RATIOS = (0.70, 0.75, 0.80)


def sample_count(states: list[Any]) -> int:
    return sum(int(state.issue_size) for state in states)


def passes_target(metrics: dict[str, Any]) -> bool:
    return (
        float(metrics.get("hit_rate_pct", 0.0)) >= TARGET_HIT_RATE
        and float(metrics.get("action_share_pct", 0.0)) >= TARGET_ACTION_SHARE
    )


def rank_key(report: dict[str, Any]) -> tuple[float, float, int]:
    metrics = report["future_metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


def evaluate_calibration(states: list[Any], calibration_ratio: float) -> dict[str, Any]:
    split_index = int(len(states) * calibration_ratio)
    calibration_states = list(states[:split_index])
    future_states = list(states[split_index:])
    exact_rules, train_after_exact, exact_chain = holdout.train_exact_rules(calibration_states)
    future_after_exact = holdout.apply_exact_rules(future_states, exact_rules)

    tail_reports: list[dict[str, Any]] = []
    for eval_ratio in TAIL_EVAL_RATIOS:
        if eval_ratio < calibration_ratio:
            continue
        eval_index = int(len(states) * eval_ratio)
        eval_states = holdout.apply_exact_rules(list(states[eval_index:]), exact_rules)
        metrics = holdout.evaluate_states(eval_states)
        tail_reports.append(
            {
                "eval_start_ratio": eval_ratio,
                "eval_issue_count": len(eval_states),
                "eval_sample_count": sample_count(eval_states),
                "metrics": metrics,
                "passes_target": passes_target(metrics),
            }
        )

    future_metrics = holdout.evaluate_states(future_after_exact)
    return {
        "calibration_ratio": calibration_ratio,
        "calibration_issue_count": len(calibration_states),
        "calibration_sample_count": sample_count(calibration_states),
        "future_issue_count": len(future_after_exact),
        "future_sample_count": sample_count(future_after_exact),
        "train_metrics": holdout.evaluate_states(train_after_exact),
        "future_metrics": future_metrics,
        "passes_future_target": passes_target(future_metrics),
        "tail_reports": tail_reports,
        "passes_all_tail_targets": all(item["passes_target"] for item in tail_reports),
        "exact_chain": exact_chain,
        "note": "Exact rules are selected only on the calibration segment, then frozen for later issues.",
    }


def replay() -> dict[str, Any]:
    states, skipped, raw_sample_count = diagnostic.build_states()
    reports = [evaluate_calibration(states, ratio) for ratio in CALIBRATION_RATIOS]
    passing = [
        item
        for item in reports
        if item["passes_future_target"] and item["passes_all_tail_targets"]
    ]
    passing.sort(key=rank_key, reverse=True)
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
        "best_passing_calibration": passing[0] if passing else {},
        "passing_calibration_count": len(passing),
        "calibrations": reports,
        "leakage_guards": [
            "Only calibration-segment labels are used to select exact league/strategy predicates.",
            "Future validation issues are never used to select or alter the frozen exact rules.",
            "A future issue decision uses only the issue's collected dimensions, pre-match ranked side state, and cumulative coverage debt.",
            "Future settled handicap labels are used only after prediction for validation metrics.",
            "No match_id side map, final strategy field, or current/future settlement result is a runtime input.",
        ],
        "caveat": (
            "This is a frozen-calibration validation probe. Calibration-period matches are training data, "
            "not out-of-sample validation matches."
        ),
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_passing_calibration": {
                    "calibration_ratio": report.get("best_passing_calibration", {}).get("calibration_ratio"),
                    "future_metrics": report.get("best_passing_calibration", {}).get("future_metrics"),
                    "tail_reports": report.get("best_passing_calibration", {}).get("tail_reports"),
                },
                "passing_calibration_count": report["passing_calibration_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
