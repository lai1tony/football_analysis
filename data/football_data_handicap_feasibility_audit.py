from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_data_handicap_models import MIN_COVERAGE, MIN_HIT_RATE, PHASES
from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


FRONTIER_COVERAGES = (0.10, 0.20, 0.30, 0.50, 0.65, 0.75, 0.90, 1.00)


def prefix_frontier(predictions: pd.DataFrame) -> dict[str, Any]:
    ordered = predictions.sort_values("best_ev", ascending=False).reset_index(drop=True)
    count = np.arange(1, len(ordered) + 1)
    cumulative_hit = ordered["hit"].astype(float).cumsum().to_numpy() / count
    cumulative_roi = ordered["profit"].astype(float).cumsum().to_numpy() / count
    coverage = count / len(ordered)
    minimum_actions = int(math.ceil(MIN_COVERAGE * len(ordered)))
    eligible_indices = np.arange(minimum_actions - 1, len(ordered))
    best_hit_index = int(eligible_indices[np.argmax(cumulative_hit[eligible_indices])])
    best_roi_index = int(eligible_indices[np.argmax(cumulative_roi[eligible_indices])])
    simultaneous = eligible_indices[
        (cumulative_hit[eligible_indices] >= MIN_HIT_RATE)
        & (cumulative_roi[eligible_indices] > 0.0)
    ]

    def row(index: int) -> dict[str, float | int]:
        return {
            "actions": int(index + 1),
            "coverage": float(coverage[index]),
            "threshold": float(ordered.loc[index, "best_ev"]),
            "hit_rate": float(cumulative_hit[index]),
            "roi": float(cumulative_roi[index]),
        }

    frontier = {}
    for requested in FRONTIER_COVERAGES:
        index = min(int(math.ceil(requested * len(ordered))) - 1, len(ordered) - 1)
        frontier[str(requested)] = row(index)
    return {
        "rows": int(len(ordered)),
        "minimum_actions_at_65pct": minimum_actions,
        "best_hit_rate_with_coverage_at_least_65pct": row(best_hit_index),
        "best_roi_with_coverage_at_least_65pct": row(best_roi_index),
        "any_threshold_meets_hit_and_roi_at_65pct_coverage": bool(len(simultaneous)),
        "coverage_frontier": frontier,
    }


def build_feasibility_audit(paths: TrainingPaths) -> dict[str, Any]:
    blind_report = paths.reports / "handicap_blind_test_report.json"
    if not blind_report.exists():
        raise FileNotFoundError("Run the one-time blind test before its post-hoc feasibility audit")
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "post_hoc_diagnostic_not_a_new_blind_test",
        "phases": {},
    }
    for phase in PHASES:
        path = paths.parquet / f"handicap_{phase}_blind_predictions.parquet"
        predictions = pd.read_parquet(path, columns=["season", "best_ev", "hit", "profit"])
        phase_report = prefix_frontier(predictions)
        phase_report["by_season"] = {
            str(season): prefix_frontier(group)
            for season, group in predictions.groupby("season", sort=True)
        }
        report["phases"][phase] = phase_report
    report["threshold_rescue_possible"] = bool(
        any(
            report["phases"][phase]["any_threshold_meets_hit_and_roi_at_65pct_coverage"]
            for phase in PHASES
        )
    )
    output = paths.reports / "handicap_feasibility_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the post-hoc action frontier of frozen handicap models.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = build_feasibility_audit(paths)
    print(
        json.dumps(
            {
                "threshold_rescue_possible": report["threshold_rescue_possible"],
                "phases": {
                    phase: report["phases"][phase]["best_hit_rate_with_coverage_at_least_65pct"]
                    for phase in PHASES
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
