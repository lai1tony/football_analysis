from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_clean_dual_coverage_strategy as strategy


OUTPUT_REPORT = Path("quota_combo_clean_dual_stream_coverage_probe_latest.json")
OUTPUT_PREDICTIONS = Path("quota_combo_clean_dual_stream_coverage_probe_predictions_latest.csv")


def write_predictions(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    rows = base.load_rows()
    predictions, skipped = strategy.walk_forward_predictions(rows)
    metrics = strategy.metric_rows(predictions)
    candidate = {
        "name": strategy.STRATEGY_KEY,
        "family": strategy.STRATEGY_FAMILY,
        "template": strategy.CleanDualCoverageStrategy().__dict__,
        "metrics": metrics,
        "strategy_metrics": strategy.METRICS,
    }
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "description": "Canonical production replay for the clean dual coverage handicap strategy.",
        "combo_artifact": str(strategy.COMBO_ARTIFACT_PATH.name),
        "combo_count": len(strategy.load_strategy_combos()),
        "candidate_count": 1,
        "best_candidate": candidate,
        "frontier": {"best_hit_with_action_share_ge_0.70": candidate},
        "top_candidates": [candidate],
        "skipped_issues": skipped,
        "prediction_target": strategy.STRATEGY_KEY,
        "leakage_guards": list(strategy.LEAKAGE_GUARDS),
    }
    OUTPUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_predictions(OUTPUT_PREDICTIONS, predictions)
    print(
        json.dumps(
            {
                "output": str(OUTPUT_REPORT),
                "predictions_csv": str(OUTPUT_PREDICTIONS),
                "best": candidate,
                "prediction_target": strategy.STRATEGY_KEY,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
