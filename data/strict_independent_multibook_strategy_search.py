from __future__ import annotations

"""Run the strict issue-forward search with all eight bookmaker trajectories."""

import json
from pathlib import Path

import strict_independent_65pct_strategy_search as search


ROOT = Path(__file__).resolve().parent
TRAJECTORY_PATHS = {
    **search.TRAJECTORY_PATHS,
    "4": ROOT / "historical_handicap_bid4_trajectory_v1.json",
    "5": ROOT / "historical_handicap_bid5_trajectory_v1.json",
    "6": ROOT / "historical_handicap_bid6_trajectory_v1.json",
    "9": ROOT / "historical_handicap_bid9_trajectory_v1.json",
    "14": ROOT / "historical_handicap_bid14_trajectory_v1.json",
    "280": ROOT / "historical_handicap_bid280_trajectory_v1.json",
}
REPORT_PATH = ROOT / "strict_independent_multibook_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_multibook_decisions_latest.json"


if __name__ == "__main__":
    search.TRAJECTORY_PATHS = TRAJECTORY_PATHS
    search.REPORT_PATH = REPORT_PATH
    search.DECISION_PATH = DECISION_PATH
    exit_code = search.main()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["method"] = report["method"].replace(
        "complete pre-cutoff bookmaker-2/bookmaker-3 Asian trajectories",
        "available complete pre-cutoff Asian trajectories for all eight allowlisted bookmakers",
    )
    report["multibook_extension"] = {
        "bookmaker_ids": list(TRAJECTORY_PATHS),
        "missing_trajectory_rows_keep_full_denominator": True,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raise SystemExit(exit_code)
