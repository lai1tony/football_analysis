from __future__ import annotations

"""Strict issue-forward search over five Asian and five European trajectories."""

import hashlib
import json
from pathlib import Path
from typing import Any

import strict_independent_65pct_strategy_search as search


ROOT = Path(__file__).resolve().parent
ASIAN_TRAJECTORY_PATHS = {
    "2": ROOT / "historical_handicap_bid2_trajectory_v1.json",
    "3": ROOT / "historical_handicap_bid3_trajectory_v1.json",
    "6": ROOT / "historical_handicap_bid6_trajectory_v1.json",
    "9": ROOT / "historical_handicap_bid9_trajectory_v1.json",
    "280": ROOT / "historical_handicap_bid280_trajectory_v1.json",
}
EUROPEAN_TRAJECTORY_PATHS = {
    "3": ROOT / "historical_european_cid3_trajectory_v1.json",
    "293": ROOT / "historical_european_cid293_trajectory_v1.json",
    "9": ROOT / "historical_european_cid9_trajectory_v1.json",
    "6": ROOT / "historical_european_cid6_trajectory_v1.json",
    "11": ROOT / "historical_european_cid11_trajectory_v1.json",
}
REPORT_PATH = ROOT / "strict_independent_multimarket_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_multimarket_decisions_latest.json"
BASE_LOAD_ROWS = search.load_rows


def load_rows_multimarket() -> list[dict[str, Any]]:
    rows = BASE_LOAD_ROWS()
    rows_by_id = {str(row["match_id"]): row for row in rows}
    summary_length = 49
    grid_length = len(search.TRAJECTORY_HORIZON_MINUTES) * 8
    for company_id, path in list(EUROPEAN_TRAJECTORY_PATHS.items())[1:]:
        summary_offset = len(rows[0]["european_trajectory_vector"])
        grid_offset = len(rows[0]["european_trajectory_grid_vector"])
        for row in rows:
            row["european_trajectory_vector"].extend([0.0] * summary_length)
            row["european_trajectory_grid_vector"].extend([0.0] * grid_length)
        for trajectory in search.iter_artifact_items(path, "rows"):
            row = rows_by_id.get(str(trajectory.get("match_id") or ""))
            if row is None:
                continue
            row["european_trajectory_vector"][
                summary_offset : summary_offset + summary_length
            ] = search.european_trajectory_vector(
                {"authoritative_kickoff": row["kickoff"]}, trajectory
            )
            row["european_trajectory_grid_vector"][
                grid_offset : grid_offset + grid_length
            ] = search.european_trajectory_grid_vector(
                {"authoritative_kickoff": row["kickoff"]}, trajectory
            )
    return rows


if __name__ == "__main__":
    search.TRAJECTORY_PATHS = ASIAN_TRAJECTORY_PATHS
    search.EUROPEAN_TRAJECTORY_PATH = EUROPEAN_TRAJECTORY_PATHS["3"]
    search.REPORT_PATH = REPORT_PATH
    search.DECISION_PATH = DECISION_PATH
    search.load_rows = load_rows_multimarket
    exit_code = search.main()

    hashes = {
        company_id: hashlib.sha256(path.read_bytes()).hexdigest()
        for company_id, path in EUROPEAN_TRAJECTORY_PATHS.items()
    }
    decisions = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    decisions["european_trajectory_artifact_sha256s"] = hashes
    DECISION_PATH.write_text(
        json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["method"] = report["method"].replace(
        "complete Bet365 European-odds trajectory",
        "available complete European-odds trajectories for companies 3, 293, 9, 6, and 11",
    )
    report["multimarket_extension"] = {
        "asian_bookmaker_ids": list(ASIAN_TRAJECTORY_PATHS),
        "european_company_ids": list(EUROPEAN_TRAJECTORY_PATHS),
        "missing_trajectory_rows_keep_full_denominator": True,
        "european_trajectory_artifact_sha256s": hashes,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    raise SystemExit(exit_code)
