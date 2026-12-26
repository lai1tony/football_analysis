from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import collection_repository as repository
from prospective_market_snapshot_queue import CAPTURE_STAGES, stage_snapshot_quality


DEFAULT_REPORT = Path(__file__).resolve().parent / "prospective_market_training_audit_latest.json"
MIN_SETTLED_ROWS_PER_PHASE = 3000


def _value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError):
        value = default
    return default if value is None else value


def build_training_audit() -> dict[str, Any]:
    repository.init_db()
    matches = [dict(row) for row in repository.list_matches()]
    snapshots_by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repository.list_all_odds_snapshots():
        snapshots_by_match[str(row["match_id"])].append(dict(row))

    stage_names = [str(stage["name"]) for stage in CAPTURE_STAGES]
    stage_counts = {
        stage: {
            "complete_matches": 0,
            "settled_complete_matches": 0,
            "matches_with_any_batch": 0,
        }
        for stage in stage_names
    }
    per_match: dict[str, dict[str, bool]] = {}
    for match in matches:
        match_id = str(_value(match, "match_id"))
        snapshots = snapshots_by_match.get(match_id, [])
        settled = bool(str(_value(match, "actual_score", "")).strip())
        per_match[match_id] = {}
        for stage in stage_names:
            quality = stage_snapshot_quality(snapshots, stage)
            complete = bool(quality["complete"])
            per_match[match_id][stage] = complete
            stage_counts[stage]["complete_matches"] += int(complete)
            stage_counts[stage]["settled_complete_matches"] += int(complete and settled)
            stage_counts[stage]["matches_with_any_batch"] += int(quality["batch_count"] > 0)

    paired = {}
    for close_stage in ("t6", "t1", "t15"):
        complete_ids = {
            match_id
            for match_id, stages in per_match.items()
            if stages["opening"] and stages[close_stage]
        }
        settled_ids = {
            str(_value(match, "match_id"))
            for match in matches
            if str(_value(match, "match_id")) in complete_ids
            and str(_value(match, "actual_score", "")).strip()
        }
        paired[f"opening_{close_stage}"] = {
            "complete_matches": len(complete_ids),
            "settled_complete_matches": len(settled_ids),
        }

    opening_settled = stage_counts["opening"]["settled_complete_matches"]
    close_settled = max(
        stage_counts[stage]["settled_complete_matches"] for stage in ("t6", "t1", "t15")
    )
    kickoff_count = sum(
        bool(str(_value(match, "kickoff_at", "")).strip()) for match in matches
    )
    report = {
        "classification": "prospective_opening_close_training_readiness",
        "generated_at": datetime.now().astimezone().isoformat(),
        "capture_contract": {
            "stages": list(CAPTURE_STAGES),
            "minimum_settled_rows_per_phase": MIN_SETTLED_ROWS_PER_PHASE,
            "strict_hit_states": ["full_win", "half_win"],
            "push_is_hit": False,
        },
        "database": {
            "matches": len(matches),
            "settled_matches": sum(
                bool(str(_value(match, "actual_score", "")).strip()) for match in matches
            ),
            "matches_with_kickoff_at": kickoff_count,
            "odds_snapshot_rows": sum(len(rows) for rows in snapshots_by_match.values()),
        },
        "stage_counts": stage_counts,
        "paired_stage_counts": paired,
        "training_readiness": {
            "opening_model": {
                "settled_rows": opening_settled,
                "minimum_required": MIN_SETTLED_ROWS_PER_PHASE,
                "ready": opening_settled >= MIN_SETTLED_ROWS_PER_PHASE,
            },
            "close_model": {
                "settled_rows": close_settled,
                "minimum_required": MIN_SETTLED_ROWS_PER_PHASE,
                "ready": close_settled >= MIN_SETTLED_ROWS_PER_PHASE,
            },
            "opening_and_close_ready": (
                opening_settled >= MIN_SETTLED_ROWS_PER_PHASE
                and close_settled >= MIN_SETTLED_ROWS_PER_PHASE
            ),
        },
        "production_strategy_changed": False,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = build_training_audit()
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
