from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as diagnostic
import handicap_guard_risk_dynamic_fill_probe as dynamic


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_early_state_audit_latest.json")
TARGET_SHARE = 0.70


def summarize(stats: dict[str, int]) -> dict[str, Any]:
    sample_count = stats["sample_count"]
    action_count = stats["action_count"]
    return {
        **stats,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_rate_pct": round(stats["hit_count"] / action_count * 100.0, 2) if action_count else 0.0,
    }


def issue_record(state: Any, count: int) -> dict[str, Any]:
    normal_hits = int(state.normal_prefix_hits[count])
    flip_hits = int(state.flip_prefix_hits[count])
    leagues = {
        key.removeprefix("league_share="): value
        for key, value in state.features.items()
        if key.startswith("league_share=") and value > 0.0
    }
    return {
        "issue": state.issue,
        "sample_count": int(state.issue_size),
        "action_count": count,
        "quota": state.quota,
        "current_flip": state.flip,
        "current_hits": flip_hits if state.flip else normal_hits,
        "normal_hits": normal_hits,
        "whole_issue_flip_hits": flip_hits,
        "better_whole_issue_side": "flip" if flip_hits > normal_hits else "normal",
        "whole_issue_flip_delta": flip_hits - normal_hits,
        "normal_prefix_hits": list(state.normal_prefix_hits),
        "whole_issue_flip_prefix_hits": list(state.flip_prefix_hits),
        "match_label": state.match_label,
        "league_shares": leagues,
    }


def replay() -> dict[str, Any]:
    states, skipped, raw_sample_count = diagnostic.build_states()
    checkpoints = {9, 12, 20, len(states)}
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    records: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for index, state in enumerate(states, start=1):
        count = dynamic.select_count(state.issue_size, stats, state.quota, TARGET_SHARE)
        record = issue_record(state, count)
        records.append(record)
        stats["sample_count"] += int(state.issue_size)
        stats["action_count"] += count
        stats["hit_count"] += int(record["current_hits"])
        if index in checkpoints:
            summaries[str(index)] = summarize(dict(stats))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_sample_count": raw_sample_count,
        "evaluated_sample_count": sum(int(state.issue_size) for state in states),
        "skipped_issues": skipped,
        "checkpoint_metrics": summaries,
        "first_20_issue_records": records[:20],
        "leakage_note": "Per-issue hit fields are retrospective diagnostics only and are not runtime inputs.",
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
