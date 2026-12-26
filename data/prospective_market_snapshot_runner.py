from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import collection_service
from prospective_market_result_sync import sync_due_snapshot_results
from prospective_market_snapshot_queue import run_snapshot_queue


DEFAULT_LOG = Path(__file__).resolve().parent / "prospective_market_snapshot_queue.log"


def sync_current_matches() -> dict[str, Any]:
    try:
        matches = collection_service.sync_matches()
        return {"synced_matches": len(matches), "sync_error": ""}
    except Exception as exc:  # noqa: BLE001
        return {"synced_matches": 0, "sync_error": str(exc)}


def summarize_result(result: Mapping[str, Any]) -> dict[str, Any]:
    statuses = Counter(
        str(row.get("status") or "") for row in result.get("matches", [])
    )
    return {
        "generated_at": str(result.get("generated_at") or ""),
        "issue": str(result.get("issue") or ""),
        "scanned_matches": int(result.get("scanned_matches") or 0),
        "due_matches": int(result.get("due_matches") or 0),
        "collected_matches": int(result.get("collected_matches") or 0),
        "complete_matches": int(result.get("complete_matches") or 0),
        "failure_count": len(result.get("failures", [])),
        "statuses": dict(sorted(statuses.items())),
        "failures": list(result.get("failures", [])),
    }


def append_summary(log_path: Path, summary: Mapping[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the prospective market queue and append one audit summary line."
    )
    parser.add_argument("--issue", default="")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args()

    try:
        sync_summary = sync_current_matches()
        result = run_snapshot_queue(args.issue or None)
        result_sync_summary = sync_due_snapshot_results()
        summary = {
            **summarize_result(result),
            **sync_summary,
            "result_sync": result_sync_summary,
        }
        exit_code = 0 if not result["failures"] and not result_sync_summary["failures"] else 2
    except Exception as exc:  # noqa: BLE001
        summary = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "issue": str(args.issue or ""),
            "runner_error": str(exc),
        }
        exit_code = 1
    append_summary(args.log, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
