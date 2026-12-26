from __future__ import annotations

"""Fetch complete pre-cutoff AJAX trajectories for research-only features.

This artifact intentionally contains no settlement fields.  It is separate
from the compact market artifact so a failed/partial fetch cannot change the
production collection path.
"""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

import historical_handicap_market_availability_probe as source


ROOT = Path(__file__).resolve().parent
MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
OUTPUT_PATH = ROOT / "historical_handicap_bid2_trajectory_v1.json"
BOOKMAKER_ID = "2"
WORKERS = 4


def fetch(task: tuple[str, str, str, str]) -> dict[str, Any]:
    match_id, page_url, kickoff_text, cutoff_text = task
    result: dict[str, Any] = {"match_id": match_id, "bookmaker_id": BOOKMAKER_ID, "history": [], "error": ""}
    try:
        kickoff = datetime.fromisoformat(kickoff_text)
        cutoff = datetime.fromisoformat(cutoff_text)
        headers = {
            "User-Agent": source.USER_AGENT,
            "Referer": page_url,
            "X-Requested-With": "XMLHttpRequest",
            "Accept": "application/json, text/javascript, */*; q=0.01",
        }
        session = requests.Session()
        session.trust_env = False
        try:
            response = None
            last_error: Exception | None = None
            for attempt in range(3):
                try:
                    response = session.get(
                        source.HISTORY_URL,
                        params={"fid": match_id, "id": BOOKMAKER_ID, "r": "1", "t": "0"},
                        headers=headers,
                        timeout=20,
                    )
                    response.raise_for_status()
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if attempt < 2:
                        time.sleep(1.0 + attempt * 1.5)
            if response is None or not response.ok:
                raise RuntimeError(str(last_error or "history request failed"))
            parsed = source.parse_history_rows(response.json(), kickoff)
            result["history"] = [
                {
                    **row,
                    "changed_at": (
                        row["changed_at"].isoformat(sep=" ")
                        if isinstance(row.get("changed_at"), datetime)
                        else str(row.get("changed_at") or "")
                    ),
                }
                for row in parsed
                if row["changed_at"] <= cutoff
            ]
            result["raw_count"] = len(parsed)
            result["source_sha256"] = hashlib.sha256(response.content).hexdigest()
        finally:
            session.close()
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
    return result


def main() -> int:
    artifact = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    tasks: list[tuple[str, str, str, str]] = []
    for row in artifact.get("matches", []):
        if not row.get("authoritative_kickoff") or not row.get("decision_cutoff"):
            continue
        tasks.append(
            (
                str(row.get("match_id") or ""),
                str(row.get("page_url") or ""),
                str(row["authoritative_kickoff"]),
                str(row["decision_cutoff"]),
            )
        )
    saved: dict[str, dict[str, Any]] = {}
    if OUTPUT_PATH.exists():
        try:
            existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
            saved = {str(row["match_id"]): row for row in existing.get("rows", []) if row.get("match_id")}
        except (OSError, json.JSONDecodeError):
            saved = {}
    pending = [task for task in tasks if task[0] not in saved or saved[task[0]].get("error")]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch, task) for task in pending]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            saved[result["match_id"]] = result
            if index % 100 == 0:
                ordered = [saved[key] for key, *_rest in tasks if key in saved]
                with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
                    json.dump(
                        {
                            "artifact_version": f"bid{BOOKMAKER_ID}_ajax_trajectory_v1_cutoff1",
                            "market_artifact_sha256": hashlib.sha256(MARKET_PATH.read_bytes()).hexdigest(),
                            "contains_settlement_labels": False,
                            "rows": ordered,
                        },
                        handle,
                        ensure_ascii=False,
                        indent=2,
                    )
                print(f"checkpoint {index}/{len(pending)}")
            time.sleep(0.02)
    ordered = [saved[key] for key, *_rest in tasks if key in saved]
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "artifact_version": f"bid{BOOKMAKER_ID}_ajax_trajectory_v1_cutoff1",
                "market_artifact_sha256": hashlib.sha256(MARKET_PATH.read_bytes()).hexdigest(),
                "contains_settlement_labels": False,
                "requested_count": len(tasks),
                "row_count": len(ordered),
                "success_count": sum(not row.get("error") for row in ordered),
                "rows": ordered,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps({"requested": len(tasks), "saved": len(ordered), "success": sum(not row.get("error") for row in ordered), "output": str(OUTPUT_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
