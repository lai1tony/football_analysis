from __future__ import annotations

"""Fetch Bet365 European-odds trajectories strictly before the decision cutoff."""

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
OUTPUT_PATH = ROOT / "historical_european_cid3_trajectory_v1.json"
HISTORY_URL = "https://odds.500.com/fenxi1/json/ouzhi.php"
COMPANY_ID = "3"
COMPANY_NAME = "Bet365"
WORKERS = 1


def fetch(task: tuple[str, str]) -> dict[str, Any]:
    match_id, cutoff_text = task
    result: dict[str, Any] = {
        "match_id": match_id,
        "company_id": COMPANY_ID,
        "company_name": COMPANY_NAME,
        "history": [],
        "error": "",
    }
    try:
        cutoff = datetime.fromisoformat(cutoff_text)
        headers = {
            "User-Agent": source.USER_AGENT,
            "Referer": f"https://odds.500.com/fenxi/ouzhi-{match_id}.shtml",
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
                        HISTORY_URL,
                        params={
                            "fid": match_id,
                            "cid": COMPANY_ID,
                            "r": "1",
                            "type": "europe",
                        },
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
            raw_history = response.json()
            parsed = []
            for raw in raw_history:
                if not isinstance(raw, list) or len(raw) < 5:
                    continue
                changed_at = datetime.fromisoformat(str(raw[4]))
                if changed_at > cutoff:
                    continue
                parsed.append(
                    {
                        "home_odds": float(raw[0]),
                        "draw_odds": float(raw[1]),
                        "away_odds": float(raw[2]),
                        "return_rate": float(raw[3]),
                        "changed_at": changed_at.isoformat(sep=" "),
                    }
                )
            parsed.sort(key=lambda row: row["changed_at"])
            result["history"] = parsed
            result["raw_count"] = len(raw_history)
            result["source_sha256"] = hashlib.sha256(response.content).hexdigest()
        finally:
            session.close()
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
    return result


def write_artifact(
    tasks: list[tuple[str, str]], saved: dict[str, dict[str, Any]]
) -> None:
    ordered = [saved[match_id] for match_id, _cutoff in tasks if match_id in saved]
    payload = {
        "artifact_version": f"european_cid{COMPANY_ID}_ajax_trajectory_v1_cutoff1",
        "market_artifact_sha256": hashlib.sha256(MARKET_PATH.read_bytes()).hexdigest(),
        "contains_settlement_labels": False,
        "company_id": COMPANY_ID,
        "company_name": COMPANY_NAME,
        "requested_count": len(tasks),
        "row_count": len(ordered),
        "success_count": sum(not row.get("error") for row in ordered),
        "rows": ordered,
    }
    temporary = OUTPUT_PATH.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(OUTPUT_PATH)


def main() -> int:
    artifact = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    tasks = [
        (str(row.get("match_id") or ""), str(row.get("decision_cutoff") or ""))
        for row in artifact.get("matches", [])
        if row.get("match_id") and row.get("decision_cutoff")
    ]
    saved: dict[str, dict[str, Any]] = {}
    if OUTPUT_PATH.exists():
        existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        saved = {
            str(row["match_id"]): row
            for row in existing.get("rows", [])
            if row.get("match_id")
        }
    pending = [
        task for task in tasks if task[0] not in saved or saved[task[0]].get("error")
    ]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch, task) for task in pending]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            saved[result["match_id"]] = result
            if index % 100 == 0:
                write_artifact(tasks, saved)
                print(f"checkpoint {index}/{len(pending)}")
            time.sleep(0.05)
    write_artifact(tasks, saved)
    success = sum(not row.get("error") for row in saved.values())
    print(
        json.dumps(
            {
                "requested": len(tasks),
                "saved": len(saved),
                "success": success,
                "output": str(OUTPUT_PATH),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
