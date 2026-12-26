from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import collection_repository as repository
from prospective_market_snapshot_queue import stage_snapshot_quality
from source_500_client import fetch_issue_results


DEFAULT_STATE_PATH = Path(__file__).resolve().parent / ".cache" / "prospective_market_result_sync_state.json"
SETTLEMENT_GRACE_SECONDS = 3 * 3600
RETRY_COOLDOWN_SECONDS = 6 * 3600


def _value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError):
        value = default
    return default if value is None else value


def _parse_datetime(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value or "").strip())
    except ValueError:
        return None


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"issues": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"issues": {}}
    if not isinstance(value, dict) or not isinstance(value.get("issues"), dict):
        return {"issues": {}}
    return value


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _opening_complete_match_ids(
    snapshots: list[Mapping[str, Any]],
) -> set[str]:
    by_match: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for snapshot in snapshots:
        by_match[str(_value(snapshot, "match_id"))].append(snapshot)
    return {
        match_id
        for match_id, rows in by_match.items()
        if match_id and stage_snapshot_quality(rows, "opening")["complete"]
    }


def eligible_matches(
    matches: list[Mapping[str, Any]],
    snapshots: list[Mapping[str, Any]],
    *,
    now: datetime,
) -> dict[str, list[Mapping[str, Any]]]:
    opening_complete = _opening_complete_match_ids(snapshots)
    by_issue: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for match in matches:
        match_id = str(_value(match, "match_id")).strip()
        issue = str(_value(match, "issue")).strip()
        kickoff = _parse_datetime(_value(match, "kickoff_at"))
        if (
            not match_id
            or not issue
            or match_id not in opening_complete
            or str(_value(match, "actual_score")).strip()
            or kickoff is None
            or (now - kickoff).total_seconds() < SETTLEMENT_GRACE_SECONDS
        ):
            continue
        by_issue[issue].append(match)
    return dict(by_issue)


def _in_cooldown(
    issue_state: Mapping[str, Any],
    now: datetime,
    due_match_ids: set[str],
) -> bool:
    last_attempt = _parse_datetime(issue_state.get("last_attempt_at"))
    attempted_match_ids = {
        str(match_id)
        for match_id in issue_state.get("attempted_match_ids", [])
        if str(match_id)
    }
    return bool(
        last_attempt is not None
        and due_match_ids.issubset(attempted_match_ids)
        and 0 <= (now - last_attempt).total_seconds() < RETRY_COOLDOWN_SECONDS
    )


def sync_due_snapshot_results(
    *,
    now: datetime | None = None,
    state_path: Path = DEFAULT_STATE_PATH,
) -> dict[str, Any]:
    repository.init_db()
    current_time = now or datetime.now()
    matches = [dict(row) for row in repository.list_matches()]
    snapshots = [dict(row) for row in repository.list_all_odds_snapshots()]
    due_by_issue = eligible_matches(matches, snapshots, now=current_time)
    state = load_state(state_path)
    issue_state = state.setdefault("issues", {})

    attempted_issues: list[dict[str, Any]] = []
    cooldown_issues: list[str] = []
    failures: list[dict[str, str]] = []
    synced_match_ids: list[str] = []
    for issue, due_matches in sorted(due_by_issue.items()):
        previous = issue_state.get(issue, {})
        due_ids = {str(_value(match, "match_id")) for match in due_matches}
        if isinstance(previous, Mapping) and _in_cooldown(previous, current_time, due_ids):
            cooldown_issues.append(issue)
            continue

        attempt: dict[str, Any] = {
            "issue": issue,
            "eligible_matches": len(due_ids),
            "synced_matches": 0,
            "unresolved_match_ids": [],
        }
        try:
            result_map = {
                str(_value(result, "match_id")): result
                for result in fetch_issue_results(issue)
            }
            synced_at = current_time.strftime("%Y-%m-%d %H:%M:%S")
            payloads = []
            for match_id in sorted(due_ids):
                result = result_map.get(match_id)
                if result is None:
                    continue
                actual_score = str(_value(result, "actual_score")).strip()
                actual_result = str(_value(result, "actual_result")).strip()
                if not actual_score or actual_result not in {"home", "draw", "away"}:
                    continue
                payloads.append(
                    {
                        "match_id": match_id,
                        "actual_result": actual_result,
                        "actual_score": actual_score,
                        "result_status": "settled",
                        "result_source_url": str(_value(result, "result_source_url")).strip(),
                        "result_synced_at": synced_at,
                    }
                )
            repository.upsert_match_results(payloads)
            synced = {str(payload["match_id"]) for payload in payloads}
            synced_match_ids.extend(sorted(synced))
            attempt["synced_matches"] = len(synced)
            attempt["unresolved_match_ids"] = sorted(due_ids - synced)
            issue_state[issue] = {
                "last_attempt_at": current_time.isoformat(timespec="seconds"),
                "attempted_match_ids": sorted(due_ids),
                "eligible_matches": len(due_ids),
                "synced_matches": len(synced),
                "unresolved_match_ids": attempt["unresolved_match_ids"],
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            attempt["error"] = message
            failures.append({"issue": issue, "reason": message})
            issue_state[issue] = {
                "last_attempt_at": current_time.isoformat(timespec="seconds"),
                "attempted_match_ids": sorted(due_ids),
                "eligible_matches": len(due_ids),
                "synced_matches": 0,
                "unresolved_match_ids": sorted(due_ids),
                "error": message,
            }
        attempted_issues.append(attempt)

    state["generated_at"] = current_time.isoformat(timespec="seconds")
    save_state(state_path, state)
    return {
        "classification": "prospective_opening_snapshot_result_sync",
        "generated_at": current_time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": "opening-complete matches at least three hours after kickoff",
        "scanned_matches": len(matches),
        "opening_complete_due_matches": sum(len(rows) for rows in due_by_issue.values()),
        "attempted_issue_count": len(attempted_issues),
        "cooldown_issue_count": len(cooldown_issues),
        "cooldown_issues": cooldown_issues,
        "synced_match_count": len(synced_match_ids),
        "synced_match_ids": synced_match_ids,
        "attempted_issues": attempted_issues,
        "failures": failures,
        "snapshots_modified": False,
        "prediction_runs_modified": False,
        "feedback_logs_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync results only for completed matches with immutable opening snapshots."
    )
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    args = parser.parse_args()
    report = sync_due_snapshot_results(state_path=args.state)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report["failures"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
