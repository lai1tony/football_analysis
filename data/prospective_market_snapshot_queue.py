from __future__ import annotations

import argparse
import json
from datetime import datetime
from typing import Any, Mapping

import collection_repository as repository
import collection_service


CAPTURE_STAGES = (
    {"name": "opening", "minimum_seconds": 24 * 3600, "maximum_seconds": 14 * 24 * 3600},
    {"name": "t6", "minimum_seconds": 5.5 * 3600, "maximum_seconds": 6.5 * 3600},
    {"name": "t1", "minimum_seconds": 45 * 60, "maximum_seconds": 75 * 60},
    {"name": "t15", "minimum_seconds": 10 * 60, "maximum_seconds": 20 * 60},
)
MIN_BOOKMAKERS = 6
RETRY_COOLDOWN_SECONDS = 5 * 60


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


def capture_stage_for_lead_seconds(lead_seconds: float) -> str:
    for stage in CAPTURE_STAGES:
        if stage["minimum_seconds"] <= lead_seconds < stage["maximum_seconds"]:
            return str(stage["name"])
    return ""


def capture_stage(captured_at: Any, kickoff_at: Any) -> str:
    captured = _parse_datetime(captured_at)
    kickoff = _parse_datetime(kickoff_at)
    if captured is None or kickoff is None or captured >= kickoff:
        return ""
    return capture_stage_for_lead_seconds((kickoff - captured).total_seconds())


def _required_markets(stage: str) -> tuple[str, ...]:
    if stage == "opening":
        return ("wdl_opening", "handicap_opening", "wdl", "handicap")
    return ("wdl", "handicap")


def stage_snapshot_quality(
    snapshots: list[Mapping[str, Any]],
    stage: str,
) -> dict[str, Any]:
    stage_rows = [
        row
        for row in snapshots
        if capture_stage(_value(row, "captured_at"), _value(row, "kickoff_at")) == stage
    ]
    batches: dict[str, list[Mapping[str, Any]]] = {}
    for row in stage_rows:
        batches.setdefault(str(_value(row, "captured_at")), []).append(row)
    best: dict[str, Any] = {
        "complete": False,
        "captured_at": "",
        "market_bookmaker_counts": {},
        "handicap_has_ladbrokes": False,
    }
    required = _required_markets(stage)
    for captured_at, rows in sorted(batches.items()):
        executable = [row for row in rows if int(_value(row, "is_executable", 0)) == 1]
        counts = {
            market: len(
                {
                    str(_value(row, "bookmaker"))
                    for row in executable
                    if str(_value(row, "market_type")) == market
                    and str(_value(row, "bookmaker"))
                }
            )
            for market in required
        }
        handicap_market = "handicap_opening" if stage == "opening" else "handicap"
        handicap_books = {
            str(_value(row, "bookmaker"))
            for row in executable
            if str(_value(row, "market_type")) == handicap_market
        }
        complete = all(counts[market] >= MIN_BOOKMAKERS for market in required) and (
            "立博" in handicap_books
        )
        score = sum(counts.values())
        best_score = sum(best["market_bookmaker_counts"].values())
        if complete or score > best_score:
            best = {
                "complete": complete,
                "captured_at": captured_at,
                "market_bookmaker_counts": counts,
                "handicap_has_ladbrokes": "立博" in handicap_books,
            }
        if complete:
            break
    best["batch_count"] = len(batches)
    return best


def _kickoff_for_match(row: Mapping[str, Any], now: datetime) -> str:
    existing = str(_value(row, "kickoff_at", "") or "").strip()
    if existing:
        return existing
    return collection_service._normalized_kickoff_at(
        _value(row, "match_time"),
        issue=_value(row, "issue"),
        reference_time=now.strftime("%Y-%m-%d %H:%M:%S"),
    )


def run_snapshot_queue(
    issue: str | None = None,
    *,
    collect: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    repository.init_db()
    current_time = now or datetime.now()
    matches = repository.list_matches_by_issue(issue) if issue else repository.list_matches()
    due_rows: list[dict[str, Any]] = []
    collected_count = 0
    failures: list[dict[str, str]] = []
    for match in matches:
        match_id = str(_value(match, "match_id"))
        kickoff_text = _kickoff_for_match(match, current_time)
        kickoff = _parse_datetime(kickoff_text)
        if not match_id or kickoff is None or kickoff <= current_time:
            continue
        repository.update_match_kickoff_at(match_id, kickoff_text)
        lead_seconds = (kickoff - current_time).total_seconds()
        stage = capture_stage_for_lead_seconds(lead_seconds)
        if not stage:
            continue
        before = repository.list_odds_snapshots_for_match(match_id)
        before_quality = stage_snapshot_quality(before, stage)
        row = {
            "match_id": match_id,
            "issue": str(_value(match, "issue")),
            "match": f"{_value(match, 'home_team')} vs {_value(match, 'away_team')}",
            "kickoff_at": kickoff_text,
            "lead_minutes": round(lead_seconds / 60.0, 2),
            "stage": stage,
            "before": before_quality,
            "collected": False,
        }
        if before_quality["complete"]:
            row["status"] = "already_complete"
            due_rows.append(row)
            continue
        last_capture = _parse_datetime(before_quality["captured_at"])
        if (
            last_capture is not None
            and (current_time - last_capture).total_seconds() < RETRY_COOLDOWN_SECONDS
        ):
            row["status"] = "retry_cooldown"
            due_rows.append(row)
            continue
        if not collect:
            row["status"] = "due"
            due_rows.append(row)
            continue
        try:
            collection_service.collect_match(match_id, fast_mode=True)
            collected_count += 1
            row["collected"] = True
            after = repository.list_odds_snapshots_for_match(match_id)
            row["after"] = stage_snapshot_quality(after, stage)
            row["status"] = "complete" if row["after"]["complete"] else "incomplete"
        except Exception as exc:  # noqa: BLE001
            row["status"] = "failed"
            row["error"] = str(exc)
            failures.append({"match_id": match_id, "reason": str(exc)})
        due_rows.append(row)
    return {
        "generated_at": current_time.strftime("%Y-%m-%d %H:%M:%S"),
        "issue": str(issue or ""),
        "capture_contract": {
            "stages": list(CAPTURE_STAGES),
            "minimum_unique_bookmakers_per_market": MIN_BOOKMAKERS,
            "handicap_requires_ladbrokes": True,
            "opening_requires_initial_and_observed_market_rows": True,
        },
        "scanned_matches": len(matches),
        "due_matches": len(due_rows),
        "collected_matches": collected_count,
        "complete_matches": sum(
            row["status"] in {"complete", "already_complete"} for row in due_rows
        ),
        "failures": failures,
        "matches": due_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect immutable prospective opening and pre-kickoff market snapshots."
    )
    parser.add_argument("--issue", default="")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--now", default="", help="ISO local time override for audit/testing")
    args = parser.parse_args()
    now = _parse_datetime(args.now) if args.now else None
    if args.now and now is None:
        raise ValueError("--now must be an ISO datetime")
    result = run_snapshot_queue(
        args.issue or None,
        collect=not args.audit_only,
        now=now,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not result["failures"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
