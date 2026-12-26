"""Build prior-issue ESPN player match-stat histories for strict replay research."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from rebuild_historical_espn_lineups import (
    OUTPUT_PATH as LINEUP_PATH,
    SUMMARY_URL,
    request_json,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "historical_espn_player_stats_v1.json"
STAT_NAMES = (
    "appearances",
    "foulsCommitted",
    "foulsSuffered",
    "goalAssists",
    "goalsConceded",
    "offsides",
    "ownGoals",
    "redCards",
    "saves",
    "shotsFaced",
    "shotsOnTarget",
    "subIns",
    "totalGoals",
    "totalShots",
    "yellowCards",
)


def finite(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def parse_player_stats(payload: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]] | None:
    output: dict[str, list[dict[str, Any]]] = {}
    for roster in payload.get("rosters") or []:
        side = str(roster.get("homeAway") or "")
        if side not in {"home", "away"}:
            continue
        players: list[dict[str, Any]] = []
        for item in roster.get("roster") or []:
            athlete = item.get("athlete") or {}
            athlete_id = str(athlete.get("id") or "")
            if not athlete_id:
                continue
            raw_stats = {
                str(stat.get("name") or ""): finite(stat.get("value"))
                for stat in item.get("stats") or []
                if stat.get("name") in STAT_NAMES
            }
            players.append(
                {
                    "athlete_id": athlete_id,
                    "starter": item.get("starter") is True,
                    "position": str(
                        (item.get("position") or {}).get("abbreviation")
                        or (item.get("position") or {}).get("displayName")
                        or ""
                    ),
                    "stats": {name: raw_stats.get(name, 0.0) for name in STAT_NAMES},
                }
            )
        output[side] = players
    return output if set(output) == {"home", "away"} else None


def enrich_entries(
    entries: list[dict[str, Any]], existing_entries: Iterable[Mapping[str, Any]] = ()
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    existing = {
        str(entry.get("match_id")): entry.get("player_stats")
        for entry in existing_entries
        if entry.get("player_stats") is not None
    }
    pending = [
        entry
        for entry in entries
        if entry.get("event_id") and str(entry["match_id"]) not in existing
    ]
    fetched: dict[str, dict[str, list[dict[str, Any]]] | None] = {}
    errors: list[dict[str, str]] = []

    def get(entry: Mapping[str, Any]) -> tuple[str, dict[str, list[dict[str, Any]]] | None]:
        event_id = str(entry["event_id"])
        return event_id, parse_player_stats(
            request_json(SUMMARY_URL.format(event_id=event_id))
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            str(entry["event_id"]): executor.submit(get, entry) for entry in pending
        }
        for index, event_id in enumerate(sorted(futures), start=1):
            try:
                key, stats = futures[event_id].result()
                fetched[key] = stats
            except Exception as exc:  # noqa: BLE001
                errors.append({"event_id": event_id, "error": str(exc)})
                fetched[event_id] = None
            if index % 25 == 0 or index == len(futures):
                print(
                    f"ESPN player stats {index}/{len(futures)} errors={len(errors)}",
                    flush=True,
                )
    for entry in entries:
        entry["player_stats"] = existing.get(str(entry["match_id"])) or fetched.get(
            str(entry.get("event_id"))
        )
    return entries, errors


def build_artifact(retry_missing: bool = False) -> dict[str, Any]:
    lineup_artifact = json.loads(LINEUP_PATH.read_text(encoding="utf-8"))
    entries = [
        {
            "match_id": str(entry["match_id"]),
            "issue": str(entry["issue"]),
            "league": str(entry["league"]),
            "kickoff": str(entry["kickoff"]),
            "event_id": entry.get("event_id"),
            "event_kickoff_utc": entry.get("event_kickoff_utc"),
        }
        for entry in lineup_artifact.get("entries") or []
    ]
    existing_entries: Iterable[Mapping[str, Any]] = ()
    if retry_missing and OUTPUT_PATH.exists():
        existing_entries = json.loads(OUTPUT_PATH.read_text(encoding="utf-8")).get(
            "entries"
        ) or []
    entries, errors = enrich_entries(entries, existing_entries)
    available = sum(entry.get("player_stats") is not None for entry in entries)
    artifact = {
        "artifact_version": "historical_espn_player_stats_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "decision_safety": {
            "availability_rule": (
                "Each event's player match statistics become training history only after the "
                "complete target issue has been predicted; current-issue statistics are never "
                "read while producing current-issue decisions."
            ),
            "retained_fields": [
                "athlete_id",
                "starter",
                "position",
                *STAT_NAMES,
            ],
            "discarded_sections": [
                "header",
                "winner",
                "score",
                "odds",
                "pickcenter",
                "commentary",
                "keyEvents",
                "news",
                "videos",
            ],
            "target_settlement_fields_used_for_mapping": [],
        },
        "source_url": SUMMARY_URL,
        "source_errors": errors,
        "lineup_artifact_sha256": hashlib.sha256(LINEUP_PATH.read_bytes()).hexdigest(),
        "target_audit": {
            "target_matches": len(entries),
            "unique_target_match_ids": len({entry["match_id"] for entry in entries}),
            "mapped_events": sum(entry.get("event_id") is not None for entry in entries),
            "player_stat_matches": available,
            "player_stat_coverage": round(available / len(entries), 6),
        },
        "entries": entries,
    }
    serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
    artifact["sha256_without_sha_field"] = hashlib.sha256(serialized.encode()).hexdigest()
    OUTPUT_PATH.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-missing", action="store_true")
    args = parser.parse_args()
    artifact = build_artifact(retry_missing=args.retry_missing)
    print(json.dumps(artifact["target_audit"], ensure_ascii=False, indent=2))
    return 0 if not artifact["source_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
