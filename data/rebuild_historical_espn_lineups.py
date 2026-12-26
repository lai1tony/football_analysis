"""Build a strict pre-kickoff ESPN event and confirmed-starting-lineup artifact."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests

from source_supplement_client import _TEAM_CN_EN_MAP
from strict_independent_65pct_strategy_search import load_rows, parse_time
from team_name_aliases import resolve_team_aliases


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "historical_espn_lineups_v1.json"
SCHEDULE_PATH = ROOT / "historical_espn_schedule_v1.json"
FOOTBALL_DATA_PATH = ROOT / "historical_football_data_matches_v1.json"
ELO_PATH = ROOT / "historical_elo_ratings_v1.json"
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard?dates={date}&limit=1000"
SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/all/summary?event={event_id}"
NATIONAL_LEAGUES = {"世界杯", "世外欧洲", "世外亚洲", "非洲杯", "友谊赛"}


NATIONAL_ALIASES = {
    "丹麦": ["Denmark"], "乌兹别克斯坦": ["Uzbekistan"], "乌干达": ["Uganda"],
    "乌拉圭": ["Uruguay"], "伊拉克": ["Iraq"], "亚美尼亚": ["Armenia"],
    "保加利亚": ["Bulgaria"], "佛得角": ["Cape Verde"], "克罗地亚": ["Croatia"],
    "冰岛": ["Iceland"], "刚果(金)": ["Congo DR", "DR Congo"], "加拿大": ["Canada"],
    "加纳": ["Ghana"], "加蓬": ["Gabon"], "匈牙利": ["Hungary"], "北爱尔兰": ["Northern Ireland"],
    "北马其顿": ["North Macedonia"], "卢森堡": ["Luxembourg"], "南非": ["South Africa"],
    "博茨瓦纳": ["Botswana"], "卡塔尔": ["Qatar"], "厄瓜多": ["Ecuador"], "厄瓜多尔": ["Ecuador"],
    "哥伦比亚": ["Colombia"], "哥斯达黎加": ["Costa Rica"], "喀麦隆": ["Cameroon"],
    "哈萨克斯坦": ["Kazakhstan"], "土耳其": ["Turkey"], "坦桑尼亚": ["Tanzania"],
    "埃及": ["Egypt"], "塞内加尔": ["Senegal"], "塞尔维亚": ["Serbia"], "墨西哥": ["Mexico"],
    "奥地利": ["Austria"], "威尔士": ["Wales"], "安哥拉": ["Angola"], "尼日利亚": ["Nigeria"],
    "巴拿马": ["Panama"], "巴拉圭": ["Paraguay"], "巴西": ["Brazil"], "布基纳法索": ["Burkina Faso"],
    "希腊": ["Greece"], "德国": ["Germany"], "意大利": ["Italy"], "拉脱维亚": ["Latvia"],
    "挪威": ["Norway"], "捷克": ["Czechia", "Czech Republic"], "摩尔多瓦": ["Moldova"],
    "摩洛哥": ["Morocco"], "斯洛伐克": ["Slovakia"], "斯洛文尼亚": ["Slovenia"], "新西兰": ["New Zealand"],
    "日本": ["Japan"], "智利": ["Chile"], "格鲁吉亚": ["Georgia"], "比利时": ["Belgium"],
    "法国": ["France"], "法罗群岛": ["Faroe Islands"], "波兰": ["Poland"], "波黑": ["Bosnia-Herzegovina", "Bosnia and Herzegovina"],
    "津巴布韦": ["Zimbabwe"], "海地": ["Haiti"], "澳大利": ["Australia"], "澳大利亚": ["Australia"],
    "爱尔兰": ["Republic of Ireland", "Ireland"], "瑞典": ["Sweden"], "瑞士": ["Switzerland"],
    "科摩罗": ["Comoros"], "科特迪": ["Ivory Coast"], "科特迪瓦": ["Ivory Coast"], "科索沃": ["Kosovo"],
    "突尼斯": ["Tunisia"], "约旦": ["Jordan"], "罗马尼亚": ["Romania"], "美国": ["United States", "USA"],
    "芬兰": ["Finland"], "苏丹": ["Sudan"], "苏格兰": ["Scotland"], "英格兰": ["England"],
    "荷兰": ["Netherlands"], "莫桑比克": ["Mozambique"], "葡萄牙": ["Portugal"], "西班牙": ["Spain"],
    "贝宁": ["Benin"], "赞比亚": ["Zambia"], "赤道几内亚": ["Equatorial Guinea"], "阿塞拜疆": ["Azerbaijan"],
    "阿尔及利亚": ["Algeria"], "阿尔巴尼亚": ["Albania"], "阿根廷": ["Argentina"], "阿联酋": ["United Arab Emirates", "UAE"],
    "韩国": ["South Korea", "Korea Republic"], "沙特": ["Saudi Arabia"], "沙特阿拉伯": ["Saudi Arabia"],
    "黑山": ["Montenegro"], "马里": ["Mali"],
}


def team_key(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().casefold()
    replacements = (
        ("paris saint germain", "paris sg"), ("paris saint-germain", "paris sg"),
        ("internazionale", "inter"), ("inter milan", "inter"), ("inter milano", "inter"),
        ("manchester", "man"), ("nottingham forest", "forest"), ("athletic club", "bilbao"),
        ("athletic bilbao", "bilbao"), ("atletico de madrid", "atletico"), ("atletico madrid", "atletico"),
        ("bayern munich", "bayern"), ("fc bayern", "bayern"), ("werder bremen", "bremen"),
        ("eintracht frankfurt", "frankfurt"), ("borussia monchengladbach", "gladbach"),
        ("borussia m gladbach", "gladbach"), ("borussia dortmund", "dortmund"),
        ("rasenballsport leipzig", "rb leipzig"), ("bayer 04 leverkusen", "leverkusen"),
        ("wolverhampton wanderers", "wolves"), ("sporting cp", "sporting"), ("sporting lisbon", "sporting"),
        ("psv eindhoven", "psv"), ("fc copenhagen", "copenhagen"), ("kobenhavn", "copenhagen"),
        ("slavia prague", "slavia praha"), ("club brugge", "brugge"), ("sao paulo", "saopaulo"),
        ("red bull salzburg", "salzburg"), ("newcastle united", "newcastle"),
        ("republic of ireland", "ireland"), ("korea republic", "south korea"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    text = re.sub(r"\b(fc|afc|cf|sc|fk|bk|ifk|sk|ac)\b", "", text)
    return re.sub(r"[^a-z0-9]", "", text)


def request_json(url: str) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            session = requests.Session()
            session.headers.update({"User-Agent": "football-analysis-strict-espn-audit/1.0"})
            response = session.get(url, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(attempt + 1)
    raise RuntimeError(f"failed to fetch {url}: {last_error}")


def target_utc_date(value: str) -> str:
    local = parse_time(value)
    if local is None:
        raise ValueError(f"invalid kickoff: {value}")
    utc = local - timedelta(hours=8)
    return utc.date().isoformat()


def parse_events(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for event in payload.get("events") or []:
        competitors = (event.get("competitions") or [{}])[0].get("competitors") or []
        sides: dict[str, Mapping[str, Any]] = {}
        for competitor in competitors:
            side = str(competitor.get("homeAway") or "")
            if side in {"home", "away"}:
                sides[side] = competitor
        if set(sides) != {"home", "away"}:
            continue
        teams = {
            side: {
                "id": str((sides[side].get("team") or {}).get("id") or ""),
                "name": str((sides[side].get("team") or {}).get("displayName") or (sides[side].get("team") or {}).get("name") or ""),
                "abbreviation": str((sides[side].get("team") or {}).get("abbreviation") or ""),
            }
            for side in ("home", "away")
        }
        if not event.get("id") or not event.get("date"):
            continue
        output.append(
            {
                "event_id": str(event["id"]),
                "kickoff_utc": str(event["date"]),
                "home": teams["home"],
                "away": teams["away"],
            }
        )
    return output


def aliases_for_target(name: str, mappings: Mapping[str, Any]) -> set[str]:
    values: list[str] = [name, *resolve_team_aliases(name)]
    values.extend([_TEAM_CN_EN_MAP.get(name), mappings.get(name)])
    values.extend(NATIONAL_ALIASES.get(name, []))
    return {team_key(value) for value in values if value}


def load_alias_mappings() -> dict[str, Any]:
    mappings: dict[str, Any] = {}
    if FOOTBALL_DATA_PATH.exists():
        mappings.update(json.loads(FOOTBALL_DATA_PATH.read_text(encoding="utf-8")).get("team_mappings") or {})
    if ELO_PATH.exists():
        mappings.update(json.loads(ELO_PATH.read_text(encoding="utf-8")).get("club_team_mappings") or {})
    return mappings


def candidate_events(
    row: Mapping[str, Any], events_by_date: Mapping[str, list[Mapping[str, Any]]], aliases: Mapping[str, set[str]]
) -> list[Mapping[str, Any]]:
    utc_date = target_utc_date(str(row["kickoff"]))
    kickoff = parse_time(str(row["kickoff"])) - timedelta(hours=8)
    target_epoch = kickoff.replace(tzinfo=timezone.utc).timestamp()
    home_keys, away_keys = aliases[str(row["home_team"])], aliases[str(row["away_team"])]
    timed = [
        event for event in events_by_date.get(utc_date, [])
        if abs(datetime.fromisoformat(str(event["kickoff_utc"]).replace("Z", "+00:00")).timestamp() - target_epoch) <= 600
    ]
    exact = [
        event for event in timed
        if team_key(event["home"]["name"]) in home_keys and team_key(event["away"]["name"]) in away_keys
    ]
    return exact or timed


def infer_team_mappings(
    target_rows: list[Mapping[str, Any]], events_by_date: Mapping[str, list[Mapping[str, Any]]], aliases: dict[str, set[str]]
) -> tuple[dict[str, str], dict[str, str]]:
    resolved: dict[str, str] = {}
    sources: dict[str, str] = {}
    for name, keys in aliases.items():
        direct = {event_team for events in events_by_date.values() for event in events for side in ("home", "away")
                  for event_team in [team_key(event[side]["name"])] if event_team in keys}
        if len(direct) == 1:
            resolved[name] = next(iter(direct))
            sources[name] = "reviewed_alias"
    for _ in range(3):
        changed = False
        possibilities: dict[str, set[str]] = {}
        evidence: collections.Counter[str] = collections.Counter()
        for row in target_rows:
            home, away = str(row["home_team"]), str(row["away_team"])
            events = candidate_events(row, events_by_date, aliases)
            if not events:
                continue
            for side, name, other in (("home", home, away), ("away", away, home)):
                values = {team_key(event[side]["name"]) for event in events}
                if other in resolved:
                    values = {
                        team_key(event[side]["name"])
                        for event in events
                        if team_key(event["away" if side == "home" else "home"]["name"]) == resolved[other]
                    }
                if values:
                    possibilities[name] = values if name not in possibilities else possibilities[name] & values
                    evidence[name] += 1
        for name, values in possibilities.items():
            if len(values) == 1 and evidence[name] >= 2 and name not in resolved:
                resolved[name] = next(iter(values))
                sources[name] = "schedule_intersection"
                changed = True
        for row in target_rows:
            home, away = str(row["home_team"]), str(row["away_team"])
            if home not in resolved and away not in resolved:
                continue
            events = candidate_events(row, events_by_date, aliases)
            if home in resolved:
                events = [event for event in events if team_key(event["home"]["name"]) == resolved[home]]
                if len(events) == 1 and away not in resolved:
                    resolved[away] = team_key(events[0]["away"]["name"])
                    sources[away] = "paired_schedule_identity"
                    changed = True
            if away in resolved:
                events = [event for event in events if team_key(event["away"]["name"]) == resolved[away]]
                if len(events) == 1 and home not in resolved:
                    resolved[home] = team_key(events[0]["home"]["name"])
                    sources[home] = "paired_schedule_identity"
                    changed = True
        if not changed:
            break
    return resolved, sources


def map_target_rows(target_rows: list[Mapping[str, Any]], events: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mappings = load_alias_mappings()
    names = {str(row[field]) for row in target_rows for field in ("home_team", "away_team")}
    aliases = {name: aliases_for_target(name, mappings) for name in names}
    events_by_date: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for event in events:
        events_by_date[str(event["kickoff_utc"])[:10]].append(event)
    resolved, mapping_sources = infer_team_mappings(target_rows, events_by_date, aliases)
    entries: list[dict[str, Any]] = []
    for row in target_rows:
        candidates = candidate_events(row, events_by_date, aliases)
        home_key, away_key = resolved.get(str(row["home_team"])), resolved.get(str(row["away_team"]))
        if home_key and away_key:
            candidates = [
                event for event in candidates
                if team_key(event["home"]["name"]) == home_key and team_key(event["away"]["name"]) == away_key
            ]
        event = candidates[0] if len(candidates) == 1 else None
        entries.append(
            {
                "match_id": str(row["match_id"]),
                "issue": str(row["issue"]),
                "league": str(row["league"]),
                "kickoff": str(row["kickoff"]),
                "event_id": str(event["event_id"]) if event else None,
                "event_kickoff_utc": str(event["kickoff_utc"]) if event else None,
                "home": event["home"] if event else None,
                "away": event["away"] if event else None,
            }
        )
    event_counts = collections.Counter(str(entry["event_id"]) for entry in entries if entry["event_id"])
    duplicate_ids = sorted(event_id for event_id, count in event_counts.items() if count > 1)
    if duplicate_ids:
        for entry in entries:
            if str(entry["event_id"]) in duplicate_ids:
                entry["event_id"] = None
                entry["event_kickoff_utc"] = None
                entry["home"] = None
                entry["away"] = None
    audit = {
        "target_matches": len(entries),
        "unique_target_match_ids": len({entry["match_id"] for entry in entries}),
        "events": len(events),
        "mapped_matches": sum(entry["event_id"] is not None for entry in entries),
        "pair_coverage": round(sum(entry["event_id"] is not None for entry in entries) / len(entries), 6),
        "duplicate_event_ids": duplicate_ids,
        "resolved_team_count": len(resolved),
        "resolved_team_sources": dict(collections.Counter(mapping_sources.values())),
        "unresolved_target_teams": sorted(names - resolved.keys()),
    }
    return entries, {"audit": audit, "team_mappings": resolved, "team_mapping_sources": mapping_sources}


def parse_lineup(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    rosters = payload.get("rosters") or []
    output: dict[str, Any] = {}
    for roster in rosters:
        side = str(roster.get("homeAway") or "")
        if side not in {"home", "away"}:
            continue
        starters: list[dict[str, str]] = []
        for item in roster.get("roster") or []:
            if item.get("starter") is not True:
                continue
            athlete = item.get("athlete") or {}
            position = item.get("position") or {}
            athlete_id = str(athlete.get("id") or "")
            if not athlete_id:
                continue
            starters.append(
                {
                    "athlete_id": athlete_id,
                    "name": str(athlete.get("displayName") or athlete.get("fullName") or ""),
                    "position": str(position.get("abbreviation") or position.get("displayName") or ""),
                    "formation_place": str(item.get("formationPlace") or ""),
                }
            )
        if len(starters) != 11:
            return None
        output[side] = {"formation": str(roster.get("formation") or ""), "starters": starters}
    return output if set(output) == {"home", "away"} else None


def fetch_schedule(target_rows: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    dates = sorted({target_utc_date(str(row["kickoff"])) for row in target_rows})
    errors: list[dict[str, str]] = []

    def get(date: str) -> tuple[str, list[dict[str, Any]]]:
        return date, parse_events(request_json(SCOREBOARD_URL.format(date=date.replace("-", ""))))

    payloads: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {date: executor.submit(get, date) for date in dates}
        for index, date in enumerate(dates, start=1):
            try:
                key, events = futures[date].result()
                payloads[key] = events
            except Exception as exc:  # noqa: BLE001
                errors.append({"date": date, "error": str(exc)})
                payloads[date] = []
            print(f"ESPN schedule {index}/{len(dates)} errors={len(errors)}", flush=True)
    events = [event for date in dates for event in payloads.get(date, [])]
    return events, errors


def enrich_lineups(
    entries: list[dict[str, Any]], existing_entries: Iterable[Mapping[str, Any]] = ()
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    existing = {
        str(entry.get("match_id")): entry.get("lineup")
        for entry in existing_entries
        if entry.get("lineup") is not None
    }
    mapped = [entry for entry in entries if entry.get("event_id") and str(entry["match_id"]) not in existing]
    errors: list[dict[str, str]] = []

    def get(entry: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
        return str(entry["event_id"]), parse_lineup(request_json(SUMMARY_URL.format(event_id=entry["event_id"])))

    lineups: dict[str, dict[str, Any] | None] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {str(entry["event_id"]): executor.submit(get, entry) for entry in mapped}
        for index, event_id in enumerate(sorted(futures), start=1):
            try:
                key, lineup = futures[event_id].result()
                lineups[key] = lineup
            except Exception as exc:  # noqa: BLE001
                errors.append({"event_id": event_id, "error": str(exc)})
                lineups[event_id] = None
            if index % 25 == 0 or index == len(futures):
                print(f"ESPN lineups {index}/{len(futures)} errors={len(errors)}", flush=True)
    for entry in entries:
        lineup = existing.get(str(entry["match_id"])) or lineups.get(str(entry.get("event_id")))
        entry["lineup"] = lineup
    return entries, errors


def build_artifact(
    schedule_only: bool = False, reuse_schedule: bool = False, retry_missing: bool = False
) -> dict[str, Any]:
    target_rows = load_rows()
    if reuse_schedule and SCHEDULE_PATH.exists():
        schedule_artifact = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
        events = schedule_artifact.get("events") or []
        schedule_errors = schedule_artifact.get("source_errors") or []
    else:
        events, schedule_errors = fetch_schedule(target_rows)
        schedule_artifact = {
            "artifact_version": "historical_espn_schedule_v1",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_url": SCOREBOARD_URL,
            "source_errors": schedule_errors,
            "events": events,
        }
        schedule_artifact["sha256_without_sha_field"] = hashlib.sha256(
            json.dumps(schedule_artifact, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        SCHEDULE_PATH.write_text(json.dumps(schedule_artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    entries, mapping_audit = map_target_rows(target_rows, events)
    lineup_errors: list[dict[str, str]] = []
    if not schedule_only:
        existing_entries: Iterable[Mapping[str, Any]] = ()
        if retry_missing and OUTPUT_PATH.exists():
            existing_entries = json.loads(OUTPUT_PATH.read_text(encoding="utf-8")).get("entries") or []
        entries, lineup_errors = enrich_lineups(entries, existing_entries)
    else:
        for entry in entries:
            entry["lineup"] = None
    mapped = sum(entry.get("lineup") is not None for entry in entries)
    artifact = {
        "artifact_version": "historical_espn_lineups_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "decision_safety": {
            "availability_rule": "only confirmed starting-player identity, position, and formation fields are retained; the official starting XI is treated as known at the one-minute pre-kickoff cutoff",
            "mapping_inputs": ["target kickoff", "home/away identity", "reviewed aliases"],
            "target_settlement_fields_used": [],
            "post_match_fields_retained": [],
        },
        "source_urls": {"schedule": SCOREBOARD_URL, "summary": SUMMARY_URL},
        "source_errors": [*schedule_errors, *lineup_errors],
        "schedule_artifact_sha256": hashlib.sha256(SCHEDULE_PATH.read_bytes()).hexdigest() if SCHEDULE_PATH.exists() else "",
        "target_audit": {**mapping_audit["audit"], "lineup_matches": mapped, "lineup_pair_coverage": round(mapped / len(entries), 6)},
        "team_mappings": mapping_audit["team_mappings"],
        "team_mapping_sources": mapping_audit["team_mapping_sources"],
        "entries": entries,
    }
    serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
    artifact["sha256_without_sha_field"] = hashlib.sha256(serialized.encode()).hexdigest()
    OUTPUT_PATH.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule-only", action="store_true")
    parser.add_argument("--reuse-schedule", action="store_true")
    parser.add_argument("--retry-missing", action="store_true")
    args = parser.parse_args()
    artifact = build_artifact(
        schedule_only=args.schedule_only,
        reuse_schedule=args.reuse_schedule or args.retry_missing,
        retry_missing=args.retry_missing,
    )
    print(json.dumps(artifact["target_audit"], ensure_ascii=False, indent=2))
    return 0 if not artifact["source_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
