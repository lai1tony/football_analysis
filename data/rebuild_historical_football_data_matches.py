"""Build a strict dated Football-Data league-history artifact."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import re
import time
import calendar
from datetime import datetime, time as datetime_time, timedelta
from pathlib import Path
from typing import Any, Mapping
import requests

from source_supplement_client import _TEAM_CN_EN_MAP
from strict_independent_65pct_strategy_search import load_rows, parse_time
from team_name_aliases import resolve_team_aliases


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "historical_football_data_matches_v1.json"
SEASONS = ("2425", "2526")
DIVISIONS = {
    "E0": "Europe/London",
    "E1": "Europe/London",
    "E2": "Europe/London",
    "D1": "Europe/Berlin",
    "D2": "Europe/Berlin",
    "I1": "Europe/Rome",
    "I2": "Europe/Rome",
    "SP1": "Europe/Madrid",
    "SP2": "Europe/Madrid",
    "F1": "Europe/Paris",
    "F2": "Europe/Paris",
    "N1": "Europe/Amsterdam",
    "P1": "Europe/Lisbon",
    "SC0": "Europe/London",
    "B1": "Europe/Brussels",
    "T1": "Europe/Istanbul",
    "G1": "Europe/Athens",
}
STANDARD_UTC_OFFSETS = {
    "Europe/London": 0,
    "Europe/Lisbon": 0,
    "Europe/Berlin": 1,
    "Europe/Rome": 1,
    "Europe/Madrid": 1,
    "Europe/Paris": 1,
    "Europe/Amsterdam": 1,
    "Europe/Brussels": 1,
    "Europe/Athens": 2,
    "Europe/Istanbul": 3,
}
TARGET_LEAGUE_DIVISIONS = {
    "英超": "E0",
    "英冠": "E1",
    "德甲": "D1",
    "德乙": "D2",
    "意甲": "I1",
    "西甲": "SP1",
    "法甲": "F1",
    "法乙": "F2",
    "荷甲": "N1",
    "葡超": "P1",
}
MANUAL_MAPPINGS = {
    "斯托克城": "Stoke",
    "达姆施塔特": "Darmstadt",
    "兰斯": "Reims",
    "圣埃蒂安": "St Etienne",
    "巴斯蒂亚": "Bastia",
    "纽伦堡": "Nurnberg",
    "波鸿": "Bochum",
    "帕德博恩": "Paderborn",
    "布伦特": "Brentford",
    "诺维奇": "Norwich",
    "德比郡": "Derby",
    "波尔图": "Porto",
    "法马利康": "Famalicao",
    "卡萨比亚": "Casa Pia",
    "前进之鹰": "Go Ahead Eagles",
    "阿尔克马尔": "AZ Alkmaar",
    "埃因霍温": "PSV Eindhoven",
    "费耶诺德": "Feyenoord",
    "乌德勒支": "Utrecht",
    "阿贾克斯": "Ajax",
    "本菲卡": "Benfica",
    "葡萄牙体育": "Sp Lisbon",
    "里斯本": "Sp Lisbon",
    "布拉加": "Sp Braga",
    "凯尔特人": "Celtic",
    "流浪者": "Rangers",
    "加拉塔萨雷": "Galatasaray",
    "费内巴切": "Fenerbahce",
    "奥林匹亚科斯": "Olympiakos",
    "奥林匹亚": "Olympiakos",
    "布鲁日": "Club Brugge",
    "安德莱赫特": "Anderlecht",
    "塞萨洛尼基": "PAOK",
    "塞萨洛": "PAOK",
    "帕纳辛纳科斯": "Panathinaikos",
    "帕纳辛纳": "Panathinaikos",
}
NUMERIC_FIELDS = (
    "FTHG",
    "FTAG",
    "HTHG",
    "HTAG",
    "HS",
    "AS",
    "HST",
    "AST",
    "HF",
    "AF",
    "HC",
    "AC",
    "HY",
    "AY",
    "HR",
    "AR",
)


def normalized_title(value: Any) -> str:
    text = str(value or "").casefold()
    replacements = (
        ("football club", ""),
        ("united", "utd"),
        ("nottingham", "nottm"),
        ("manchester", "man"),
        ("athletic club", "ath bilbao"),
        ("borussia monchengladbach", "mgladbach"),
        ("real betis", "betis"),
        ("real sociedad", "sociedad"),
        ("bayer 04", ""),
        ("borussia dortmund", "dortmund"),
        ("eintracht frankfurt", "ein frankfurt"),
        ("atletico de madrid", "ath madrid"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    return re.sub(r"[^a-z0-9]", "", text)


def last_sunday(year: int, month: int) -> int:
    return max(
        day
        for day in range(1, calendar.monthrange(year, month)[1] + 1)
        if datetime(year, month, day).weekday() == 6
    )


def utc_offset_hours(local: datetime, division: str) -> int:
    zone = DIVISIONS[division]
    base = STANDARD_UTC_OFFSETS[zone]
    if zone == "Europe/Istanbul":
        return base
    start = datetime(local.year, 3, last_sunday(local.year, 3))
    end = datetime(local.year, 10, last_sunday(local.year, 10))
    return base + int(start.date() <= local.date() < end.date())


def china_text_from_local(local: datetime, division: str) -> str:
    utc = local - timedelta(hours=utc_offset_hours(local, division))
    return (utc + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S")


def utc_text_from_local(local: datetime, division: str) -> str:
    return (local - timedelta(hours=utc_offset_hours(local, division))).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def parse_source_times(raw: Mapping[str, Any], division: str) -> tuple[str, str, str]:
    match_date = datetime.strptime(str(raw.get("Date") or ""), "%d/%m/%Y").date()
    time_text = str(raw.get("Time") or "").strip()
    precise = bool(re.fullmatch(r"\d{1,2}:\d{2}", time_text))
    if precise:
        hour, minute = (int(value) for value in time_text.split(":"))
        local = datetime.combine(match_date, datetime_time(hour, minute))
        available_local = local + timedelta(hours=3)
    else:
        local = datetime.combine(match_date, datetime_time(23, 59))
        available_local = datetime.combine(match_date + timedelta(days=1), datetime_time())
    return (
        utc_text_from_local(local, division),
        china_text_from_local(available_local, division),
        "minute" if precise else "day",
    )


def integer(raw: Mapping[str, Any], field: str) -> int | None:
    text = str(raw.get(field) or "").strip()
    try:
        return int(float(text)) if text else None
    except ValueError:
        return None


def fetch_csv(season: str, division: str) -> tuple[str, list[dict[str, str]]]:
    url = f"https://www.football-data.co.uk/mmz4281/{season}/{division}.csv"
    session = requests.Session()
    session.trust_env = False
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            text = response.content.decode("utf-8-sig", errors="replace")
            rows = [dict(row) for row in csv.DictReader(io.StringIO(text))]
            if not rows:
                raise RuntimeError("empty CSV")
            return url, rows
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Football-Data fetch failed {url}: {last_error}")


def parse_match(
    raw: Mapping[str, Any], *, season: str, division: str, source_url: str
) -> dict[str, Any] | None:
    home = str(raw.get("HomeTeam") or "").strip()
    away = str(raw.get("AwayTeam") or "").strip()
    home_goals = integer(raw, "FTHG")
    away_goals = integer(raw, "FTAG")
    if not home or not away or home_goals is None or away_goals is None:
        return None
    try:
        match_time_utc, available_from, precision = parse_source_times(raw, division)
    except ValueError:
        return None
    row = {
        "source_match_id": hashlib.sha256(
            f"{season}|{division}|{raw.get('Date')}|{raw.get('Time')}|{home}|{away}".encode()
        ).hexdigest()[:20],
        "season": season,
        "division": division,
        "match_time_utc": match_time_utc,
        "available_from": available_from,
        "source_time_zone": DIVISIONS[division],
        "decision_time_zone": "Asia/Shanghai",
        "time_precision": precision,
        "home_team": home,
        "away_team": away,
        "source_url": source_url,
    }
    row.update({field.lower(): integer(raw, field) for field in NUMERIC_FIELDS})
    return row


def infer_schedule_mappings(
    target_rows: list[Mapping[str, Any]],
    current_matches: list[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    schedule: dict[tuple[str, str], list[tuple[str, str]]] = collections.defaultdict(list)
    for row in current_matches:
        division = str(row["division"])
        utc = datetime.strptime(str(row["match_time_utc"]), "%Y-%m-%d %H:%M:%S")
        approximate_local = utc + timedelta(hours=STANDARD_UTC_OFFSETS[DIVISIONS[division]])
        local = utc + timedelta(hours=utc_offset_hours(approximate_local, division))
        local_date = local.strftime("%Y-%m-%d")
        schedule[(str(row["division"]), local_date)].append(
            (str(row["home_team"]), str(row["away_team"]))
        )

    candidates: dict[str, set[str]] = {}
    for row in target_rows:
        division = TARGET_LEAGUE_DIVISIONS.get(str(row["league"]))
        kickoff = parse_time(row.get("kickoff") or row.get("match_time"))
        if not division or kickoff is None:
            continue
        utc = kickoff - timedelta(hours=8)
        approximate_local = utc + timedelta(hours=STANDARD_UTC_OFFSETS[DIVISIONS[division]])
        local_date = (
            utc + timedelta(hours=utc_offset_hours(approximate_local, division))
        ).strftime("%Y-%m-%d")
        games = schedule.get((division, local_date), [])
        for field, index in (("home_team", 0), ("away_team", 1)):
            options = {game[index] for game in games}
            if not options:
                continue
            name = str(row[field])
            candidates[name] = options if name not in candidates else candidates[name] & options
    unique = {name: next(iter(values)) for name, values in candidates.items() if len(values) == 1}
    unresolved = {name: sorted(values) for name, values in candidates.items() if len(values) != 1}
    return unique, unresolved


def build_mappings(
    target_rows: list[Mapping[str, Any]], matches: list[Mapping[str, Any]]
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    current = [row for row in matches if row["season"] == "2526"]
    mappings, unresolved = infer_schedule_mappings(target_rows, current)
    sources = {name: "schedule_identity_intersection" for name in mappings}
    all_teams = {str(row[field]) for row in matches for field in ("home_team", "away_team")}
    for name, title in MANUAL_MAPPINGS.items():
        if title in all_teams:
            mappings[name] = title
            sources[name] = "manual_identity_review"

    index: dict[str, set[str]] = collections.defaultdict(set)
    for title in all_teams:
        index[normalized_title(title)].add(title)
    target_names = {str(row[field]) for row in target_rows for field in ("home_team", "away_team")}
    for name in target_names - mappings.keys():
        aliases = list(resolve_team_aliases(name))
        if name in _TEAM_CN_EN_MAP:
            aliases.append(_TEAM_CN_EN_MAP[name])
        hits = {
            title
            for alias in aliases
            for title in index.get(normalized_title(alias), set())
        }
        if len(hits) == 1:
            mappings[name] = next(iter(hits))
            sources[name] = "exact_normalized_alias"
    return mappings, sources, unresolved


def build_artifact() -> dict[str, Any]:
    target_rows = load_rows()
    matches: list[dict[str, Any]] = []
    source_files: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for season in SEASONS:
        for division in DIVISIONS:
            try:
                url, raw_rows = fetch_csv(season, division)
                parsed = [
                    row
                    for raw in raw_rows
                    if (row := parse_match(raw, season=season, division=division, source_url=url))
                ]
                matches.extend(parsed)
                source_files.append(
                    {
                        "season": season,
                        "division": division,
                        "source_url": url,
                        "completed_matches": len(parsed),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                errors.append({"season": season, "division": division, "error": str(exc)})
            print(
                f"source files {len(source_files) + len(errors)}/{len(SEASONS) * len(DIVISIONS)} "
                f"matches={len(matches)} errors={len(errors)}",
                flush=True,
            )
    matches.sort(key=lambda row: (row["available_from"], row["source_match_id"]))
    mappings, mapping_sources, unresolved = build_mappings(target_rows, matches)
    pair_covered = sum(
        str(row["home_team"]) in mappings and str(row["away_team"]) in mappings
        for row in target_rows
    )
    target_names = {str(row[field]) for row in target_rows for field in ("home_team", "away_team")}
    artifact = {
        "artifact_version": "historical_football_data_matches_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "decision_safety": {
            "availability_rule": "minute-precision rows become available three hours after local kickoff; date-only rows become available the next local day",
            "mapping_inputs": ["target kickoff", "target league", "home/away identity", "team aliases"],
            "target_settlement_fields_used": [],
            "issue_rule": "consumers must freeze all features at the earliest decision cutoff in each issue",
        },
        "seasons": list(SEASONS),
        "divisions": DIVISIONS,
        "source_files": source_files,
        "source_errors": errors,
        "source_audit": {
            "completed_matches": len(matches),
            "minute_precision_matches": sum(row["time_precision"] == "minute" for row in matches),
            "earliest_match_time_utc": matches[0]["match_time_utc"] if matches else "",
            "latest_match_time_utc": matches[-1]["match_time_utc"] if matches else "",
        },
        "target_audit": {
            "target_matches": len(target_rows),
            "target_issues": len({row["issue"] for row in target_rows}),
            "unique_target_teams": len(target_names),
            "mapped_target_teams": len(mappings),
            "pair_covered_matches": pair_covered,
            "pair_coverage": round(pair_covered / len(target_rows), 6),
            "mapping_source_counts": dict(collections.Counter(mapping_sources.values())),
            "unresolved_schedule_candidates": unresolved,
            "unmapped_target_teams": sorted(target_names - mappings.keys()),
        },
        "team_mappings": mappings,
        "team_mapping_sources": mapping_sources,
        "matches": matches,
    }
    serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
    artifact["sha256_without_sha_field"] = hashlib.sha256(serialized.encode()).hexdigest()
    OUTPUT_PATH.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> int:
    argparse.ArgumentParser().parse_args()
    artifact = build_artifact()
    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "source_audit": artifact["source_audit"],
        "target_audit": {
            key: value
            for key, value in artifact["target_audit"].items()
            if key not in {"unresolved_schedule_candidates", "unmapped_target_teams"}
        },
        "source_errors": len(artifact["source_errors"]),
        "sha256": artifact["sha256_without_sha_field"],
    }, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
