"""Build a dated Understat match-history artifact for strict pre-match research."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests
from bs4 import BeautifulSoup

from source_understat_client import UNDERSTAT_LEAGUES
from strict_independent_65pct_strategy_search import load_rows
from team_name_aliases import resolve_team_aliases


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "historical_understat_matches_v1.json"
SEASONS = ("2024", "2025")
MATCH_ID_RE = re.compile(r"(?:^|/)match/(\d+)")


def normalized_title(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def parse_number(node: Any) -> float | None:
    if node is None:
        return None
    text = node.get_text("", strip=True)
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def parse_team_calendar(
    html: str,
    *,
    team_title: str,
    league: str,
    season: str,
    source_url: str,
) -> list[dict[str, Any]]:
    """Parse completed league matches from a rendered Understat team page."""

    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict[str, Any]] = []
    for container in soup.select(".calendar-container .calendar-date-container"):
        date_node = container.select_one(".calendar-date")
        info = container.select_one(".calendar-game a.match-info[href]")
        opponent_node = container.select_one(".calendar-game .team-title a")
        if date_node is None or info is None or opponent_node is None:
            continue
        if str(info.get("data-isresult", "")).lower() != "true":
            continue
        side = str(date_node.get("data-side", "")).lower()
        if side not in {"h", "a"}:
            continue
        match = MATCH_ID_RE.search(str(info.get("href", "")))
        if match is None:
            continue
        try:
            match_date = datetime.strptime(date_node.get_text(" ", strip=True), "%b %d, %Y")
        except ValueError:
            continue

        goals = info.select(".teams-goals span")
        xg = info.select(".teams-xG span")
        if len(goals) < 2 or len(xg) < 2:
            continue
        home_goals = parse_number(goals[0])
        away_goals = parse_number(goals[1])
        home_xg = parse_number(xg[0])
        away_xg = parse_number(xg[1])
        if None in {home_goals, away_goals, home_xg, away_xg}:
            continue

        opponent = opponent_node.get_text(" ", strip=True)
        home_team, away_team = (
            (team_title, opponent) if side == "h" else (opponent, team_title)
        )
        rows.append(
            {
                "understat_match_id": match.group(1),
                "match_date": match_date.strftime("%Y-%m-%d"),
                "available_from": (match_date + timedelta(days=1)).strftime("%Y-%m-%d 00:00:00"),
                "date_precision": "day",
                "league": league,
                "season": season,
                "home_team": home_team,
                "away_team": away_team,
                "home_goals": int(home_goals),
                "away_goals": int(away_goals),
                "home_xg": round(float(home_xg), 4),
                "away_xg": round(float(away_xg), 4),
                "source_url": source_url,
            }
        )
    return rows


def china_available_from(utc_text: str) -> str:
    kickoff_utc = datetime.strptime(utc_text, "%Y-%m-%d %H:%M:%S")
    return (kickoff_utc + timedelta(hours=11)).strftime("%Y-%m-%d %H:%M:%S")


def fetch_league_payload(league: str, season: str) -> tuple[str, dict[str, Any]]:
    url = f"https://understat.com/getLeagueData/{league}/{season}/"
    session = requests.Session()
    session.trust_env = False
    headers = {
        "User-Agent": "Mozilla/5.0",
        "X-Requested-With": "XMLHttpRequest",
        "Referer": f"https://understat.com/league/{league}/{season}",
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, headers=headers, timeout=45)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("dates"), list):
                raise RuntimeError("Understat league payload has no dates array")
            return url, payload
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Understat league fetch failed {url}: {last_error}")


def parse_league_matches(
    payload: Mapping[str, Any], *, league: str, season: str, source_url: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in payload.get("dates") or []:
        if not isinstance(raw, Mapping) or not raw.get("isResult"):
            continue
        home = raw.get("h") if isinstance(raw.get("h"), Mapping) else {}
        away = raw.get("a") if isinstance(raw.get("a"), Mapping) else {}
        goals = raw.get("goals") if isinstance(raw.get("goals"), Mapping) else {}
        xg = raw.get("xG") if isinstance(raw.get("xG"), Mapping) else {}
        utc_text = str(raw.get("datetime") or "")
        try:
            available_from = china_available_from(utc_text)
            home_goals = int(goals.get("h"))
            away_goals = int(goals.get("a"))
            home_xg = float(xg.get("h"))
            away_xg = float(xg.get("a"))
        except (TypeError, ValueError):
            continue
        rows.append(
            {
                "understat_match_id": str(raw.get("id") or ""),
                "match_time_utc": utc_text,
                "available_from": available_from,
                "source_timezone": "UTC",
                "decision_timezone": "Asia/Shanghai",
                "league": league,
                "season": season,
                "home_team_id": str(home.get("id") or ""),
                "away_team_id": str(away.get("id") or ""),
                "home_team": str(home.get("title") or ""),
                "away_team": str(away.get("title") or ""),
                "home_goals": home_goals,
                "away_goals": away_goals,
                "home_xg": round(home_xg, 6),
                "away_xg": round(away_xg, 6),
                "source_url": source_url,
            }
        )
    return rows


def parse_team_histories(
    payload: Mapping[str, Any], *, league: str, season: str, source_url: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    teams = payload.get("teams") if isinstance(payload.get("teams"), Mapping) else {}
    for team_id, raw_team in teams.items():
        if not isinstance(raw_team, Mapping):
            continue
        for raw in raw_team.get("history") or []:
            if not isinstance(raw, Mapping):
                continue
            utc_text = str(raw.get("date") or "")
            try:
                available_from = china_available_from(utc_text)
            except ValueError:
                continue
            ppda = raw.get("ppda") if isinstance(raw.get("ppda"), Mapping) else {}
            ppda_allowed = (
                raw.get("ppda_allowed") if isinstance(raw.get("ppda_allowed"), Mapping) else {}
            )
            rows.append(
                {
                    "team_id": str(team_id),
                    "team_title": str(raw_team.get("title") or ""),
                    "match_time_utc": utc_text,
                    "available_from": available_from,
                    "source_timezone": "UTC",
                    "decision_timezone": "Asia/Shanghai",
                    "league": league,
                    "season": season,
                    "side": str(raw.get("h_a") or ""),
                    "xg": round(float(raw.get("xG") or 0.0), 6),
                    "xga": round(float(raw.get("xGA") or 0.0), 6),
                    "npxg": round(float(raw.get("npxG") or 0.0), 6),
                    "npxga": round(float(raw.get("npxGA") or 0.0), 6),
                    "xpts": round(float(raw.get("xpts") or 0.0), 6),
                    "goals_for": int(raw.get("scored") or 0),
                    "goals_against": int(raw.get("missed") or 0),
                    "deep": int(raw.get("deep") or 0),
                    "deep_allowed": int(raw.get("deep_allowed") or 0),
                    "ppda_att": int(ppda.get("att") or 0),
                    "ppda_def": int(ppda.get("def") or 0),
                    "ppda_allowed_att": int(ppda_allowed.get("att") or 0),
                    "ppda_allowed_def": int(ppda_allowed.get("def") or 0),
                    "source_url": source_url,
                }
            )
    return rows


def roster_matches(team_name: str, rosters: Mapping[tuple[str, str], Mapping[str, Any]]) -> list[dict[str, str]]:
    candidates = {normalized_title(value) for value in resolve_team_aliases(team_name)}
    exact: list[dict[str, str]] = []
    fuzzy: list[dict[str, str]] = []
    for (season, league), teams in rosters.items():
        for stored, metrics in teams.items():
            title = str(metrics.get("title") or stored)
            key = normalized_title(title)
            item = {
                "season": season,
                "league": league,
                "team_title": title,
                "team_id": str(metrics.get("team_id") or ""),
            }
            if key in candidates:
                exact.append(item)
            elif any(key.startswith(candidate) or candidate.startswith(key) for candidate in candidates):
                fuzzy.append(item)
    matches = exact or fuzzy
    return sorted(matches, key=lambda item: (item["season"], item["league"], item["team_title"]))


def dedupe_matches(rows: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    by_id: dict[str, dict[str, Any]] = {}
    conflicts: list[str] = []
    compare_fields = (
        "match_time_utc",
        "league",
        "season",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "home_xg",
        "away_xg",
    )
    for raw in rows:
        row = dict(raw)
        match_id = str(row["understat_match_id"])
        existing = by_id.get(match_id)
        if existing is None:
            by_id[match_id] = row
            continue
        if any(existing.get(field) != row.get(field) for field in compare_fields):
            conflicts.append(match_id)
    ordered = sorted(
        by_id.values(), key=lambda row: (row["match_time_utc"], row["understat_match_id"])
    )
    return ordered, sorted(set(conflicts))


def build_artifact() -> dict[str, Any]:
    target_rows = load_rows()
    team_names = sorted({str(row[key]) for row in target_rows for key in ("home_team", "away_team")})

    rosters: dict[tuple[str, str], dict[str, Any]] = {}
    source_pages: list[dict[str, Any]] = []
    page_errors: list[dict[str, str]] = []
    raw_matches: list[dict[str, Any]] = []
    team_histories: list[dict[str, Any]] = []
    for season in SEASONS:
        for league in UNDERSTAT_LEAGUES:
            try:
                url, payload = fetch_league_payload(league, season)
                teams = payload.get("teams") if isinstance(payload.get("teams"), Mapping) else {}
                rosters[(season, league)] = {
                    normalized_title(team.get("title")): {
                        "team_id": str(team_id),
                        "title": str(team.get("title") or ""),
                    }
                    for team_id, team in teams.items()
                    if isinstance(team, Mapping) and team.get("title")
                }
                matches = parse_league_matches(
                    payload, league=league, season=season, source_url=url
                )
                histories = parse_team_histories(
                    payload, league=league, season=season, source_url=url
                )
                raw_matches.extend(matches)
                team_histories.extend(histories)
                source_pages.append(
                    {
                        "season": season,
                        "league": league,
                        "source_url": url,
                        "teams": len(teams),
                        "completed_matches": len(matches),
                        "team_history_rows": len(histories),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                rosters[(season, league)] = {}
                page_errors.append({"season": season, "league": league, "error": str(exc)})
            print(
                f"league pages {len(source_pages) + len(page_errors)}/{len(SEASONS) * len(UNDERSTAT_LEAGUES)} "
                f"matches={len(raw_matches)} errors={len(page_errors)}",
                flush=True,
            )

    mappings = {name: roster_matches(name, rosters) for name in team_names}
    matches, conflicts = dedupe_matches(raw_matches)
    team_histories.sort(
        key=lambda row: (row["available_from"], row["league"], row["season"], row["team_id"])
    )
    mapped_names = {name for name, items in mappings.items() if items}
    pair_covered = sum(
        str(row["home_team"]) in mapped_names and str(row["away_team"]) in mapped_names
        for row in target_rows
    )
    artifact = {
        "artifact_version": "historical_understat_matches_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "decision_safety": {
            "source_time_zone": "UTC",
            "decision_time_zone": "Asia/Shanghai",
            "availability_rule": "available_from is UTC kickoff converted to Asia/Shanghai plus three hours",
            "issue_rule": "consumers must freeze all features at the earliest decision cutoff in each issue",
            "target_settlement_fields_used_for_source_collection": [],
        },
        "seasons": list(SEASONS),
        "leagues": list(UNDERSTAT_LEAGUES),
        "source_pages": source_pages,
        "page_errors": page_errors,
        "target_audit": {
            "target_matches": len(target_rows),
            "target_issues": len({row["issue"] for row in target_rows}),
            "unique_target_teams": len(team_names),
            "mapped_target_teams": len(mapped_names),
            "pair_covered_matches": pair_covered,
            "pair_coverage": round(pair_covered / len(target_rows), 6),
            "unmapped_target_teams": sorted(set(team_names) - mapped_names),
        },
        "source_audit": {
            "unique_completed_matches": len(matches),
            "team_history_rows": len(team_histories),
            "duplicate_conflicts": conflicts,
            "earliest_match_time_utc": matches[0]["match_time_utc"] if matches else "",
            "latest_match_time_utc": matches[-1]["match_time_utc"] if matches else "",
        },
        "team_mappings": mappings,
        "team_histories": team_histories,
        "matches": matches,
    }
    serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
    artifact["sha256_without_sha_field"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    OUTPUT_PATH.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> int:
    argparse.ArgumentParser().parse_args()
    artifact = build_artifact()
    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "target_audit": artifact["target_audit"],
        "source_audit": artifact["source_audit"],
        "page_errors": len(artifact["page_errors"]),
        "sha256": artifact["sha256_without_sha_field"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
