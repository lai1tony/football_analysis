"""Audit strict known-at Transfermarkt squad-value coverage without settlements."""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import gzip
import hashlib
import json
import os
import re
import sqlite3
import statistics
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

from source_supplement_client import _TEAM_CN_EN_MAP
from team_name_aliases import resolve_team_aliases


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "football_analysis_transfermarkt"
DEFAULT_MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
DEFAULT_DB_PATH = ROOT / "football_data.db"
DEFAULT_OUTPUT_PATH = ROOT / "historical_transfermarkt_value_coverage_v1.json"
MAPPING_ARTIFACTS = (
    (ROOT / "historical_football_data_matches_v1.json", "team_mappings"),
    (ROOT / "historical_espn_lineups_v1.json", "team_mappings"),
    (ROOT / "historical_elo_ratings_v1.json", "club_team_mappings"),
)
SOURCE_FILES = (
    "games.csv.gz",
    "clubs.csv.gz",
    "player_valuations.csv.gz",
    "appearances.csv.gz",
    "national_teams.csv.gz",
)
NATIONAL_LEAGUES = {"世界杯", "世外欧洲", "世外亚洲", "非洲杯", "友谊赛"}
CLUB_MAX_AGE_DAYS = (540, 730, 1095, None)
CLUB_MIN_PLAYERS = (11, 8, 1)
NATIONAL_MAX_AGE_DAYS = (730, 1095)
NATIONAL_MIN_PLAYERS = 8
SELECTED_MAX_AGE_DAYS = 1095
SELECTED_CLUB_MIN_PLAYERS = 1
SELECTED_NATIONAL_MIN_PLAYERS = 8
REVIEWED_CLUB_NAMES = {
    "埃尔夫斯堡": "Idrottsföreningen Elfsborg",
    "塞萨洛": "Panthessalonikios Athlitikos Omilos Konstantinoupoliton",
    "塞萨洛尼基": "Panthessalonikios Athlitikos Omilos Konstantinoupoliton",
    "特罗姆瑟": "Tromsø Idrettslag",
    "纽伦堡": "1.FC Nuremberg",
    "维也纳快速": "Rapid Vienna",
    "雅典AEK": "Athlitiki Enosi Konstantinoupoleos",
    "雷恩": "Stade Rennais FC",
    "马尔默": "Malmö Fotbollförening",
}
FORBIDDEN_OUTPUT_FIELDS = {
    "actual",
    "actual_score",
    "actual_result",
    "away_goals",
    "goals",
    "handicap_actual_result",
    "hit",
    "home_goals",
    "result",
    "roi",
    "score",
    "settlement_state",
}


def normalized_name(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().casefold()
    return re.sub(r"[^a-z0-9]", "", text)


def resolve_unique_identity(
    aliases: Iterable[str], identities: Mapping[str, Iterable[str]]
) -> tuple[str, str]:
    alias_keys = {normalized_name(alias) for alias in aliases if normalized_name(alias)}
    exact = {
        identity_id
        for identity_id, names in identities.items()
        if alias_keys.intersection(normalized_name(name) for name in names)
    }
    if len(exact) == 1:
        return next(iter(exact)), "unique_exact_alias"
    if exact:
        return "", "unmapped"
    containment: set[str] = set()
    for identity_id, names in identities.items():
        for name in names:
            source = normalized_name(name)
            if source and any(
                len(alias) >= 4 and (alias in source or source in alias)
                for alias in alias_keys
            ):
                containment.add(identity_id)
    if len(containment) == 1:
        return next(iter(containment)), "unique_containment_alias"
    return "", "unmapped"


def _latest_before(
    records: list[tuple[date, int, str]], cutoff: date
) -> tuple[date, int, str] | None:
    index = bisect.bisect_left(records, cutoff, key=lambda row: row[0]) - 1
    return records[index] if index >= 0 else None


def _latest_on_or_before(
    records: list[tuple[date, int, str]], cutoff: date
) -> tuple[date, int, str] | None:
    index = bisect.bisect_right(records, cutoff, key=lambda row: row[0]) - 1
    return records[index] if index >= 0 else None


def _value_summary(values: Iterable[int]) -> dict[str, int]:
    ordered = sorted((int(value) for value in values if int(value) > 0), reverse=True)
    return {
        "player_count": len(ordered),
        "top18_value_eur": sum(ordered[:18]),
        "top1_value_eur": sum(ordered[:1]),
        "top3_value_eur": sum(ordered[:3]),
        "top5_value_eur": sum(ordered[:5]),
        "mean_value_eur": int(statistics.mean(ordered)) if ordered else 0,
        "median_value_eur": int(statistics.median(ordered)) if ordered else 0,
    }


def _detailed_value_summary(
    entries: Iterable[tuple[int, int | None, int]]
) -> dict[str, Any]:
    rows = list(entries)
    summary: dict[str, Any] = _value_summary(row[0] for row in rows)
    comparable = [(current, prior) for current, prior, _age in rows if prior is not None]
    prior_total = sum(int(prior) for _current, prior in comparable)
    current_total = sum(current for current, _prior in comparable)
    summary.update(
        {
            "prior180_player_count": len(comparable),
            "prior180_top18_value_eur": sum(
                sorted((int(prior) for _current, prior in comparable), reverse=True)[:18]
            ),
            "value_change_180d": round(current_total / prior_total - 1.0, 6)
            if prior_total
            else 0.0,
            "rising_player_share_180d": round(
                sum(current > int(prior) for current, prior in comparable) / len(comparable), 6
            )
            if comparable
            else 0.0,
            "falling_player_share_180d": round(
                sum(current < int(prior) for current, prior in comparable) / len(comparable), 6
            )
            if comparable
            else 0.0,
            "mean_valuation_age_days": round(
                statistics.mean(age for _current, _prior, age in rows), 3
            )
            if rows
            else 0.0,
            "max_valuation_age_days": max((age for _current, _prior, age in rows), default=0),
        }
    )
    return summary


def build_club_snapshots(
    valuations: Mapping[str, list[tuple[date, int, str]]],
    cutoff_dates: Iterable[date],
    *,
    max_age_days: Iterable[int | None] = CLUB_MAX_AGE_DAYS,
) -> dict[tuple[date, int | None], dict[str, dict[str, int]]]:
    ages = tuple(max_age_days)
    output: dict[tuple[date, int | None], dict[str, dict[str, int]]] = {}
    for cutoff in sorted(set(cutoff_dates)):
        grouped: dict[int | None, dict[str, list[tuple[int, int | None, int]]]] = {
            age: collections.defaultdict(list) for age in ages
        }
        for records in valuations.values():
            latest = _latest_before(records, cutoff)
            if latest is None:
                continue
            valued_on, value, club_id = latest
            age_days = (cutoff - valued_on).days
            prior = _latest_on_or_before(records, cutoff - timedelta(days=180))
            prior_value = int(prior[1]) if prior is not None else None
            for max_age in ages:
                if max_age is None or age_days <= max_age:
                    grouped[max_age][club_id].append((value, prior_value, age_days))
        for max_age in ages:
            output[(cutoff, max_age)] = {
                club_id: _detailed_value_summary(entries)
                for club_id, entries in grouped[max_age].items()
            }
    return output


def build_national_summary(
    team_id: str,
    cutoff: date,
    games_by_team: Mapping[str, list[tuple[date, str, set[str]]]],
    valuations: Mapping[str, list[tuple[date, int, str]]],
    *,
    max_age_days: int,
    max_games: int = 10,
) -> dict[str, Any]:
    prior_games = [game for game in games_by_team.get(team_id, []) if game[0] < cutoff][-max_games:]
    players = set().union(*(game[2] for game in prior_games)) if prior_games else set()
    entries: list[tuple[int, int | None, int]] = []
    for player_id in players:
        latest = _latest_before(valuations.get(player_id, []), cutoff)
        if latest is None or (cutoff - latest[0]).days > max_age_days:
            continue
        prior = _latest_on_or_before(
            valuations.get(player_id, []), cutoff - timedelta(days=180)
        )
        entries.append(
            (
                latest[1],
                int(prior[1]) if prior is not None else None,
                (cutoff - latest[0]).days,
            )
        )
    summary: dict[str, Any] = _detailed_value_summary(entries)
    summary["prior_game_count"] = len(prior_games)
    summary["latest_prior_game_date"] = prior_games[-1][0].isoformat() if prior_games else ""
    return summary


def find_forbidden_field(value: Any) -> str:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).casefold()
            if normalized in FORBIDDEN_OUTPUT_FIELDS:
                return normalized
            found = find_forbidden_field(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = find_forbidden_field(child)
            if found:
                return found
    return ""


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_csv_rows(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        return [
            {field: str(raw.get(field) or "") for field in fields}
            for raw in csv.DictReader(handle)
        ]


def _target_aliases(
    team_name: str, external_mappings: Mapping[str, Iterable[str]]
) -> list[str]:
    values = [team_name, *resolve_team_aliases(team_name)]
    if _TEAM_CN_EN_MAP.get(team_name):
        values.append(_TEAM_CN_EN_MAP[team_name])
    values.extend(external_mappings.get(team_name, ()))
    return list(dict.fromkeys(str(value) for value in values if value))


def _name_match_kind(aliases: Iterable[str], source_name: str) -> str:
    source = normalized_name(source_name)
    if not source:
        return ""
    alias_keys = {normalized_name(alias) for alias in aliases if normalized_name(alias)}
    if source in alias_keys:
        return "exact"
    if any(len(alias) >= 4 and (alias in source or source in alias) for alias in alias_keys):
        return "containment"
    return ""


def _load_external_mappings() -> dict[str, list[str]]:
    output: dict[str, list[str]] = collections.defaultdict(list)
    for path, key in MAPPING_ARTIFACTS:
        if not path.exists():
            continue
        mappings = _read_json(path).get(key, {})
        if not isinstance(mappings, Mapping):
            continue
        for target, source in mappings.items():
            values = source if isinstance(source, list) else [source]
            output[str(target)].extend(str(value) for value in values if value)
    return {key: list(dict.fromkeys(values)) for key, values in output.items()}


def load_targets(market_path: Path, db_path: Path) -> list[dict[str, Any]]:
    market = _read_json(market_path)
    if market.get("contains_settlement_labels") is not False:
        raise AssertionError("market artifact is not declared label-free")
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        leagues = {
            str(match_id): str(league or "")
            for match_id, league in conn.execute("SELECT match_id, league FROM matches")
        }
    finally:
        conn.close()
    rows: list[dict[str, Any]] = []
    for item in market.get("matches", []):
        match_id = str(item.get("match_id") or "")
        cutoff = str(item.get("decision_cutoff") or "")
        kickoff = str(item.get("authoritative_kickoff") or "")
        league = leagues.get(match_id, "")
        if not match_id or not cutoff or not kickoff or not league:
            raise ValueError(f"incomplete target identity for match {match_id!r}")
        rows.append(
            {
                "match_id": match_id,
                "issue": str(item.get("issue") or ""),
                "match_no": int(item.get("match_no") or 0),
                "league": league,
                "home_team": str(item.get("home_team") or ""),
                "away_team": str(item.get("away_team") or ""),
                "decision_cutoff": cutoff,
                "cutoff_date": date.fromisoformat(cutoff[:10]),
                "match_date": date.fromisoformat(kickoff[:10]),
                "is_national": league in NATIONAL_LEAGUES,
            }
        )
    if len(rows) != len({row["match_id"] for row in rows}):
        raise AssertionError("target match ids are not unique")
    return rows


def _identity_names(rows: Iterable[Mapping[str, str]], id_field: str, fields: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    return {
        str(row[id_field]): tuple(dict.fromkeys(str(row[field]) for field in fields if row.get(field)))
        for row in rows
        if row.get(id_field)
    }


def apply_reviewed_club_mappings(
    mappings: dict[str, str],
    sources: dict[str, str],
    identities: Mapping[str, Iterable[str]],
    reviewed_names: Mapping[str, str] = REVIEWED_CLUB_NAMES,
) -> None:
    source_index: dict[str, set[str]] = collections.defaultdict(set)
    for identity_id, names in identities.items():
        for name in names:
            source_index[unicodedata.normalize("NFKC", str(name)).casefold()].add(identity_id)
    for target_name, source_name in reviewed_names.items():
        if target_name in mappings:
            continue
        hits = source_index.get(unicodedata.normalize("NFKC", source_name).casefold(), set())
        if len(hits) == 1:
            mappings[target_name] = next(iter(hits))
            sources[target_name] = "manual_identity_review"


def resolve_target_identities(
    targets: list[Mapping[str, Any]],
    games: list[Mapping[str, Any]],
    identities: Mapping[str, Iterable[str]],
    external_mappings: Mapping[str, Iterable[str]],
    *,
    is_national: bool,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    by_date: dict[date, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for game in games:
        if bool(game["is_national"]) == is_national:
            by_date[game["date"]].append(game)
    team_candidates: dict[str, set[str]] = collections.defaultdict(set)
    pair_matches: dict[str, str] = {}
    for target in targets:
        if bool(target["is_national"]) != is_national:
            continue
        home_aliases = _target_aliases(str(target["home_team"]), external_mappings)
        away_aliases = _target_aliases(str(target["away_team"]), external_mappings)
        candidates: list[Mapping[str, Any]] = []
        for offset in (-1, 0, 1):
            for game in by_date.get(target["match_date"] + timedelta(days=offset), []):
                if _name_match_kind(home_aliases, str(game["home_name"])) and _name_match_kind(
                    away_aliases, str(game["away_name"])
                ):
                    candidates.append(game)
        if len(candidates) != 1:
            continue
        game = candidates[0]
        pair_matches[str(target["match_id"])] = str(game["game_id"])
        team_candidates[str(target["home_team"])].add(str(game["home_id"]))
        team_candidates[str(target["away_team"])].add(str(game["away_id"]))

    mappings = {
        team: next(iter(candidate_ids))
        for team, candidate_ids in team_candidates.items()
        if len(candidate_ids) == 1
    }
    sources = {team: "schedule_pair_date" for team in mappings}
    target_names = {
        str(target[field])
        for target in targets
        if bool(target["is_national"]) == is_national
        for field in ("home_team", "away_team")
    }
    for team in sorted(target_names - mappings.keys()):
        identity_id, source = resolve_unique_identity(
            _target_aliases(team, external_mappings), identities
        )
        if identity_id:
            mappings[team] = identity_id
            sources[team] = source
    return mappings, sources, pair_matches


def _load_valuations(path: Path) -> dict[str, list[tuple[date, int, str]]]:
    rows = _selected_csv_rows(
        path, ("player_id", "date", "market_value_in_eur", "current_club_id")
    )
    output: dict[str, list[tuple[date, int, str]]] = collections.defaultdict(list)
    for row in rows:
        try:
            value = int(row["market_value_in_eur"])
            valued_on = date.fromisoformat(row["date"])
        except (TypeError, ValueError):
            continue
        if row["player_id"] and row["current_club_id"] and value > 0:
            output[row["player_id"]].append((valued_on, value, row["current_club_id"]))
    for records in output.values():
        records.sort()
    return dict(output)


def _load_national_games(
    path: Path, national_ids: set[str]
) -> dict[str, list[tuple[date, str, set[str]]]]:
    rows = _selected_csv_rows(path, ("game_id", "player_id", "player_club_id", "date"))
    grouped: dict[str, dict[str, tuple[date, set[str]]]] = collections.defaultdict(dict)
    for row in rows:
        team_id = row["player_club_id"]
        if team_id not in national_ids or not row["game_id"] or not row["player_id"]:
            continue
        try:
            played_on = date.fromisoformat(row["date"])
        except ValueError:
            continue
        if row["game_id"] not in grouped[team_id]:
            grouped[team_id][row["game_id"]] = (played_on, set())
        grouped[team_id][row["game_id"]][1].add(row["player_id"])
    return {
        team_id: sorted((played_on, game_id, players) for game_id, (played_on, players) in games.items())
        for team_id, games in grouped.items()
    }


def _age_label(max_age: int | None) -> str:
    return "unlimited" if max_age is None else str(max_age)


def build_artifact(data_root: Path, market_path: Path, db_path: Path) -> dict[str, Any]:
    source_paths = {name: data_root / name for name in SOURCE_FILES}
    missing = [str(path) for path in source_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing Transfermarkt source files: {missing}")
    targets = load_targets(market_path, db_path)
    external_mappings = _load_external_mappings()
    club_rows = _selected_csv_rows(source_paths["clubs.csv.gz"], ("club_id", "name"))
    national_rows = _selected_csv_rows(
        source_paths["national_teams.csv.gz"],
        ("national_team_id", "name", "team_code", "country_name"),
    )
    club_identities = _identity_names(club_rows, "club_id", ("name",))
    national_identities = _identity_names(
        national_rows, "national_team_id", ("name", "country_name", "team_code")
    )
    national_ids = set(national_identities)
    raw_games = _selected_csv_rows(
        source_paths["games.csv.gz"],
        ("game_id", "date", "home_club_id", "away_club_id", "home_club_name", "away_club_name"),
    )
    games: list[dict[str, Any]] = []
    for row in raw_games:
        try:
            played_on = date.fromisoformat(row["date"])
        except ValueError:
            continue
        games.append(
            {
                "game_id": row["game_id"],
                "date": played_on,
                "home_id": row["home_club_id"],
                "away_id": row["away_club_id"],
                "home_name": row["home_club_name"],
                "away_name": row["away_club_name"],
                "is_national": row["home_club_id"] in national_ids
                and row["away_club_id"] in national_ids,
            }
        )

    club_mappings, club_sources, club_pair_matches = resolve_target_identities(
        targets,
        games,
        club_identities,
        external_mappings,
        is_national=False,
    )
    apply_reviewed_club_mappings(club_mappings, club_sources, club_identities)
    national_mappings, national_sources, national_pair_matches = resolve_target_identities(
        targets,
        games,
        national_identities,
        external_mappings,
        is_national=True,
    )
    valuations = _load_valuations(source_paths["player_valuations.csv.gz"])
    cutoff_dates = {target["cutoff_date"] for target in targets}
    club_snapshots = build_club_snapshots(valuations, cutoff_dates)
    national_games = _load_national_games(source_paths["appearances.csv.gz"], national_ids)
    national_cache: dict[tuple[str, date, int], dict[str, Any]] = {}

    club_coverage = {
        _age_label(age): {str(minimum): 0 for minimum in CLUB_MIN_PLAYERS}
        for age in CLUB_MAX_AGE_DAYS
    }
    national_coverage = {str(age): 0 for age in NATIONAL_MAX_AGE_DAYS}
    rows: list[dict[str, Any]] = []
    for target in targets:
        home_team = str(target["home_team"])
        away_team = str(target["away_team"])
        cutoff = target["cutoff_date"]
        if target["is_national"]:
            home_id = national_mappings.get(home_team, "")
            away_id = national_mappings.get(away_team, "")
            available_specs: list[str] = []
            for age in NATIONAL_MAX_AGE_DAYS:
                for team_id in (home_id, away_id):
                    key = (team_id, cutoff, age)
                    if team_id and key not in national_cache:
                        national_cache[key] = build_national_summary(
                            team_id,
                            cutoff,
                            national_games,
                            valuations,
                            max_age_days=age,
                        )
                home = national_cache.get((home_id, cutoff, age), {})
                away = national_cache.get((away_id, cutoff, age), {})
                if home.get("player_count", 0) >= NATIONAL_MIN_PLAYERS and away.get(
                    "player_count", 0
                ) >= NATIONAL_MIN_PLAYERS:
                    national_coverage[str(age)] += 1
                    available_specs.append(f"age{age}_min{NATIONAL_MIN_PLAYERS}")
            selected_home = national_cache.get((home_id, cutoff, SELECTED_MAX_AGE_DAYS), {})
            selected_away = national_cache.get((away_id, cutoff, SELECTED_MAX_AGE_DAYS), {})
            selected_minimum = SELECTED_NATIONAL_MIN_PLAYERS
        else:
            home_id = club_mappings.get(home_team, "")
            away_id = club_mappings.get(away_team, "")
            available_specs = []
            for age in CLUB_MAX_AGE_DAYS:
                snapshot = club_snapshots[(cutoff, age)]
                home = snapshot.get(home_id, {})
                away = snapshot.get(away_id, {})
                for minimum in CLUB_MIN_PLAYERS:
                    if home.get("player_count", 0) >= minimum and away.get(
                        "player_count", 0
                    ) >= minimum:
                        club_coverage[_age_label(age)][str(minimum)] += 1
                        available_specs.append(f"age{_age_label(age)}_min{minimum}")
            selected_snapshot = club_snapshots[(cutoff, SELECTED_MAX_AGE_DAYS)]
            selected_home = selected_snapshot.get(home_id, {})
            selected_away = selected_snapshot.get(away_id, {})
            selected_minimum = SELECTED_CLUB_MIN_PLAYERS
        value_available = selected_home.get("player_count", 0) >= selected_minimum and selected_away.get(
            "player_count", 0
        ) >= selected_minimum
        rows.append(
            {
                "match_id": target["match_id"],
                "issue": target["issue"],
                "match_no": target["match_no"],
                "league": target["league"],
                "home_team": home_team,
                "away_team": away_team,
                "decision_cutoff": target["decision_cutoff"],
                "competition_class": "national" if target["is_national"] else "club",
                "home_source_team_id": home_id,
                "away_source_team_id": away_id,
                "home_mapping_source": (
                    national_sources.get(home_team, "unmapped")
                    if target["is_national"]
                    else club_sources.get(home_team, "unmapped")
                ),
                "away_mapping_source": (
                    national_sources.get(away_team, "unmapped")
                    if target["is_national"]
                    else club_sources.get(away_team, "unmapped")
                ),
                "available_specs": available_specs,
                "value_features": {
                    "available": value_available,
                    "max_age_days": SELECTED_MAX_AGE_DAYS,
                    "minimum_players_per_side": selected_minimum,
                    "home_player_count": int(selected_home.get("player_count", 0)),
                    "away_player_count": int(selected_away.get("player_count", 0)),
                    "home_top18_value_eur": int(selected_home.get("top18_value_eur", 0)),
                    "away_top18_value_eur": int(selected_away.get("top18_value_eur", 0)),
                    "home_top1_value_eur": int(selected_home.get("top1_value_eur", 0)),
                    "away_top1_value_eur": int(selected_away.get("top1_value_eur", 0)),
                    "home_top3_value_eur": int(selected_home.get("top3_value_eur", 0)),
                    "away_top3_value_eur": int(selected_away.get("top3_value_eur", 0)),
                    "home_top5_value_eur": int(selected_home.get("top5_value_eur", 0)),
                    "away_top5_value_eur": int(selected_away.get("top5_value_eur", 0)),
                    "home_mean_value_eur": int(selected_home.get("mean_value_eur", 0)),
                    "away_mean_value_eur": int(selected_away.get("mean_value_eur", 0)),
                    "home_median_value_eur": int(selected_home.get("median_value_eur", 0)),
                    "away_median_value_eur": int(selected_away.get("median_value_eur", 0)),
                    "home_prior180_player_count": int(selected_home.get("prior180_player_count", 0)),
                    "away_prior180_player_count": int(selected_away.get("prior180_player_count", 0)),
                    "home_prior180_top18_value_eur": int(
                        selected_home.get("prior180_top18_value_eur", 0)
                    ),
                    "away_prior180_top18_value_eur": int(
                        selected_away.get("prior180_top18_value_eur", 0)
                    ),
                    "home_value_change_180d": float(selected_home.get("value_change_180d", 0.0)),
                    "away_value_change_180d": float(selected_away.get("value_change_180d", 0.0)),
                    "home_rising_player_share_180d": float(
                        selected_home.get("rising_player_share_180d", 0.0)
                    ),
                    "away_rising_player_share_180d": float(
                        selected_away.get("rising_player_share_180d", 0.0)
                    ),
                    "home_falling_player_share_180d": float(
                        selected_home.get("falling_player_share_180d", 0.0)
                    ),
                    "away_falling_player_share_180d": float(
                        selected_away.get("falling_player_share_180d", 0.0)
                    ),
                    "home_mean_valuation_age_days": float(
                        selected_home.get("mean_valuation_age_days", 0.0)
                    ),
                    "away_mean_valuation_age_days": float(
                        selected_away.get("mean_valuation_age_days", 0.0)
                    ),
                    "home_max_valuation_age_days": int(
                        selected_home.get("max_valuation_age_days", 0)
                    ),
                    "away_max_valuation_age_days": int(
                        selected_away.get("max_valuation_age_days", 0)
                    ),
                },
            }
        )

    club_pair_mapped = sum(
        not row["is_national"]
        and str(row["home_team"]) in club_mappings
        and str(row["away_team"]) in club_mappings
        for row in targets
    )
    national_pair_mapped = sum(
        row["is_national"]
        and str(row["home_team"]) in national_mappings
        and str(row["away_team"]) in national_mappings
        for row in targets
    )
    club_upper = club_coverage["unlimited"]["1"]
    national_upper = national_coverage["1095"]
    combined_upper = club_upper + national_upper
    target_names = {
        "club": {
            str(row[field])
            for row in targets
            if not row["is_national"]
            for field in ("home_team", "away_team")
        },
        "national": {
            str(row[field])
            for row in targets
            if row["is_national"]
            for field in ("home_team", "away_team")
        },
    }
    artifact: dict[str, Any] = {
        "artifact_version": "historical_transfermarkt_value_coverage_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "research_only": True,
        "database_open_mode": "read_only",
        "contains_settlement_labels": False,
        "decision_safety": {
            "target_identity_fields_used": [
                "match_id",
                "issue",
                "match_no",
                "league",
                "home_team",
                "away_team",
                "authoritative_kickoff",
                "decision_cutoff",
            ],
            "target_settlement_fields_used": [],
            "source_score_fields_used": [],
            "mapping_rule": "date +/-1 day, home/away identity, competition class, audited aliases; unique matches only",
            "reviewed_club_name_overrides": REVIEWED_CLUB_NAMES,
            "valuation_rule": "for each player use the last valuation strictly before the target cutoff date and its historical current_club_id",
            "same_day_valuations_excluded": True,
            "national_pool_rule": "players from at most 10 earlier completed national-team appearances; target-match appearances and static current squads are forbidden",
        },
        "selected_model_spec": {
            "selection_basis": "smallest fixed staleness/player-count specification whose label-free optimistic coverage exceeds 874 matches",
            "max_age_days": SELECTED_MAX_AGE_DAYS,
            "club_minimum_players_per_side": SELECTED_CLUB_MIN_PLAYERS,
            "national_minimum_players_per_side": SELECTED_NATIONAL_MIN_PLAYERS,
            "top_n_players": 18,
            "national_prior_games": 10,
        },
        "source_root": str(data_root),
        "source_files": {
            name: {"size": path.stat().st_size, "sha256": _sha256(path)}
            for name, path in source_paths.items()
        },
        "input_artifact_sha256s": {
            "market": _sha256(market_path),
            **{
                path.name: _sha256(path)
                for path, _key in MAPPING_ARTIFACTS
                if path.exists()
            },
        },
        "target_audit": {
            "matches": len(targets),
            "issues": len({row["issue"] for row in targets}),
            "unique_match_ids": len({row["match_id"] for row in targets}),
            "club_matches": sum(not row["is_national"] for row in targets),
            "national_matches": sum(row["is_national"] for row in targets),
        },
        "mapping_audit": {
            "club_resolved_teams": len(club_mappings),
            "club_pair_mapped_matches": club_pair_mapped,
            "club_schedule_pair_matches": len(club_pair_matches),
            "club_mapping_source_counts": dict(collections.Counter(club_sources.values())),
            "club_unmapped_teams": sorted(target_names["club"] - club_mappings.keys()),
            "national_resolved_teams": len(national_mappings),
            "national_pair_mapped_matches": national_pair_mapped,
            "national_schedule_pair_matches": len(national_pair_matches),
            "national_mapping_source_counts": dict(collections.Counter(national_sources.values())),
            "national_unmapped_teams": sorted(target_names["national"] - national_mappings.keys()),
        },
        "team_mappings": {
            "club": club_mappings,
            "club_sources": club_sources,
            "national": national_mappings,
            "national_sources": national_sources,
        },
        "coverage_audit": {
            "required_matches": 874,
            "club_double_sided": club_coverage,
            "national_double_sided_min8": national_coverage,
            "optimistic_club_matches": club_upper,
            "optimistic_national_matches": national_upper,
            "optimistic_combined_matches": combined_upper,
            "optimistic_combined_coverage": round(combined_upper / len(targets), 6),
            "selected_value_feature_matches": sum(
                bool(row["value_features"]["available"]) for row in rows
            ),
            "shortfall_matches": max(0, 874 - combined_upper),
            "modeling_allowed": combined_upper >= 874,
        },
        "rows": rows,
    }
    forbidden = find_forbidden_field(artifact)
    if forbidden:
        raise AssertionError(f"coverage artifact contains forbidden field: {forbidden}")
    serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
    artifact["sha256_without_sha_field"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--market", type=Path, default=DEFAULT_MARKET_PATH)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    artifact = build_artifact(args.data_root, args.market, args.db)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "target_audit": artifact["target_audit"],
                "mapping_audit": {
                    key: value
                    for key, value in artifact["mapping_audit"].items()
                    if not key.endswith("unmapped_teams")
                },
                "coverage_audit": artifact["coverage_audit"],
                "sha256": artifact["sha256_without_sha_field"],
            },
            ensure_ascii=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
