from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from asian_handicap_math import settlement_state
from football_data_training_config import (
    ALL_DIVISIONS,
    FOOTBALL_DATA_BASE_URL,
    LEAGUES,
    TrainingPaths,
    complete_season_codes,
    raw_file_path,
    season_start_year,
    write_soccerdata_config,
)


USER_AGENT = "football-analysis-training/1.0 (+https://www.football-data.co.uk/)"
REQUIRED_COLUMNS = {"Div", "Date", "HomeTeam", "AwayTeam"}
PREFERRED_BOOKMAKERS = ("Avg", "BbAv", "B365", "P", "PS", "Max", "BbMx")
STATE_INDEX = {
    "full_win": 0,
    "half_win": 1,
    "push": 2,
    "half_loss": 3,
    "full_loss": 4,
}
STATE_COMPLEMENT = {
    "full_win": "full_loss",
    "half_win": "half_loss",
    "push": "push",
    "half_loss": "half_win",
    "full_loss": "full_win",
}
_THREAD_LOCAL = threading.local()


class SourceUnavailableError(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.trust_env = False
        session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/csv,*/*;q=0.8"})
        _THREAD_LOCAL.session = session
    return session


def _encoding_for_season(season: str) -> str:
    return "utf-8-sig" if int(season) >= 2425 else "latin-1"


def decode_csv_bytes(data: bytes, season: str) -> str:
    encoding = "utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else _encoding_for_season(season)
    return data.decode(encoding, errors="replace")


def inspect_csv_bytes(data: bytes, season: str) -> tuple[list[str], int]:
    if not data or b"<html" in data[:1024].lower() or b"<!doctype" in data[:1024].lower():
        raise SourceUnavailableError("Source file is not available")
    text = decode_csv_bytes(data, season)
    rows = csv.reader(text.splitlines())
    try:
        columns = [value.strip() for value in next(rows)]
    except StopIteration as exc:
        raise ValueError("CSV is empty") from exc
    normalized_columns = set(columns)
    if "HT" in normalized_columns:
        normalized_columns.add("HomeTeam")
    if "AT" in normalized_columns:
        normalized_columns.add("AwayTeam")
    if not REQUIRED_COLUMNS.issubset(normalized_columns):
        missing = sorted(REQUIRED_COLUMNS - normalized_columns)
        raise ValueError(f"CSV is missing required columns: {missing}")
    row_count = sum(1 for row in rows if row and any(value.strip() for value in row))
    if row_count == 0:
        raise ValueError("CSV contains no match rows")
    return columns, row_count


def inspect_csv_file(path: Path, season: str) -> tuple[list[str], int]:
    return inspect_csv_bytes(path.read_bytes(), season)


def _download_one(paths: TrainingPaths, division: str, season: str, timeout: int) -> dict[str, Any]:
    target = raw_file_path(paths, division, season)
    url = f"{FOOTBALL_DATA_BASE_URL}/{season}/{division}.csv"
    base = {
        "division": division,
        "season": season,
        "url": url,
        "relative_path": target.relative_to(paths.root).as_posix(),
    }
    if target.exists():
        try:
            columns, row_count = inspect_csv_file(target, season)
        except ValueError as exc:
            return {**base, "status": "invalid_cached", "error": str(exc)}
        return {
            **base,
            "status": "cached",
            "sha256": sha256_file(target),
            "bytes": target.stat().st_size,
            "row_count": row_count,
            "columns": columns,
        }

    last_error = ""
    for attempt in range(1, 4):
        try:
            response = _session().get(url, timeout=timeout)
            if response.status_code == 404:
                return {**base, "status": "missing", "http_status": 404}
            response.raise_for_status()
            columns, row_count = inspect_csv_bytes(response.content, season)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(response.content)
            os.replace(temporary, target)
            return {
                **base,
                "status": "downloaded",
                "http_status": response.status_code,
                "sha256": sha256_bytes(response.content),
                "bytes": len(response.content),
                "row_count": row_count,
                "columns": columns,
            }
        except SourceUnavailableError as exc:
            return {
                **base,
                "status": "missing",
                "http_status": response.status_code,
                "reason": str(exc),
            }
        except (requests.RequestException, ValueError, OSError) as exc:
            last_error = str(exc)
            if attempt < 3:
                time.sleep(float(attempt))
    return {**base, "status": "error", "error": last_error}


def download_football_data(
    paths: TrainingPaths,
    divisions: Sequence[str],
    seasons: Sequence[str],
    *,
    workers: int = 6,
    timeout: int = 45,
) -> dict[str, Any]:
    paths.ensure()
    invalid = sorted(set(divisions) - set(LEAGUES))
    if invalid:
        raise ValueError(f"Unknown divisions: {invalid}")
    jobs = [(division, season) for division in divisions for season in seasons]
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_download_one, paths, division, season, timeout): (division, season)
            for division, season in jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if index % 25 == 0 or index == len(jobs):
                available = sum(item["status"] in {"downloaded", "cached"} for item in results)
                print(f"download progress {index}/{len(jobs)} available={available}", flush=True)
    results.sort(key=lambda item: (item["division"], item["season"]))
    manifest = {
        "schema_version": 1,
        "source": "Football-Data",
        "generated_at": utc_now(),
        "base_url": FOOTBALL_DATA_BASE_URL,
        "requested_divisions": list(divisions),
        "requested_seasons": list(seasons),
        "results": results,
        "summary": {
            status: sum(item["status"] == status for item in results)
            for status in sorted({item["status"] for item in results})
        },
    }
    paths.manifest.parent.mkdir(parents=True, exist_ok=True)
    paths.manifest.write_text(json.dumps(manifest, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_manifest(paths: TrainingPaths) -> dict[str, Any]:
    if not paths.manifest.exists():
        raise FileNotFoundError(f"Download manifest not found: {paths.manifest}")
    return json.loads(paths.manifest.read_text(encoding="utf-8"))


def available_files(
    paths: TrainingPaths,
    divisions: Sequence[str] | None = None,
    seasons: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    manifest = load_manifest(paths)
    division_filter = set(divisions or ALL_DIVISIONS)
    season_filter = set(seasons or manifest.get("requested_seasons", []))
    rows = [
        item
        for item in manifest["results"]
        if item["status"] in {"downloaded", "cached"}
        and item["division"] in division_filter
        and item["season"] in season_filter
    ]
    for item in rows:
        path = paths.root / item["relative_path"]
        if not path.exists() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Raw source hash mismatch: {path}")
    return rows


def _configure_soccerdata(paths: TrainingPaths) -> None:
    write_soccerdata_config(paths)
    os.environ["SOCCERDATA_DIR"] = str(paths.soccerdata_home)
    os.environ["SOCCERDATA_MAXAGE"] = "365000"
    os.environ.setdefault("SOCCERDATA_LOGLEVEL", "WARNING")


def prepare_soccerdata_cache(
    paths: TrainingPaths,
    files: Sequence[Mapping[str, Any]],
) -> tuple[Path, dict[tuple[str, str], dict[str, int]]]:
    cache = paths.soccerdata_home / "data" / "MatchHistory"
    cache.mkdir(parents=True, exist_ok=True)
    aliases = {"HT": "HomeTeam", "AT": "AwayTeam"}
    stats: dict[tuple[str, str], dict[str, int]] = {}
    for item in files:
        source = paths.root / str(item["relative_path"])
        target = cache / f"{item['division']}_{item['season']}.csv"
        text = decode_csv_bytes(source.read_bytes(), str(item["season"]))
        reader = csv.reader(io.StringIO(text))
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV is empty: {source}") from exc
        normalized_header = [aliases.get(column, column) for column in header]
        writer.writerow(normalized_header)
        width = len(normalized_header)
        home_index = normalized_header.index("HomeTeam")
        away_index = normalized_header.index("AwayTeam")
        date_index = normalized_header.index("Date")
        file_stats = {
            "raw_rows": 0,
            "valid_match_rows": 0,
            "truncated_rows": 0,
            "padded_rows": 0,
            "repeated_headers": 0,
            "missing_team_rows": 0,
        }
        for source_row in reader:
            if not source_row or not any(value.strip() for value in source_row):
                continue
            file_stats["raw_rows"] += 1
            if len(source_row) > width:
                file_stats["truncated_rows"] += 1
            elif len(source_row) < width:
                file_stats["padded_rows"] += 1
            normalized = (source_row + [""] * width)[:width]
            if normalized[0] == "Div" and normalized[date_index] == "Date":
                file_stats["repeated_headers"] += 1
                continue
            writer.writerow(normalized)
            if normalized[home_index].strip() and normalized[away_index].strip():
                file_stats["valid_match_rows"] += 1
            else:
                file_stats["missing_team_rows"] += 1
        encoding = _encoding_for_season(str(item["season"]))
        payload = output.getvalue().encode(encoding)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, target)
        stats[(str(item["division"]), str(item["season"]))] = file_stats
    return cache, stats


def load_source_frames(
    paths: TrainingPaths,
    files: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, pd.DataFrame]], dict[str, Any]]:
    _configure_soccerdata(paths)
    import soccerdata as sd

    class CachedMatchHistory(sd.MatchHistory):
        @classmethod
        def _all_leagues(cls) -> dict[str, str]:
            return sd.MatchHistory._all_leagues()

        def _init_session(self, headers: Mapping[str, str] | None) -> None:
            return None

    frames: list[tuple[str, pd.DataFrame]] = []
    soccerdata_cache, normalization_stats = prepare_soccerdata_cache(paths, files)
    validation: dict[str, Any] = {
        "soccerdata_version": getattr(sd, "__version__", "unknown"),
        "generated_at": utc_now(),
        "divisions": {},
    }
    seasons_by_division: dict[str, list[str]] = {}
    expected_rows: dict[tuple[str, str], int] = {}
    for item in files:
        seasons_by_division.setdefault(str(item["division"]), []).append(str(item["season"]))
        expected_rows[(str(item["division"]), str(item["season"]))] = int(item["row_count"])
    for division in sorted(seasons_by_division):
        seasons = sorted(set(seasons_by_division[division]))
        season_args = [
            f"{season_start_year(season)}-{season_start_year(season) + 1}"
            for season in seasons
        ]
        spec = LEAGUES[division]
        reader = CachedMatchHistory(
            leagues=[spec.canonical_name],
            seasons=season_args,
            no_cache=False,
            no_store=False,
            data_dir=soccerdata_cache,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            frame = reader.read_games().reset_index().copy()
        frame["division"] = division
        frames.append((division, frame))
        actual_by_season = {str(key): int(value) for key, value in frame.groupby("season").size().items()}
        expected_by_season = {
            season: normalization_stats[(division, season)]["valid_match_rows"]
            for season in seasons
        }
        raw_by_season = {season: expected_rows[(division, season)] for season in seasons}
        normalization_by_season = {
            season: normalization_stats[(division, season)] for season in seasons
        }
        validation["divisions"][division] = {
            "seasons": seasons,
            "raw_rows": raw_by_season,
            "expected_valid_rows": expected_by_season,
            "soccerdata_rows": actual_by_season,
            "normalization": normalization_by_season,
            "row_counts_match": expected_by_season == actual_by_season,
        }
    validation["all_row_counts_match"] = all(
        item["row_counts_match"] for item in validation["divisions"].values()
    )
    return frames, validation


def safe_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def valid_price(value: Any) -> float | None:
    number = safe_float(value)
    if number is None or number <= 1.0 or number >= 1000.0:
        return None
    return number


def valid_line(value: Any, *, minimum: float = -5.0, maximum: float = 5.0) -> float | None:
    number = safe_float(value)
    if number is None or number < minimum or number > maximum:
        return None
    rounded = round(number * 4.0) / 4.0
    return rounded if abs(number - rounded) < 1e-6 else None


def extract_wdl_quotes(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    columns = {str(column) for column in row.keys()}
    quotes: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for home_column in sorted(columns):
        close_match = re.fullmatch(r"(.+)CH", home_column)
        if close_match:
            prefix = close_match.group(1)
            draw_column, away_column, phase = f"{prefix}CD", f"{prefix}CA", "close"
        else:
            early_match = re.fullmatch(r"(.+)H", home_column)
            if not early_match or home_column.endswith("AHH"):
                continue
            prefix = early_match.group(1)
            draw_column, away_column, phase = f"{prefix}D", f"{prefix}A", "early"
        if draw_column not in columns or away_column not in columns:
            continue
        key = (phase, prefix)
        if key in seen:
            continue
        prices = tuple(valid_price(row.get(column)) for column in (home_column, draw_column, away_column))
        if any(price is None for price in prices):
            continue
        seen.add(key)
        quotes.append(
            {
                "market_type": "wdl",
                "phase": phase,
                "bookmaker": prefix,
                "line": 0.0,
                "home_odds": prices[0],
                "draw_odds": prices[1],
                "away_odds": prices[2],
                "over_odds": None,
                "under_odds": None,
                "source_columns": json.dumps([home_column, draw_column, away_column]),
            }
        )
    return quotes


def extract_totals_quotes(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    columns = {str(column) for column in row.keys()}
    quotes: list[dict[str, Any]] = []
    for over_column in sorted(column for column in columns if ">" in column):
        match = re.fullmatch(r"(.+?)(C)?>(\d+(?:\.\d+)?)", over_column)
        if not match:
            continue
        prefix, close_marker, line_text = match.groups()
        under_column = f"{prefix}{close_marker or ''}<{line_text}"
        if under_column not in columns:
            continue
        over_odds, under_odds = valid_price(row.get(over_column)), valid_price(row.get(under_column))
        if over_odds is None or under_odds is None:
            continue
        quotes.append(
            {
                "market_type": "totals",
                "phase": "close" if close_marker else "early",
                "bookmaker": prefix,
                "line": float(line_text),
                "home_odds": None,
                "draw_odds": None,
                "away_odds": None,
                "over_odds": over_odds,
                "under_odds": under_odds,
                "source_columns": json.dumps([over_column, under_column]),
            }
        )
    return quotes


def extract_handicap_quotes(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    columns = {str(column) for column in row.keys()}
    quotes: list[dict[str, Any]] = []
    for home_column in sorted(column for column in columns if column.endswith("AHH")):
        prefix = home_column[:-3]
        away_column = f"{prefix}AHA"
        if away_column not in columns:
            continue
        is_close = prefix.endswith("C") and "AHCh" in columns
        bookmaker = prefix[:-1] if is_close else prefix
        if is_close:
            line_column = "AHCh"
        elif f"{bookmaker}AH" in columns:
            line_column = f"{bookmaker}AH"
        elif bookmaker.startswith("Bb") and "BbAHh" in columns:
            line_column = "BbAHh"
        else:
            line_column = "AHh"
        line = valid_line(row.get(line_column)) if line_column in columns else None
        home_odds, away_odds = valid_price(row.get(home_column)), valid_price(row.get(away_column))
        if line is None or home_odds is None or away_odds is None:
            continue
        quotes.append(
            {
                "market_type": "asian_handicap",
                "phase": "close" if is_close else "early",
                "bookmaker": bookmaker,
                "line": line,
                "home_odds": home_odds,
                "draw_odds": None,
                "away_odds": away_odds,
                "over_odds": None,
                "under_odds": None,
                "source_columns": json.dumps([line_column, home_column, away_column]),
            }
        )
    return quotes


def extract_market_quotes(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    return extract_wdl_quotes(row) + extract_totals_quotes(row) + extract_handicap_quotes(row)


def select_quote(
    quotes: Iterable[Mapping[str, Any]],
    market_type: str,
    phase: str,
) -> Mapping[str, Any] | None:
    candidates = [quote for quote in quotes if quote["market_type"] == market_type and quote["phase"] == phase]
    for bookmaker in PREFERRED_BOOKMAKERS:
        for quote in candidates:
            if quote["bookmaker"] == bookmaker:
                return quote
    return candidates[0] if candidates else None


def make_match_id(division: str, season: str, match_date: str, home_team: str, away_team: str) -> str:
    raw = "|".join(("football-data", division, season, match_date, home_team, away_team))
    return "fd_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _integer(value: Any) -> int | None:
    number = safe_float(value)
    return int(number) if number is not None and float(number).is_integer() else None


def _date_text(value: Any) -> tuple[str, str]:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Match date is missing")
    return timestamp.date().isoformat(), timestamp.isoformat(sep=" ")


def build_training_example(
    match: Mapping[str, Any],
    quotes: Sequence[Mapping[str, Any]],
    phase: str,
) -> dict[str, Any] | None:
    handicap = select_quote(quotes, "asian_handicap", phase)
    if handicap is None or match["home_goals"] is None or match["away_goals"] is None:
        return None
    wdl = select_quote(quotes, "wdl", phase)
    totals = select_quote(quotes, "totals", phase)
    early_handicap = select_quote(quotes, "asian_handicap", "early")
    early_wdl = select_quote(quotes, "wdl", "early")
    early_totals = select_quote(quotes, "totals", "early")
    home_state = settlement_state(
        int(match["home_goals"]),
        int(match["away_goals"]),
        handicap["line"],
        "home",
    )

    def field(quote: Mapping[str, Any] | None, key: str) -> Any:
        return quote.get(key) if quote else None

    return {
        "match_id": match["match_id"],
        "phase": phase,
        "division": match["division"],
        "league": match["league"],
        "is_core": match["is_core"],
        "season": match["season"],
        "match_date": match["match_date"],
        "kickoff_at_local": match["kickoff_at_local"],
        "home_team": match["home_team"],
        "away_team": match["away_team"],
        "home_goals": match["home_goals"],
        "away_goals": match["away_goals"],
        "goal_difference": int(match["home_goals"]) - int(match["away_goals"]),
        "handicap_bookmaker": handicap["bookmaker"],
        "handicap_line": handicap["line"],
        "handicap_home_odds": handicap["home_odds"],
        "handicap_away_odds": handicap["away_odds"],
        "home_settlement_state": home_state,
        "away_settlement_state": STATE_COMPLEMENT[home_state],
        "home_label": STATE_INDEX[home_state],
        "wdl_bookmaker": field(wdl, "bookmaker"),
        "wdl_home_odds": field(wdl, "home_odds"),
        "wdl_draw_odds": field(wdl, "draw_odds"),
        "wdl_away_odds": field(wdl, "away_odds"),
        "totals_bookmaker": field(totals, "bookmaker"),
        "totals_line": field(totals, "line"),
        "totals_over_odds": field(totals, "over_odds"),
        "totals_under_odds": field(totals, "under_odds"),
        "early_handicap_line": field(early_handicap, "line"),
        "early_handicap_home_odds": field(early_handicap, "home_odds"),
        "early_handicap_away_odds": field(early_handicap, "away_odds"),
        "early_wdl_home_odds": field(early_wdl, "home_odds"),
        "early_wdl_draw_odds": field(early_wdl, "draw_odds"),
        "early_wdl_away_odds": field(early_wdl, "away_odds"),
        "early_totals_line": field(early_totals, "line"),
        "early_totals_over_odds": field(early_totals, "over_odds"),
        "early_totals_under_odds": field(early_totals, "under_odds"),
    }


SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE source_files (
    division TEXT NOT NULL,
    season TEXT NOT NULL,
    source_url TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    byte_count INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    columns_json TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    PRIMARY KEY (division, season)
);

CREATE TABLE matches (
    match_id TEXT PRIMARY KEY,
    division TEXT NOT NULL,
    league TEXT NOT NULL,
    is_core INTEGER NOT NULL,
    season TEXT NOT NULL,
    match_date TEXT NOT NULL,
    kickoff_at_local TEXT NOT NULL,
    kickoff_time_known INTEGER NOT NULL,
    timezone TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    result TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    source_file_sha256 TEXT NOT NULL,
    UNIQUE (division, season, match_date, home_team, away_team)
);

CREATE TABLE market_quotes (
    quote_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    market_type TEXT NOT NULL,
    phase TEXT NOT NULL,
    bookmaker TEXT NOT NULL,
    line REAL,
    home_odds REAL,
    draw_odds REAL,
    away_odds REAL,
    over_odds REAL,
    under_odds REAL,
    source_columns TEXT NOT NULL,
    FOREIGN KEY (match_id) REFERENCES matches(match_id),
    UNIQUE (match_id, market_type, phase, bookmaker, line)
);

CREATE TABLE handicap_training_examples (
    match_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    division TEXT NOT NULL,
    league TEXT NOT NULL,
    is_core INTEGER NOT NULL,
    season TEXT NOT NULL,
    match_date TEXT NOT NULL,
    kickoff_at_local TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_goals INTEGER NOT NULL,
    away_goals INTEGER NOT NULL,
    goal_difference INTEGER NOT NULL,
    handicap_bookmaker TEXT NOT NULL,
    handicap_line REAL NOT NULL,
    handicap_home_odds REAL NOT NULL,
    handicap_away_odds REAL NOT NULL,
    home_settlement_state TEXT NOT NULL,
    away_settlement_state TEXT NOT NULL,
    home_label INTEGER NOT NULL,
    wdl_bookmaker TEXT,
    wdl_home_odds REAL,
    wdl_draw_odds REAL,
    wdl_away_odds REAL,
    totals_bookmaker TEXT,
    totals_line REAL,
    totals_over_odds REAL,
    totals_under_odds REAL,
    early_handicap_line REAL,
    early_handicap_home_odds REAL,
    early_handicap_away_odds REAL,
    early_wdl_home_odds REAL,
    early_wdl_draw_odds REAL,
    early_wdl_away_odds REAL,
    early_totals_line REAL,
    early_totals_over_odds REAL,
    early_totals_under_odds REAL,
    PRIMARY KEY (match_id, phase),
    FOREIGN KEY (match_id) REFERENCES matches(match_id)
);

CREATE INDEX idx_matches_season_division ON matches(season, division, match_date);
CREATE INDEX idx_quotes_market_phase ON market_quotes(market_type, phase, match_id);
CREATE INDEX idx_examples_phase_season ON handicap_training_examples(phase, season, is_core);
"""


def _insert_source_files(conn: sqlite3.Connection, files: Sequence[Mapping[str, Any]], retrieved_at: str) -> None:
    conn.executemany(
        """
        INSERT INTO source_files (
            division, season, source_url, relative_path, sha256,
            byte_count, row_count, columns_json, retrieved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                item["division"],
                item["season"],
                item["url"],
                item["relative_path"],
                item["sha256"],
                item["bytes"],
                item["row_count"],
                json.dumps(item["columns"]),
                retrieved_at,
            )
            for item in files
        ],
    )


def _export_query_to_parquet(
    conn: sqlite3.Connection,
    query: str,
    output: Path,
    *,
    chunksize: int = 100_000,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    table_match = re.search(r"\bFROM\s+([A-Za-z_][A-Za-z0-9_]*)", query, re.IGNORECASE)
    if table_match is None:
        raise ValueError(f"Cannot infer SQLite table from query: {query}")
    table_name = table_match.group(1)
    sqlite_columns = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    type_map = {
        "INTEGER": pa.int64(),
        "REAL": pa.float64(),
        "BLOB": pa.binary(),
    }
    arrow_schema = pa.schema(
        [
            pa.field(str(column[1]), type_map.get(str(column[2]).upper(), pa.string()))
            for column in sqlite_columns
        ]
    )
    writer: pq.ParquetWriter | None = None
    try:
        for chunk in pd.read_sql_query(query, conn, chunksize=chunksize):
            table = pa.Table.from_pandas(
                chunk,
                schema=arrow_schema,
                preserve_index=False,
                safe=False,
            )
            if writer is None:
                writer = pq.ParquetWriter(output, arrow_schema, compression="zstd")
            writer.write_table(table)
        if writer is None:
            pq.write_table(pa.Table.from_batches([], schema=arrow_schema), output, compression="zstd")
    finally:
        if writer is not None:
            writer.close()


def build_store(
    paths: TrainingPaths,
    divisions: Sequence[str] | None = None,
    seasons: Sequence[str] | None = None,
) -> dict[str, Any]:
    paths.ensure()
    files = available_files(paths, divisions, seasons)
    if not files:
        raise ValueError("No downloaded source files matched the requested build scope")
    source_file_map = {(item["division"], item["season"]): item for item in files}
    source_columns = {
        (item["division"], item["season"]): set(item["columns"])
        for item in files
    }
    frames, soccerdata_validation = load_source_frames(paths, files)
    validation_path = paths.reports / "soccerdata_validation.json"
    validation_path.write_text(
        json.dumps(soccerdata_validation, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    if not soccerdata_validation["all_row_counts_match"]:
        raise ValueError(f"soccerdata row-count validation failed; see {validation_path}")

    temporary = paths.store.with_suffix(paths.store.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    conn = sqlite3.connect(temporary)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(SCHEMA)
        _insert_source_files(conn, files, load_manifest(paths)["generated_at"])
        total_matches = 0
        total_quotes = 0
        total_examples = 0
        for division, frame in frames:
            spec = LEAGUES[division]
            match_rows: list[tuple[Any, ...]] = []
            quote_rows: list[tuple[Any, ...]] = []
            example_rows: list[dict[str, Any]] = []
            for source_row in frame.to_dict(orient="records"):
                season = str(source_row["season"])
                match_date, kickoff = _date_text(source_row["date"])
                home_team = str(source_row["home_team"]).strip()
                away_team = str(source_row["away_team"]).strip()
                match_id = make_match_id(division, season, match_date, home_team, away_team)
                home_goals, away_goals = _integer(source_row.get("FTHG")), _integer(source_row.get("FTAG"))
                source_file = source_file_map[(division, season)]
                match = {
                    "match_id": match_id,
                    "division": division,
                    "league": spec.canonical_name,
                    "is_core": int(spec.core),
                    "season": season,
                    "match_date": match_date,
                    "kickoff_at_local": kickoff,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                }
                result = str(source_row.get("FTR") or "") if home_goals is not None else ""
                match_rows.append(
                    (
                        match_id,
                        division,
                        spec.canonical_name,
                        int(spec.core),
                        season,
                        match_date,
                        kickoff,
                        int("Time" in source_columns[(division, season)]),
                        spec.timezone,
                        home_team,
                        away_team,
                        home_goals,
                        away_goals,
                        result,
                        str(source_row.get("game") or ""),
                        source_file["sha256"],
                    )
                )
                quotes = extract_market_quotes(source_row)
                quote_rows.extend(
                    (
                        match_id,
                        quote["market_type"],
                        quote["phase"],
                        quote["bookmaker"],
                        quote["line"],
                        quote["home_odds"],
                        quote["draw_odds"],
                        quote["away_odds"],
                        quote["over_odds"],
                        quote["under_odds"],
                        quote["source_columns"],
                    )
                    for quote in quotes
                )
                for phase in ("early", "close"):
                    example = build_training_example(match, quotes, phase)
                    if example is not None:
                        example_rows.append(example)
            conn.executemany(
                """
                INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                match_rows,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO market_quotes (
                    match_id, market_type, phase, bookmaker, line,
                    home_odds, draw_odds, away_odds, over_odds, under_odds, source_columns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                quote_rows,
            )
            if example_rows:
                columns = list(example_rows[0])
                placeholders = ", ".join("?" for _ in columns)
                conn.executemany(
                    f"INSERT INTO handicap_training_examples ({', '.join(columns)}) VALUES ({placeholders})",
                    [tuple(row[column] for column in columns) for row in example_rows],
                )
            conn.commit()
            total_matches += len(match_rows)
            total_quotes += len(quote_rows)
            total_examples += len(example_rows)
            print(
                f"build division={division} matches={len(match_rows)} quotes={len(quote_rows)} examples={len(example_rows)}",
                flush=True,
            )
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.commit()
        report = build_report(conn, files, soccerdata_validation)
        report["inserted"] = {
            "matches": total_matches,
            "market_quotes": total_quotes,
            "handicap_training_examples": total_examples,
        }
        paths.reports.mkdir(parents=True, exist_ok=True)
        (paths.reports / "training_store_report.json").write_text(
            json.dumps(report, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        _export_query_to_parquet(conn, "SELECT * FROM matches ORDER BY match_date, match_id", paths.parquet / "matches.parquet")
        _export_query_to_parquet(
            conn,
            "SELECT * FROM market_quotes ORDER BY match_id, market_type, phase, bookmaker",
            paths.parquet / "market_quotes.parquet",
        )
        _export_query_to_parquet(
            conn,
            "SELECT * FROM handicap_training_examples ORDER BY match_date, match_id, phase",
            paths.parquet / "handicap_training_examples.parquet",
        )
    finally:
        conn.close()
    os.replace(temporary, paths.store)
    return report


def build_report(
    conn: sqlite3.Connection,
    files: Sequence[Mapping[str, Any]],
    soccerdata_validation: Mapping[str, Any],
) -> dict[str, Any]:
    conn.row_factory = sqlite3.Row

    def rows(query: str) -> list[dict[str, Any]]:
        return [dict(row) for row in conn.execute(query).fetchall()]

    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "source_file_count": len(files),
        "source_file_sha256": hashlib.sha256(
            "".join(sorted(str(item["sha256"]) for item in files)).encode("ascii")
        ).hexdigest(),
        "soccerdata_validation": soccerdata_validation,
        "matches": rows(
            "SELECT COUNT(*) AS count, SUM(is_core) AS core_count, MIN(match_date) AS first_date, MAX(match_date) AS last_date FROM matches"
        )[0],
        "quotes_by_market_phase": rows(
            "SELECT market_type, phase, COUNT(*) AS quote_count, COUNT(DISTINCT match_id) AS match_count "
            "FROM market_quotes GROUP BY market_type, phase ORDER BY market_type, phase"
        ),
        "examples_by_phase": rows(
            "SELECT phase, COUNT(*) AS example_count, SUM(is_core) AS core_count, "
            "MIN(match_date) AS first_date, MAX(match_date) AS last_date "
            "FROM handicap_training_examples GROUP BY phase ORDER BY phase"
        ),
        "core_examples_by_division": rows(
            "SELECT division, phase, COUNT(*) AS example_count FROM handicap_training_examples "
            "WHERE is_core = 1 GROUP BY division, phase ORDER BY division, phase"
        ),
        "settlement_states": rows(
            "SELECT phase, home_settlement_state, COUNT(*) AS count FROM handicap_training_examples "
            "GROUP BY phase, home_settlement_state ORDER BY phase, home_settlement_state"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the auditable Football-Data training store.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download")
    download.add_argument("--division", action="append", choices=ALL_DIVISIONS)
    download.add_argument("--season", action="append")
    download.add_argument("--start-year", type=int, default=1993)
    download.add_argument("--end-year", type=int)
    download.add_argument("--workers", type=int, default=6)

    build = subparsers.add_parser("build")
    build.add_argument("--division", action="append", choices=ALL_DIVISIONS)
    build.add_argument("--season", action="append")

    all_command = subparsers.add_parser("all")
    all_command.add_argument("--division", action="append", choices=ALL_DIVISIONS)
    all_command.add_argument("--season", action="append")
    all_command.add_argument("--start-year", type=int, default=1993)
    all_command.add_argument("--end-year", type=int)
    all_command.add_argument("--workers", type=int, default=6)
    return parser.parse_args()


def _requested_seasons(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(args.season) if args.season else complete_season_codes(args.start_year, args.end_year)


def main() -> int:
    args = parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    divisions = tuple(args.division or ALL_DIVISIONS)
    if args.command == "download":
        manifest = download_football_data(paths, divisions, _requested_seasons(args), workers=args.workers)
        print(json.dumps(manifest["summary"], sort_keys=True))
        return 0
    if args.command == "build":
        report = build_store(paths, divisions, args.season)
        print(json.dumps(report["matches"], sort_keys=True))
        return 0
    manifest = download_football_data(paths, divisions, _requested_seasons(args), workers=args.workers)
    if manifest["summary"].get("error") or manifest["summary"].get("invalid_cached"):
        raise SystemExit("Download completed with errors; inspect the manifest before building")
    report = build_store(paths, divisions, args.season)
    print(json.dumps({"download": manifest["summary"], "matches": report["matches"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
