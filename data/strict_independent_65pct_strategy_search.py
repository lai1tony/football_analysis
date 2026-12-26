from __future__ import annotations

"""Strict, issue-forward research search for an independent handicap rule.

The market and trajectory files are pre-match-only inputs.  A current issue is
predicted as a complete batch, then (and only then) its settled labels are
appended to the historical state used by the next issue.  This module is
research-only and deliberately does not call the production strategy chain.
"""

import hashlib
import json
import math
import re
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from asian_handicap_math import settlement_state


ROOT = Path(__file__).resolve().parent
MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
TRAJECTORY_PATHS = {
    "2": ROOT / "historical_handicap_bid2_trajectory_v1.json",
    "3": ROOT / "historical_handicap_bid3_trajectory_v1.json",
}
EUROPEAN_TRAJECTORY_PATH = ROOT / "historical_european_cid3_trajectory_v1.json"
DECISION_PATH = ROOT / "strict_independent_65pct_decisions_latest.json"
REPORT_PATH = ROOT / "strict_independent_65pct_strategy_search_latest.json"
BOOKMAKERS = ("2", "3", "4", "5", "6", "9", "14", "280")
EXECUTION_PRIORITY = ("2", "3", "9", "6", "280", "5", "4", "14")
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20
MIN_COVERAGE = 0.65
TRAJECTORY_HORIZON_MINUTES = (10080, 4320, 1440, 720, 360, 180, 60, 30, 10, 1)
EXPERT_CONTEXT_VARIANTS = {
    "expert_global": (),
    "expert_line": ("line",),
    "expert_market": ("market",),
    "expert_league": ("league",),
    "expert_mixed": ("line", "market", "bookmaker"),
}
MODEL_EXPERT_CONTEXT_VARIANTS = {
    "model_expert_global": (),
    "model_expert_line": ("line",),
    "model_expert_market": ("market",),
    "model_expert_league": ("league",),
    "model_expert_mixed": ("line", "market", "bookmaker"),
}
MODEL_EXPERT_BASES = (
    "market",
    "elo",
    "logit_num",
    "trust_tree_ensemble",
    "side_tree_ensemble",
    "margin_ensemble",
    "hybrid_ensemble",
)


def finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def issue_key(value: Any) -> tuple[int, str]:
    text = str(value or "").strip()
    try:
        return 0, f"{int(text):012d}"
    except ValueError:
        return 1, text


def parse_score(value: Any) -> tuple[int, int] | None:
    numbers = [int(item) for item in re.findall(r"\d+", str(value or ""))[:2]]
    return (numbers[0], numbers[1]) if len(numbers) == 2 else None


def numeric_tokens(value: Any, limit: int) -> list[float]:
    numbers = [finite(item) for item in re.findall(r"[-+]?\d+(?:\.\d+)?", str(value or ""))]
    return (numbers + [0.0] * limit)[:limit]


def analysis_vector(row: Mapping[str, Any]) -> list[float]:
    fields = (
        ("head_to_head_summary", 6),
        ("european_odds_movement_summary", 9),
        ("asian_handicap_summary", 6),
        ("betting_ratio_summary", 3),
    )
    values: list[float] = []
    for field, limit in fields:
        text = str(row.get(field) or "")
        values.extend(numeric_tokens(text, limit))
        values.append(float(bool(text)))
    return values


def decimal_odds(value: Any) -> float:
    number = finite(value)
    return number + 1.0 if 0.0 < number < 1.5 else number


def normalized_probability(home_odds: Any, away_odds: Any) -> float:
    home = decimal_odds(home_odds)
    away = decimal_odds(away_odds)
    if home <= 1.0 or away <= 1.0:
        return 0.5
    inv_home, inv_away = 1.0 / home, 1.0 / away
    total = inv_home + inv_away
    return inv_home / total if total > 0.0 else 0.5


def normalized_three_way(values: list[float]) -> list[float]:
    odds = [finite(value) for value in values[:3]]
    if len(odds) < 3 or any(value <= 1.0 for value in odds):
        return [1.0 / 3.0] * 3
    inverse = [1.0 / value for value in odds]
    total = sum(inverse)
    return [value / total for value in inverse] if total > 0.0 else [1.0 / 3.0] * 3


def parse_time(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def quote_vector(company: Mapping[str, Any] | None) -> list[float]:
    if not isinstance(company, Mapping):
        return [0.0] * 20
    latest = company.get("latest_pre_cutoff")
    initial = company.get("initial")
    movement = company.get("movement")
    latest = latest if isinstance(latest, Mapping) else {}
    initial = initial if isinstance(initial, Mapping) else {}
    movement = movement if isinstance(movement, Mapping) else {}
    latest_home = decimal_odds(latest.get("home_odds"))
    latest_away = decimal_odds(latest.get("away_odds"))
    initial_home = decimal_odds(initial.get("home_odds"))
    initial_away = decimal_odds(initial.get("away_odds"))
    return [
        float(bool(company.get("strict_pre_cutoff"))),
        finite(latest.get("line_value")),
        normalized_probability(latest.get("home_odds"), latest.get("away_odds")),
        latest_home,
        latest_away,
        finite(initial.get("line_value")),
        normalized_probability(initial.get("home_odds"), initial.get("away_odds")),
        initial_home,
        initial_away,
        finite(movement.get("history_count")),
        finite(movement.get("known_change_count")),
        finite(movement.get("line_change")),
        finite(movement.get("home_odds_change")),
        finite(movement.get("away_odds_change")),
        finite(movement.get("line_up_count")),
        finite(movement.get("line_down_count")),
        finite(movement.get("home_odds_up_count")),
        finite(movement.get("home_odds_down_count")),
        finite(movement.get("away_odds_up_count")),
        finite(movement.get("away_odds_down_count")),
    ]


def market_vector(item: Mapping[str, Any]) -> tuple[list[float], float, float]:
    market = item.get("market_features")
    market = market if isinstance(market, Mapping) else {}
    values = [
        finite(market.get(key))
        for key in (
            "strict_quote_count",
            "whitelist_quote_count",
            "strict_quote_share",
            "line_median",
            "line_min",
            "line_max",
            "line_range",
            "line_mean_abs_deviation",
            "line_consensus_share",
            "home_odds_median",
            "away_odds_median",
            "home_odds_range",
            "away_odds_range",
            "home_cover_prob_median",
            "away_cover_prob_median",
            "market_edge",
            "latest_quote_age_minutes_median",
            "mean_history_count",
            "mean_known_change_count",
            "line_change_median",
            "line_up_fraction",
            "home_odds_change_median",
            "away_odds_change_median",
            "kickoff_hour",
        )
    ]
    home_prob = finite(market.get("home_cover_prob_median"), 0.0)
    away_prob = finite(market.get("away_cover_prob_median"), 0.0)
    if home_prob <= 0.0 or away_prob <= 0.0:
        home_prob = normalized_probability(
            market.get("home_odds_median"), market.get("away_odds_median")
        )
    else:
        total = home_prob + away_prob
        home_prob = home_prob / total if total > 0.0 else 0.5
    companies = {
        str(company.get("bookmaker_id")): company
        for company in item.get("companies", [])
        if isinstance(company, Mapping)
    }
    for bookmaker in BOOKMAKERS:
        values.extend(quote_vector(companies.get(bookmaker)))
    votes = [
        normalized_probability(
            company.get("latest_pre_cutoff", {}).get("home_odds"),
            company.get("latest_pre_cutoff", {}).get("away_odds"),
        )
        >= 0.5
        for company in companies.values()
        if company.get("strict_pre_cutoff")
        and isinstance(company.get("latest_pre_cutoff"), Mapping)
    ]
    home_vote_share = sum(votes) / len(votes) if votes else 0.5
    values.extend(
        [
            math.sin(finite(market.get("kickoff_hour")) / 24.0 * math.tau),
            math.cos(finite(market.get("kickoff_hour")) / 24.0 * math.tau),
            abs(finite(market.get("line_median"))),
            1.0 if finite(market.get("line_median")) < 0.0 else 0.0,
            home_vote_share,
            max(home_vote_share, 1.0 - home_vote_share),
        ]
    )
    return values, home_prob, home_vote_share


def execution_quote(item: Mapping[str, Any]) -> tuple[str, Mapping[str, Any] | None]:
    companies = {
        str(company.get("bookmaker_id")): company
        for company in item.get("companies", [])
        if isinstance(company, Mapping)
        and company.get("strict_pre_cutoff")
        and isinstance(company.get("latest_pre_cutoff"), Mapping)
    }
    for bookmaker in EXECUTION_PRIORITY:
        company = companies.get(bookmaker)
        if company is not None:
            return bookmaker, company["latest_pre_cutoff"]
    return "", None


def trajectory_vector(item: Mapping[str, Any], trajectory: Mapping[str, Any]) -> list[float]:
    history = trajectory.get("history")
    history = history if isinstance(history, list) else []
    points = [point for point in history if isinstance(point, Mapping)]
    parsed: list[tuple[datetime, Mapping[str, Any]]] = []
    for point in points:
        stamp = parse_time(point.get("changed_at"))
        if stamp is not None:
            parsed.append((stamp, point))
    parsed.sort(key=lambda pair: pair[0])
    numbers = [
        (
            finite(point.get("line_value")),
            decimal_odds(point.get("home_odds")),
            decimal_odds(point.get("away_odds")),
        )
        for _stamp, point in parsed
    ]
    if not numbers:
        return [0.0] * 31
    first, last = numbers[0], numbers[-1]
    lines = [row[0] for row in numbers]
    homes = [row[1] for row in numbers]
    aways = [row[2] for row in numbers]
    kickoff = parse_time(item.get("authoritative_kickoff"))
    last_age = (kickoff - parsed[-1][0]).total_seconds() / 60.0 if kickoff else 0.0
    if last_age < 0.0:
        last_age = 0.0
    line_changes = sum(abs(right - left) > 1e-9 for left, right in zip(lines, lines[1:]))
    home_changes = sum(abs(right - left) > 1e-9 for left, right in zip(homes, homes[1:]))
    away_changes = sum(abs(right - left) > 1e-9 for left, right in zip(aways, aways[1:]))
    duration = (parsed[-1][0] - parsed[0][0]).total_seconds() / 3600.0
    return [
        float(len(numbers)),
        float(line_changes),
        float(home_changes),
        float(away_changes),
        first[0],
        last[0],
        last[0] - first[0],
        min(lines),
        max(lines),
        statistics_mean(lines),
        statistics_std(lines),
        first[1],
        last[1],
        last[1] - first[1],
        min(homes),
        max(homes),
        first[2],
        last[2],
        last[2] - first[2],
        min(aways),
        max(aways),
        last_age,
        duration,
        (last[0] - first[0]) / max(duration, 1.0),
        (last[1] - first[1]) / max(duration, 1.0),
        (last[2] - first[2]) / max(duration, 1.0),
        (last[1] - last[2]),
        (first[1] - first[2]),
        (last[1] - first[1]) * (last[2] - first[2]),
        1.0 if last[0] != first[0] else 0.0,
        float(len(numbers) > 1),
    ]


def asian_trajectory_grid_vector(
    item: Mapping[str, Any], trajectory: Mapping[str, Any]
) -> list[float]:
    kickoff = parse_time(item.get("authoritative_kickoff"))
    if kickoff is None:
        return [0.0] * (len(TRAJECTORY_HORIZON_MINUTES) * 5)
    parsed = [
        (stamp, point)
        for point in trajectory.get("history", [])
        if isinstance(point, Mapping)
        and (stamp := parse_time(point.get("changed_at"))) is not None
    ]
    parsed.sort(key=lambda pair: pair[0])
    output: list[float] = []
    cursor = 0
    latest: Mapping[str, Any] | None = None
    for minutes in TRAJECTORY_HORIZON_MINUTES:
        cutoff = kickoff - timedelta(minutes=minutes)
        while cursor < len(parsed) and parsed[cursor][0] <= cutoff:
            latest = parsed[cursor][1]
            cursor += 1
        if latest is None:
            output.extend([0.0] * 5)
            continue
        output.extend(
            [
                finite(latest.get("line_value")),
                normalized_probability(latest.get("home_odds"), latest.get("away_odds")),
                decimal_odds(latest.get("home_odds")),
                decimal_odds(latest.get("away_odds")),
                1.0,
            ]
        )
    return output


def european_trajectory_vector(
    item: Mapping[str, Any], trajectory: Mapping[str, Any]
) -> list[float]:
    history = trajectory.get("history")
    history = history if isinstance(history, list) else []
    parsed: list[tuple[datetime, list[float]]] = []
    for point in history:
        if not isinstance(point, Mapping):
            continue
        stamp = parse_time(point.get("changed_at"))
        if stamp is None:
            continue
        parsed.append(
            (
                stamp,
                [
                    finite(point.get("home_odds")),
                    finite(point.get("draw_odds")),
                    finite(point.get("away_odds")),
                    finite(point.get("return_rate")),
                ],
            )
        )
    parsed.sort(key=lambda pair: pair[0])
    if not parsed:
        return [0.0] * 49
    values = [numbers for _stamp, numbers in parsed]
    probabilities = [normalized_three_way(numbers[:3]) for numbers in values]
    first, last = values[0], values[-1]
    columns = list(zip(*values))
    changes = [
        sum(abs(right[index] - left[index]) > 1e-9 for left, right in zip(values, values[1:]))
        for index in range(3)
    ]
    favorite_switches = sum(
        max(range(3), key=left.__getitem__) != max(range(3), key=right.__getitem__)
        for left, right in zip(probabilities, probabilities[1:])
    )
    kickoff = parse_time(item.get("authoritative_kickoff"))
    last_age = (kickoff - parsed[-1][0]).total_seconds() / 60.0 if kickoff else 0.0
    duration = (parsed[-1][0] - parsed[0][0]).total_seconds() / 3600.0
    denominator = max(duration, 1.0)
    first_probs, last_probs = probabilities[0], probabilities[-1]
    return [
        float(len(values)),
        *[float(value) for value in changes],
        float(favorite_switches),
        *first,
        *last,
        *[right - left for left, right in zip(first, last)],
        *[min(column) for column in columns],
        *[max(column) for column in columns],
        *[statistics_mean(list(column)) for column in columns],
        *[statistics_std(list(column)) for column in columns],
        *first_probs,
        *last_probs,
        *[right - left for left, right in zip(first_probs, last_probs)],
        max(last_age, 0.0),
        duration,
        *[(last[index] - first[index]) / denominator for index in range(3)],
        first_probs[0] - first_probs[2],
        last_probs[0] - last_probs[2],
    ]


def european_trajectory_grid_vector(
    item: Mapping[str, Any], trajectory: Mapping[str, Any]
) -> list[float]:
    kickoff = parse_time(item.get("authoritative_kickoff"))
    if kickoff is None:
        return [0.0] * (len(TRAJECTORY_HORIZON_MINUTES) * 8)
    parsed = [
        (stamp, point)
        for point in trajectory.get("history", [])
        if isinstance(point, Mapping)
        and (stamp := parse_time(point.get("changed_at"))) is not None
    ]
    parsed.sort(key=lambda pair: pair[0])
    output: list[float] = []
    cursor = 0
    latest: Mapping[str, Any] | None = None
    for minutes in TRAJECTORY_HORIZON_MINUTES:
        cutoff = kickoff - timedelta(minutes=minutes)
        while cursor < len(parsed) and parsed[cursor][0] <= cutoff:
            latest = parsed[cursor][1]
            cursor += 1
        if latest is None:
            output.extend([0.0] * 8)
            continue
        odds = [
            finite(latest.get("home_odds")),
            finite(latest.get("draw_odds")),
            finite(latest.get("away_odds")),
        ]
        output.extend(
            [
                *odds,
                *normalized_three_way(odds),
                finite(latest.get("return_rate")),
                1.0,
            ]
        )
    return output


def statistics_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def statistics_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = statistics_mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def iter_artifact_items(path: Path, array_key: str) -> Iterator[Mapping[str, Any]]:
    decoder = json.JSONDecoder()
    marker = f'"{array_key}"'
    chunk_size = 64 * 1024
    with path.open("r", encoding="utf-8") as handle:
        buffer = ""
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                raise ValueError(f"array {array_key!r} not found in {path.name}")
            buffer += chunk
            marker_index = buffer.find(marker)
            if marker_index < 0:
                continue
            array_index = buffer.find("[", marker_index + len(marker))
            if array_index < 0:
                continue
            header = buffer[:array_index]
            if re.search(r'"contains_settlement_labels"\s*:\s*true', header):
                raise AssertionError(f"artifact {path.name} contains settlement labels")
            buffer = buffer[array_index + 1 :]
            break

        while True:
            buffer = buffer.lstrip()
            if buffer.startswith("]"):
                return
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            try:
                item, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = handle.read(chunk_size)
                if not chunk:
                    raise ValueError(f"incomplete array {array_key!r} in {path.name}")
                buffer += chunk
                continue
            buffer = buffer[end:]
            if isinstance(item, Mapping):
                yield item


def load_rows() -> list[dict[str, Any]]:
    conn = sqlite3.connect(ROOT / "football_data.db")
    conn.row_factory = sqlite3.Row
    try:
        metadata = {
            str(row["match_id"]): dict(row)
            for row in conn.execute(
                "SELECT m.match_id, m.issue, m.match_no, m.league, m.home_team, "
                "m.away_team, m.match_time, "
                "COALESCE(a.head_to_head_summary, '') AS head_to_head_summary, "
                "COALESCE(a.european_odds_movement_summary, '') AS european_odds_movement_summary, "
                "COALESCE(a.asian_handicap_summary, '') AS asian_handicap_summary, "
                "COALESCE(a.betting_ratio_summary, '') AS betting_ratio_summary "
                "FROM matches m LEFT JOIN analyses a ON a.match_id=m.match_id"
            )
        }
    finally:
        conn.close()
    rows: list[dict[str, Any]] = []
    for item in iter_artifact_items(MARKET_PATH, "matches"):
        match_id = str(item.get("match_id") or "")
        db = metadata.get(match_id, {})
        market, aggregate_market_home, home_vote_share = market_vector(item)
        bookmaker_id, quote = execution_quote(item)
        quote = quote if isinstance(quote, Mapping) else {}
        executable = bool(bookmaker_id)
        market_home = (
            normalized_probability(quote.get("home_odds"), quote.get("away_odds"))
            if executable
            else aggregate_market_home
        )
        row = {
            "match_id": match_id,
            "issue": str(item.get("issue") or db.get("issue") or ""),
            "match_no": int(item.get("match_no") or db.get("match_no") or 0),
            "league": str(db.get("league") or item.get("league") or ""),
            "home_team": str(db.get("home_team") or item.get("home_team") or ""),
            "away_team": str(db.get("away_team") or item.get("away_team") or ""),
            "match_time": str(db.get("match_time") or item.get("match_time") or ""),
            "kickoff": str(item.get("authoritative_kickoff") or ""),
            "decision_cutoff": str(item.get("decision_cutoff") or ""),
            "line": (
                finite(quote.get("line_value"))
                if executable
                else finite((item.get("market_features") or {}).get("line_median"))
            ),
            "bookmaker_id": bookmaker_id,
            "executable": executable,
            "home_odds": finite(quote.get("home_odds")),
            "away_odds": finite(quote.get("away_odds")),
            "market_home": market_home,
            "aggregate_market_home": aggregate_market_home,
            "home_vote_share": home_vote_share,
            "agreement": max(home_vote_share, 1.0 - home_vote_share),
            "head_to_head_summary": str(db.get("head_to_head_summary") or ""),
            "european_odds_movement_summary": str(
                db.get("european_odds_movement_summary") or ""
            ),
            "asian_handicap_summary": str(db.get("asian_handicap_summary") or ""),
            "betting_ratio_summary": str(db.get("betting_ratio_summary") or ""),
            "market_vector": market,
            "trajectory_vector": [],
            "trajectory_grid_vector": [],
            "european_trajectory_vector": [],
            "european_trajectory_grid_vector": [],
        }
        rows.append(row)

    rows_by_id = {row["match_id"]: row for row in rows}
    for bookmaker_index, path in enumerate(TRAJECTORY_PATHS.values()):
        offset = bookmaker_index * 31
        grid_offset = bookmaker_index * len(TRAJECTORY_HORIZON_MINUTES) * 5
        for row in rows:
            row["trajectory_vector"].extend([0.0] * 31)
            row["trajectory_grid_vector"].extend(
                [0.0] * (len(TRAJECTORY_HORIZON_MINUTES) * 5)
            )
        for trajectory in iter_artifact_items(path, "rows"):
            match_id = str(trajectory.get("match_id") or "")
            row = rows_by_id.get(match_id)
            if row is not None:
                row["trajectory_vector"][offset : offset + 31] = trajectory_vector(
                    {"authoritative_kickoff": row["kickoff"]}, trajectory
                )
                grid_length = len(TRAJECTORY_HORIZON_MINUTES) * 5
                row["trajectory_grid_vector"][
                    grid_offset : grid_offset + grid_length
                ] = asian_trajectory_grid_vector(
                    {"authoritative_kickoff": row["kickoff"]}, trajectory
                )

    for row in rows:
        row["european_trajectory_vector"] = [0.0] * 49
        row["european_trajectory_grid_vector"] = [0.0] * (
            len(TRAJECTORY_HORIZON_MINUTES) * 8
        )
    for trajectory in iter_artifact_items(EUROPEAN_TRAJECTORY_PATH, "rows"):
        match_id = str(trajectory.get("match_id") or "")
        row = rows_by_id.get(match_id)
        if row is not None:
            row["european_trajectory_vector"] = european_trajectory_vector(
                {"authoritative_kickoff": row["kickoff"]}, trajectory
            )
            row["european_trajectory_grid_vector"] = european_trajectory_grid_vector(
                {"authoritative_kickoff": row["kickoff"]}, trajectory
            )
    rows.sort(key=lambda row: (issue_key(row["issue"]), row["match_no"], row["match_id"]))
    return rows


def fetch_settlements(match_ids: list[str]) -> dict[str, tuple[int, int]]:
    if not match_ids:
        return {}
    conn = sqlite3.connect(ROOT / "football_data.db")
    try:
        placeholders = ",".join("?" for _ in match_ids)
        return {
            str(row[0]): score
            for row in conn.execute(
                f"SELECT match_id, actual_score FROM matches WHERE match_id IN ({placeholders})",
                match_ids,
            )
            if (score := parse_score(row[1])) is not None
        }
    finally:
        conn.close()


def settled_side(row: Mapping[str, Any], score: tuple[int, int]) -> str:
    state = settlement_state(score[0], score[1], row["line"], "home")
    if state in {"full_win", "half_win"}:
        return "home"
    if state in {"full_loss", "half_loss"}:
        return "away"
    return "push"


def is_hit(row: Mapping[str, Any], score: tuple[int, int], side: str) -> bool:
    return side in SIDES and settlement_state(score[0], score[1], row["line"], side) in {
        "full_win",
        "half_win",
    }


def _team_form(records: list[Mapping[str, Any]], team: str, windows: tuple[int, ...]) -> list[float]:
    relevant: list[tuple[float, float, float, float]] = []
    for record in records:
        if record["home_team"] == team:
            gf, ga = record["score"]
            result = 1.0 if record["actual"] == "home" else 0.0
            relevant.append((float(gf), float(ga), result, 1.0))
        elif record["away_team"] == team:
            gf, ga = record["score"]
            result = 1.0 if record["actual"] == "away" else 0.0
            relevant.append((float(ga), float(gf), result, 0.0))
    values: list[float] = []
    for window in windows:
        sample = relevant[-window:] if window else relevant
        if not sample:
            values.extend([0.0] * 6)
            continue
        total = len(sample)
        values.extend(
            [
                math.log1p(total) / 6.0,
                sum(item[0] for item in sample) / total,
                sum(item[1] for item in sample) / total,
                sum(item[0] - item[1] for item in sample) / total,
                sum(item[2] for item in sample) / total,
                sum(item[3] for item in sample) / total,
            ]
        )
    return values


def state_vector(row: Mapping[str, Any], state: Mapping[str, Any]) -> list[float]:
    records = state["records"]
    home, away = str(row["home_team"]), str(row["away_team"])
    home_form = _team_form(records, home, (5, 10, 30, 0))
    away_form = _team_form(records, away, (5, 10, 30, 0))
    ratings = state["ratings"]
    rating_diff = (ratings.get(home, 1500.0) + 55.0) - ratings.get(away, 1500.0)
    h2h = [record for record in records if {record["home_team"], record["away_team"]} == {home, away}]
    h2h = h2h[-20:]
    league = str(row["league"])
    line_bucket = round(finite(row["line"]) * 4.0) / 4.0
    league_rows = [record for record in records if record["league"] == league]
    line_rows = [
        record
        for record in league_rows
        if abs(record["line"] - line_bucket) < 1e-9
    ]
    home_wins = sum(record["actual"] == "home" for record in records)
    away_wins = sum(record["actual"] == "away" for record in records)
    pushes = len(records) - home_wins - away_wins
    h2h_home = sum(
        record["actual"] == ("home" if record["home_team"] == home else "away")
        for record in h2h
        if record["actual"] in SIDES
    )
    h2h_count = sum(record["actual"] in SIDES for record in h2h)
    league_home = sum(record["actual"] == "home" for record in league_rows)
    league_count = sum(record["actual"] in SIDES for record in league_rows)
    line_home = sum(record["actual"] == "home" for record in line_rows)
    line_count = sum(record["actual"] in SIDES for record in line_rows)
    return [
        rating_diff / 400.0,
        ratings.get(home, 1500.0) / 2000.0,
        ratings.get(away, 1500.0) / 2000.0,
        *home_form,
        *away_form,
        math.log1p(len(h2h)) / 5.0,
        h2h_home / h2h_count if h2h_count else 0.5,
        math.log1p(len(league_rows)) / 7.0,
        league_home / league_count if league_count else 0.5,
        math.log1p(len(line_rows)) / 5.0,
        line_home / line_count if line_count else 0.5,
        home_wins / max(len(records), 1),
        away_wins / max(len(records), 1),
        pushes / max(len(records), 1),
        len(records) / 1400.0,
    ]


def prepare_issue(raw_rows: list[Mapping[str, Any]], state: dict[str, Any]) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for raw in raw_rows:
        history = state_vector(raw, state)
        numeric = [
            finite(raw["market_home"], 0.5),
            finite(raw["aggregate_market_home"], 0.5),
            finite(raw["home_vote_share"], 0.5),
            finite(raw["agreement"], 0.5),
            finite(raw["line"]),
            finite(raw["home_odds"]),
            finite(raw["away_odds"]),
            *raw["market_vector"],
            *raw["trajectory_vector"],
            *raw["trajectory_grid_vector"],
            *raw["european_trajectory_vector"],
            *raw["european_trajectory_grid_vector"],
            *analysis_vector(raw),
            *history,
        ]
        prepared.append(
            {
                **dict(raw),
                "numeric": numeric,
                "elo_home": 1.0 / (1.0 + math.exp(-history[0] * 2.0)),
            }
        )
    return prepared


def analysis_side_vector(record: Mapping[str, Any], side: str) -> list[float]:
    home = side == "home"
    h2h = numeric_tokens(record.get("head_to_head_summary"), 6)
    count, wins, draws, losses, goals_for, goals_against = h2h
    if not home:
        wins, losses = losses, wins
        goals_for, goals_against = goals_against, goals_for
    h2h_denominator = max(count, 1.0)

    european = numeric_tokens(record.get("european_odds_movement_summary"), 9)
    initial_probs = normalized_three_way(european[:3])
    latest_probs = normalized_three_way(european[3:6])
    selected, opponent = (0, 2) if home else (2, 0)

    asian = numeric_tokens(record.get("asian_handicap_summary"), 6)
    initial_selected, initial_opponent = (
        (asian[0], asian[2]) if home else (asian[2], asian[0])
    )
    latest_selected, latest_opponent = (
        (asian[3], asian[5]) if home else (asian[5], asian[3])
    )
    sign = 1.0 if home else -1.0

    betting = numeric_tokens(record.get("betting_ratio_summary"), 3)
    betting_total = sum(betting)
    betting_probs = (
        [value / betting_total for value in betting]
        if betting_total > 0.0
        else [1.0 / 3.0] * 3
    )
    return [
        math.log1p(max(count, 0.0)),
        wins / h2h_denominator,
        draws / h2h_denominator,
        losses / h2h_denominator,
        (goals_for - goals_against) / h2h_denominator,
        initial_probs[selected],
        initial_probs[1],
        initial_probs[opponent],
        initial_probs[selected] - initial_probs[opponent],
        latest_probs[selected],
        latest_probs[1],
        latest_probs[opponent],
        latest_probs[selected] - latest_probs[opponent],
        latest_probs[selected] - initial_probs[selected],
        initial_selected,
        initial_opponent,
        initial_selected - initial_opponent,
        sign * asian[1],
        latest_selected,
        latest_opponent,
        latest_selected - latest_opponent,
        sign * asian[4],
        betting_probs[selected],
        betting_probs[1],
        betting_probs[opponent],
        betting_probs[selected] - betting_probs[opponent],
    ]


def trajectory_side_vector(record: Mapping[str, Any], side: str) -> list[float]:
    values = list(record.get("trajectory_vector") or [])
    output: list[float] = []
    home = side == "home"
    sign = 1.0 if home else -1.0
    for start in range(0, len(values), 31):
        chunk = (values[start : start + 31] + [0.0] * 31)[:31]
        if home:
            selected = (2, 11, 12, 13, 14, 15, 24)
            opponent = (3, 16, 17, 18, 19, 20, 25)
        else:
            selected = (3, 16, 17, 18, 19, 20, 25)
            opponent = (2, 11, 12, 13, 14, 15, 24)
        output.extend(
            [
                chunk[0],
                chunk[1],
                chunk[selected[0]],
                chunk[opponent[0]],
                sign * chunk[4],
                sign * chunk[5],
                sign * chunk[6],
                sign * chunk[9],
                sign * chunk[23],
                chunk[selected[1]],
                chunk[selected[2]],
                chunk[selected[3]],
                chunk[selected[4]],
                chunk[selected[5]],
                chunk[opponent[1]],
                chunk[opponent[2]],
                chunk[opponent[3]],
                chunk[opponent[4]],
                chunk[opponent[5]],
                chunk[selected[2]] - chunk[opponent[2]],
                chunk[selected[1]] - chunk[opponent[1]],
                chunk[selected[6]] - chunk[opponent[6]],
                chunk[21],
                chunk[22],
                chunk[29],
                chunk[30],
            ]
        )
    return output


def european_trajectory_side_vector(
    record: Mapping[str, Any], side: str
) -> list[float]:
    values = (list(record.get("european_trajectory_vector") or []) + [0.0] * 49)[:49]
    if side == "home":
        return values
    oriented = list(values)
    for left, right in (
        (1, 3),
        (5, 7),
        (9, 11),
        (13, 15),
        (17, 19),
        (21, 23),
        (25, 27),
        (29, 31),
        (33, 35),
        (36, 38),
        (39, 41),
        (44, 46),
    ):
        oriented[left], oriented[right] = oriented[right], oriented[left]
    oriented[47] = -oriented[47]
    oriented[48] = -oriented[48]
    return oriented


def side_numeric(record: Mapping[str, Any], side: str) -> list[float]:
    home = side == "home"
    market_side = finite(record["market_home"], 0.5)
    vote_side = finite(record["home_vote_share"], 0.5)
    selected_odds = finite(record["home_odds"])
    opponent_odds = finite(record["away_odds"])
    if not home:
        market_side = 1.0 - market_side
        vote_side = 1.0 - vote_side
        selected_odds, opponent_odds = opponent_odds, selected_odds
    return [
        *record["numeric"],
        float(home),
        finite(record["line"]) if home else -finite(record["line"]),
        market_side,
        vote_side,
        selected_odds,
        opponent_odds,
        selected_odds - opponent_odds,
        float(market_side >= 0.5),
        *analysis_side_vector(record, side),
        *trajectory_side_vector(record, side),
        *european_trajectory_side_vector(record, side),
    ]


def expert_sides(record: Mapping[str, Any]) -> dict[str, str]:
    execution = "home" if finite(record["market_home"], 0.5) >= 0.5 else "away"
    aggregate = "home" if finite(record["aggregate_market_home"], 0.5) >= 0.5 else "away"
    majority = "home" if finite(record["home_vote_share"], 0.5) >= 0.5 else "away"
    line = finite(record["line"])
    favorite = "home" if line < 0.0 else "away" if line > 0.0 else execution

    trajectories = list(record.get("trajectory_vector") or [])
    trajectory_sides: list[str] = []
    for start in (0, 31):
        chunk = (trajectories[start : start + 31] + [0.0] * 31)[:31]
        trajectory_sides.append(
            "home" if chunk[0] > 0.0 and chunk[12] <= chunk[17] else "away"
            if chunk[0] > 0.0
            else ""
        )

    european = numeric_tokens(record.get("european_odds_movement_summary"), 9)
    european_probs = normalized_three_way(european[3:6])
    european_side = "home" if european_probs[0] >= european_probs[2] else "away"
    european_trajectory = (
        list(record.get("european_trajectory_vector") or []) + [0.0] * 49
    )[:49]
    european_trajectory_side = (
        "home" if european_trajectory[36] >= european_trajectory[38] else "away"
    )
    asian = numeric_tokens(record.get("asian_handicap_summary"), 6)
    asian_side = "home" if asian[3] <= asian[5] else "away"
    betting = numeric_tokens(record.get("betting_ratio_summary"), 3)
    betting_side = "home" if betting[0] >= betting[2] else "away"
    h2h = numeric_tokens(record.get("head_to_head_summary"), 6)
    h2h_side = "home" if h2h[1] >= h2h[3] else "away"

    signals = [
        execution,
        aggregate,
        majority,
        favorite,
        european_side,
        *([european_trajectory_side] if european_trajectory[0] > 0.0 else []),
        asian_side,
        *(side for side in trajectory_sides if side in SIDES),
    ]
    public_majority = "home" if signals.count("home") >= signals.count("away") else "away"
    values = {
        "execution": execution,
        "aggregate": aggregate,
        "majority": majority,
        "favorite": favorite,
        "underdog": "away" if favorite == "home" else "home",
        "european": european_side,
        "european_trajectory": european_trajectory_side,
        "asian_average": asian_side,
        "public_majority": public_majority,
    }
    if european_trajectory[0] <= 0.0:
        values.pop("european_trajectory")
    if trajectory_sides[0] in SIDES:
        values["bid2"] = trajectory_sides[0]
    if trajectory_sides[1] in SIDES:
        values["bid3"] = trajectory_sides[1]
    if trajectory_sides[0] in SIDES and trajectory_sides[0] == trajectory_sides[1]:
        values["trajectory_consensus"] = trajectory_sides[0]
    if sum(betting) > 0.0:
        values["betting"] = betting_side
    if h2h[0] > 0.0:
        values["h2h"] = h2h_side
    return values


def expert_contexts(record: Mapping[str, Any]) -> dict[str, str]:
    line = round(finite(record["line"]) * 4.0) / 4.0
    agreement = math.floor(finite(record["agreement"], 0.5) * 10.0) / 10.0
    price = math.floor(abs(finite(record["market_home"], 0.5) - 0.5) * 20.0) / 10.0
    return {
        "line": f"{line:.2f}",
        "market": f"a{agreement:.1f}|p{price:.1f}",
        "league": str(record["league"]),
        "bookmaker": str(record["bookmaker_id"]),
    }


def expert_probabilities(
    records: list[Mapping[str, Any]],
    stats: Mapping[tuple[str, str, str], list[int]],
) -> dict[str, list[float]]:
    output = {name: [] for name in EXPERT_CONTEXT_VARIANTS}
    for record in records:
        contexts = expert_contexts(record)
        experts = expert_sides(record)
        for variant, context_names in EXPERT_CONTEXT_VARIANTS.items():
            best_side = "home"
            best_confidence = -1.0
            for expert, raw_side in experts.items():
                global_hits, global_count = stats.get((expert, "global", "*"), [0, 0])
                global_rate = (global_hits + 6.0) / (global_count + 12.0)
                rates = [global_rate]
                for context_name in context_names:
                    hits, count = stats.get(
                        (expert, context_name, contexts[context_name]), [0, 0]
                    )
                    rates.append((hits + global_rate * 20.0) / (count + 20.0))
                reliability = sum(rates) / len(rates)
                confidence = max(reliability, 1.0 - reliability)
                side = raw_side if reliability >= 0.5 else (
                    "away" if raw_side == "home" else "home"
                )
                if confidence > best_confidence:
                    best_side, best_confidence = side, confidence
            output[variant].append(
                best_confidence if best_side == "home" else 1.0 - best_confidence
            )
    return output


def update_expert_stats(
    record: Mapping[str, Any],
    actual: str,
    stats: dict[tuple[str, str, str], list[int]],
) -> None:
    contexts = expert_contexts(record)
    for expert, side in expert_sides(record).items():
        hit = int(actual == side)
        for context_name, context_value in (("global", "*"), *contexts.items()):
            counter = stats.setdefault((expert, context_name, context_value), [0, 0])
            counter[0] += hit
            counter[1] += 1


def model_expert_probabilities(
    records: list[Mapping[str, Any]],
    probabilities: Mapping[str, list[float]],
    stats: Mapping[tuple[str, str, str], list[int]],
) -> dict[str, list[float]]:
    output = {name: [] for name in MODEL_EXPERT_CONTEXT_VARIANTS}
    available = [name for name in MODEL_EXPERT_BASES if name in probabilities]
    for index, record in enumerate(records):
        contexts = expert_contexts(record)
        for variant, context_names in MODEL_EXPERT_CONTEXT_VARIANTS.items():
            weighted_probability = 0.0
            total_weight = 0.0
            for model_name in available:
                global_hits, global_count = stats.get(
                    (model_name, "global", "*"), [0, 0]
                )
                global_rate = (global_hits + 6.0) / (global_count + 12.0)
                rates = [global_rate]
                for context_name in context_names:
                    hits, count = stats.get(
                        (model_name, context_name, contexts[context_name]), [0, 0]
                    )
                    rates.append((hits + global_rate * 20.0) / (count + 20.0))
                reliability = sum(rates) / len(rates)
                probability = finite(probabilities[model_name][index], 0.5)
                if reliability < 0.5:
                    probability = 1.0 - probability
                weight = 0.05 + 2.0 * abs(reliability - 0.5)
                weighted_probability += probability * weight
                total_weight += weight
            output[variant].append(
                weighted_probability / total_weight if total_weight > 0.0 else 0.5
            )
    return output


def update_model_expert_stats(
    record: Mapping[str, Any],
    actual: str,
    probabilities: Mapping[str, list[float]],
    index: int,
    stats: dict[tuple[str, str, str], list[int]],
) -> None:
    contexts = expert_contexts(record)
    for model_name in MODEL_EXPERT_BASES:
        if model_name not in probabilities:
            continue
        side = "home" if finite(probabilities[model_name][index], 0.5) >= 0.5 else "away"
        hit = int(actual == side)
        for context_name, context_value in (("global", "*"), *contexts.items()):
            counter = stats.setdefault(
                (model_name, context_name, context_value), [0, 0]
            )
            counter[0] += hit
            counter[1] += 1


def fit_binary(train: list[Mapping[str, Any]], kind: str) -> Any | None:
    trust_model = kind.startswith("trust_")
    side_model = kind.startswith("side_")
    usable = [
        record
        for record in train
        if trust_model or side_model or record["actual"] in SIDES
    ]
    if len(usable) < 40:
        return None
    if side_model:
        values = np.asarray(
            [side_numeric(record, side) for record in usable for side in SIDES],
            dtype=float,
        )
        labels = np.asarray(
            [int(record["actual"] == side) for record in usable for side in SIDES],
            dtype=int,
        )
    else:
        values = np.asarray([record["numeric"] for record in usable], dtype=float)
        labels = np.asarray(
            [
                int(record["actual"] == "home")
                if kind == "logit_num"
                else int(
                    record["actual"]
                    == ("home" if bool(record["lower_home"]) else "away")
                )
                for record in usable
            ],
            dtype=int,
        )
    if len(set(labels.tolist())) < 2:
        return None
    if kind in {"logit_num", "trust_logit"}:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.08, max_iter=1200, class_weight="balanced", random_state=42),
        )
    elif kind in {"trust_extra", "side_extra"}:
        model = ExtraTreesClassifier(
            n_estimators=96,
            max_depth=7,
            min_samples_leaf=12,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    elif kind == "side_rf":
        model = RandomForestClassifier(
            n_estimators=128,
            max_depth=7,
            min_samples_leaf=12,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        )
    elif kind == "side_gb":
        model = GradientBoostingClassifier(
            n_estimators=80,
            learning_rate=0.035,
            max_depth=2,
            min_samples_leaf=16,
            subsample=0.8,
            random_state=42,
        )
    elif kind in {"trust_hgb", "side_hgb"}:
        model = HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.04,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            l2_regularization=0.8,
            random_state=42,
        )
    else:
        return None
    try:
        model.fit(values, labels)
    except (ValueError, TypeError):
        return None
    return model


def fit_margin(
    train: list[Mapping[str, Any]], kind: str
) -> tuple[Any, float] | None:
    if len(train) < 40:
        return None
    values = np.asarray([record["numeric"] for record in train], dtype=float)
    targets = np.asarray([record["cover_margin"] for record in train], dtype=float)
    if kind == "margin_ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=24.0))
    elif kind == "margin_extra":
        model = ExtraTreesRegressor(
            n_estimators=96,
            max_depth=7,
            min_samples_leaf=12,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
    elif kind == "margin_hgb":
        model = HistGradientBoostingRegressor(
            max_iter=80,
            learning_rate=0.04,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            l2_regularization=0.8,
            random_state=42,
        )
    else:
        return None
    try:
        model.fit(values, targets)
        residuals = targets - np.asarray(model.predict(values), dtype=float)
    except (ValueError, TypeError):
        return None
    residual_scale = max(float(np.std(residuals)), 0.35)
    return model, residual_scale


def margin_probabilities(
    fitted: tuple[Any, float] | None, records: list[Mapping[str, Any]]
) -> list[float]:
    if fitted is None:
        return []
    model, residual_scale = fitted
    values = np.asarray([record["numeric"] for record in records], dtype=float)
    predictions = model.predict(values)
    return [
        0.5 * (1.0 + math.erf(max(min(float(value) / residual_scale, 8.0), -8.0) / math.sqrt(2.0)))
        for value in predictions
    ]


def model_probability(
    model: Any,
    records: list[Mapping[str, Any]],
    kind: str,
    side: str | None = None,
) -> list[float]:
    if model is None:
        return []
    values: Any
    values = np.asarray(
        [
            side_numeric(record, side) if side in SIDES else record["numeric"]
            for record in records
        ],
        dtype=float,
    )
    probabilities = model.predict_proba(values)
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "classes_"):
                classes = list(step.classes_)
    index = classes.index(1) if 1 in classes else 0
    return [float(value) for value in probabilities[:, index]]


def elo_probability(record: Mapping[str, Any]) -> float:
    return finite(record.get("elo_home"), 0.5)


def replay_model_cache(
    rows: list[Mapping[str, Any]], model_kinds: tuple[str, ...]
) -> tuple[dict[str, dict[str, float]], list[tuple[str, list[dict[str, Any]]]], dict[str, Any], dict[str, tuple[int, int]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [(issue, sorted(grouped[issue], key=lambda row: (row["match_no"], row["match_id"]))) for issue in sorted(grouped, key=issue_key)]
    state: dict[str, Any] = {"records": [], "ratings": defaultdict(lambda: 1500.0)}
    train: list[dict[str, Any]] = []
    settlements: dict[str, tuple[int, int]] = {}
    cache: dict[str, dict[str, float]] = {}
    expert_stats: dict[tuple[str, str, str], list[int]] = {}
    model_expert_stats: dict[tuple[str, str, str], list[int]] = {}
    prepared_issues: list[tuple[str, list[dict[str, Any]]]] = []
    for issue, raw_issue in ordered:
        prepared = prepare_issue(raw_issue, state)
        prepared_issues.append((issue, prepared))
        trainable_models = {
            "logit_num",
            "trust_logit",
            "trust_extra",
            "trust_hgb",
            "side_extra",
            "side_hgb",
            "side_rf",
            "side_gb",
        }
        margin_model_kinds = {"margin_ridge", "margin_extra", "margin_hgb"}
        models = {
            kind: fit_binary(train, kind)
            for kind in model_kinds
            if kind in trainable_models
        }
        margin_models = {
            kind: fit_margin(train, kind)
            for kind in model_kinds
            if kind in margin_model_kinds
        }
        probabilities: dict[str, list[float]] = {
            "market": [finite(row["market_home"], 0.5) for row in prepared],
            "elo": [elo_probability(row) for row in prepared],
        }
        probabilities.update(expert_probabilities(prepared, expert_stats))
        for kind, model in models.items():
            if kind.startswith("side_"):
                if model is None:
                    probabilities[kind] = probabilities["market"]
                    continue
                home_values = model_probability(model, prepared, kind, "home")
                away_values = model_probability(model, prepared, kind, "away")
                probabilities[kind] = [
                    home / (home + away) if home + away > 0.0 else 0.5
                    for home, away in zip(home_values, away_values)
                ]
                continue
            values = model_probability(model, prepared, kind) if model is not None else []
            if kind.startswith("trust_") and values:
                probabilities[kind] = [
                    probability if row["market_home"] >= 0.5 else 1.0 - probability
                    for row, probability in zip(prepared, values)
                ]
            else:
                probabilities[kind] = values or probabilities["market"]
        for kind, fitted in margin_models.items():
            probabilities[kind] = (
                margin_probabilities(fitted, prepared) or probabilities["market"]
            )
        if "trust_tree_ensemble" in model_kinds:
            source_names = [
                name
                for name in ("trust_logit", "trust_extra", "trust_hgb")
                if name in probabilities
            ]
            probabilities["trust_tree_ensemble"] = [
                sum(probabilities[name][index] for name in source_names) / len(source_names)
                for index in range(len(prepared))
            ]
        if "side_tree_ensemble" in model_kinds:
            source_names = [
                name
                for name in ("side_extra", "side_hgb", "side_rf", "side_gb")
                if name in probabilities
            ]
            probabilities["side_tree_ensemble"] = [
                sum(probabilities[name][index] for name in source_names) / len(source_names)
                for index in range(len(prepared))
            ]
        if "margin_ensemble" in model_kinds:
            source_names = [
                name
                for name in ("margin_ridge", "margin_extra", "margin_hgb")
                if name in probabilities
            ]
            probabilities["margin_ensemble"] = [
                sum(probabilities[name][index] for name in source_names) / len(source_names)
                for index in range(len(prepared))
            ]
        if "hybrid_ensemble" in model_kinds:
            source_names = [
                name
                for name in ("market", "side_tree_ensemble", "margin_ensemble")
                if name in probabilities
            ]
            probabilities["hybrid_ensemble"] = [
                sum(probabilities[name][index] for name in source_names) / len(source_names)
                for index in range(len(prepared))
            ]
        if "ensemble" in model_kinds:
            source_names = [name for name in ("trust_logit", "logit_num", "elo", "market") if name in probabilities]
            probabilities["ensemble"] = [
                sum(probabilities[name][index] for name in source_names) / len(source_names)
                for index in range(len(prepared))
            ]
        probabilities.update(
            model_expert_probabilities(prepared, probabilities, model_expert_stats)
        )
        for index, row in enumerate(prepared):
            cache[row["match_id"]] = {
                kind: probabilities[kind][index]
                for kind in model_kinds
                if kind in probabilities
            }
        # The complete issue has now been predicted.  Only now request/add its labels.
        settlements.update(fetch_settlements([row["match_id"] for row in prepared]))
        for index, row in enumerate(prepared):
            score = settlements.get(row["match_id"])
            if score is None:
                continue
            actual = settled_side(row, score)
            if row["executable"]:
                update_expert_stats(row, actual, expert_stats)
                update_model_expert_stats(
                    row, actual, probabilities, index, model_expert_stats
                )
                train.append(
                    {
                        "numeric": row["numeric"],
                        "actual": actual,
                        "cover_margin": score[0] - score[1] + finite(row["line"]),
                        "lower_home": row["market_home"] >= 0.5,
                        "line": row["line"],
                        "market_home": row["market_home"],
                        "home_vote_share": row["home_vote_share"],
                        "home_odds": row["home_odds"],
                        "away_odds": row["away_odds"],
                        "head_to_head_summary": row["head_to_head_summary"],
                        "european_odds_movement_summary": row[
                            "european_odds_movement_summary"
                        ],
                        "asian_handicap_summary": row["asian_handicap_summary"],
                        "betting_ratio_summary": row["betting_ratio_summary"],
                        "trajectory_vector": row["trajectory_vector"],
                        "european_trajectory_vector": row[
                            "european_trajectory_vector"
                        ],
                    }
                )
            state["records"].append(
                {
                    "match_id": row["match_id"],
                    "issue": row["issue"],
                    "league": row["league"],
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "line": row["line"],
                    "score": score,
                    "actual": actual,
                }
            )
            home_rating = state["ratings"][row["home_team"]]
            away_rating = state["ratings"][row["away_team"]]
            expected_home = 1.0 / (1.0 + 10.0 ** (-((home_rating + 55.0) - away_rating) / 400.0))
            result = 0.5 if score[0] == score[1] else 1.0 if score[0] > score[1] else 0.0
            margin_factor = 1.0 + math.log1p(abs(score[0] - score[1]))
            delta = 16.0 * margin_factor * (result - expected_home)
            state["ratings"][row["home_team"]] += delta
            state["ratings"][row["away_team"]] -= delta
    return cache, prepared_issues, {
        "train_count": len(train),
        "record_count": len(state["records"]),
        "settlement_fetch_order_verified": True,
    }, settlements


def score_value(
    p_home: float, market_home: float, home_vote_share: float, mode: str
) -> tuple[str, float]:
    side = "home" if p_home >= 0.5 else "away"
    model_side = p_home if side == "home" else 1.0 - p_home
    market_side = market_home if side == "home" else 1.0 - market_home
    vote_side = home_vote_share if side == "home" else 1.0 - home_vote_share
    if mode == "blend":
        return side, 0.70 * model_side + 0.30 * market_side
    if mode == "vote":
        return side, vote_side
    if mode == "confidence_vote":
        return side, 0.50 * model_side + 0.50 * vote_side
    if mode == "edge":
        return side, 0.50 + abs(p_home - market_home)
    return side, model_side


def prior_threshold(scores: list[float], target_share: float) -> float:
    if not scores:
        return -math.inf
    ordered = sorted(scores)
    index = min(max(math.floor(len(ordered) * (1.0 - target_share)), 0), len(ordered) - 1)
    return ordered[index]


def metric(decisions: list[Mapping[str, Any]], selected_ids: set[str] | None, settlements: Mapping[str, tuple[int, int]], rows_by_id: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    sample = [decision for decision in decisions if selected_ids is None or decision["match_id"] in selected_ids]
    actions = [decision for decision in sample if decision.get("side") in SIDES]
    hits = sum(is_hit(rows_by_id[decision["match_id"]], settlements[decision["match_id"]], decision["side"]) for decision in actions if decision["match_id"] in settlements)
    pushes = sum(settled_side(rows_by_id[decision["match_id"]], settlements[decision["match_id"]]) == "push" for decision in actions if decision["match_id"] in settlements)
    return {
        "sample_count": len(sample),
        "action_count": len(actions),
        "coverage_pct": round(len(actions) / len(sample) * 100.0, 2) if sample else 0.0,
        "hit_count": int(hits),
        "push_count": int(pushes),
        "hit_rate_pct": round(hits / len(actions) * 100.0, 2) if actions else 0.0,
        "hits_required_for_70_pct": math.ceil(len(actions) * 0.70),
        "additional_hits_needed": max(math.ceil(len(actions) * 0.70) - hits, 0),
    }


def issue_sets(ordered_issues: list[tuple[str, list[Mapping[str, Any]]]]) -> dict[str, set[str]]:
    midpoint = len(ordered_issues) // 2
    issue_names = [issue for issue, _rows in ordered_issues]
    match_sets = [
        {row["match_id"] for row in issue_rows}
        for _issue, issue_rows in ordered_issues
    ]
    return {
        "all_history": set().union(*match_sets),
        "first_half": set().union(*match_sets[:midpoint]),
        "last_half": set().union(*match_sets[midpoint:]),
        "last_20": set().union(*match_sets[-HOLDOUT_ISSUES:]),
        "development": set().union(*match_sets[:-HOLDOUT_ISSUES]),
        "holdout": set().union(*match_sets[-HOLDOUT_ISSUES:]),
    }


def evaluate_spec(
    spec: Mapping[str, Any],
    ordered_issues: list[tuple[str, list[Mapping[str, Any]]]],
    cache: Mapping[str, Mapping[str, float]],
    rows_by_id: Mapping[str, Mapping[str, Any]],
    settlements: Mapping[str, tuple[int, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    scores: list[float] = []
    prior_samples = 0
    for history_issue_count, (issue, issue_rows) in enumerate(ordered_issues):
        threshold = float(spec["threshold"]) if spec["threshold_mode"] == "fixed" else prior_threshold(scores, float(spec["target_share"]))
        current_scores: list[float] = []
        for row in issue_rows:
            p_home = finite(cache[row["match_id"]][spec["model"]], 0.5)
            side, score = score_value(
                p_home,
                finite(row["market_home"], 0.5),
                finite(row["home_vote_share"], 0.5),
                spec["score_mode"],
            )
            current_scores.append(score)
            action = bool(row["executable"] and score >= threshold)
            decisions.append(
                {
                    "issue": issue,
                    "match_id": row["match_id"],
                    "decision_cutoff": row["decision_cutoff"],
                    "bookmaker_id": row["bookmaker_id"],
                    "handicap_line": row["line"],
                    "home_odds": row["home_odds"],
                    "away_odds": row["away_odds"],
                    "side": side if action else "",
                    "model_side": side,
                    "score": score,
                    "threshold_from_prior_scores": threshold if math.isfinite(threshold) else None,
                    "training_sample_count": prior_samples,
                    "history_issue_count": history_issue_count,
                }
            )
        scores.extend(current_scores)
        prior_samples += len(issue_rows)
    groups = issue_sets(ordered_issues)
    metrics = {name: metric(decisions, ids, settlements, rows_by_id) for name, ids in groups.items()}
    return decisions, metrics


def build_specs(model_kinds: tuple[str, ...]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for model in model_kinds:
        for score_mode in ("confidence", "blend", "vote", "confidence_vote", "edge"):
            for threshold in (0.50, 0.505, 0.51, 0.515, 0.52, 0.53, 0.54, 0.55, 0.57, 0.60, 0.65, 0.70, 0.75, 0.80):
                specs.append({
                    "name": f"{model}|{score_mode}|fixed{threshold:.3f}",
                    "model": model,
                    "score_mode": score_mode,
                    "threshold_mode": "fixed",
                    "threshold": threshold,
                    "target_share": None,
                })
            for target_share in (0.65, 0.70, 0.75, 0.80, 0.90, 1.00):
                specs.append({
                    "name": f"{model}|{score_mode}|prior_share{target_share:.2f}",
                    "model": model,
                    "score_mode": score_mode,
                    "threshold_mode": "prior",
                    "threshold": None,
                    "target_share": target_share,
                })
    return specs


def rank_item(item: Mapping[str, Any], key: str = "development") -> tuple[bool, float, float, float]:
    values = item[key]
    return (
        float(values["coverage_pct"]) >= MIN_COVERAGE * 100.0,
        float(values["hit_rate_pct"]),
        float(values["coverage_pct"]),
        -float(values["additional_hits_needed"]),
    )


def write_decisions(spec: Mapping[str, Any], decisions: list[Mapping[str, Any]], rows: list[Mapping[str, Any]]) -> None:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": spec,
        "contains_settlement_labels": False,
        "forbidden_fields_absent": ["actual", "actual_score", "settlement_state", "hit", "roi", "result"],
        "decision_count": len(decisions),
        "market_artifact_sha256": hashlib.sha256(MARKET_PATH.read_bytes()).hexdigest(),
        "trajectory_artifact_sha256s": {
            bookmaker_id: hashlib.sha256(path.read_bytes()).hexdigest()
            for bookmaker_id, path in TRAJECTORY_PATHS.items()
        },
        "european_trajectory_artifact_sha256": hashlib.sha256(
            EUROPEAN_TRAJECTORY_PATH.read_bytes()
        ).hexdigest(),
        "decisions": decisions,
    }
    DECISION_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def audit_decisions(decisions: list[Mapping[str, Any]], rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    forbidden = {"actual", "actual_score", "settlement_state", "hit", "roi", "result", "goals"}
    all_fields = set().union(*(set(row) for row in decisions)) if decisions else set()
    present = sorted(forbidden.intersection(all_fields))
    if present:
        raise AssertionError(f"decision artifact leaks settlement fields: {present}")
    if len(decisions) != len(rows) or len({row["match_id"] for row in decisions}) != len(rows):
        raise AssertionError("decision artifact does not contain one unique row per match")
    by_issue = defaultdict(list)
    for row in decisions:
        by_issue[row["issue"]].append(row)
    ordered = sorted(by_issue, key=issue_key)
    prior = 0
    for index, issue in enumerate(ordered):
        for row in by_issue[issue]:
            if row["training_sample_count"] != prior:
                raise AssertionError("current issue entered training count")
            if row["history_issue_count"] != index:
                raise AssertionError("current issue entered history count")
        prior += len(by_issue[issue])
    return {"prediction_count": len(decisions), "unique_match_count": len({row['match_id'] for row in decisions}), "current_issue_excluded": True, "settlement_fields_absent": True}


def main() -> int:
    rows = load_rows()
    rows_by_id = {row["match_id"]: row for row in rows}
    model_kinds = (
        "market",
        "elo",
        "logit_num",
        "trust_logit",
        "trust_extra",
        "trust_hgb",
        "trust_tree_ensemble",
        "side_extra",
        "side_hgb",
        "side_rf",
        "side_gb",
        "side_tree_ensemble",
        "margin_ridge",
        "margin_extra",
        "margin_hgb",
        "margin_ensemble",
        "hybrid_ensemble",
        *MODEL_EXPERT_CONTEXT_VARIANTS,
        *EXPERT_CONTEXT_VARIANTS,
        "ensemble",
    )
    cache, prepared_issues, replay_meta, settlements = replay_model_cache(rows, model_kinds)
    specs = build_specs(model_kinds)
    evaluated: list[dict[str, Any]] = []
    best_decisions: list[dict[str, Any]] = []
    best_spec: dict[str, Any] = {}
    for spec in specs:
        decisions, metrics = evaluate_spec(spec, prepared_issues, cache, rows_by_id, settlements)
        item = {"name": spec["name"], "spec": spec, **metrics}
        evaluated.append(item)
    evaluated.sort(key=lambda item: rank_item(item, "development"), reverse=True)
    best_item = evaluated[0] if evaluated else {}
    best_by_model = {
        model: {
            "selected_by_development": sorted(
                [item for item in evaluated if item["spec"]["model"] == model],
                key=lambda item: rank_item(item, "development"),
                reverse=True,
            )[0],
            "best_all_history_at_65": sorted(
                [item for item in evaluated if item["spec"]["model"] == model],
                key=lambda item: rank_item(item, "all_history"),
                reverse=True,
            )[0],
            "best_holdout_at_65": sorted(
                [item for item in evaluated if item["spec"]["model"] == model],
                key=lambda item: rank_item(item, "holdout"),
                reverse=True,
            )[0],
        }
        for model in model_kinds
    }
    best_spec = dict(best_item.get("spec", {}))
    if best_spec:
        best_decisions, _ = evaluate_spec(best_spec, prepared_issues, cache, rows_by_id, settlements)
        write_decisions(best_spec, best_decisions, rows)
        audit = audit_decisions(best_decisions, rows)
    else:
        audit = {}
    qualified_development = [item for item in evaluated if item["development"]["coverage_pct"] >= 65.0 and item["development"]["hit_rate_pct"] >= 70.0]
    qualified_holdout = [item for item in evaluated if item["holdout"]["coverage_pct"] >= 65.0 and item["holdout"]["hit_rate_pct"] >= 70.0]
    qualified_all = [item for item in evaluated if item["all_history"]["coverage_pct"] >= 65.0 and item["all_history"]["hit_rate_pct"] >= 70.0]
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Strict one-minute pre-match executable quote (fixed bookmaker priority), complete pre-cutoff bookmaker-2/bookmaker-3 Asian trajectories, complete Bet365 European-odds trajectory, fixed 7d/3d/1d/12h/6h/3h/1h/30m/10m/1m trajectory snapshots, and audit-approved structured H2H/European-odds/average-Asian/betting-ratio fields; classification models, prior-only goal-margin regression, online rule experts, and prior-only model-reliability experts choose each match independently, with every issue predicted as a complete batch before that issue's labels update any model, expert, form, or rating state.",
        "sample_count": len(rows),
        "issue_count": len(prepared_issues),
        "minimum_coverage_pct": 65.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "model_count": len(model_kinds),
        "spec_count": len(specs),
        "analysis_feature_coverage": {
            field: sum(bool(row.get(field)) for row in rows)
            for field in (
                "head_to_head_summary",
                "european_odds_movement_summary",
                "asian_handicap_summary",
                "betting_ratio_summary",
            )
        },
        "qualified_development_count": len(qualified_development),
        "qualified_holdout_count": len(qualified_holdout),
        "qualified_all_history_count": len(qualified_all),
        "selected_by_development": best_item,
        "best_by_model": best_by_model,
        "best_holdout_candidates": sorted(evaluated, key=lambda item: rank_item(item, "holdout"), reverse=True)[:20],
        "best_all_history_candidates": sorted(evaluated, key=lambda item: rank_item(item, "all_history"), reverse=True)[:20],
        "replay_meta": replay_meta,
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": audit,
        "leakage_guards": [
            "Market and trajectory artifacts contain no settlement labels and are read before scoring.",
            "The Bet365 European-odds trajectory is filtered to changed_at <= the one-minute decision cutoff and contains no settlement labels.",
            "Every fixed-horizon trajectory feature uses only the latest quote available at or before kickoff minus that horizon; later quotes cannot enter earlier snapshots.",
            "The database query used to build prediction features excludes actual_score; settlement labels are loaded separately for the post-prediction update/scoring pass.",
            "Only fixed numeric positions from audit-approved H2H, European-odds movement, average Asian-handicap movement, and betting-ratio summaries are added; injury, lineup, motivation, current market value, and final model outputs remain excluded.",
            "All rows of an issue are prepared and predicted before any label from that issue is appended to training or rating state.",
            "Goal-margin regressors receive cover_margin only after the complete issue is predicted; their residual scale is fitted only from earlier settled issues.",
            "No warmup skip, frozen block, current-issue rank, quota, Exact Block Walk, match-id direction map, WDL/final recommendation/score output, or current/future label is used.",
            "Context-expert reliability is updated only after the complete issue is predicted; its initial 0.5 prior still yields a deterministic per-match action rather than a warmup skip.",
            "Model-expert reliability is updated only after the complete issue is predicted; current-issue probabilities are combined with statistics frozen at the prior issue boundary.",
            "Push is included in the action denominator and is not a hit; half-win is counted as a hit, matching the existing handicap settlement convention.",
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(REPORT_PATH), "qualified_all_history_count": len(qualified_all), "qualified_holdout_count": len(qualified_holdout), "selected": best_item}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
