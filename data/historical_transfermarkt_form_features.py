"""Build strict known-at Transfermarkt prior-form and squad-continuity features."""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import gzip
import hashlib
import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

from historical_transfermarkt_value_coverage import (
    _load_valuations,
    _value_summary,
    find_forbidden_field,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "football_analysis_transfermarkt"
VALUE_PATH = ROOT / "historical_transfermarkt_value_coverage_v1.json"
OUTPUT_PATH = ROOT / "historical_transfermarkt_form_features_v1.json"
SOURCE_FILES = (
    "games.csv.gz",
    "club_games.csv.gz",
    "appearances.csv.gz",
    "player_valuations.csv.gz",
)
FORM_WINDOWS = (5, 10, 20)
CONTINUITY_GAMES = 5


def safe_history_cutoff(decision_cutoff: str) -> date:
    return date.fromisoformat(str(decision_cutoff)[:10]) - timedelta(days=1)


def _number(value: Any) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    return sum(rows) / len(rows) if rows else 0.0


def summarize_form(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(records)
    margins = [int(row["for_value"]) - int(row["against_value"]) for row in records]
    own_positions = [int(value) for row in records if (value := row.get("own_position"))]
    opponent_positions = [
        int(value) for row in records if (value := row.get("opponent_position"))
    ]
    managers = [str(row.get("manager") or "") for row in records]
    latest_manager = managers[-1] if managers else ""
    manager_streak = 0
    for manager in reversed(managers):
        if not latest_manager or manager != latest_manager:
            break
        manager_streak += 1
    return {
        "match_count": count,
        "win_rate": sum(margin > 0 for margin in margins) / count if count else 0.0,
        "draw_rate": sum(margin == 0 for margin in margins) / count if count else 0.0,
        "loss_rate": sum(margin < 0 for margin in margins) / count if count else 0.0,
        "for_avg": _mean(float(row["for_value"]) for row in records),
        "against_avg": _mean(float(row["against_value"]) for row in records),
        "margin_avg": _mean(float(value) for value in margins),
        "own_position_avg": _mean(float(value) for value in own_positions),
        "opponent_position_avg": _mean(float(value) for value in opponent_positions),
        "home_share": sum(str(row.get("hosting") or "").casefold() == "home" for row in records)
        / count
        if count
        else 0.0,
        "latest_manager_streak_share": manager_streak / count if count else 0.0,
    }


def summarize_continuity(
    games: list[tuple[date, str, set[str]]]
) -> dict[str, Any]:
    player_sets = [players for _played_on, _game_id, players in games]
    union = set().union(*player_sets) if player_sets else set()
    overlaps: list[float] = []
    for left, right in zip(player_sets, player_sets[1:]):
        combined = left | right
        overlaps.append(len(left & right) / len(combined) if combined else 0.0)
    minimum_core_games = max(2, math.ceil(len(player_sets) * 0.6)) if player_sets else 0
    frequency = collections.Counter(player for players in player_sets for player in players)
    return {
        "game_count": len(games),
        "unique_player_count": len(union),
        "average_players_per_game": _mean(float(len(players)) for players in player_sets),
        "stable_core_count": sum(count >= minimum_core_games for count in frequency.values())
        if minimum_core_games
        else 0,
        "mean_consecutive_overlap": _mean(overlaps),
        "latest_pair_overlap": overlaps[-1] if overlaps else 0.0,
        "latest_roster_size": len(player_sets[-1]) if player_sets else 0,
    }


def summarize_active_value(
    games: list[tuple[date, str, set[str]]],
    valuations: Mapping[str, list[tuple[date, int, str]]],
    cutoff: date,
    *,
    max_age_days: int,
) -> dict[str, Any]:
    players = set().union(*(game[2] for game in games)) if games else set()
    values: list[int] = []
    for player_id in players:
        records = valuations.get(player_id, [])
        index = bisect.bisect_left(records, cutoff, key=lambda row: row[0]) - 1
        if index < 0:
            continue
        valued_on, value, _club_id = records[index]
        if (cutoff - valued_on).days <= max_age_days:
            values.append(value)
    return _value_summary(values)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_selected(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        return [
            {field: str(raw.get(field) or "") for field in fields}
            for raw in csv.DictReader(handle)
        ]


def _load_team_form(
    game_dates: Mapping[str, date], path: Path
) -> dict[str, list[dict[str, Any]]]:
    rows = _read_selected(
        path,
        (
            "game_id",
            "club_id",
            "own_goals",
            "opponent_goals",
            "own_position",
            "opponent_position",
            "own_manager_name",
            "hosting",
        ),
    )
    output: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        played_on = game_dates.get(row["game_id"])
        for_value = _number(row["own_goals"])
        against_value = _number(row["opponent_goals"])
        if played_on is None or not row["club_id"] or for_value is None or against_value is None:
            continue
        output[row["club_id"]].append(
            {
                "date": played_on,
                "game_id": row["game_id"],
                "for_value": for_value,
                "against_value": against_value,
                "own_position": _number(row["own_position"]),
                "opponent_position": _number(row["opponent_position"]),
                "manager": row["own_manager_name"],
                "hosting": row["hosting"],
            }
        )
    for records in output.values():
        records.sort(key=lambda row: (row["date"], row["game_id"]))
    return dict(output)


def _load_appearance_games(
    game_dates: Mapping[str, date], path: Path
) -> dict[str, list[tuple[date, str, set[str]]]]:
    rows = _read_selected(path, ("game_id", "player_id", "player_club_id"))
    grouped: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    for row in rows:
        if row["game_id"] in game_dates and row["player_club_id"] and row["player_id"]:
            grouped[row["player_club_id"]][row["game_id"]].add(row["player_id"])
    return {
        team_id: sorted(
            (game_dates[game_id], game_id, players)
            for game_id, players in games.items()
        )
        for team_id, games in grouped.items()
    }


def build_artifact(data_root: Path, value_path: Path = VALUE_PATH) -> dict[str, Any]:
    source_paths = {name: data_root / name for name in SOURCE_FILES}
    missing = [str(path) for path in source_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing Transfermarkt source files: {missing}")
    values = json.loads(value_path.read_text(encoding="utf-8"))
    if values.get("contains_settlement_labels") is not False:
        raise AssertionError("value identity artifact is not label-free")
    game_rows = _read_selected(source_paths["games.csv.gz"], ("game_id", "date"))
    game_dates = {
        row["game_id"]: date.fromisoformat(row["date"])
        for row in game_rows
        if row["game_id"] and row["date"]
    }
    team_form = _load_team_form(game_dates, source_paths["club_games.csv.gz"])
    valuations = _load_valuations(source_paths["player_valuations.csv.gz"])
    appearance_games = _load_appearance_games(
        game_dates, source_paths["appearances.csv.gz"]
    )
    rows: list[dict[str, Any]] = []
    for target in values.get("rows", []):
        cutoff = safe_history_cutoff(str(target["decision_cutoff"]))
        side_payloads: dict[str, Any] = {}
        for side in ("home", "away"):
            team_id = str(target.get(f"{side}_source_team_id") or "")
            prior_form = [row for row in team_form.get(team_id, []) if row["date"] < cutoff]
            prior_appearances = [
                row for row in appearance_games.get(team_id, []) if row[0] < cutoff
            ]
            side_payloads[side] = {
                "form": {
                    f"last{window}": summarize_form(prior_form[-window:])
                    for window in FORM_WINDOWS
                },
                "continuity": summarize_continuity(
                    prior_appearances[-CONTINUITY_GAMES:]
                ),
                "active_value": summarize_active_value(
                    prior_appearances[-CONTINUITY_GAMES:],
                    valuations,
                    date.fromisoformat(str(target["decision_cutoff"])[:10]),
                    max_age_days=1095,
                ),
            }
        rows.append(
            {
                "match_id": str(target["match_id"]),
                "issue": str(target["issue"]),
                "match_no": int(target["match_no"]),
                "league": str(target["league"]),
                "decision_cutoff": str(target["decision_cutoff"]),
                "history_cutoff_date_exclusive": cutoff.isoformat(),
                "home_source_team_id": str(target.get("home_source_team_id") or ""),
                "away_source_team_id": str(target.get("away_source_team_id") or ""),
                "home": side_payloads["home"],
                "away": side_payloads["away"],
                "both_form_min5": min(
                    side_payloads[side]["form"]["last5"]["match_count"]
                    for side in ("home", "away")
                )
                >= 5,
                "both_continuity_min1": min(
                    side_payloads[side]["continuity"]["game_count"]
                    for side in ("home", "away")
                )
                >= 1,
                "both_active_value_min1": min(
                    side_payloads[side]["active_value"]["player_count"]
                    for side in ("home", "away")
                )
                >= 1,
            }
        )
    artifact: dict[str, Any] = {
        "artifact_version": "historical_transfermarkt_form_features_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "research_only": True,
        "contains_settlement_labels": False,
        "decision_safety": {
            "identity_artifact_sha256": _sha256(value_path),
            "target_settlement_fields_used": [],
            "source_score_fields_used": ["club_games.own_goals", "club_games.opponent_goals"],
            "history_rule": "source game date must be strictly earlier than target China decision date minus one day; this conservatively excludes the target local date",
            "target_match_source_rows_excluded_by_date": True,
            "current_issue_rank_or_quota": False,
        },
        "source_root": str(data_root),
        "source_files": {
            name: {"size": path.stat().st_size, "sha256": _sha256(path)}
            for name, path in source_paths.items()
        },
        "valuation_source": {
            "name": "player_valuations.csv.gz",
            "size": (data_root / "player_valuations.csv.gz").stat().st_size,
            "sha256": _sha256(data_root / "player_valuations.csv.gz"),
        },
        "target_audit": {
            "matches": len(rows),
            "unique_match_ids": len({row["match_id"] for row in rows}),
            "both_form_min5": sum(row["both_form_min5"] for row in rows),
            "both_continuity_min1": sum(row["both_continuity_min1"] for row in rows),
            "both_active_value_min1": sum(row["both_active_value_min1"] for row in rows),
        },
        "rows": rows,
    }
    forbidden = find_forbidden_field(artifact)
    if forbidden:
        raise AssertionError(f"form artifact contains forbidden field: {forbidden}")
    serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
    artifact["sha256_without_sha_field"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--value", type=Path, default=VALUE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    artifact = build_artifact(args.data_root, args.value)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "target_audit": artifact["target_audit"],
                "sha256": artifact["sha256_without_sha_field"],
            },
            ensure_ascii=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
