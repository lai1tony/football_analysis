from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any, Mapping, Sequence

import collection_repository as repository
from asian_handicap_math import settlement_state
from prospective_market_snapshot_queue import capture_stage, stage_snapshot_quality


CLOSE_STAGES = ("t6", "t1", "t15")
DEFAULT_CLOSE_STAGE = "t15"
MIN_SETTLED_ROWS_PER_PHASE = 3000
TARGET_BOOKMAKER = "立博"
HIT_STATES = frozenset({"full_win", "half_win"})
IDENTITY_COLUMNS = (
    "match_id",
    "issue",
    "league",
    "home_team",
    "away_team",
    "phase",
    "stage",
    "opening_captured_at",
    "captured_at",
    "kickoff_at",
    "target_bookmaker",
)
LABEL_COLUMNS = (
    "actual_score",
    "actual_home_goals",
    "actual_away_goals",
    "home_settlement_state",
    "away_settlement_state",
    "home_hit",
    "away_hit",
)
FORBIDDEN_FEATURE_TOKENS = (
    "actual",
    "score",
    "result",
    "settlement",
    "hit",
    "roi",
    "goal",
)


class TrainingDataNotReady(RuntimeError):
    pass


def _value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError):
        value = default
    return default if value is None else value


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _decimal_odds(value: Any) -> float:
    odds = _finite(value)
    return odds + 1.0 if 0.0 < odds < 1.5 else odds


def _summary(values: Sequence[float], prefix: str) -> dict[str, float]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_median": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
        }
    return {
        f"{prefix}_mean": fmean(clean),
        f"{prefix}_median": median(clean),
        f"{prefix}_std": pstdev(clean) if len(clean) > 1 else 0.0,
        f"{prefix}_min": min(clean),
        f"{prefix}_max": max(clean),
    }


def _parse_datetime(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value or "").strip())
    except ValueError:
        return None


def _parse_score(value: Any) -> tuple[int, int] | None:
    numbers = re.findall(r"\d+", str(value or ""))[:2]
    if len(numbers) != 2:
        return None
    return int(numbers[0]), int(numbers[1])


def _complete_batch(
    snapshots: list[Mapping[str, Any]], stage: str
) -> list[Mapping[str, Any]]:
    quality = stage_snapshot_quality(snapshots, stage)
    captured_at = str(quality.get("captured_at") or "")
    if not quality.get("complete") or not captured_at:
        return []
    return [
        row
        for row in snapshots
        if int(_value(row, "is_executable", 0)) == 1
        and str(_value(row, "captured_at")) == captured_at
        and capture_stage(_value(row, "captured_at"), _value(row, "kickoff_at")) == stage
    ]


def _market_rows(
    batch: list[Mapping[str, Any]], market_type: str
) -> list[Mapping[str, Any]]:
    return [row for row in batch if str(_value(row, "market_type")) == market_type]


def _wdl_bookmaker_values(
    rows: list[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for row in rows:
        bookmaker = str(_value(row, "bookmaker")).strip()
        odds = [_finite(_value(row, key)) for key in ("home_odds", "draw_odds", "away_odds")]
        if not bookmaker or any(value <= 1.0 for value in odds):
            continue
        inverse = [1.0 / value for value in odds]
        inverse_total = sum(inverse)
        if inverse_total <= 0.0:
            continue
        result[bookmaker] = {
            "home_odds": odds[0],
            "draw_odds": odds[1],
            "away_odds": odds[2],
            "home_prob": inverse[0] / inverse_total,
            "draw_prob": inverse[1] / inverse_total,
            "away_prob": inverse[2] / inverse_total,
            "return_rate": 1.0 / inverse_total,
        }
    return result


def _wdl_features(rows: list[Mapping[str, Any]], prefix: str) -> dict[str, float]:
    by_bookmaker = _wdl_bookmaker_values(rows)
    features: dict[str, float] = {f"{prefix}_bookmaker_count": float(len(by_bookmaker))}
    for key in (
        "home_odds",
        "draw_odds",
        "away_odds",
        "home_prob",
        "draw_prob",
        "away_prob",
        "return_rate",
    ):
        features.update(_summary([values[key] for values in by_bookmaker.values()], f"{prefix}_{key}"))
    probabilities = [
        values[key]
        for values in by_bookmaker.values()
        for key in ("home_prob", "draw_prob", "away_prob")
    ]
    features[f"{prefix}_probability_dispersion"] = (
        pstdev(probabilities) if len(probabilities) > 1 else 0.0
    )
    return features


def _handicap_bookmaker_values(
    rows: list[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for row in rows:
        bookmaker = str(_value(row, "bookmaker")).strip()
        home_water = _finite(_value(row, "handicap_home_odds"))
        away_water = _finite(_value(row, "handicap_away_odds"))
        if not bookmaker or home_water <= 0.0 or away_water <= 0.0:
            continue
        home_decimal = _decimal_odds(home_water)
        away_decimal = _decimal_odds(away_water)
        inverse_total = 1.0 / home_decimal + 1.0 / away_decimal
        if inverse_total <= 0.0:
            continue
        result[bookmaker] = {
            "line": _finite(_value(row, "handicap_line")),
            "home_water": home_water,
            "away_water": away_water,
            "home_prob": (1.0 / home_decimal) / inverse_total,
            "away_prob": (1.0 / away_decimal) / inverse_total,
            "return_rate": 1.0 / inverse_total,
        }
    return result


def _handicap_features(
    rows: list[Mapping[str, Any]], prefix: str
) -> dict[str, float]:
    by_bookmaker = _handicap_bookmaker_values(rows)
    features: dict[str, float] = {f"{prefix}_bookmaker_count": float(len(by_bookmaker))}
    for key in (
        "line",
        "home_water",
        "away_water",
        "home_prob",
        "away_prob",
        "return_rate",
    ):
        features.update(_summary([values[key] for values in by_bookmaker.values()], f"{prefix}_{key}"))
    lines = [round(values["line"] * 4.0) / 4.0 for values in by_bookmaker.values()]
    line_counts = Counter(lines)
    mode_line, mode_count = (0.0, 0)
    if line_counts:
        mode_line, mode_count = sorted(line_counts.items(), key=lambda item: (-item[1], item[0]))[0]
    features[f"{prefix}_line_mode"] = mode_line
    features[f"{prefix}_line_consensus_share"] = (
        mode_count / len(lines) if lines else 0.0
    )
    features[f"{prefix}_home_lower_water_share"] = (
        sum(values["home_water"] < values["away_water"] for values in by_bookmaker.values())
        / len(by_bookmaker)
        if by_bookmaker
        else 0.0
    )
    target = by_bookmaker.get(TARGET_BOOKMAKER, {})
    for key in ("line", "home_water", "away_water", "home_prob", "away_prob", "return_rate"):
        features[f"{prefix}_target_{key}"] = _finite(target.get(key))
    return features


def _movement_features(
    earlier: dict[str, dict[str, float]],
    later: dict[str, dict[str, float]],
    keys: Sequence[str],
    prefix: str,
) -> dict[str, float]:
    common = sorted(set(earlier) & set(later))
    features: dict[str, float] = {f"{prefix}_bookmaker_count": float(len(common))}
    for key in keys:
        deltas = [later[bookmaker][key] - earlier[bookmaker][key] for bookmaker in common]
        features.update(_summary(deltas, f"{prefix}_{key}_delta"))
    return features


def _target_handicap_quote(
    rows: list[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    for row in rows:
        if str(_value(row, "bookmaker")).strip() == TARGET_BOOKMAKER:
            return row
    return None


def _feature_columns(rows: list[dict[str, Any]]) -> list[str]:
    excluded = set(IDENTITY_COLUMNS) | set(LABEL_COLUMNS)
    return sorted({key for row in rows for key in row if key not in excluded})


def _row_for_match(
    match: Mapping[str, Any],
    snapshots: list[Mapping[str, Any]],
    *,
    phase: str,
    close_stage: str,
) -> tuple[dict[str, Any] | None, str]:
    score = _parse_score(_value(match, "actual_score"))
    if score is None:
        return None, "unsettled_or_invalid_score"
    opening_batch = _complete_batch(snapshots, "opening")
    if not opening_batch:
        return None, "missing_complete_opening"
    selected_batch = opening_batch if phase == "opening" else _complete_batch(snapshots, close_stage)
    if not selected_batch:
        return None, f"missing_complete_{close_stage}"

    opening_initial_wdl = _market_rows(opening_batch, "wdl_opening")
    opening_observed_wdl = _market_rows(opening_batch, "wdl")
    opening_initial_handicap = _market_rows(opening_batch, "handicap_opening")
    opening_observed_handicap = _market_rows(opening_batch, "handicap")
    current_wdl = opening_observed_wdl if phase == "opening" else _market_rows(selected_batch, "wdl")
    current_handicap = (
        opening_observed_handicap
        if phase == "opening"
        else _market_rows(selected_batch, "handicap")
    )
    target_quote = _target_handicap_quote(current_handicap)
    if target_quote is None:
        return None, "missing_executable_target_bookmaker"

    captured_at = str(_value(target_quote, "captured_at"))
    kickoff_at = str(_value(target_quote, "kickoff_at"))
    captured = _parse_datetime(captured_at)
    kickoff = _parse_datetime(kickoff_at)
    if captured is None or kickoff is None or captured >= kickoff:
        return None, "invalid_capture_time"

    row: dict[str, Any] = {
        "match_id": str(_value(match, "match_id")),
        "issue": str(_value(match, "issue")),
        "league": str(_value(match, "league")),
        "home_team": str(_value(match, "home_team")),
        "away_team": str(_value(match, "away_team")),
        "phase": phase,
        "stage": "opening" if phase == "opening" else close_stage,
        "opening_captured_at": str(_value(opening_batch[0], "captured_at")),
        "captured_at": captured_at,
        "kickoff_at": kickoff_at,
        "target_bookmaker": TARGET_BOOKMAKER,
        "lead_seconds": (kickoff - captured).total_seconds(),
        "target_handicap_line": _finite(_value(target_quote, "handicap_line")),
        "target_home_water": _finite(_value(target_quote, "handicap_home_odds")),
        "target_away_water": _finite(_value(target_quote, "handicap_away_odds")),
    }

    feature_groups = (
        _wdl_features(opening_initial_wdl, "opening_initial_wdl"),
        _wdl_features(opening_observed_wdl, "opening_observed_wdl"),
        _handicap_features(opening_initial_handicap, "opening_initial_handicap"),
        _handicap_features(opening_observed_handicap, "opening_observed_handicap"),
        _wdl_features(current_wdl, "current_wdl"),
        _handicap_features(current_handicap, "current_handicap"),
        _movement_features(
            _wdl_bookmaker_values(opening_initial_wdl),
            _wdl_bookmaker_values(current_wdl),
            ("home_prob", "draw_prob", "away_prob", "return_rate"),
            "current_vs_opening_initial_wdl",
        ),
        _movement_features(
            _handicap_bookmaker_values(opening_initial_handicap),
            _handicap_bookmaker_values(current_handicap),
            ("line", "home_water", "away_water", "home_prob", "away_prob", "return_rate"),
            "current_vs_opening_initial_handicap",
        ),
        _movement_features(
            _wdl_bookmaker_values(opening_observed_wdl),
            _wdl_bookmaker_values(current_wdl),
            ("home_prob", "draw_prob", "away_prob", "return_rate"),
            "current_vs_opening_observed_wdl",
        ),
        _movement_features(
            _handicap_bookmaker_values(opening_observed_handicap),
            _handicap_bookmaker_values(current_handicap),
            ("line", "home_water", "away_water", "home_prob", "away_prob", "return_rate"),
            "current_vs_opening_observed_handicap",
        ),
    )
    for features in feature_groups:
        row.update(features)

    home_state = settlement_state(score[0], score[1], row["target_handicap_line"], "home")
    away_state = settlement_state(score[0], score[1], row["target_handicap_line"], "away")
    row.update(
        {
            "actual_score": f"{score[0]}-{score[1]}",
            "actual_home_goals": score[0],
            "actual_away_goals": score[1],
            "home_settlement_state": home_state,
            "away_settlement_state": away_state,
            "home_hit": int(home_state in HIT_STATES),
            "away_hit": int(away_state in HIT_STATES),
        }
    )
    return row, "included"


def build_training_dataset(
    matches: list[Mapping[str, Any]],
    snapshots: list[Mapping[str, Any]],
    *,
    phase: str,
    close_stage: str = DEFAULT_CLOSE_STAGE,
    minimum_rows: int = MIN_SETTLED_ROWS_PER_PHASE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if phase not in {"opening", "close"}:
        raise ValueError("phase must be opening or close")
    if close_stage not in CLOSE_STAGES:
        raise ValueError(f"close_stage must be one of {CLOSE_STAGES}")
    minimum = max(int(minimum_rows), 1)
    snapshots_by_match: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for snapshot in snapshots:
        snapshots_by_match[str(_value(snapshot, "match_id"))].append(snapshot)

    rows: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    seen_match_ids: set[str] = set()
    for match in matches:
        match_id = str(_value(match, "match_id"))
        if match_id in seen_match_ids:
            exclusions["duplicate_match_input"] += 1
            continue
        seen_match_ids.add(match_id)
        row, reason = _row_for_match(
            match,
            snapshots_by_match.get(match_id, []),
            phase=phase,
            close_stage=close_stage,
        )
        if row is None:
            exclusions[reason] += 1
            continue
        rows.append(row)
    rows.sort(key=lambda row: (str(row["kickoff_at"]), str(row["match_id"])))

    feature_columns = _feature_columns(rows)
    forbidden = sorted(
        column
        for column in feature_columns
        if any(token in column.casefold() for token in FORBIDDEN_FEATURE_TOKENS)
    )
    duplicate_count = len(rows) - len({(row["match_id"], row["stage"]) for row in rows})
    all_pre_match = all(
        (_parse_datetime(row["captured_at"]) or datetime.max)
        < (_parse_datetime(row["kickoff_at"]) or datetime.min)
        for row in rows
    )
    canonical = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    ready = len(rows) >= minimum and not forbidden and duplicate_count == 0 and all_pre_match
    report = {
        "classification": "prospective_market_training_dataset",
        "generated_at": datetime.now().astimezone().isoformat(),
        "phase": phase,
        "stage": "opening" if phase == "opening" else close_stage,
        "target_bookmaker": TARGET_BOOKMAKER,
        "target_quote_contract": "current_executable_handicap_at_selected_stage",
        "close_requires_complete_opening": phase == "close",
        "strict_hit_states": sorted(HIT_STATES),
        "push_is_hit": False,
        "input_counts": {
            "matches": len(matches),
            "unique_matches": len(seen_match_ids),
            "odds_snapshot_rows": len(snapshots),
        },
        "output_counts": {
            "rows": len(rows),
            "feature_columns": len(feature_columns),
            "excluded_matches": sum(exclusions.values()),
            "exclusions": dict(sorted(exclusions.items())),
        },
        "feature_columns": feature_columns,
        "label_columns": list(LABEL_COLUMNS),
        "leakage_audit": {
            "forbidden_feature_columns": forbidden,
            "duplicate_match_stage_rows": duplicate_count,
            "all_captures_pre_kickoff": all_pre_match,
        },
        "readiness": {
            "settled_rows": len(rows),
            "minimum_required": minimum,
            "ready": ready,
        },
        "dataset_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "training_refusal": "" if ready else (
            f"{phase} dataset has {len(rows)} eligible settled rows; "
            f"at least {minimum} leakage-safe rows are required"
        ),
    }
    return report, rows


def _write_csv(path: Path, rows: list[dict[str, Any]], feature_columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [*IDENTITY_COLUMNS, *feature_columns, *LABEL_COLUMNS]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_training_dataset(
    *,
    phase: str,
    close_stage: str,
    minimum_rows: int,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    repository.init_db()
    report, rows = build_training_dataset(
        [dict(row) for row in repository.list_matches()],
        [dict(row) for row in repository.list_all_odds_snapshots()],
        phase=phase,
        close_stage=close_stage,
        minimum_rows=minimum_rows,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["readiness"]["ready"]:
        raise TrainingDataNotReady(str(report["training_refusal"]))
    _write_csv(output_path, rows, list(report["feature_columns"]))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a leakage-safe one-match one-stage prospective market training dataset."
    )
    parser.add_argument("--phase", choices=("opening", "close"), required=True)
    parser.add_argument("--close-stage", choices=CLOSE_STAGES, default=DEFAULT_CLOSE_STAGE)
    parser.add_argument("--minimum-rows", type=int, default=MIN_SETTLED_ROWS_PER_PHASE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = export_training_dataset(
            phase=args.phase,
            close_stage=args.close_stage,
            minimum_rows=args.minimum_rows,
            output_path=args.output,
            report_path=args.report,
        )
    except TrainingDataNotReady as exc:
        print(str(exc))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
