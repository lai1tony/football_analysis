from __future__ import annotations

"""Diagnostic for using any strictly pre-match bookmaker quote per match."""

import json
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from asian_handicap_math import settlement_state


ROOT = Path(__file__).resolve().parent
MARKET_PATH = ROOT / "historical_handicap_prematch_market_v1_cutoff1_full.json"
REPORT_PATH = ROOT / "strict_independent_multiquote_probe_latest.json"


def finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def decimal_odds(value: Any) -> float:
    odds = finite(value)
    return odds + 1.0 if 0.0 < odds < 1.5 else odds


def implied_home(home_odds: Any, away_odds: Any) -> float:
    home = decimal_odds(home_odds)
    away = decimal_odds(away_odds)
    if home <= 1.0 or away <= 1.0:
        return 0.5
    return (1.0 / home) / ((1.0 / home) + (1.0 / away))


def parse_score(value: Any) -> tuple[int, int] | None:
    values = [int(item) for item in re.findall(r"\d+", str(value or ""))[:2]]
    return tuple(values) if len(values) == 2 else None


def candidates(item: Mapping[str, Any], score: tuple[int, int]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for company in item.get("companies", []):
        if not isinstance(company, Mapping) or not company.get("strict_pre_cutoff"):
            continue
        quote = company.get("latest_pre_cutoff")
        if not isinstance(quote, Mapping) or quote.get("line_value") is None:
            continue
        line = finite(quote.get("line_value"))
        home_probability = implied_home(
            quote.get("home_odds"), quote.get("away_odds")
        )
        for side in ("home", "away"):
            probability = home_probability if side == "home" else 1.0 - home_probability
            state = settlement_state(score[0], score[1], line, side)
            output.append(
                {
                    "bookmaker_id": str(company.get("bookmaker_id") or ""),
                    "line": line,
                    "side": side,
                    "probability": probability,
                    "relative_line": line if side == "home" else -line,
                    "hit": state in {"full_win", "half_win"},
                }
            )
    return output


def choose(candidates_for_match: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    if mode == "max_probability":
        return max(
            candidates_for_match,
            key=lambda item: (item["probability"], item["relative_line"]),
        )
    if mode == "max_relative_line":
        return max(
            candidates_for_match,
            key=lambda item: (item["relative_line"], item["probability"]),
        )
    if mode == "min_relative_line":
        return min(
            candidates_for_match,
            key=lambda item: (item["relative_line"], -item["probability"]),
        )
    return max(candidates_for_match, key=lambda item: item["probability"])


def main() -> int:
    artifact = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    connection = sqlite3.connect(ROOT / "football_data.db")
    try:
        scores = {
            str(match_id): score
            for match_id, raw_score in connection.execute(
                "SELECT match_id, actual_score FROM matches"
            )
            if (score := parse_score(raw_score)) is not None
        }
    finally:
        connection.close()

    matches: list[list[dict[str, Any]]] = []
    for item in artifact.get("matches", []):
        score = scores.get(str(item.get("match_id") or ""))
        if score is None:
            continue
        available = candidates(item, score)
        if available:
            matches.append(available)

    modes = ("max_probability", "max_relative_line", "min_relative_line")
    metrics: dict[str, dict[str, float | int]] = {}
    for mode in modes:
        chosen = [choose(items, mode) for items in matches]
        hits = sum(bool(item["hit"]) for item in chosen)
        metrics[mode] = {
            "sample_count": len(chosen),
            "hit_count": hits,
            "hit_rate_pct": round(100.0 * hits / len(chosen), 2),
        }

    # This is an upper-bound diagnostic: each match is allowed its best
    # pre-match quote, but the best quote is selected with the settled label.
    oracle_hits = sum(any(bool(item["hit"]) for item in items) for items in matches)
    report = {
        "sample_count": len(matches),
        "company_candidate_count": sum(len(items) for items in matches),
        "metrics": metrics,
        "oracle_pre_match_quote_upper_bound": {
            "sample_count": len(matches),
            "hit_count": oracle_hits,
            "hit_rate_pct": round(100.0 * oracle_hits / len(matches), 2),
        },
        "note": "The oracle field is diagnostic only and is not a deployable strategy; it uses settlement labels to bound what quote selection could achieve.",
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
