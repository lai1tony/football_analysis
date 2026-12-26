from __future__ import annotations

import argparse
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import hashlib
import requests
from bs4 import BeautifulSoup

import historical_handicap_market_availability_probe as source


OUTPUT_PATH = Path(__file__).resolve().with_name(
    "historical_handicap_prematch_market_v1.json"
)
ARTIFACT_VERSION = "prematch_market_v1_cutoff5_whitelist500_mainstream_v1"


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _quote_copy(quote: dict[str, Any] | None) -> dict[str, Any] | None:
    if not quote:
        return None
    return {
        "home_odds": _finite(quote.get("home_odds")),
        "line_text": str(quote.get("line_text") or ""),
        "line_value": _finite(quote.get("line_value")),
        "away_odds": _finite(quote.get("away_odds")),
        "changed_at": str(quote.get("changed_at") or ""),
    }


def _quote_datetime(quote: dict[str, Any] | None) -> datetime | None:
    text = str((quote or {}).get("changed_at") or "")
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _movement(
    history: list[dict[str, Any]],
    initial: dict[str, Any] | None,
    latest: dict[str, Any] | None,
) -> dict[str, Any]:
    ordered = list(history)
    if not ordered and initial:
        ordered = [initial]
    if latest and (not ordered or ordered[-1].get("changed_at") != latest.get("changed_at")):
        ordered.append(latest)
    lines = [_finite(row.get("line_value")) for row in ordered]
    home = [_finite(row.get("home_odds")) for row in ordered]
    away = [_finite(row.get("away_odds")) for row in ordered]
    line_deltas = [right - left for left, right in zip(lines, lines[1:])]
    home_deltas = [right - left for left, right in zip(home, home[1:])]
    away_deltas = [right - left for left, right in zip(away, away[1:])]
    return {
        "history_count": len(history),
        "known_change_count": max(len(ordered) - 1, 0),
        "line_change": (lines[-1] - lines[0]) if len(lines) >= 2 else 0.0,
        "home_odds_change": (home[-1] - home[0]) if len(home) >= 2 else 0.0,
        "away_odds_change": (away[-1] - away[0]) if len(away) >= 2 else 0.0,
        "line_up_count": sum(delta > 1e-9 for delta in line_deltas),
        "line_down_count": sum(delta < -1e-9 for delta in line_deltas),
        "line_flat_count": sum(abs(delta) <= 1e-9 for delta in line_deltas),
        "home_odds_up_count": sum(delta > 1e-9 for delta in home_deltas),
        "home_odds_down_count": sum(delta < -1e-9 for delta in home_deltas),
        "away_odds_up_count": sum(delta > 1e-9 for delta in away_deltas),
        "away_odds_down_count": sum(delta < -1e-9 for delta in away_deltas),
    }


def _decimal_probability(odds: float) -> float:
    decimal = odds + 1.0 if 0.0 < odds < 1.5 else odds
    return 1.0 / decimal if decimal > 1.0 else 0.0


def _aggregate(companies: list[dict[str, Any]], cutoff: datetime) -> dict[str, Any]:
    usable = [
        row
        for row in companies
        if row.get("strict_pre_cutoff") and row.get("latest_pre_cutoff")
    ]
    quotes = [row["latest_pre_cutoff"] for row in usable]
    lines = [_finite(row.get("line_value")) for row in quotes]
    home_odds = [_finite(row.get("home_odds")) for row in quotes]
    away_odds = [_finite(row.get("away_odds")) for row in quotes]
    home_probs = [_decimal_probability(value) for value in home_odds]
    away_probs = [_decimal_probability(value) for value in away_odds]
    normalized_home: list[float] = []
    normalized_away: list[float] = []
    for home, away in zip(home_probs, away_probs):
        total = home + away
        normalized_home.append(home / total if total > 0 else 0.5)
        normalized_away.append(away / total if total > 0 else 0.5)
    median_line = statistics.median(lines) if lines else 0.0
    median_home = statistics.median(home_odds) if home_odds else 0.0
    median_away = statistics.median(away_odds) if away_odds else 0.0
    median_home_prob = statistics.median(normalized_home) if normalized_home else 0.5
    median_away_prob = statistics.median(normalized_away) if normalized_away else 0.5
    ages: list[float] = []
    for quote in quotes:
        changed_at = _quote_datetime(quote)
        if changed_at is not None:
            ages.append(max((cutoff - changed_at).total_seconds() / 60.0, 0.0))
    movement = [row.get("movement", {}) for row in usable]
    return {
        "strict_quote_count": len(usable),
        "whitelist_quote_count": len(companies),
        "strict_quote_share": len(usable) / len(companies) if companies else 0.0,
        "line_median": median_line,
        "line_min": min(lines) if lines else 0.0,
        "line_max": max(lines) if lines else 0.0,
        "line_range": (max(lines) - min(lines)) if lines else 0.0,
        "line_mean_abs_deviation": (
            statistics.mean(abs(value - median_line) for value in lines) if lines else 0.0
        ),
        "line_consensus_share": (
            sum(abs(value - median_line) <= 0.125 for value in lines) / len(lines)
            if lines
            else 0.0
        ),
        "home_odds_median": median_home,
        "away_odds_median": median_away,
        "home_odds_range": (max(home_odds) - min(home_odds)) if home_odds else 0.0,
        "away_odds_range": (max(away_odds) - min(away_odds)) if away_odds else 0.0,
        "home_cover_prob_median": median_home_prob,
        "away_cover_prob_median": median_away_prob,
        "market_edge": median_home_prob - median_away_prob,
        "market_side": "home" if median_home_prob >= median_away_prob else "away",
        "latest_quote_age_minutes_median": statistics.median(ages) if ages else 0.0,
        "mean_history_count": (
            statistics.mean(_finite(row.get("history_count")) for row in movement)
            if movement
            else 0.0
        ),
        "mean_known_change_count": (
            statistics.mean(_finite(row.get("known_change_count")) for row in movement)
            if movement
            else 0.0
        ),
        "line_change_median": (
            statistics.median(_finite(row.get("line_change")) for row in movement)
            if movement
            else 0.0
        ),
        "line_up_fraction": (
            sum(_finite(row.get("line_up_count")) for row in movement)
            / max(sum(_finite(row.get("known_change_count")) for row in movement), 1.0)
        ),
        "home_odds_change_median": (
            statistics.median(_finite(row.get("home_odds_change")) for row in movement)
            if movement
            else 0.0
        ),
        "away_odds_change_median": (
            statistics.median(_finite(row.get("away_odds_change")) for row in movement)
            if movement
            else 0.0
        ),
    }


def collect_match_market(row: dict[str, str], cutoff_minutes: int) -> dict[str, Any]:
    match_id = row["match_id"]
    page_url = row["yazhi_url"] or f"https://odds.500.com/fenxi/yazhi-{match_id}.shtml"
    result: dict[str, Any] = {
        **row,
        "page_url": page_url,
        "collection_ok": False,
        "strict_pre_match": False,
        "authoritative_kickoff": None,
        "decision_cutoff": None,
        "companies": [],
        "market_features": {},
        "source_hashes": {},
        "error": "",
    }
    session = requests.Session()
    session.trust_env = False
    try:
        page_response = source._request(
            session,
            page_url,
            headers={
                "User-Agent": source.USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        )
        html = page_response.content.decode("gb18030", errors="ignore")
        kickoff = source.parse_authoritative_kickoff(html)
        if kickoff is None:
            result["error"] = "authoritative_kickoff_not_found"
            return result
        cutoff = kickoff - timedelta(minutes=cutoff_minutes)
        result["collection_ok"] = True
        result["authoritative_kickoff"] = kickoff.strftime("%Y-%m-%d %H:%M:%S")
        result["decision_cutoff"] = cutoff.strftime("%Y-%m-%d %H:%M:%S")
        title = BeautifulSoup(html, "html.parser").title
        result["page_title"] = title.get_text(" ", strip=True) if title else ""
        result["source_hashes"]["page"] = hashlib.sha256(page_response.content).hexdigest()
        static_quotes = source.parse_static_quotes(html, kickoff)
        bookmaker_ids = source.page_bookmaker_ids(html)
        for bookmaker_id in bookmaker_ids:
            static = static_quotes.get(bookmaker_id, {})
            current = static.get("current", {})
            initial = static.get("initial", {})
            history: list[dict[str, Any]] = []
            latest: dict[str, Any] | None = None
            strict = False
            source_name = ""
            endpoint_hash = ""
            error = ""
            if current.get("changed_at") and current["changed_at"] <= cutoff:
                latest = current
                strict = True
                source_name = "static_current"
                history = [item for item in (initial, current) if item.get("changed_at") and item["changed_at"] <= cutoff]
            elif initial.get("changed_at") and initial["changed_at"] <= cutoff:
                try:
                    response = source._history_request(session, match_id, bookmaker_id, page_url)
                    endpoint_hash = hashlib.sha256(response.content).hexdigest()
                    history = [
                        item
                        for item in source.parse_history_rows(response.json(), kickoff)
                        if item["changed_at"] <= cutoff
                    ]
                    if history:
                        latest = history[-1]
                        strict = True
                        source_name = "ajax_history"
                except Exception as exc:  # noqa: BLE001
                    error = str(exc)
                if latest is None:
                    latest = initial
                    source_name = "static_initial_fallback" if latest else ""
            if latest is None:
                continue
            movement = _movement(history, initial, latest)
            company = {
                "bookmaker_id": bookmaker_id,
                "strict_pre_cutoff": strict,
                "source": source_name,
                "latest_pre_cutoff": _quote_copy(latest),
                "initial": _quote_copy(initial),
                "current": _quote_copy(current),
                "movement": movement,
                "endpoint_hash": endpoint_hash,
                "error": error,
            }
            result["companies"].append(company)
            if endpoint_hash:
                result["source_hashes"][f"history_{bookmaker_id}"] = endpoint_hash
        result["strict_pre_match"] = any(
            bool(company["strict_pre_cutoff"]) for company in result["companies"]
        )
        result["market_features"] = _aggregate(result["companies"], cutoff)
        result["market_features"]["kickoff_hour"] = kickoff.hour + kickoff.minute / 60.0
        result["market_features"]["strict_pre_match"] = result["strict_pre_match"]
        result["capture_hash"] = hashlib.sha256(
            json.dumps(result["source_hashes"], sort_keys=True).encode("utf-8")
        ).hexdigest()
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        return result
    finally:
        session.close()


def _write_artifact(path: Path, matches: list[dict[str, Any]], universe_count: int, issue_count: int, cutoff_minutes: int) -> None:
    payload = {
        "artifact_version": ARTIFACT_VERSION,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "research_only": True,
        "database_open_mode": "read_only",
        "contains_settlement_labels": False,
        "universe_count": universe_count,
        "issue_count": issue_count,
        "cutoff_minutes_before_kickoff": cutoff_minutes,
        "kickoff_source": "500 yazhi page p.game_time",
        "ignored_time_source": "500 bookmaker row dt attribute",
        "history_filter": "changed_at <= authoritative_kickoff - cutoff",
        "bookmaker_allowlist_version": source.BOOKMAKER_ALLOWLIST_VERSION,
        "bookmaker_ids": list(source.BOOKMAKER_IDS),
        "match_count": len(matches),
        "matches": matches,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild immutable pre-match Asian-handicap market features.")
    parser.add_argument("--limit", type=int, default=0, help="0 means all settled matches")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cutoff-minutes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    universe = source.load_settled_match_universe()
    if args.limit > 0:
        universe = universe[: args.limit]
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if saved.get("artifact_version") != ARTIFACT_VERSION:
            raise RuntimeError("existing artifact version does not match")
        existing = {
            str(row.get("match_id")): row
            for row in saved.get("matches", [])
            if row.get("match_id")
        }
    pending = [
        row
        for row in universe
        if row["match_id"] not in existing
        or not existing[row["match_id"]].get("collection_ok")
        or not existing[row["match_id"]].get("strict_pre_match")
    ]
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 4))) as executor:
            futures = {
                executor.submit(collect_match_market, row, args.cutoff_minutes): row["match_id"]
                for row in pending
            }
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                existing[result["match_id"]] = result
                completed += 1
                if completed % 20 == 0:
                    ordered = [existing[row["match_id"]] for row in universe if row["match_id"] in existing]
                    _write_artifact(args.output, ordered, len(universe), len({row["issue"] for row in universe}), args.cutoff_minutes)
                    print(f"checkpoint {completed}/{len(pending)}")
    ordered = [existing[row["match_id"]] for row in universe if row["match_id"] in existing]
    _write_artifact(args.output, ordered, len(universe), len({row["issue"] for row in universe}), args.cutoff_minutes)
    strict = sum(bool(row.get("strict_pre_match")) for row in ordered)
    failures = sum(not bool(row.get("collection_ok")) for row in ordered)
    print(json.dumps({
        "match_count": len(ordered),
        "strict_pre_match_count": strict,
        "strict_pre_match_coverage": strict / len(ordered) if ordered else 0.0,
        "collection_failure_count": failures,
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0 if len(ordered) == len(universe) else 2


if __name__ == "__main__":
    raise SystemExit(main())
