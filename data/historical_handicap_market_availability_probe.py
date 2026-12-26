from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

import requests
from bs4 import BeautifulSoup

from feature_engine import _handicap_line_to_float


DB_PATH = Path(__file__).resolve().with_name("football_data.db")
OUTPUT_PATH = Path(__file__).resolve().with_name(
    "historical_handicap_market_availability_probe_latest.json"
)
HISTORY_URL = "https://odds.500.com/fenxi1/inc/yazhiajax.php"
BOOKMAKER_IDS = ("2", "3", "4", "5", "6", "9", "14", "280")
BOOKMAKER_ALLOWLIST_VERSION = "500_mainstream_v1"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/124 Safari/537.36"
)
AJAX_MIN_INTERVAL_SECONDS = 0.30
_AJAX_LOCK = Lock()
_LAST_AJAX_AT = 0.0


def _issue_key(value: str) -> tuple[int, str]:
    text = str(value or "").strip()
    return (int(text), text) if text.isdigit() else (10**12, text)


def load_settled_match_universe() -> list[dict[str, str]]:
    connection = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT m.match_id, m.issue, m.match_no, m.match_time,
                   m.home_team, m.away_team, m.yazhi_url
              FROM matches AS m
             WHERE EXISTS (
                       SELECT 1
                         FROM feedback_logs AS f
                        WHERE f.match_id = m.match_id
                          AND IFNULL(f.actual_score, '') <> ''
                   )
             ORDER BY m.issue, CAST(m.match_no AS INTEGER), m.match_id
            """
        ).fetchall()
    finally:
        connection.close()
    result = [{key: str(row[key] or "") for key in row.keys()} for row in rows]
    result.sort(
        key=lambda row: (
            _issue_key(row["issue"]),
            int(row["match_no"]) if row["match_no"].isdigit() else 10**6,
            row["match_id"],
        )
    )
    return result


def evenly_spaced_sample(
    rows: list[dict[str, str]], sample_size: int
) -> list[dict[str, str]]:
    if sample_size <= 0 or not rows:
        return []
    if sample_size == 1:
        return [rows[len(rows) // 2]]
    if sample_size >= len(rows):
        return list(rows)
    indexes = {
        round(index * (len(rows) - 1) / (sample_size - 1))
        for index in range(sample_size)
    }
    return [rows[index] for index in sorted(indexes)]


def parse_authoritative_kickoff(html: str) -> datetime | None:
    soup = BeautifulSoup(html or "", "html.parser")
    node = soup.select_one("p.game_time")
    text = node.get_text(" ", strip=True) if node else ""
    match = re.search(r"(20\d{2}-\d{2}-\d{2}\s+\d{2}:\d{2})", text)
    return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M") if match else None


def page_bookmaker_ids(html: str) -> list[str]:
    soup = BeautifulSoup(html or "", "html.parser")
    available = {
        str(row.get("id") or "").strip()
        for row in soup.select("tr[xls='row'][id]")
    }
    return [bookmaker_id for bookmaker_id in BOOKMAKER_IDS if bookmaker_id in available]


def resolve_history_time(text: str, kickoff: datetime) -> datetime | None:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    full = re.search(r"(20\d{2})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2})", normalized)
    if full:
        return datetime.strptime(full.group(0), "%Y-%m-%d %H:%M")
    partial = re.search(r"(\d{2})-(\d{2})\s+(\d{2}):(\d{2})", normalized)
    if not partial:
        return None
    month, day, hour, minute = (int(value) for value in partial.groups())
    candidates: list[datetime] = []
    for year in (kickoff.year - 1, kickoff.year, kickoff.year + 1):
        try:
            candidates.append(datetime(year, month, day, hour, minute))
        except ValueError:
            continue
    return min(candidates, key=lambda value: abs(value - kickoff)) if candidates else None


def _number(text: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text or "")
    return float(match.group(0)) if match else None


def _cell_text(cell: Any) -> str:
    direct = cell.find(string=True, recursive=False)
    text = str(direct or cell.get_text(" ", strip=True))
    return re.sub(r"\s+", " ", text).strip()


def _clean_line(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _serializable_quote(quote: dict[str, Any] | None) -> dict[str, Any] | None:
    if not quote or quote.get("changed_at") is None:
        return None
    return {
        "home_odds": float(quote["home_odds"]),
        "line_text": str(quote["line_text"] or ""),
        "line_value": float(quote.get("line_value", 0.0) or 0.0),
        "away_odds": float(quote["away_odds"]),
        "changed_at": quote["changed_at"].strftime("%Y-%m-%d %H:%M:%S"),
    }


def parse_static_quotes(
    html: str, kickoff: datetime
) -> dict[str, dict[str, Any]]:
    soup = BeautifulSoup(html or "", "html.parser")
    quotes: dict[str, dict[str, Any]] = {}
    for row in soup.select("tr[xls='row'][id]"):
        bookmaker_id = str(row.get("id") or "").strip()
        if bookmaker_id not in BOOKMAKER_IDS:
            continue
        nested_rows = row.select("table.pl_table_data tr")
        times = row.find_all("time")
        if len(nested_rows) < 2 or len(times) < 2:
            continue
        current_cells = nested_rows[0].find_all("td")
        initial_cells = nested_rows[1].find_all("td")
        if len(current_cells) < 3 or len(initial_cells) < 3:
            continue
        current_time = resolve_history_time(_cell_text(times[0]), kickoff)
        initial_time = resolve_history_time(_cell_text(times[1]), kickoff)
        current_home = _number(_cell_text(current_cells[0]))
        current_away = _number(_cell_text(current_cells[2]))
        initial_home = _number(_cell_text(initial_cells[0]))
        initial_away = _number(_cell_text(initial_cells[2]))
        if not all(value is not None for value in (current_home, current_away, initial_home, initial_away)):
            continue
        current_line_cell = current_cells[1]
        initial_line_cell = initial_cells[1]
        current_line = _clean_line(_cell_text(current_line_cell))
        initial_line = _clean_line(_cell_text(initial_line_cell))
        if not current_line or not initial_line:
            continue
        current_ref = _number(str(current_line_cell.get("ref") or ""))
        initial_ref = _number(str(initial_line_cell.get("ref") or ""))
        quotes[bookmaker_id] = {
            "current": {
                "home_odds": current_home,
                "line_text": current_line,
                "line_value": current_ref if current_ref is not None else -_handicap_line_to_float(current_line),
                "away_odds": current_away,
                "changed_at": current_time,
            },
            "initial": {
                "home_odds": initial_home,
                "line_text": initial_line,
                "line_value": initial_ref if initial_ref is not None else -_handicap_line_to_float(initial_line),
                "away_odds": initial_away,
                "changed_at": initial_time,
            },
        }
    return quotes


def parse_history_rows(payload: Any, kickoff: datetime) -> list[dict[str, Any]]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return []
    if not isinstance(payload, list):
        return []
    parsed: list[dict[str, Any]] = []
    for fragment in payload:
        soup = BeautifulSoup(str(fragment or ""), "html.parser")
        cells = soup.find_all("td")
        if len(cells) < 4:
            continue
        home_odds = _number(_cell_text(cells[0]))
        away_odds = _number(_cell_text(cells[2]))
        line_text = _clean_line(_cell_text(cells[1]))
        changed_at = resolve_history_time(_cell_text(cells[3]), kickoff)
        if (
            changed_at is None
            or home_odds is None
            or away_odds is None
            or home_odds <= 0
            or away_odds <= 0
            or not line_text
        ):
            continue
        parsed.append(
            {
                "home_odds": home_odds,
                "line_text": line_text,
                "line_value": -_handicap_line_to_float(line_text),
                "away_odds": away_odds,
                "changed_at": changed_at,
            }
        )
    parsed.sort(key=lambda row: row["changed_at"])
    return parsed


def _request(session: requests.Session, url: str, **kwargs: Any) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            response = session.get(url, timeout=20, **kwargs)
            response.raise_for_status()
            return response
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(str(last_error or "request failed"))


def _history_request(
    session: requests.Session,
    match_id: str,
    bookmaker_id: str,
    page_url: str,
) -> requests.Response:
    global _LAST_AJAX_AT
    headers = {
        "User-Agent": USER_AGENT,
        "Referer": page_url,
        "X-Requested-With": "XMLHttpRequest",
        "Accept": "application/json, text/javascript, */*; q=0.01",
    }
    last_error: Exception | None = None
    for attempt in range(3):
        with _AJAX_LOCK:
            wait = AJAX_MIN_INTERVAL_SECONDS - (time.monotonic() - _LAST_AJAX_AT)
            if wait > 0:
                time.sleep(wait)
            _LAST_AJAX_AT = time.monotonic()
            try:
                response = session.get(
                    HISTORY_URL,
                    params={
                        "fid": match_id,
                        "id": bookmaker_id,
                        "r": "1",
                        "t": "0",
                    },
                    headers=headers,
                    timeout=20,
                )
                response.raise_for_status()
                return response
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(str(last_error or "history request failed"))


def probe_match(row: dict[str, str], cutoff_minutes: int) -> dict[str, Any]:
    match_id = row["match_id"]
    page_url = row["yazhi_url"] or f"https://odds.500.com/fenxi/yazhi-{match_id}.shtml"
    result: dict[str, Any] = {
        **row,
        "page_url": page_url,
        "page_ok": False,
        "authoritative_kickoff": None,
        "decision_cutoff": None,
        "bookmaker_ids_on_page": [],
        "static_quote_count": 0,
        "companies": [],
        "eligible_pre_cutoff_quote": False,
        "available_with_static_fallback": False,
        "error": "",
    }
    session = requests.Session()
    session.trust_env = False
    try:
        page_response = _request(
            session,
            page_url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        )
        html = page_response.content.decode("gb18030", errors="ignore")
        result["page_ok"] = True
        result["page_sha256"] = hashlib.sha256(page_response.content).hexdigest()
        soup = BeautifulSoup(html, "html.parser")
        result["page_title"] = soup.title.get_text(" ", strip=True) if soup.title else ""
        kickoff = parse_authoritative_kickoff(html)
        if kickoff is None:
            result["error"] = "authoritative_kickoff_not_found"
            return result
        cutoff = kickoff - timedelta(minutes=cutoff_minutes)
        result["authoritative_kickoff"] = kickoff.strftime("%Y-%m-%d %H:%M:%S")
        result["decision_cutoff"] = cutoff.strftime("%Y-%m-%d %H:%M:%S")
        bookmaker_ids = page_bookmaker_ids(html)
        result["bookmaker_ids_on_page"] = bookmaker_ids
        static_quotes = parse_static_quotes(html, kickoff)
        result["static_quote_count"] = len(static_quotes)
        companies: list[dict[str, Any]] = []
        for bookmaker_id in bookmaker_ids:
            company: dict[str, Any] = {
                "bookmaker_id": bookmaker_id,
                "ajax_attempted": False,
                "request_ok": False,
                "history_count": 0,
                "pre_cutoff_count": 0,
                "static_current": None,
                "static_initial": None,
                "latest_pre_cutoff": None,
                "available_pre_cutoff": False,
                "strict_pre_cutoff": False,
                "source": "",
                "error": "",
            }
            static = static_quotes.get(bookmaker_id, {})
            current = static.get("current", {})
            initial = static.get("initial", {})
            company["static_current"] = _serializable_quote(current)
            company["static_initial"] = _serializable_quote(initial)
            if current.get("changed_at") and current["changed_at"] <= cutoff:
                company["latest_pre_cutoff"] = _serializable_quote(current)
                company["available_pre_cutoff"] = True
                company["strict_pre_cutoff"] = True
                company["source"] = "static_current"
                companies.append(company)
                continue
            if initial.get("changed_at") and initial["changed_at"] <= cutoff:
                company["ajax_attempted"] = True
                try:
                    history_response = _history_request(
                        session, match_id, bookmaker_id, page_url
                    )
                    company["request_ok"] = True
                    company["history_sha256"] = hashlib.sha256(history_response.content).hexdigest()
                    history = parse_history_rows(history_response.json(), kickoff)
                    pre_cutoff = [item for item in history if item["changed_at"] <= cutoff]
                    company["history_count"] = len(history)
                    company["pre_cutoff_count"] = len(pre_cutoff)
                    if pre_cutoff:
                        company["latest_pre_cutoff"] = _serializable_quote(pre_cutoff[-1])
                        company["available_pre_cutoff"] = True
                        company["strict_pre_cutoff"] = True
                        company["source"] = "ajax_history"
                except Exception as exc:  # noqa: BLE001
                    company["error"] = str(exc)
                if not company["available_pre_cutoff"]:
                    company["latest_pre_cutoff"] = _serializable_quote(initial)
                    company["available_pre_cutoff"] = company["latest_pre_cutoff"] is not None
                    company["source"] = "static_initial_fallback" if company["available_pre_cutoff"] else ""
            companies.append(company)
        result["companies"] = companies
        result["eligible_pre_cutoff_quote"] = any(
            company["strict_pre_cutoff"] for company in companies
        )
        result["available_with_static_fallback"] = any(
            company["available_pre_cutoff"] for company in companies
        )
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        return result
    finally:
        session.close()


def summarize(
    universe: list[dict[str, str]],
    sample: list[dict[str, str]],
    matches: list[dict[str, Any]],
    cutoff_minutes: int,
) -> dict[str, Any]:
    probed = len(matches)
    eligible = sum(bool(row["eligible_pre_cutoff_quote"]) for row in matches)
    companies = [company for row in matches for company in row["companies"]]
    request_ok = sum(bool(company["request_ok"]) for company in companies)
    with_history = sum(int(company["history_count"]) > 0 for company in companies)
    ajax_attempts = sum(bool(company["ajax_attempted"]) for company in companies)
    fallback_eligible = sum(bool(row.get("available_with_static_fallback")) for row in matches)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "research_only": True,
        "database_open_mode": "read_only",
        "settlement_values_queried_for_features": False,
        "universe_selection": "feedback_logs has actual_score; score value is not used in probe",
        "universe_count": len(universe),
        "universe_issue_count": len({row["issue"] for row in universe}),
        "sample_selection": "evenly_spaced_by_issue_match_order",
        "sample_count": len(sample),
        "cutoff_minutes_before_kickoff": cutoff_minutes,
        "kickoff_source": "500 yazhi page p.game_time",
        "ignored_time_source": "500 bookmaker row dt attribute",
        "history_filter": "changed_at <= authoritative_kickoff - cutoff",
        "bookmaker_allowlist_version": BOOKMAKER_ALLOWLIST_VERSION,
        "bookmaker_ids": list(BOOKMAKER_IDS),
        "metrics": {
            "probed_match_count": probed,
            "page_success_count": sum(bool(row["page_ok"]) for row in matches),
            "kickoff_parsed_count": sum(bool(row["authoritative_kickoff"]) for row in matches),
            "matches_with_whitelist_company_count": sum(
                bool(row["bookmaker_ids_on_page"]) for row in matches
            ),
            "matches_with_pre_cutoff_quote_count": eligible,
            "pre_cutoff_quote_coverage": eligible / probed if probed else 0.0,
            "coverage_at_least_70_percent": bool(probed and eligible / probed >= 0.70),
            "matches_with_quote_including_static_fallback_count": fallback_eligible,
            "quote_coverage_including_static_fallback": (
                fallback_eligible / probed if probed else 0.0
            ),
            "ajax_attempt_count": ajax_attempts,
            "company_endpoint_count": len(companies),
            "company_endpoint_success_count": request_ok,
            "company_endpoint_with_history_count": with_history,
        },
        "matches": matches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe historical 500 Asian-handicap histories without reading result labels."
    )
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--cutoff-minutes", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    universe = load_settled_match_universe()
    sample = evenly_spaced_sample(universe, args.sample_size)
    matches: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 8))) as executor:
        futures = {
            executor.submit(probe_match, row, args.cutoff_minutes): row["match_id"]
            for row in sample
        }
        for future in as_completed(futures):
            matches.append(future.result())
    sample_order = {row["match_id"]: index for index, row in enumerate(sample)}
    matches.sort(key=lambda row: sample_order[row["match_id"]])
    report = summarize(universe, sample, matches, args.cutoff_minutes)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(str(args.output.resolve()))
    return 0 if report["metrics"]["coverage_at_least_70_percent"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
