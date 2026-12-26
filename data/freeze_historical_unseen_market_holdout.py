from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

import requests

import historical_handicap_market_availability_probe as asian_source
import source_500_client


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "historical_unseen_holdout_26094_26096_manifest.json"
DEFAULT_OUTPUT = ROOT / "historical_unseen_holdout_26094_26096_market.json"
EUROPEAN_HISTORY_URL = "https://odds.500.com/fenxi1/json/ouzhi.php"
EUROPEAN_COMPANY_IDS = ("3", "293", "9", "6", "11")
FORBIDDEN_ROW_KEYS = {
    "actual_score",
    "actual_result",
    "settlement_state",
    "hit",
    "roi",
    "home_goals",
    "away_goals",
}
EUROPEAN_MIN_INTERVAL_SECONDS = 0.12
_EUROPEAN_LOCK = Lock()
_LAST_EUROPEAN_AT = 0.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _request(session: requests.Session, url: str, **kwargs: Any) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, timeout=25, **kwargs)
            response.raise_for_status()
            return response
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < 2:
                time.sleep(1.0 + 1.5 * attempt)
    raise RuntimeError(str(last_error or "request failed"))


def _serialize_asian_point(point: Mapping[str, Any]) -> dict[str, Any]:
    changed_at = point.get("changed_at")
    return {
        "home_odds": float(point.get("home_odds", 0.0) or 0.0),
        "line_text": str(point.get("line_text", "") or ""),
        "line_value": float(point.get("line_value", 0.0) or 0.0),
        "away_odds": float(point.get("away_odds", 0.0) or 0.0),
        "changed_at": (
            changed_at.isoformat(sep=" ")
            if isinstance(changed_at, datetime)
            else str(changed_at or "")
        ),
    }


def merge_asian_points(
    history: list[Mapping[str, Any]],
    static_quote: Mapping[str, Any],
    cutoff: datetime,
) -> list[dict[str, Any]]:
    candidates = [point for point in history if point.get("changed_at") and point["changed_at"] <= cutoff]
    for key in ("initial", "current"):
        point = static_quote.get(key, {}) if static_quote else {}
        if point.get("changed_at") and point["changed_at"] <= cutoff:
            candidates.append(point)
    serialized = [_serialize_asian_point(point) for point in candidates]
    unique = {
        (
            row["changed_at"],
            row["line_value"],
            row["home_odds"],
            row["away_odds"],
        ): row
        for row in serialized
        if row["changed_at"]
    }
    return sorted(unique.values(), key=lambda row: row["changed_at"])


def parse_european_history(payload: Any, cutoff: datetime) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    parsed: list[dict[str, Any]] = []
    for raw in payload:
        if not isinstance(raw, list) or len(raw) < 5:
            continue
        try:
            changed_at = datetime.fromisoformat(str(raw[4]))
            if changed_at > cutoff:
                continue
            parsed.append(
                {
                    "home_odds": float(raw[0]),
                    "draw_odds": float(raw[1]),
                    "away_odds": float(raw[2]),
                    "return_rate": float(raw[3]),
                    "changed_at": changed_at.isoformat(sep=" "),
                }
            )
        except (TypeError, ValueError):
            continue
    parsed.sort(key=lambda row: row["changed_at"])
    return parsed


def _fetch_european_history(
    session: requests.Session,
    match_id: str,
    company_id: str,
    cutoff: datetime,
) -> dict[str, Any]:
    global _LAST_EUROPEAN_AT
    headers = {
        "User-Agent": asian_source.USER_AGENT,
        "Referer": f"https://odds.500.com/fenxi/ouzhi-{match_id}.shtml",
        "X-Requested-With": "XMLHttpRequest",
        "Accept": "application/json, text/javascript, */*; q=0.01",
    }
    try:
        with _EUROPEAN_LOCK:
            wait = EUROPEAN_MIN_INTERVAL_SECONDS - (time.monotonic() - _LAST_EUROPEAN_AT)
            if wait > 0:
                time.sleep(wait)
            response = _request(
                session,
                EUROPEAN_HISTORY_URL,
                params={"fid": match_id, "cid": company_id, "r": "1", "type": "europe"},
                headers=headers,
            )
            _LAST_EUROPEAN_AT = time.monotonic()
        raw = response.json()
        return {
            "company_id": company_id,
            "history": parse_european_history(raw, cutoff),
            "raw_count": len(raw) if isinstance(raw, list) else 0,
            "source_sha256": hashlib.sha256(response.content).hexdigest(),
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "company_id": company_id,
            "history": [],
            "raw_count": 0,
            "source_sha256": "",
            "error": str(exc),
        }


def freeze_match(row: Mapping[str, Any], cutoff_minutes: int) -> dict[str, Any]:
    match_id = str(row.get("match_id", "") or "")
    page_url = str(row.get("yazhi_url", "") or "")
    result: dict[str, Any] = {
        "match_id": match_id,
        "issue": str(row.get("issue", "") or ""),
        "match_no": str(row.get("match_no", "") or ""),
        "league": str(row.get("league", "") or ""),
        "match_time": str(row.get("match_time", "") or ""),
        "home_team": str(row.get("home_team", "") or ""),
        "away_team": str(row.get("away_team", "") or ""),
        "page_url": page_url,
        "authoritative_kickoff": "",
        "decision_cutoff": "",
        "page_sha256": "",
        "asian": {},
        "european": {},
        "error": "",
    }
    session = requests.Session()
    session.trust_env = False
    try:
        page_response = _request(
            session,
            page_url,
            headers={
                "User-Agent": asian_source.USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        )
        html = page_response.content.decode("gb18030", errors="ignore")
        result["page_sha256"] = hashlib.sha256(page_response.content).hexdigest()
        kickoff = asian_source.parse_authoritative_kickoff(html)
        if kickoff is None:
            result["error"] = "authoritative_kickoff_not_found"
            return result
        cutoff = kickoff - timedelta(minutes=int(cutoff_minutes))
        result["authoritative_kickoff"] = kickoff.isoformat(sep=" ")
        result["decision_cutoff"] = cutoff.isoformat(sep=" ")
        static_quotes = asian_source.parse_static_quotes(html, kickoff)
        page_ids = set(asian_source.page_bookmaker_ids(html))

        for bookmaker_id in asian_source.BOOKMAKER_IDS:
            company = {
                "bookmaker_id": bookmaker_id,
                "history": [],
                "raw_count": 0,
                "source_sha256": "",
                "source": "",
                "error": "",
            }
            history: list[Mapping[str, Any]] = []
            if bookmaker_id in page_ids:
                try:
                    response = asian_source._history_request(
                        session, match_id, bookmaker_id, page_url
                    )
                    raw = response.json()
                    history = asian_source.parse_history_rows(raw, kickoff)
                    company["raw_count"] = len(raw) if isinstance(raw, list) else 0
                    company["source_sha256"] = hashlib.sha256(response.content).hexdigest()
                    company["source"] = "ajax_history"
                except Exception as exc:  # noqa: BLE001
                    company["error"] = str(exc)
            company["history"] = merge_asian_points(
                history,
                static_quotes.get(bookmaker_id, {}),
                cutoff,
            )
            if company["history"] and not company["source"]:
                company["source"] = "static_fallback"
            result["asian"][bookmaker_id] = company

        for company_id in EUROPEAN_COMPANY_IDS:
            result["european"][company_id] = _fetch_european_history(
                session, match_id, company_id, cutoff
            )
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        return result
    finally:
        session.close()


def forbidden_row_paths(value: Any, path: str = "rows") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if str(key).casefold() in FORBIDDEN_ROW_KEYS:
                found.append(child_path)
            found.extend(forbidden_row_paths(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(forbidden_row_paths(child, f"{path}[{index}]"))
    return found


def build_artifact(
    manifest: Mapping[str, Any],
    rows: list[dict[str, Any]],
    *,
    manifest_sha256: str,
) -> dict[str, Any]:
    expected_issues = [str(issue) for issue in manifest.get("issues", [])]
    expected_count = int(manifest.get("expected_match_count", 0) or 0)
    duplicate_count = len(rows) - len({str(row.get("match_id", "")) for row in rows})
    observed_issues = sorted({str(row.get("issue", "")) for row in rows})
    forbidden = forbidden_row_paths(rows)
    if len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} rows, got {len(rows)}")
    if observed_issues != sorted(expected_issues):
        raise ValueError(f"unexpected issues: {observed_issues}")
    if duplicate_count:
        raise ValueError(f"duplicate match ids: {duplicate_count}")
    if forbidden:
        raise ValueError(f"forbidden settlement fields: {forbidden[:5]}")

    asian_counts = {
        str(row["match_id"]): sum(
            bool(company.get("history")) for company in row.get("asian", {}).values()
        )
        for row in rows
    }
    european_counts = {
        str(row["match_id"]): sum(
            bool(company.get("history")) for company in row.get("european", {}).values()
        )
        for row in rows
    }
    eligible = [
        row
        for row in rows
        if asian_counts[str(row["match_id"])] >= 6
        and bool(row.get("asian", {}).get("2", {}).get("history"))
        and european_counts[str(row["match_id"])] >= 3
        and not row.get("error")
    ]
    return {
        "classification": "strict_unseen_chronological_market_holdout",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "manifest_path": str(DEFAULT_MANIFEST),
        "manifest_sha256": manifest_sha256,
        "issues": expected_issues,
        "prior_research_last_issue": str(manifest.get("prior_research_last_issue", "")),
        "decision_cutoff_minutes_before_kickoff": int(
            manifest.get("decision_cutoff_minutes_before_kickoff", 1) or 1
        ),
        "contains_settlement_labels": False,
        "existing_decision_artifact_match_overlap": int(
            manifest.get("existing_decision_artifact_match_overlap", -1)
        ),
        "metrics": {
            "match_count": len(rows),
            "duplicate_match_ids": duplicate_count,
            "kickoff_parsed_count": sum(bool(row.get("authoritative_kickoff")) for row in rows),
            "matches_with_at_least_6_asian_bookmakers": sum(count >= 6 for count in asian_counts.values()),
            "matches_with_target_bookmaker_2": sum(
                bool(row.get("asian", {}).get("2", {}).get("history")) for row in rows
            ),
            "matches_with_at_least_3_european_companies": sum(
                count >= 3 for count in european_counts.values()
            ),
            "eligible_market_matches": len(eligible),
            "eligible_market_coverage": len(eligible) / len(rows) if rows else 0.0,
            "forbidden_row_fields": forbidden,
        },
        "rows": rows,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze label-free Asian and European odds trajectories for the unseen SFC holdout."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("final holdout market artifact already exists; refusing to overwrite")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cutoff_minutes = int(manifest["decision_cutoff_minutes_before_kickoff"])
    matches: list[dict[str, Any]] = []
    for issue in manifest["issues"]:
        issue_rows = source_500_client.fetch_issue_matches(str(issue))
        if len(issue_rows) != int(manifest["expected_matches_per_issue"]):
            raise RuntimeError(f"issue {issue} returned {len(issue_rows)} matches")
        matches.extend(issue_rows)
    if len({str(row["match_id"]) for row in matches}) != len(matches):
        raise RuntimeError("duplicate match ids in fetched issue lists")

    partial_path = args.output.with_suffix(".partial.json")
    saved: dict[str, dict[str, Any]] = {}
    if partial_path.exists():
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        saved = {
            str(row["match_id"]): row
            for row in partial.get("rows", [])
            if row.get("match_id")
        }
    pending = [row for row in matches if str(row["match_id"]) not in saved]
    with ThreadPoolExecutor(max_workers=max(1, min(int(args.workers), 4))) as pool:
        futures = {
            pool.submit(freeze_match, row, cutoff_minutes): str(row["match_id"])
            for row in pending
        }
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            saved[str(result["match_id"])] = result
            if index % 5 == 0 or index == len(pending):
                ordered = [saved[str(row["match_id"])] for row in matches if str(row["match_id"]) in saved]
                _write_json(
                    partial_path,
                    {
                        "classification": "partial_unseen_market_holdout",
                        "contains_settlement_labels": False,
                        "rows": ordered,
                    },
                )
                print(f"checkpoint {index}/{len(pending)} total={len(ordered)}/{len(matches)}")

    ordered = [saved[str(row["match_id"])] for row in matches]
    artifact = build_artifact(
        manifest,
        ordered,
        manifest_sha256=sha256_file(args.manifest),
    )
    _write_json(args.output, artifact)
    partial_path.unlink(missing_ok=True)
    print(json.dumps(artifact["metrics"], ensure_ascii=False, indent=2))
    print(str(args.output.resolve()))
    return 0 if artifact["metrics"]["eligible_market_coverage"] >= 0.65 else 2


if __name__ == "__main__":
    raise SystemExit(main())
