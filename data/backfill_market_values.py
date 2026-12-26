from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import collection_repository
from collection_repository import get_match_analysis, init_db, list_issues, list_matches_by_issue, save_analysis
from collection_service import split_lines, unique_non_empty
from source_market_value_client import (
    ANYSEARCH_MARKET_VALUE_CACHE_PROVIDER,
    TeamMarketValue,
    _clear_failure,
    build_market_value_summary,
    fetch_team_market_value_via_anysearch,
    fetch_team_market_value_with_browser,
)
from playwright_cli_client import PlaywrightCliBrowser, PlaywrightCliSettings


ANALYSIS_FIELDS = (
    "match_id",
    "collected_at",
    "elo_home",
    "elo_away",
    "market_value_summary",
    "recent_form_home",
    "recent_form_away",
    "home_away_form",
    "head_to_head_summary",
    "injury_or_lineup_notes",
    "motivation_or_schedule_notes",
    "european_odds_movement_summary",
    "asian_handicap_summary",
    "betting_heat_summary",
    "media_source_links",
    "collected_sources",
    "collection_quality_summary",
    "remarks",
)

MARKET_VALUE_STATUS_COMPLETE = "complete"
MARKET_VALUE_STATUS_PARTIAL = "partial_one_side"
MARKET_VALUE_STATUS_BOTH_FAILED = "both_failed"
MARKET_VALUE_STATUS_LEGACY = "legacy_not_attempted"
MARKET_VALUE_STATUS_BELOW_BASELINE = "below_local_baseline"
MARKET_VALUE_BACKFILL_CLASSES = (
    MARKET_VALUE_STATUS_PARTIAL,
    MARKET_VALUE_STATUS_BOTH_FAILED,
    MARKET_VALUE_STATUS_LEGACY,
    MARKET_VALUE_STATUS_BELOW_BASELINE,
)


def _row_dict(row: Any) -> dict[str, Any]:
    return {field: row[field] if field in row.keys() else "" for field in ANALYSIS_FIELDS}


def _merge_sources(analysis: dict[str, Any], sources: list[str]) -> None:
    links = split_lines(str(analysis.get("media_source_links", "") or ""))
    labels = split_lines(str(analysis.get("collected_sources", "") or ""))
    for src in sources:
        if ":" not in src:
            continue
        label, url = src.split(":", 1)
        label = label.strip()
        url = url.strip()
        if url:
            links.append(url)
        if label:
            labels.append(label)
    analysis["media_source_links"] = "\n".join(unique_non_empty(links))
    analysis["collected_sources"] = "\n".join(unique_non_empty(labels))


def _append_remarks(analysis: dict[str, Any], remarks: list[str]) -> None:
    existing = split_lines(str(analysis.get("remarks", "") or ""))
    analysis["remarks"] = "\n".join(unique_non_empty(existing + [item for item in remarks if item]))


def _has_complete_market_value_summary(summary: str) -> bool:
    lines = split_lines(summary)
    value_lines = [line for line in lines if "squad market value" in line]
    has_note = any("market value collection note" in line for line in lines)
    return len(value_lines) >= 2 and not has_note


def _has_value_below_local_baseline(
    summary: str,
    local_baselines: dict[str, TeamMarketValue],
) -> bool:
    for team, value in _parse_market_value_lines(summary).items():
        baseline = local_baselines.get(team)
        if baseline is not None and value < baseline.value_eur_m * LOCAL_BASELINE_REJECT_RATIO:
            return True
    return False

def classify_market_value_status(
    analysis: dict[str, Any],
    local_baselines: dict[str, TeamMarketValue] | None = None,
) -> str:
    summary = str(analysis.get("market_value_summary", "") or "")
    remarks = str(analysis.get("remarks", "") or "")
    lines = split_lines(summary)
    value_lines = [line for line in lines if "squad market value" in line]
    if _has_complete_market_value_summary(summary):
        if local_baselines and _has_value_below_local_baseline(summary, local_baselines):
            return MARKET_VALUE_STATUS_BELOW_BASELINE
        return MARKET_VALUE_STATUS_COMPLETE
    if len(value_lines) == 1:
        return MARKET_VALUE_STATUS_PARTIAL
    attempted = "market value collection note" in summary or "market value" in remarks.lower() or "MarketValue" in remarks
    if attempted:
        return MARKET_VALUE_STATUS_BOTH_FAILED
    return MARKET_VALUE_STATUS_LEGACY


def _refresh_market_value_quality_summary(analysis: dict[str, Any]) -> None:
    existing = split_lines(str(analysis.get("collection_quality_summary", "") or ""))
    filtered = [
        line
        for line in existing
        if not (
            "dim1_strength.market_value_summary:" in line
            and "status=missing" in line
        )
    ]
    filtered.append(
        "dim1_strength.market_value_summary: status=success; "
        "stage=backfill; source=Transfermarkt/AnySearch; quality=0.78"
    )
    analysis["collection_quality_summary"] = "\n".join(unique_non_empty(filtered))


def _mark_market_value_missing(analysis: dict[str, Any], reason: str) -> None:
    existing = split_lines(str(analysis.get("collection_quality_summary", "") or ""))
    filtered = [
        line
        for line in existing
        if "dim1_strength.market_value_summary:" not in line
    ]
    reason_text = " ".join(str(reason or "source unavailable").split())[:220]
    filtered.append(
        "dim1_strength.market_value_summary: status=missing; "
        "stage=backfill; source=Transfermarkt/AnySearch; quality=0.00; "
        f"reason={reason_text}"
    )
    analysis["collection_quality_summary"] = "\n".join(unique_non_empty(filtered))


MARKET_VALUE_LINE_RE = re.compile(r"^(?P<team>.+?): squad market value EUR (?P<value>[0-9]+(?:\.[0-9]+)?)m")
LOCAL_BASELINE_MIN_EUR_M = 40.0
LOCAL_BASELINE_REJECT_RATIO = 0.4


def _parse_market_value_lines(summary: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in split_lines(summary):
        match = MARKET_VALUE_LINE_RE.search(line)
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        team = match.group("team").strip()
        if team and value > 0:
            values[team] = value
    return values


def _stable_local_baseline_value(values: list[float]) -> float:
    candidates = sorted(value for value in values if value > 0)
    if not candidates:
        return 0.0
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 2 and candidates[1] > candidates[0] / LOCAL_BASELINE_REJECT_RATIO:
        return candidates[0]
    mid = len(candidates) // 2
    if len(candidates) % 2:
        median = candidates[mid]
    else:
        median = (candidates[mid - 1] + candidates[mid]) / 2
    stable = [value for value in candidates if value <= median / LOCAL_BASELINE_REJECT_RATIO]
    return max(stable or candidates)


def _load_local_market_value_baselines() -> dict[str, TeamMarketValue]:
    values_by_team: dict[str, list[float]] = {}
    for match in _iter_analysis_matches():
        analysis_row = get_match_analysis(match["match_id"])
        if analysis_row is None:
            continue
        analysis = _row_dict(analysis_row)
        if classify_market_value_status(analysis) != MARKET_VALUE_STATUS_COMPLETE:
            continue
        for team, value in _parse_market_value_lines(str(analysis.get("market_value_summary", "") or "")).items():
            values_by_team.setdefault(team, []).append(value)

    baselines: dict[str, TeamMarketValue] = {}
    for team, values in values_by_team.items():
        value = _stable_local_baseline_value(values)
        if value <= 0:
            continue
        baselines[team] = TeamMarketValue(
            team_name=team,
            value_eur_m=value,
            summary=f"{team}: squad market value EUR {value:.2f}m (source: LocalBaseline)",
            source_label="LocalBaseline",
            source_url="local-history",
        )
    return baselines


def _validate_against_local_baseline(value: TeamMarketValue, baseline: TeamMarketValue | None) -> TeamMarketValue:
    if baseline is None or value.value_eur_m <= 0:
        return value
    if value.value_eur_m < baseline.value_eur_m * LOCAL_BASELINE_REJECT_RATIO:
        return TeamMarketValue(
            team_name=value.team_name,
            error=(
                f"market value rejected below local baseline: "
                f"{value.value_eur_m:.2f}m < {LOCAL_BASELINE_REJECT_RATIO:.0%} "
                f"of {baseline.value_eur_m:.2f}m"
            ),
        )
    return value


def _clear_market_value_failures(home_team: str, away_team: str, league: str) -> None:
    for team_name in (home_team, away_team):
        _clear_failure("playwright", team_name)
        _clear_failure(ANYSEARCH_MARKET_VALUE_CACHE_PROVIDER, team_name, league)


def _iter_analysis_matches(issue: str = "", match_id: str = "") -> list[Any]:
    if match_id:
        match_row = get_match_analysis(match_id)
        return [match_row] if match_row is not None else []
    issues = [issue] if issue else list_issues()
    matches: list[Any] = []
    for issue_text in issues:
        matches.extend(list_matches_by_issue(issue_text))
    return matches


def audit_market_values(
    *,
    issue: str = "",
    match_id: str = "",
    classes: tuple[str, ...] = (),
    limit: int = 0,
) -> list[dict[str, str]]:
    init_db()
    rows: list[dict[str, str]] = []
    local_baselines = _load_local_market_value_baselines()
    for match in _iter_analysis_matches(issue=issue, match_id=match_id):
        analysis_row = get_match_analysis(match["match_id"])
        if analysis_row is None or not str(analysis_row["collected_at"] or "").strip():
            continue
        analysis = _row_dict(analysis_row)
        status = classify_market_value_status(analysis, local_baselines)
        if status == MARKET_VALUE_STATUS_COMPLETE:
            continue
        if classes and status not in classes:
            continue
        rows.append(
            {
                "issue": str(match["issue"] or ""),
                "match_id": str(match["match_id"] or ""),
                "league": str(match["league"] or ""),
                "home": str(match["home_team"] or ""),
                "away": str(match["away_team"] or ""),
                "failure_class": status,
                "failure_reason": _market_value_failure_reason(analysis),
                "current_summary": str(analysis.get("market_value_summary", "") or ""),
            }
        )
        if limit and len(rows) >= limit:
            break
    return rows


def _market_value_failure_reason(analysis: dict[str, Any]) -> str:
    summary = str(analysis.get("market_value_summary", "") or "")
    quality = str(analysis.get("collection_quality_summary", "") or "")
    remarks = str(analysis.get("remarks", "") or "")
    reasons = []
    for line in split_lines(summary):
        if "market value collection note" in line:
            reasons.append(line)
    for line in split_lines(quality):
        if "dim1_strength.market_value_summary:" in line and "status=missing" in line:
            reasons.append(line)
    for line in split_lines(remarks):
        if "market value" in line.lower() or "MarketValue" in line:
            reasons.append(line)
    return " | ".join(unique_non_empty(reasons))[:500]


def print_audit_csv(rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "issue",
        "match_id",
        "league",
        "home",
        "away",
        "failure_class",
        "failure_reason",
        "current_summary",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def backup_database() -> Path | None:
    db_path = collection_repository.PRIMARY_DB_PATH
    if not db_path.exists():
        return None
    backup_path = db_path.with_name(f"{db_path.stem}.backup_market_value_{datetime.now():%Y%m%d_%H%M%S}{db_path.suffix}")
    shutil.copy2(db_path, backup_path)
    return backup_path


def backfill_market_values(
    *,
    issue: str = "",
    match_id: str = "",
    limit: int = 0,
    dry_run: bool = False,
    overwrite_partial: bool = False,
    classes: tuple[str, ...] = (),
    use_browser: bool = True,
) -> dict[str, int]:
    init_db()
    scanned = updated = skipped = failed = 0
    team_cache: dict[tuple[str, str], TeamMarketValue] = {}
    local_baselines = _load_local_market_value_baselines()
    browser: PlaywrightCliBrowser | None = None

    def fetch_team(team_name: str, league: str) -> TeamMarketValue:
        nonlocal browser
        key = (team_name, league)
        if key in team_cache:
            return team_cache[key]
        baseline = local_baselines.get(team_name)
        if baseline is not None:
            team_cache[key] = baseline
            return baseline
        value = TeamMarketValue(
            team_name=team_name,
            error="playwright market value skipped for this backfill run",
        )
        if use_browser:
            if browser is None:
                browser = PlaywrightCliBrowser(PlaywrightCliSettings.from_env())
            value = fetch_team_market_value_with_browser(browser, team_name)
        if value.value_eur_m <= 0:
            fallback = fetch_team_market_value_via_anysearch(team_name, league)
            if fallback.value_eur_m > 0:
                value = _validate_against_local_baseline(fallback, baseline)
            elif fallback.error:
                value.error = "; ".join([item for item in (value.error, fallback.error) if item])
        team_cache[key] = value
        return value

    try:
        for match in _iter_analysis_matches(issue=issue, match_id=match_id):
            if limit and scanned >= limit:
                return {
                    "scanned": scanned,
                    "updated": updated,
                    "skipped": skipped,
                    "failed": failed,
                }
            analysis_row = get_match_analysis(match["match_id"])
            if analysis_row is None or not str(analysis_row["collected_at"] or "").strip():
                skipped += 1
                continue
            analysis = _row_dict(analysis_row)
            status = classify_market_value_status(analysis, local_baselines)
            existing_summary = str(analysis_row["market_value_summary"] or "").strip()
            if status == MARKET_VALUE_STATUS_COMPLETE:
                skipped += 1
                continue
            if classes and status not in classes:
                skipped += 1
                continue
            if status == MARKET_VALUE_STATUS_PARTIAL and not overwrite_partial:
                skipped += 1
                continue
            if not classes and existing_summary and not overwrite_partial:
                skipped += 1
                continue

            scanned += 1
            label = f"{match['issue']} {match['home_team']} vs {match['away_team']}"
            print(f"[{scanned}] market value backfill ({status}): {label}", flush=True)
            try:
                league = str(match["league"] or "")
                home_team = str(match["home_team"] or "")
                away_team = str(match["away_team"] or "")
                _clear_market_value_failures(home_team, away_team, league)
                home_value = fetch_team(home_team, league)
                away_value = fetch_team(away_team, league)
                summary = build_market_value_summary(home_value, away_value).strip()
                if not summary or not _has_complete_market_value_summary(summary):
                    failed += 1
                    reason = "; ".join([item for item in (home_value.error, away_value.error) if item])
                    print(f"  miss: {reason}", flush=True)
                    if not dry_run:
                        analysis["market_value_summary"] = ""
                        _mark_market_value_missing(analysis, reason)
                        _append_remarks(
                            analysis,
                            [f"MarketValue backfill failed at {datetime.now():%Y-%m-%d %H:%M:%S}: {reason}"],
                        )
                        save_analysis(analysis)
                    continue

                analysis["market_value_summary"] = summary
                _refresh_market_value_quality_summary(analysis)
                sources = []
                for item in (home_value, away_value):
                    if item.source_url:
                        sources.append(f"{item.source_label or 'MarketValue'}: {item.source_url}")
                _merge_sources(analysis, sources)
                remarks = [f"MarketValue backfill completed at {datetime.now():%Y-%m-%d %H:%M:%S}"]
                remarks.extend(f"MarketValue: {err}" for err in (home_value.error, away_value.error) if err)
                _append_remarks(analysis, remarks)
                if not dry_run:
                    save_analysis(analysis)
                updated += 1
                print("  updated", flush=True)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"  failed: {exc}", flush=True)
    finally:
        if browser is not None:
            browser.close()

    return {
        "scanned": scanned,
        "updated": updated,
        "skipped": skipped,
        "failed": failed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill team squad market values into analyses.")
    parser.add_argument("--issue", default="", help="Only process one issue.")
    parser.add_argument("--match-id", default="", help="Only process one match_id.")
    parser.add_argument("--limit", type=int, default=0, help="Max missing rows to process.")
    parser.add_argument("--audit", action="store_true", help="Print historical market-value anomaly list as CSV.")
    parser.add_argument(
        "--class",
        dest="classes",
        action="append",
        choices=MARKET_VALUE_BACKFILL_CLASSES + ("all",),
        default=[],
        help="Only process one anomaly class. Repeatable. Use all for every class.",
    )
    parser.add_argument("--backup-db", action="store_true", help="Copy football_data.db before a formal write run.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite-partial", action="store_true")
    parser.add_argument(
        "--skip-browser",
        action="store_true",
        help="Skip Playwright/Transfermarkt browser probing and use AnySearch only.",
    )
    parser.add_argument(
        "--playwright-timeout-ms",
        type=int,
        default=0,
        help="Override PLAYWRIGHT_CLI_TIMEOUT_MS for this run.",
    )
    parser.add_argument(
        "--anysearch-timeout",
        type=int,
        default=0,
        help="Override FOOTBALL_ANYSEARCH_TIMEOUT for this run.",
    )
    parser.add_argument(
        "--anysearch-extract-timeout",
        type=int,
        default=0,
        help="Override FOOTBALL_ANYSEARCH_EXTRACT_TIMEOUT for this run.",
    )
    args = parser.parse_args()
    classes = tuple(MARKET_VALUE_BACKFILL_CLASSES if "all" in args.classes else args.classes)
    if args.playwright_timeout_ms > 0:
        os.environ["PLAYWRIGHT_CLI_TIMEOUT_MS"] = str(args.playwright_timeout_ms)
    if args.anysearch_timeout > 0:
        os.environ["FOOTBALL_ANYSEARCH_TIMEOUT"] = str(args.anysearch_timeout)
    if args.anysearch_extract_timeout > 0:
        os.environ["FOOTBALL_ANYSEARCH_EXTRACT_TIMEOUT"] = str(args.anysearch_extract_timeout)
    if args.audit:
        print_audit_csv(
            audit_market_values(
                issue=args.issue,
                match_id=args.match_id,
                classes=classes,
                limit=args.limit,
            )
        )
        return
    if args.backup_db and not args.dry_run:
        backup_path = backup_database()
        if backup_path:
            print(f"database backup: {backup_path}", flush=True)
    print(
        backfill_market_values(
            issue=args.issue,
            match_id=args.match_id,
            limit=args.limit,
            dry_run=args.dry_run,
            overwrite_partial=args.overwrite_partial,
            classes=classes,
            use_browser=not args.skip_browser,
        )
    )


if __name__ == "__main__":
    main()








