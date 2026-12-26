from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from bs4 import BeautifulSoup

import collection_repository as repo
from collection_service import (
    COLLECTION_PLACEHOLDER_TEXTS,
    collect_match,
    get_match_analysis,
    has_parseable_asian_handicap_summary,
    normalize_text,
)
from collection_repository import save_analysis
from historical_snapshot_audit import (
    FIELD_POLICY,
    audit_rows,
    non_empty,
    parse_quality_summary,
    split_lines,
    stage_tier,
)
from source_500_client import fetch_html


BLOCKING_FIELDS = (
    "head_to_head_summary",
    "european_odds_movement_summary",
    "asian_handicap_summary",
)
REPAIR_FIELDS = BLOCKING_FIELDS + ("betting_ratio_summary",)
HEAT_FIELD = "betting_heat_summary"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "historical_dimension_repair_latest.json"
ASIAN_SUMMARY_PREFIX = "亚盘平均"


def _unique_settled_rows(issue: str = "") -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in audit_rows():
        if issue and str(row.get("issue") or "") != str(issue):
            continue
        rows.setdefault(str(row.get("match_id") or ""), row)
    return list(rows.values())


def _value_missing(value: Any) -> bool:
    text = normalize_text(str(value or ""))
    if not non_empty(text):
        return True
    return any(token in text for token in COLLECTION_PLACEHOLDER_TEXTS)


def _add_reason(
    reasons: list[dict[str, str]],
    seen: set[tuple[str, str]],
    *,
    field: str,
    severity: str,
    code: str,
    detail: str,
) -> None:
    key = (field, code)
    if key in seen:
        return
    seen.add(key)
    reasons.append(
        {
            "field": field,
            "severity": severity,
            "code": code,
            "detail": detail,
        }
    )


def analyze_row(row: Mapping[str, Any]) -> list[dict[str, str]]:
    reasons: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    quality = parse_quality_summary(str(row.get("collection_quality_summary") or ""))

    if _value_missing(row.get("collected_at")):
        _add_reason(
            reasons,
            seen,
            field="collected_at",
            severity="blocking",
            code="missing_analysis",
            detail="未找到有效采集时间，历史训练样本缺少分析记录。",
        )

    for field in REPAIR_FIELDS:
        value = row.get(field)
        severity = "blocking" if field in BLOCKING_FIELDS else "warning"
        if _value_missing(value):
            _add_reason(
                reasons,
                seen,
                field=field,
                severity=severity,
                code="missing_or_placeholder",
                detail="字段为空或包含采集失败占位文本。",
            )
        if field == "asian_handicap_summary" and not has_parseable_asian_handicap_summary(str(value or "")):
            _add_reason(
                reasons,
                seen,
                field=field,
                severity="blocking",
                code="unparseable_handicap",
                detail="让球亚盘字段无法解析为初盘/即时盘结构。",
            )

        item = quality.get(field, {})
        status = normalize_text(str(item.get("status") or ""))
        if status == "missing":
            _add_reason(
                reasons,
                seen,
                field=field,
                severity=severity,
                code="quality_marked_missing",
                detail="采集质量摘要标记该字段缺失。",
            )
        tier = stage_tier(str(item.get("stage") or ""), str(item.get("source") or ""))
        if tier.startswith("fallback"):
            _add_reason(
                reasons,
                seen,
                field=field,
                severity="warning",
                code="fallback_source",
                detail="历史样本该字段来自候补源，需优先用 500 主源重采。",
            )

    ratio = normalize_text(str(row.get("betting_ratio_summary") or ""))
    heat = normalize_text(str(row.get(HEAT_FIELD) or ""))
    if ratio and heat and ratio != heat:
        _add_reason(
            reasons,
            seen,
            field=HEAT_FIELD,
            severity="warning",
            code="heat_ratio_mismatch",
            detail="投注热度未与投注比保持一致。",
        )
    return reasons


def abnormal_rows(issue: str = "", include_warnings: bool = True) -> list[dict[str, Any]]:
    items = []
    for row in _unique_settled_rows(issue):
        reasons = analyze_row(row)
        if not include_warnings:
            reasons = [item for item in reasons if item["severity"] == "blocking"]
        if not reasons:
            continue
        items.append(
            {
                "issue": row.get("issue"),
                "match_id": row.get("match_id"),
                "match": f"{row.get('home_team')} vs {row.get('away_team')}",
                "reasons": reasons,
            }
        )
    return items


def _backup_database() -> str:
    source = repo.PRIMARY_DB_PATH
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = source.with_name(f"{source.stem}.before_historical_dimension_repair_{stamp}{source.suffix}")
    shutil.copy2(source, target)
    return str(target)


def _latest_analysis_payload(original: Mapping[str, Any], match_id: str) -> dict[str, Any]:
    analysis = get_match_analysis(match_id)
    if analysis is None:
        return dict(original)
    updated = dict(original)
    updated.update(dict(analysis))
    return updated


def normalize_asian_handicap_summary(summary: str) -> str:
    text = normalize_text(summary)
    if has_parseable_asian_handicap_summary(text):
        return text
    if "初盘" not in text or "即时" not in text:
        return text
    prefix = ASIAN_SUMMARY_PREFIX if text.startswith(ASIAN_SUMMARY_PREFIX) else ""
    body = text[len(prefix):].strip() if prefix else text
    marker = "->"
    if marker not in body:
        return text
    initial_part, current_part = body.split(marker, 1)

    def _parse_part(label: str, value: str) -> tuple[str, str, str] | None:
        if label not in value:
            return None
        cells = [item.strip() for item in value.split(label, 1)[1].strip().split("/")]
        if len(cells) != 3:
            return None
        home_odds, line, away_odds = cells
        if not home_odds or not away_odds:
            return None
        return home_odds, line or "0", away_odds

    initial = _parse_part("初盘", initial_part)
    current = _parse_part("即时", current_part)
    if initial is None or current is None:
        return text
    normalized = (
        f"{prefix + ' ' if prefix else ''}"
        f"初盘 {initial[0]}/{initial[1]}/{initial[2]} -> "
        f"即时 {current[0]}/{current[1]}/{current[2]}"
    )
    return normalized if has_parseable_asian_handicap_summary(normalized) else text


def extract_probability_betting_ratio(touzhu_html: str) -> str:
    soup = BeautifulSoup(touzhu_html or "", "html.parser")
    rows: list[list[str]] = []
    for table_row in soup.find_all("tr"):
        cells = [
            normalize_text(cell.get_text(" ", strip=True))
            for cell in table_row.find_all(["th", "td"])
        ]
        if len(cells) < 3:
            continue
        if not any(cell.endswith("%") for cell in cells):
            continue
        rows.append(cells)
    if len(rows) < 3:
        return ""

    ratios: list[str] = []
    for cells in rows[:3]:
        ratio = next((cell for cell in cells[1:] if cell.endswith("%")), "")
        if not ratio:
            return ""
        ratios.append(ratio)
    return f"投注比 胜{ratios[0]} 平{ratios[1]} 负{ratios[2]}"


def repair_missing_betting_ratio_from_500(match_id: str, analysis: dict[str, Any]) -> str:
    if normalize_text(str(analysis.get("betting_ratio_summary") or "")):
        return ""
    with repo.get_connection() as conn:
        row = conn.execute(
            "SELECT touzhu_url FROM matches WHERE match_id = ?",
            (match_id,),
        ).fetchone()
    if row is None:
        return ""
    url = str(row["touzhu_url"] or "").strip()
    if not url:
        return ""
    summary = extract_probability_betting_ratio(fetch_html(url))
    if not summary:
        return ""
    analysis["betting_ratio_summary"] = summary
    analysis[HEAT_FIELD] = summary
    return "filled_betting_ratio_from_500_probability_table"


def rewrite_quality_line_success(summary: str, field: str, *, source: str, quality: float) -> str:
    lines = split_lines(summary)
    rewritten: list[str] = []
    found = False
    for line in lines:
        prefix = line.split(":", 1)[0].strip()
        if prefix.endswith(f".{field}"):
            dimension = prefix.rsplit(".", 1)[0]
            rewritten.append(
                f"{dimension}.{field}: status=success; stage=primary; source={source}; quality={quality:.2f}"
            )
            found = True
        else:
            rewritten.append(line)
    if not found:
        rewritten.append(
            f"dim3_market.{field}: status=success; stage=primary; source={source}; quality={quality:.2f}"
        )
    return "\n".join(rewritten)


def normalize_historical_analysis(analysis: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    updated = dict(analysis)
    changes: list[str] = []
    asian_before = str(updated.get("asian_handicap_summary") or "")
    asian_after = normalize_asian_handicap_summary(asian_before)
    if asian_after != normalize_text(asian_before):
        updated["asian_handicap_summary"] = asian_after
        changes.append("normalized_asian_handicap_zero_line")
    ratio = normalize_text(str(updated.get("betting_ratio_summary") or ""))
    if ratio and normalize_text(str(updated.get(HEAT_FIELD) or "")) != ratio:
        updated[HEAT_FIELD] = ratio
        changes.append("synced_betting_heat_to_ratio")
    if ratio and "betting_ratio_summary: status=missing" in str(updated.get("collection_quality_summary") or ""):
        updated["collection_quality_summary"] = rewrite_quality_line_success(
            str(updated.get("collection_quality_summary") or ""),
            "betting_ratio_summary",
            source="500.com/probability",
            quality=0.72,
        )
        changes.append("cleared_betting_ratio_missing_quality")
    return updated, changes


def repair_historical_dimensions(
    *,
    issue: str = "",
    dry_run: bool = False,
    include_warnings: bool = True,
    limit: int = 0,
    sleep_seconds: float = 0.5,
    backup: bool = True,
) -> dict[str, Any]:
    rows = _unique_settled_rows(issue)
    row_by_match_id = {str(row.get("match_id") or ""): row for row in rows}
    targets = abnormal_rows(issue, include_warnings=include_warnings)
    if limit > 0:
        targets = targets[:limit]

    report: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "dry_run" if dry_run else "repair",
        "scope": {
            "issue": issue,
            "settled_matches": len(rows),
            "targets": len(targets),
            "include_warnings": include_warnings,
        },
        "field_policy": {
            field: FIELD_POLICY.get(field, {})
            for field in REPAIR_FIELDS + (HEAT_FIELD,)
        },
        "backup_path": "",
        "items": [],
        "summary": {},
    }

    if dry_run or not targets:
        report["items"] = targets
    else:
        if backup:
            report["backup_path"] = _backup_database()
        for index, target in enumerate(targets, 1):
            match_id = str(target["match_id"])
            item = dict(target)
            item["before_reasons"] = target["reasons"]
            try:
                collect_match(match_id, fast_mode=True)
                after_row = _latest_analysis_payload(row_by_match_id.get(match_id, {}), match_id)
                normalized_row, changes = normalize_historical_analysis(after_row)
                ratio_change = repair_missing_betting_ratio_from_500(match_id, normalized_row)
                if ratio_change:
                    changes.append(ratio_change)
                normalized_row, normalization_changes = normalize_historical_analysis(normalized_row)
                changes.extend(change for change in normalization_changes if change not in changes)
                if changes:
                    save_analysis(normalized_row)
                    after_row = _latest_analysis_payload(row_by_match_id.get(match_id, {}), match_id)
                    item["normalizations"] = changes
                after_reasons = analyze_row(after_row)
                item["status"] = "repaired" if not after_reasons else "remaining_anomaly"
                item["after_reasons"] = after_reasons
            except Exception as exc:  # noqa: BLE001
                item["status"] = "error"
                item["error"] = str(exc)
            report["items"].append(item)
            if index < len(targets) and sleep_seconds > 0:
                time.sleep(sleep_seconds)

    status_counts: dict[str, int] = {}
    field_counts: dict[str, int] = {}
    severity_counts: dict[str, int] = {}
    for item in report["items"]:
        status = str(item.get("status") or ("dry_run_target" if dry_run else "target"))
        status_counts[status] = status_counts.get(status, 0) + 1
        reasons = item.get("after_reasons") if item.get("after_reasons") is not None else item.get("reasons", [])
        for reason in reasons or []:
            field = str(reason.get("field") or "")
            severity = str(reason.get("severity") or "")
            field_counts[field] = field_counts.get(field, 0) + 1
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
    report["summary"] = {
        "status_counts": status_counts,
        "remaining_field_counts": field_counts,
        "remaining_severity_counts": severity_counts,
        "remaining_policy": (
            "Rows that still have blocking anomalies after 500 primary-source repair must be excluded "
            "from strict historical training/backtesting unless a timestamped pre-match source is added. "
            "Warning-only rows may be kept for profile #45 parity, or excluded in strict sensitivity reports."
        ),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Repair abnormal historical training dimensions using 500 primary source only."
    )
    parser.add_argument("--issue", default="", help="Only repair one issue. Defaults to all historical settled samples.")
    parser.add_argument("--dry-run", action="store_true", help="Only list abnormal matches; do not write database.")
    parser.add_argument("--blocking-only", action="store_true", help="Ignore warning-level anomalies.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum target matches to process.")
    parser.add_argument("--sleep", type=float, default=0.5, help="Delay between match repairs.")
    parser.add_argument("--no-backup", action="store_true", help="Skip database backup before writes.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="JSON report path.")
    args = parser.parse_args(argv)

    report = repair_historical_dimensions(
        issue=str(args.issue or ""),
        dry_run=bool(args.dry_run),
        include_warnings=not bool(args.blocking_only),
        limit=max(int(args.limit or 0), 0),
        sleep_seconds=max(float(args.sleep or 0), 0.0),
        backup=not bool(args.no_backup),
    )
    output = Path(args.output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "mode": report["mode"],
                "scope": report["scope"],
                "backup_path": report["backup_path"],
                "summary": report["summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
