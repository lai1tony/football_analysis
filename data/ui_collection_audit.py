from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import collection_repository as repo
from collection_service import get_collection_failure_reason, get_collection_warning_reason
from backfill_market_values import LOCAL_BASELINE_REJECT_RATIO, _stable_local_baseline_value


def main() -> None:
    issues = sorted({str(m["issue"]) for m in repo.list_matches()})
    rows = []
    reason_counts = Counter()
    total_fail = 0
    total_warn = 0
    for issue in issues:
        matches = repo.list_matches_by_issue(issue)
        fail = 0
        warn = 0
        reasons = Counter()
        for match in matches:
            analysis = repo.get_match_analysis(match["match_id"])
            failure = get_collection_failure_reason(analysis) if analysis else "未找到对赛采集记录"
            warning = get_collection_warning_reason(analysis) if analysis else ""
            if failure:
                fail += 1
                reasons[failure] += 1
                reason_counts[failure] += 1
            if warning:
                warn += 1
                reasons[warning] += 1
                reason_counts[warning] += 1
        total_fail += fail
        total_warn += warn
        rows.append(
            {
                "issue": issue,
                "matches": len(matches),
                "failures": fail,
                "warnings": warn,
                "top_reason": reasons.most_common(1)[0][0] if reasons else "",
                "all_reasons": json.dumps(reasons.most_common(), ensure_ascii=False),
            }
        )

    out = Path(__file__).resolve().parent / "ui_collection_anomaly_audit_latest.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["issue", "matches", "failures", "warnings", "top_reason", "all_reasons"],
        )
        writer.writeheader()
        writer.writerows(rows)

    value_pattern = re.compile(r"^(.*?): squad market value EUR ([0-9]+(?:\.[0-9]+)?)m")
    values = defaultdict(list)
    for match in repo.list_matches():
        analysis = repo.get_match_analysis(match["match_id"])
        summary = (dict(analysis).get("market_value_summary") if analysis else "") or ""
        for line in summary.splitlines():
            value_match = value_pattern.search(line.strip())
            if not value_match:
                continue
            values[value_match.group(1)].append(
                (
                    float(value_match.group(2)),
                    str(match["issue"]),
                    str(match["match_id"]),
                    f"{match['home_team']} vs {match['away_team']}",
                )
            )
    problems = []
    for team, items in values.items():
        baseline = _stable_local_baseline_value([value for value, *_ in items])
        if baseline <= 0:
            continue
        threshold = baseline * LOCAL_BASELINE_REJECT_RATIO
        for value, issue, match_id, label in [item for item in items if item[0] < threshold]:
            problems.append(
                {
                    "team": team,
                    "low": value,
                    "baseline": baseline,
                    "issue": issue,
                    "match_id": match_id,
                    "match": label,
                }
            )

    print(
        json.dumps(
            {
                "issues_with_anomalies": sum(1 for row in rows if row["failures"] or row["warnings"]),
                "total_failures": total_fail,
                "total_warnings": total_warn,
                "clean_issues": [row["issue"] for row in rows if not row["failures"] and not row["warnings"]],
                "top_reasons": reason_counts.most_common(10),
                "audit_csv": str(out),
                "market_value_problem_count": len(problems),
                "market_value_problems": problems[:80],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    sys.exit(main())

