from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from collection_repository import DB_PATH
from strategy_validation import issue_bootstrap_lower_bound, max_drawdown


def issue_key(value: str) -> tuple[int, str]:
    text = str(value or "")
    digits = "".join(character for character in text if character.isdigit())
    return (int(digits) if digits else 0, text)


def build_report(db_path: Path) -> dict[str, object]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT p.issue, p.match_id, p.handicap_recommendation,
                   p.handicap_recommended_side, p.handicap_eligible,
                   p.handicap_home_odds, p.handicap_away_odds,
                   CASE
                     WHEN p.handicap_suggested_stake_pct > 0 THEN p.handicap_suggested_stake_pct
                     ELSE p.suggested_stake_pct
                   END AS stake_pct,
                   f.actual_score, f.handicap_settlement_state,
                   f.handicap_hit, f.handicap_roi_delta
            FROM feedback_logs f
            JOIN prediction_runs p ON p.run_id = f.prediction_run_id
            WHERE f.actual_score <> ''
            ORDER BY CAST(p.issue AS INTEGER), p.issue, p.match_id
            """
        ).fetchall()
        executable_wdl_quotes = conn.execute(
            "SELECT COUNT(*) FROM odds_snapshots WHERE market_type='wdl' AND is_executable=1"
        ).fetchone()[0]
        executable_handicap_quotes = conn.execute(
            "SELECT COUNT(*) FROM odds_snapshots WHERE market_type='handicap' AND is_executable=1"
        ).fetchone()[0]
    finally:
        conn.close()

    actions = [
        row for row in rows
        if str(row["handicap_recommendation"] or "") != "观望"
        and str(row["handicap_recommended_side"] or "") in {"home", "away"}
    ]
    issue_rows: dict[str, list[sqlite3.Row]] = defaultdict(list)
    issue_actions: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        issue_rows[str(row["issue"] or "")].append(row)
    for row in actions:
        issue_actions[str(row["issue"] or "")].append(row)
    issues = sorted(issue_rows, key=issue_key)
    rolling_shares: list[float] = []
    if issues:
        for index in range(max(len(issues) - 10 + 1, 1)):
            window = issues[index : index + 10]
            samples = sum(len(issue_rows[issue]) for issue in window)
            selected = sum(len(issue_actions[issue]) for issue in window)
            rolling_shares.append(selected / samples if samples else 0.0)

    state_counts: dict[str, int] = defaultdict(int)
    for row in actions:
        state_counts[str(row["handicap_settlement_state"] or "unknown")] += 1
    hit_count = sum(int(row["handicap_hit"] or 0) for row in actions)
    pushes = state_counts.get("push", 0)
    decisive_count = max(len(actions) - pushes, 0)
    total_stake = sum(float(row["stake_pct"] or 0.0) / 100.0 for row in actions)
    total_roi = sum(float(row["handicap_roi_delta"] or 0.0) for row in actions)
    issue_returns = {
        issue: sum(float(row["handicap_roi_delta"] or 0.0) for row in issue_actions[issue])
        for issue in issues
    }
    issue_roi_on_stake = {}
    for issue in issues:
        stake = sum(float(row["stake_pct"] or 0.0) / 100.0 for row in issue_actions[issue])
        if stake > 0:
            issue_roi_on_stake[issue] = issue_returns[issue] / stake

    proxy_eligible_count = sum(int(row["handicap_eligible"] or 0) for row in rows)
    overall_action_share = len(actions) / len(rows) if rows else 0.0
    rolling_min = min(rolling_shares) if rolling_shares else 0.0
    roi_on_stake = total_roi / total_stake if total_stake > 0 else 0.0
    bootstrap_lower = issue_bootstrap_lower_bound(issue_roi_on_stake)
    return {
        "baseline_version": "handicap_current_corrected_five_state_500_proxy_v1",
        "sample_count": len(rows),
        "issue_count": len(issues),
        "proxy_eligible_count": proxy_eligible_count,
        "proxy_data_eligibility_rate": proxy_eligible_count / len(rows) if rows else 0.0,
        "executable_wdl_quote_count": executable_wdl_quotes,
        "executable_handicap_quote_count": executable_handicap_quotes,
        "action_count": len(actions),
        "overall_action_share": overall_action_share,
        "rolling_10_min_action_share": rolling_min,
        "state_counts": dict(sorted(state_counts.items())),
        "hit_count": hit_count,
        "hit_rate_all_actions": hit_count / len(actions) if actions else 0.0,
        "hit_rate_excluding_push": hit_count / decisive_count if decisive_count else 0.0,
        "total_stake_units": total_stake,
        "total_roi_units": total_roi,
        "roi_on_stake": roi_on_stake,
        "roi_bootstrap_90_lower": bootstrap_lower,
        "max_drawdown_units": max_drawdown(issue_returns),
        "coverage_met": (
            proxy_eligible_count / len(rows) >= 0.95
            and overall_action_share >= 0.70
            and rolling_min >= 0.70
        ) if rows else False,
        "calibration_met": False,
        "hit_noninferiority_met": False,
        "roi_met": roi_on_stake > 0 and bootstrap_lower >= 0,
        "promotion_met": False,
        "promotion_blockers": [
            "Proxy data eligibility is below 95%."
            if (proxy_eligible_count / len(rows) if rows else 0.0) < 0.95 else "",
            "The corrected current strategy is below the 70% overall or rolling execution target."
            if overall_action_share < 0.70 or rolling_min < 0.70 else "",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="handicap_corrected_baseline_report.json")
    args = parser.parse_args()
    report = build_report(Path(DB_PATH))
    report["promotion_blockers"] = [item for item in report["promotion_blockers"] if item]
    output = Path(args.output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
