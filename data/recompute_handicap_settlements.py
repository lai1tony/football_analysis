from __future__ import annotations

import argparse
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from asian_handicap_math import settle_bet, settlement_state
from collection_repository import DB_PATH


def build_updates(db_path: Path) -> list[dict[str, object]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT f.feedback_id, f.actual_score,
                   f.handicap_actual_result AS old_handicap_actual_result,
                   f.handicap_settlement_state AS old_handicap_settlement_state,
                   f.handicap_hit AS old_handicap_hit,
                   f.handicap_roi_delta AS old_handicap_roi_delta,
                   p.handicap_line,
                   p.handicap_recommendation, p.handicap_recommended_side,
                   p.handicap_home_odds, p.handicap_away_odds,
                   p.handicap_suggested_stake_pct, p.suggested_stake_pct
            FROM feedback_logs f
            JOIN prediction_runs p ON p.run_id = f.prediction_run_id
            WHERE f.actual_score <> ''
            """
        ).fetchall()
    finally:
        conn.close()
    updates: list[dict[str, object]] = []
    for row in rows:
        goals = [int(value) for value in re.findall(r"\d+", str(row["actual_score"] or ""))[:2]]
        if len(goals) != 2:
            continue
        line = float(row["handicap_line"] or 0.0)
        side = str(row["handicap_recommended_side"] or "")
        home_state = settlement_state(goals[0], goals[1], line, "home")
        actual_result = (
            "home" if home_state in {"full_win", "half_win"}
            else "away" if home_state in {"full_loss", "half_loss"}
            else "push"
        )
        selected_state = settlement_state(goals[0], goals[1], line, side) if side in {"home", "away"} else home_state
        actionable = (
            str(row["handicap_recommendation"] or "") != "观望"
            and side in {"home", "away"}
        )
        hit = int(actionable and selected_state in {"full_win", "half_win"})
        roi_delta = 0.0
        stake_pct = 0.0
        odds = 0.0
        if actionable:
            odds = float(row[f"handicap_{side}_odds"] or 0.0)
            stake_pct = float(row["handicap_suggested_stake_pct"] or 0.0)
            if stake_pct <= 0:
                stake_pct = float(row["suggested_stake_pct"] or 0.0)
            stake = stake_pct / 100.0
            if odds > 0 and stake > 0:
                _state, payoff = settle_bet(goals[0], goals[1], line, side, odds)
                roi_delta = round(stake * payoff, 6)
        updates.append(
            {
                "feedback_id": int(row["feedback_id"]),
                "handicap_actual_result": actual_result,
                "handicap_settlement_state": selected_state,
                "handicap_hit": hit,
                "handicap_roi_delta": roi_delta,
                "actionable": actionable,
                "stake_pct": stake_pct,
                "odds": odds,
                "old_handicap_actual_result": str(row["old_handicap_actual_result"] or ""),
                "old_handicap_settlement_state": str(row["old_handicap_settlement_state"] or ""),
                "old_handicap_hit": int(row["old_handicap_hit"] or 0),
                "old_handicap_roi_delta": float(row["old_handicap_roi_delta"] or 0.0),
            }
        )
    return updates


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute Asian-handicap feedback with five-state settlement.")
    parser.add_argument("--apply", action="store_true", help="Write updates after creating a database backup.")
    parser.add_argument("--output", default="handicap_settlement_recompute_dry_run.json")
    args = parser.parse_args()
    db_path = Path(DB_PATH)
    updates = build_updates(db_path)
    output_path = Path(args.output)
    output_path.write_text(json.dumps(updates, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.apply:
        print(f"dry-run: {len(updates)} rows; report={output_path}")
        return 0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.with_name(f"{db_path.stem}.pre_handicap_recompute_{stamp}{db_path.suffix}")
    source = sqlite3.connect(db_path)
    backup = sqlite3.connect(backup_path)
    try:
        source.backup(backup)
    finally:
        backup.close()
        source.close()
    conn = sqlite3.connect(db_path)
    try:
        conn.executemany(
            """
            UPDATE feedback_logs SET
                handicap_actual_result=:handicap_actual_result,
                handicap_settlement_state=:handicap_settlement_state,
                handicap_hit=:handicap_hit,
                handicap_roi_delta=:handicap_roi_delta
            WHERE feedback_id=:feedback_id
            """,
            updates,
        )
        conn.commit()
    finally:
        conn.close()
    print(f"applied: {len(updates)} rows; backup={backup_path}; report={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
