from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from asian_handicap_math import (
    decimal_odds,
    expected_value,
    kelly_fraction,
    positive_return_probability,
    settlement_probabilities,
)
from collection_repository import DB_PATH, list_backtest_rows
from feature_engine import build_match_features
from prediction_engine import OUTCOMES, run_handicap_goal_model


def safe_float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def normalized_quarter_line(value: object) -> float:
    return round(safe_float(value) * 4.0) / 4.0


def historical_row_data(row: dict[str, object]) -> dict[str, object]:
    data = dict(row)
    data["recent_form_home"] = data.get("analysis_recent_form_home", "")
    data["recent_form_away"] = data.get("analysis_recent_form_away", "")
    data["home_away_form"] = data.get("analysis_home_away_form", "")
    data["head_to_head_summary"] = data.get("analysis_head_to_head_summary", "")
    return data


def build_updates() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    updates: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for raw_row in list_backtest_rows(limit=None):
        row = dict(raw_row)
        try:
            data = historical_row_data(row)
            snapshot = {
                "snapshot_id": row.get("feature_snapshot_id", 0),
                "feature_payload": row.get("feature_payload", ""),
                **row,
            }
            features = build_match_features(data, snapshot)
            handicap_model = run_handicap_goal_model(data, features)
            line = normalized_quarter_line(row.get("handicap_line"))
            home_states = settlement_probabilities(
                safe_float(handicap_model.get("lambda_home")),
                safe_float(handicap_model.get("lambda_away")),
                line,
                "home",
            )
            away_states = settlement_probabilities(
                safe_float(handicap_model.get("lambda_home")),
                safe_float(handicap_model.get("lambda_away")),
                line,
                "away",
            )
            home_decimal = decimal_odds(row.get("handicap_home_odds"))
            away_decimal = decimal_odds(row.get("handicap_away_odds"))
            handicap_eligible = home_decimal > 1.0 and away_decimal > 1.0
            home_ev = expected_value(home_states, home_decimal) if handicap_eligible else -1.0
            away_ev = expected_value(away_states, away_decimal) if handicap_eligible else -1.0
            selected_side = "home" if home_ev >= away_ev else "away"
            selected_states = home_states if selected_side == "home" else away_states
            selected_ev = max(home_ev, away_ev)
            selected_odds = home_decimal if selected_side == "home" else away_decimal
            full_kelly = kelly_fraction(selected_states, selected_odds) if handicap_eligible else 0.0

            wdl_probabilities = {
                outcome: safe_float(row.get(f"calibrated_{outcome}_prob"))
                or safe_float(row.get(f"final_{outcome}_prob"))
                for outcome in OUTCOMES
            }
            wdl_odds = {outcome: safe_float(row.get(f"market_odds_{outcome}")) for outcome in OUTCOMES}
            wdl_eligible = all(odds > 1.0 for odds in wdl_odds.values())
            wdl_evs = {
                outcome: wdl_probabilities[outcome] * wdl_odds[outcome] - 1.0
                for outcome in OUTCOMES
            }
            updates.append(
                {
                    "run_id": int(row["prediction_run_id"]),
                    "eligible": int(wdl_eligible),
                    "eligibility_reason": "" if wdl_eligible else "missing_500_average_proxy",
                    "odds_source": "500_average_proxy_at_prediction_time",
                    "ev_method": "wdl_500_average_proxy_v1",
                    "ev_home": wdl_evs["home"],
                    "ev_draw": wdl_evs["draw"],
                    "ev_away": wdl_evs["away"],
                    "handicap_line": line,
                    "handicap_eligible": int(handicap_eligible),
                    "handicap_eligibility_reason": "" if handicap_eligible else "missing_500_handicap_proxy",
                    "handicap_ev_method": "asian_five_state_500_average_proxy_v1",
                    "handicap_settlement_probs": json.dumps(
                        {
                            "selected_side": selected_side,
                            "selected": selected_states,
                            "home": home_states,
                            "away": away_states,
                        },
                        ensure_ascii=False,
                    ),
                    "handicap_home_cover_prob": positive_return_probability(home_states),
                    "handicap_away_cover_prob": positive_return_probability(away_states),
                    "handicap_expected_value": selected_ev,
                    "handicap_full_kelly_fraction": full_kelly,
                    "handicap_fractional_kelly_fraction": full_kelly * 0.25,
                }
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(
                {
                    "prediction_run_id": row.get("prediction_run_id", 0),
                    "match_id": row.get("match_id", ""),
                    "reason": str(exc),
                }
            )
    return updates, failures


def backup_database(db_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.with_name(f"{db_path.stem}.pre_proxy_prepare_{stamp}{db_path.suffix}")
    source = sqlite3.connect(db_path)
    backup = sqlite3.connect(backup_path)
    try:
        source.backup(backup)
    finally:
        backup.close()
        source.close()
    return backup_path


def apply_updates(db_path: Path, updates: list[dict[str, object]]) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executemany(
            """
            UPDATE prediction_runs SET
                eligible=:eligible,
                eligibility_reason=:eligibility_reason,
                odds_source=:odds_source,
                ev_method=:ev_method,
                ev_home=:ev_home,
                ev_draw=:ev_draw,
                ev_away=:ev_away,
                handicap_line=:handicap_line,
                handicap_eligible=:handicap_eligible,
                handicap_eligibility_reason=:handicap_eligibility_reason,
                handicap_ev_method=:handicap_ev_method,
                handicap_settlement_probs=:handicap_settlement_probs,
                handicap_home_cover_prob=:handicap_home_cover_prob,
                handicap_away_cover_prob=:handicap_away_cover_prob,
                handicap_expected_value=:handicap_expected_value,
                handicap_full_kelly_fraction=:handicap_full_kelly_fraction,
                handicap_fractional_kelly_fraction=:handicap_fractional_kelly_fraction
            WHERE run_id=:run_id
            """,
            updates,
        )
        conn.commit()
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", default="historical_proxy_prepare_report.json")
    args = parser.parse_args()
    updates, failures = build_updates()
    report: dict[str, object] = {
        "mode": "500_average_proxy_at_prediction_time",
        "sample_count": len(updates) + len(failures),
        "prepared_count": len(updates),
        "failure_count": len(failures),
        "wdl_eligible_count": sum(int(row["eligible"]) for row in updates),
        "handicap_eligible_count": sum(int(row["handicap_eligible"]) for row in updates),
        "failures": failures,
        "applied": False,
    }
    if args.apply:
        report["backup_path"] = str(backup_database(Path(DB_PATH)))
        apply_updates(Path(DB_PATH), updates)
        report["applied"] = True
    output = Path(args.output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
