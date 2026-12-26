from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import collection_repository as repo


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_label_quality_audit_latest.json")
SIDES = {"home", "away"}
RESULTS = {"home", "away", "push"}


def safe_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def settle_handicap_result(actual_score: str, handicap_line: float) -> str:
    numbers = [int(item) for item in re.findall(r"\d+", str(actual_score or ""))[:2]]
    if len(numbers) != 2:
        return ""
    adjusted_margin = float(numbers[0] - numbers[1]) + float(handicap_line)
    if adjusted_margin > 0:
        return "home"
    if adjusted_margin < 0:
        return "away"
    return "push"


def quarter_line(value: Any) -> float:
    return round(safe_float(value) * 4.0) / 4.0


def action_hit_rate(rows: list[Mapping[str, Any]], *, rounded_line: bool = False) -> dict[str, Any]:
    actions = 0
    hits = 0
    for row in rows:
        action = str(row.get("handicap_recommendation") or "").strip()
        side = str(row.get("handicap_recommended_side") or "").strip()
        if action == "观望" or side not in SIDES:
            continue
        actions += 1
        if rounded_line:
            actual = settle_handicap_result(row.get("actual_score", ""), quarter_line(row.get("handicap_line")))
        else:
            actual = str(row.get("handicap_actual_result") or "").strip()
        if side == actual:
            hits += 1
    return {
        "action_count": actions,
        "hit_count": hits,
        "hit_rate": round(hits / actions, 6) if actions else 0.0,
    }


def audit_rows(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    settled_rows = [
        row
        for row in rows
        if str(row.get("handicap_actual_result") or "").strip() in RESULTS
        and str(row.get("actual_score") or "").strip()
    ]
    stored_vs_formula_mismatches: list[dict[str, Any]] = []
    rounded_changes: list[dict[str, Any]] = []
    current_counts: Counter[str] = Counter()
    rounded_counts: Counter[str] = Counter()
    transitions: Counter[tuple[str, str]] = Counter()
    line_sign_counts: Counter[str] = Counter()

    for row in settled_rows:
        line = safe_float(row.get("handicap_line"))
        stored = str(row.get("handicap_actual_result") or "").strip()
        formula = settle_handicap_result(str(row.get("actual_score") or ""), line)
        rounded = settle_handicap_result(str(row.get("actual_score") or ""), quarter_line(line))

        current_counts[stored] += 1
        rounded_counts[rounded] += 1
        transitions[(stored, rounded)] += 1
        line_sign_counts["negative" if line < 0 else "positive" if line > 0 else "zero"] += 1

        if stored != formula:
            stored_vs_formula_mismatches.append(
                {
                    "issue": row.get("issue", ""),
                    "match_id": row.get("match_id", ""),
                    "actual_score": row.get("actual_score", ""),
                    "handicap_line": line,
                    "stored_result": stored,
                    "formula_result": formula,
                }
            )
        if stored != rounded:
            rounded_changes.append(
                {
                    "issue": row.get("issue", ""),
                    "match_id": row.get("match_id", ""),
                    "actual_score": row.get("actual_score", ""),
                    "handicap_line": round(line, 3),
                    "quarter_line": quarter_line(line),
                    "stored_result": stored,
                    "quarter_result": rounded,
                    "recommended_side": row.get("handicap_recommended_side", ""),
                    "stored_hit": int(row.get("handicap_hit") or 0),
                }
            )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "row_count": len(rows),
        "settled_with_score_count": len(settled_rows),
        "stored_vs_formula_mismatch_count": len(stored_vs_formula_mismatches),
        "stored_vs_formula_mismatch_examples": stored_vs_formula_mismatches[:20],
        "quarter_round_change_count": len(rounded_changes),
        "quarter_round_change_examples": rounded_changes[:40],
        "stored_result_counts": dict(current_counts),
        "quarter_result_counts": dict(rounded_counts),
        "transition_counts": {f"{old}->{new}": count for (old, new), count in transitions.items()},
        "line_sign_counts": dict(line_sign_counts),
        "saved_action_metrics_stored_labels": action_hit_rate(settled_rows),
        "saved_action_metrics_quarter_labels": action_hit_rate(settled_rows, rounded_line=True),
        "notes": [
            "stored_vs_formula checks the current repository formula: home_goals - away_goals + handicap_line.",
            "quarter labels round the stored average line to the nearest 0.25 before settlement.",
            "The script is read-only and does not update feedback_logs or prediction_runs.",
        ],
    }


def main() -> int:
    repo.init_db()
    rows = [dict(row) for row in repo.list_backtest_rows(limit=None)]
    report = audit_rows(rows)
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({key: report[key] for key in (
        "row_count",
        "settled_with_score_count",
        "stored_vs_formula_mismatch_count",
        "quarter_round_change_count",
        "saved_action_metrics_stored_labels",
        "saved_action_metrics_quarter_labels",
    )}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
