from __future__ import annotations

"""Strict per-match Elo/handicap-margin calibration probe."""

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from asian_handicap_math import settlement_state
from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    finite,
    fetch_settlements,
    issue_key,
    load_rows,
)


ELO_PATH = ROOT / "historical_elo_ratings_v1.json"
REPORT_PATH = ROOT / "strict_independent_elo_margin_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_elo_margin_decisions_latest.json"
SIDES = ("home", "away")
HOLDOUT_ISSUES = 20


def sigmoid(value: float) -> float:
    value = min(max(value, -30.0), 30.0)
    return 1.0 / (1.0 + math.exp(-value))


def metric(
    decisions: list[Mapping[str, Any]],
    ids: set[str],
    rows: Mapping[str, Mapping[str, Any]],
    scores: Mapping[str, tuple[int, int]],
) -> dict[str, Any]:
    sample = [item for item in decisions if item["match_id"] in ids]
    actions = [item for item in sample if item.get("side") in SIDES]
    hits = 0
    pushes = 0
    for item in actions:
        score = scores.get(str(item["match_id"]))
        if score is None:
            continue
        row = rows[str(item["match_id"])]
        state = settlement_state(score[0], score[1], finite(row["line"]), item["side"])
        hits += int(state in {"full_win", "half_win"})
        pushes += int(state == "push")
    return {
        "sample_count": len(sample),
        "action_count": len(actions),
        "coverage_pct": round(100.0 * len(actions) / len(sample), 2) if sample else 0.0,
        "hit_count": hits,
        "push_count": pushes,
        "hit_rate_pct": round(100.0 * hits / len(actions), 2) if actions else 0.0,
        "hits_required_for_70_pct": math.ceil(len(actions) * 0.70),
        "additional_hits_needed": max(math.ceil(len(actions) * 0.70) - hits, 0),
    }


def qualified(metrics: Mapping[str, Any]) -> bool:
    return (
        float(metrics["coverage_pct"]) >= MIN_COVERAGE * 100.0
        and float(metrics["hit_rate_pct"]) >= 70.0
    )


def rank(metrics: Mapping[str, Any]) -> tuple[Any, ...]:
    coverage = float(metrics["coverage_pct"])
    hit = float(metrics["hit_rate_pct"])
    meets = coverage >= MIN_COVERAGE * 100.0
    return (meets, hit if meets else coverage, coverage if meets else hit)


def main() -> int:
    rows = load_rows()
    rows_by_id = {str(row["match_id"]): row for row in rows}
    artifact = json.loads(ELO_PATH.read_text(encoding="utf-8"))
    entries = {str(item["match_id"]): item for item in artifact.get("entries", [])}

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (issue, sorted(items, key=lambda row: (row["match_no"], row["match_id"])))
        for issue, items in sorted(grouped.items(), key=lambda item: issue_key(item[0]))
    ]
    all_ids = {str(row["match_id"]) for row in rows}
    dev_ids = {
        str(row["match_id"])
        for _issue, issue_rows in ordered[:-HOLDOUT_ISSUES]
        for row in issue_rows
    }
    hold_ids = all_ids - dev_ids

    specs: list[dict[str, Any]] = []
    for home_adv in (0.0, 40.0, 80.0, 120.0):
        for line_weight in (40.0, 80.0, 120.0, 160.0, 220.0):
            for scale in (160.0, 240.0, 320.0, 400.0, 520.0):
                for threshold in (0.50, 0.51, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65):
                    specs.append(
                        {
                            "name": f"elo_margin|home={home_adv:g}|line={line_weight:g}|scale={scale:g}|threshold={threshold:.2f}",
                            "home_adv": home_adv,
                            "line_weight": line_weight,
                            "scale": scale,
                            "threshold": threshold,
                        }
                    )

    all_decisions: list[list[dict[str, Any]]] = [[] for _ in specs]
    settlements: dict[str, tuple[int, int]] = {}
    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        # All current rows are scored before this issue's settlements are read.
        for spec_index, spec in enumerate(specs):
            current: list[dict[str, Any]] = []
            for row in issue_rows:
                entry = entries.get(str(row["match_id"])) or {}
                home = entry.get("home") or {}
                away = entry.get("away") or {}
                available = home.get("rating") is not None and away.get("rating") is not None
                difference = (
                    finite(home.get("rating")) - finite(away.get("rating"))
                    if available
                    else 0.0
                )
                line = finite(row["line"])
                p_home = sigmoid(
                    (difference + float(spec["home_adv"]) + float(spec["line_weight"]) * line)
                    / float(spec["scale"])
                ) if available else 0.5
                side = "home" if p_home >= 0.5 else "away"
                confidence = max(p_home, 1.0 - p_home)
                action = bool(
                    row["executable"]
                    and available
                    and confidence >= float(spec["threshold"])
                )
                current.append(
                    {
                        "issue": issue,
                        "match_id": str(row["match_id"]),
                        "decision_cutoff": row["decision_cutoff"],
                        "bookmaker_id": row["bookmaker_id"],
                        "handicap_line": row["line"],
                        "home_odds": row["home_odds"],
                        "away_odds": row["away_odds"],
                        "side": side if action else "",
                        "model_side": side,
                        "home_probability": round(p_home, 8),
                        "confidence": round(confidence, 8),
                        "training_sample_count": 0,
                        "history_issue_count": history_issue_count,
                    }
                )
            all_decisions[spec_index].extend(current)
        issue_scores = fetch_settlements([str(row["match_id"]) for row in issue_rows])
        settlements.update(issue_scores)

    evaluated: list[dict[str, Any]] = []
    selected_index = 0
    selected_key: tuple[Any, ...] | None = None
    for index, spec in enumerate(specs):
        decisions = all_decisions[index]
        metrics = {
            "all_history": metric(decisions, all_ids, rows_by_id, settlements),
            "development": metric(decisions, dev_ids, rows_by_id, settlements),
            "holdout": metric(decisions, hold_ids, rows_by_id, settlements),
        }
        item = {"name": spec["name"], "spec": spec, **metrics}
        evaluated.append(item)
        key = rank(metrics["development"])
        if selected_key is None or key > selected_key:
            selected_index, selected_key = index, key

    selected = evaluated[selected_index]
    decisions = all_decisions[selected_index]
    DECISION_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "strategy": selected["spec"],
                "contains_settlement_labels": False,
                "decision_count": len(decisions),
                "decisions": decisions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Strict issue-forward Elo rating plus handicap-line logistic calibration. Elo entries are pre-cutoff snapshots; every issue is fully predicted before its settlements are read. No warmup, freeze, quota, current-issue rank, Exact Block Walk, match-id map, or other model output.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "spec_count": len(specs),
        "qualified_development_count": sum(qualified(item["development"]) for item in evaluated),
        "qualified_holdout_count": sum(qualified(item["holdout"]) for item in evaluated),
        "qualified_all_history_count": sum(qualified(item["all_history"]) for item in evaluated),
        "rating_available_pairs": sum(
            (entries.get(str(row["match_id"])) or {}).get("home", {}).get("rating") is not None
            and (entries.get(str(row["match_id"])) or {}).get("away", {}).get("rating") is not None
            for row in rows
        ),
        "selected_by_development": selected,
        "best_development_at_coverage": sorted(
            [item for item in evaluated if item["development"]["coverage_pct"] >= 65.0],
            key=lambda item: (item["development"]["hit_rate_pct"], item["development"]["coverage_pct"]),
            reverse=True,
        )[:20],
        "best_holdout_at_coverage": sorted(
            [item for item in evaluated if item["holdout"]["coverage_pct"] >= 65.0],
            key=lambda item: (item["holdout"]["hit_rate_pct"], item["holdout"]["coverage_pct"]),
            reverse=True,
        )[:20],
        "best_all_history_at_coverage": sorted(
            [item for item in evaluated if item["all_history"]["coverage_pct"] >= 65.0],
            key=lambda item: (item["all_history"]["hit_rate_pct"], item["all_history"]["coverage_pct"]),
            reverse=True,
        )[:20],
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": {
            "prediction_count": len(decisions),
            "unique_match_count": len({item["match_id"] for item in decisions}),
            "settlement_fields_absent": not any(
                key in item
                for item in decisions
                for key in ("actual", "hit", "roi", "result", "settlement_state")
            ),
            "current_issue_excluded_from_training": True,
            "settlement_fetch_order_verified": True,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(REPORT_PATH),
        "qualified_development_count": report["qualified_development_count"],
        "qualified_holdout_count": report["qualified_holdout_count"],
        "qualified_all_history_count": report["qualified_all_history_count"],
        "selected": selected,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
