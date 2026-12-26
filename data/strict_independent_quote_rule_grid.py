from __future__ import annotations

"""Predeclare and validate independent executable-quote handicap rules."""

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import strict_independent_65pct_strategy_search as base


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "strict_independent_quote_rule_grid_latest.json"
DECISIONS = ROOT / "strict_independent_quote_rule_grid_decisions_latest.json"
AGGREGATE_WIDTH = 24
QUOTE_WIDTH = 20


def quote_direction(row: Mapping[str, Any], bookmaker: str) -> int:
    index = base.BOOKMAKERS.index(bookmaker)
    offset = AGGREGATE_WIDTH + index * QUOTE_WIDTH
    values = row["market_vector"]
    if values[offset] < 0.5:
        return -1
    return int(values[offset + 2] >= 0.5)


def directions(row: Mapping[str, Any]) -> dict[str, int]:
    executable = int(row["market_home"] >= 0.5) if row["executable"] else -1
    majority = int(row["home_vote_share"] >= 0.5)
    aggregate = int(row["aggregate_market_home"] >= 0.5)
    line = base.finite(row["line"])
    trajectory = list(row["trajectory_vector"])

    def trajectory_values(start: int) -> tuple[int, int, int, int, int]:
        chunk = (trajectory[start : start + 31] + [0.0] * 31)[:31]
        if chunk[0] <= 0.0:
            return -1, -1, -1, -1, -1
        first = int(chunk[11] <= chunk[16])
        last = int(chunk[12] <= chunk[17])
        line_move = 1 if chunk[6] > 0.0 else 0 if chunk[6] < 0.0 else last
        water_move = 1 if chunk[13] < chunk[18] else 0 if chunk[18] < chunk[13] else last
        return first, last, line_move, water_move, int(chunk[0])

    bid2_first, bid2_last, bid2_line, bid2_water, _bid2_count = trajectory_values(0)
    bid3_first, bid3_last, bid3_line, bid3_water, _bid3_count = trajectory_values(31)

    european = base.numeric_tokens(row.get("european_odds_movement_summary"), 9)
    initial_european = base.normalized_three_way(european[:3])
    latest_european = base.normalized_three_way(european[3:6])
    european_initial = int(initial_european[0] >= initial_european[2])
    european_latest = int(latest_european[0] >= latest_european[2])
    european_move = int(
        latest_european[0] - initial_european[0]
        >= latest_european[2] - initial_european[2]
    )

    asian = base.numeric_tokens(row.get("asian_handicap_summary"), 6)
    asian_initial = int(asian[0] <= asian[2]) if any(asian[:3]) else executable
    asian_latest = int(asian[3] <= asian[5]) if any(asian[3:6]) else executable

    betting = base.numeric_tokens(row.get("betting_ratio_summary"), 3)
    betting_direction = int(betting[0] >= betting[2]) if sum(betting) > 0.0 else -1
    h2h = base.numeric_tokens(row.get("head_to_head_summary"), 6)
    h2h_direction = int(h2h[1] >= h2h[3]) if h2h[0] > 0.0 else -1

    public_signals = [
        value
        for value in (
            executable,
            majority,
            aggregate,
            european_latest,
            asian_latest,
            betting_direction,
            bid2_last,
            bid3_last,
            h2h_direction,
        )
        if value >= 0
    ]
    public_majority = int(sum(public_signals) * 2 >= len(public_signals))
    values = {
        "execution_lower_water": executable,
        "majority_lower_water": majority,
        "aggregate_market": aggregate,
        "favorite": 1 if line < 0.0 else 0 if line > 0.0 else executable,
        "underdog": 0 if line < 0.0 else 1 if line > 0.0 else 1 - executable,
        "bid2_first_lower_water": bid2_first,
        "bid2_last_lower_water": bid2_last,
        "bid2_line_move": bid2_line,
        "bid2_water_move": bid2_water,
        "bid3_first_lower_water": bid3_first,
        "bid3_last_lower_water": bid3_last,
        "bid3_line_move": bid3_line,
        "bid3_water_move": bid3_water,
        "european_initial_favorite": european_initial,
        "european_latest_favorite": european_latest,
        "european_probability_move": european_move,
        "asian_average_initial_lower_water": asian_initial,
        "asian_average_latest_lower_water": asian_latest,
        "betting_public_side_or_execution": betting_direction if betting_direction >= 0 else executable,
        "h2h_side_or_execution": h2h_direction if h2h_direction >= 0 else executable,
        "bid2_bid3_consensus_or_execution": (
            bid2_last if bid2_last >= 0 and bid2_last == bid3_last else executable
        ),
        "euro_asian_consensus_or_execution": (
            european_latest if european_latest == asian_latest else executable
        ),
        "public_signal_majority": public_majority,
    }
    values.update(
        {f"bookmaker_{bookmaker}_lower_water": quote_direction(row, bookmaker) for bookmaker in base.EXECUTION_PRIORITY}
    )
    return values


def condition_families(rows: list[Mapping[str, Any]]) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
    executable = np.asarray([bool(row["executable"]) for row in rows])
    agreement = np.asarray([base.finite(row["agreement"]) for row in rows])
    quote_count = np.asarray([base.finite(row["market_vector"][0]) for row in rows])
    line_consensus = np.asarray([base.finite(row["market_vector"][8]) for row in rows])
    abs_line = np.asarray([abs(base.finite(row["line"])) for row in rows])
    price_confidence = np.asarray([abs(base.finite(row["market_home"], 0.5) - 0.5) * 2.0 for row in rows])
    trajectory_count = np.asarray([base.finite(row["trajectory_vector"][0]) for row in rows])
    bid3_trajectory_count = np.asarray([base.finite(row["trajectory_vector"][31]) for row in rows])
    bookmaker_two = np.asarray([row["bookmaker_id"] == "2" for row in rows])
    european_gap = np.asarray(
        [
            abs(
                base.normalized_three_way(
                    base.numeric_tokens(row.get("european_odds_movement_summary"), 9)[3:6]
                )[0]
                - base.normalized_three_way(
                    base.numeric_tokens(row.get("european_odds_movement_summary"), 9)[3:6]
                )[2]
            )
            for row in rows
        ]
    )
    public_consensus = []
    for row in rows:
        values = directions(row)
        signals = [
            values[name]
            for name in (
                "execution_lower_water",
                "majority_lower_water",
                "aggregate_market",
                "european_latest_favorite",
                "asian_average_latest_lower_water",
                "bid2_last_lower_water",
                "bid3_last_lower_water",
            )
            if values[name] >= 0
        ]
        public_consensus.append(max(sum(signals), len(signals) - sum(signals)) / len(signals))
    public_consensus = np.asarray(public_consensus)
    return [
        ("executable", [("executable", executable)]),
        ("agreement", [(f"agreement>={value:.2f}", agreement >= value) for value in (0.0, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)]),
        ("quote_count", [(f"quote_count>={value}", quote_count >= value) for value in (0, 5, 6, 7)]),
        ("line_consensus", [(f"line_consensus>={value:.3f}", line_consensus >= value) for value in (0.0, 0.50, 0.625, 0.75)]),
        ("abs_line", [(f"abs_line<={value:.2f}", abs_line <= value) for value in (0.50, 0.75, 1.00, 1.50, 5.00)]),
        ("price_confidence", [(f"price_confidence>={value:.2f}", price_confidence >= value) for value in (0.0, 0.02, 0.04, 0.06, 0.08)]),
        ("trajectory_count", [(f"both_trajectory_count>={value}", np.minimum(trajectory_count, bid3_trajectory_count) >= value) for value in (0, 2, 5)]),
        ("european_gap", [(f"european_gap>={value:.2f}", european_gap >= value) for value in (0.0, 0.05, 0.10, 0.15)]),
        ("public_consensus", [(f"public_consensus>={value:.2f}", public_consensus >= value) for value in (0.50, 0.60, 0.70)]),
        ("bookmaker_two", [("bookmaker_id=2", bookmaker_two)]),
    ]


def gate_masks(rows: list[Mapping[str, Any]]) -> list[tuple[str, np.ndarray]]:
    families = condition_families(rows)
    unique: dict[bytes, tuple[str, np.ndarray]] = {
        np.ones(len(rows), dtype=bool).tobytes(): ("all", np.ones(len(rows), dtype=bool))
    }
    for _name, conditions in families:
        for label, mask in conditions:
            unique[mask.tobytes()] = label, mask
    for left, right in combinations(families, 2):
        for left_label, left_mask in left[1]:
            for right_label, right_mask in right[1]:
                mask = left_mask & right_mask
                unique[mask.tobytes()] = f"{left_label}&{right_label}", mask
    return list(unique.values())


def metric(action: np.ndarray, side: np.ndarray, actual: np.ndarray, subset: np.ndarray) -> dict[str, Any]:
    selected = action & subset
    actions = int(selected.sum())
    hits = int(((side == actual) & selected).sum())
    pushes = int(((actual == 2) & selected).sum())
    samples = int(subset.sum())
    return {
        "sample_count": samples,
        "action_count": actions,
        "coverage_pct": round(actions / samples * 100.0, 2) if samples else 0.0,
        "hit_count": hits,
        "push_count": pushes,
        "hit_rate_pct": round(hits / actions * 100.0, 2) if actions else 0.0,
        "hits_required_for_70_pct": math.ceil(actions * 0.70),
        "additional_hits_needed": max(math.ceil(actions * 0.70) - hits, 0),
    }


def rank(item: Mapping[str, Any], key: str) -> tuple[bool, float, float]:
    values = item[key]
    return values["coverage_pct"] >= 65.0, values["hit_rate_pct"], values["coverage_pct"]


def main() -> int:
    rows = base.load_rows()  # pre-match inputs only
    issues = sorted({str(row["issue"]) for row in rows}, key=base.issue_key)
    issue_values = np.asarray([str(row["issue"]) for row in rows])
    subsets = {
        "all_history": np.ones(len(rows), dtype=bool),
        "development": np.isin(issue_values, issues[:-20]),
        "holdout_last20": np.isin(issue_values, issues[-20:]),
        "first_half": np.isin(issue_values, issues[: len(issues) // 2]),
        "last_half": np.isin(issue_values, issues[len(issues) // 2 :]),
    }
    direction_rows = [directions(row) for row in rows]
    direction_names = list(direction_rows[0])
    direction_matrix = np.asarray([[item[name] for name in direction_names] for item in direction_rows], dtype=np.int8)
    gates = gate_masks(rows)

    # All candidate actions are materialized before settlement labels are read.
    candidates: list[dict[str, Any]] = []
    for index, name in enumerate(direction_names):
        raw = direction_matrix[:, index]
        valid = raw >= 0
        for flip in (False, True):
            side = np.where(valid, raw ^ int(flip), -1).astype(np.int8)
            for gate_name, gate in gates:
                candidates.append(
                    {
                        "spec": {"direction": name, "flip": flip, "gate": gate_name},
                        "side": side,
                        "action": valid & gate & np.asarray([bool(row["executable"]) for row in rows]),
                    }
                )

    settlements = base.fetch_settlements([row["match_id"] for row in rows])
    actual = np.asarray(
        [base.settled_side(row, settlements[row["match_id"]]) for row in rows]
    )
    actual = np.asarray([1 if value == "home" else 0 if value == "away" else 2 for value in actual], dtype=np.int8)
    evaluated: list[dict[str, Any]] = []
    for candidate in candidates:
        item = {"spec": candidate["spec"]}
        for name, subset in subsets.items():
            item[name] = metric(candidate["action"], candidate["side"], actual, subset)
        evaluated.append(item)

    development = sorted(
        [item for item in evaluated if item["development"]["coverage_pct"] >= 65.0],
        key=lambda item: rank(item, "development"),
        reverse=True,
    )
    all_history = sorted(
        [item for item in evaluated if item["all_history"]["coverage_pct"] >= 65.0],
        key=lambda item: rank(item, "all_history"),
        reverse=True,
    )
    holdout = sorted(
        [item for item in evaluated if item["holdout_last20"]["coverage_pct"] >= 65.0],
        key=lambda item: rank(item, "holdout_last20"),
        reverse=True,
    )
    best_by_direction = {
        direction: {
            key: sorted(
                [item for item in evaluated if item["spec"]["direction"] == direction],
                key=lambda item: rank(item, metric_key),
                reverse=True,
            )[0]
            for key, metric_key in (
                ("development", "development"),
                ("all_history", "all_history"),
                ("holdout", "holdout_last20"),
            )
        }
        for direction in direction_names
    }
    selected = development[0]
    selected_candidate = next(candidate for candidate in candidates if candidate["spec"] == selected["spec"])
    decision_rows = []
    for row, side, action in zip(rows, selected_candidate["side"], selected_candidate["action"]):
        decision_rows.append(
            {
                "match_id": row["match_id"],
                "issue": row["issue"],
                "decision_cutoff": row["decision_cutoff"],
                "bookmaker_id": row["bookmaker_id"],
                "handicap_line": row["line"],
                "home_odds": row["home_odds"],
                "away_odds": row["away_odds"],
                "action": bool(action),
                "side": "home" if action and side == 1 else "away" if action and side == 0 else "",
            }
        )
    DECISIONS.write_text(
        json.dumps(
            {
                "strategy": selected["spec"],
                "contains_settlement_labels": False,
                "decision_count": len(decision_rows),
                "decisions": decision_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    report = {
        "generated_at": base.datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "issue_count": len(issues),
        "candidate_count": len(evaluated),
        "gate_count": len(gates),
        "minimum_action_count": math.ceil(len(rows) * 0.65),
        "qualified_development_count": sum(item["development"]["coverage_pct"] >= 65.0 and item["development"]["hit_rate_pct"] >= 70.0 for item in evaluated),
        "qualified_holdout_count": sum(item["holdout_last20"]["coverage_pct"] >= 65.0 and item["holdout_last20"]["hit_rate_pct"] >= 70.0 for item in evaluated),
        "qualified_all_history_count": sum(item["all_history"]["coverage_pct"] >= 65.0 and item["all_history"]["hit_rate_pct"] >= 70.0 for item in evaluated),
        "selected_by_development": selected,
        "best_all_history_at_65": all_history[0],
        "best_holdout_at_65": holdout[0],
        "best_by_direction": best_by_direction,
        "top_development": development[:20],
        "top_all_history": all_history[:20],
        "top_holdout": holdout[:20],
        "decision_artifact": str(DECISIONS),
        "market_artifact_sha256": hashlib.sha256(base.MARKET_PATH.read_bytes()).hexdigest(),
        "trajectory_artifact_sha256s": {
            bookmaker_id: hashlib.sha256(path.read_bytes()).hexdigest()
            for bookmaker_id, path in base.TRAJECTORY_PATHS.items()
        },
        "leakage_guards": [
            "Every candidate action and side is generated from its own pre-match executable quote, structured European/Asian/betting/H2H summaries, and bookmaker-2/3 trajectories before settlement labels are loaded.",
            "The selected rule is chosen only on the first 72 issues; the final 20 issues are a separate holdout.",
            "No current-issue ranking, quota, warmup skip, freeze block, Exact Block Walk, match-id direction map, or other model output is used.",
            "Push counts as an action and not as a hit.",
        ],
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "candidate_count": len(evaluated), "qualified_all_history_count": report["qualified_all_history_count"], "best_all_history_at_65": all_history[0]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
