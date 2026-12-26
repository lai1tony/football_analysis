from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_rolling_repair_probe as repair
import handicap_rolling_window_probe as rolling


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_roi_target_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class RoiTargetSpec:
    name: str
    window: int
    quota_share: float
    bucket_mode: str
    target_mode: str
    prior_value: float
    prior_weight: float
    min_actions: int
    history_weight: float
    alt_penalty: float
    score_mode: str


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def actual_margin(row: Mapping[str, Any]) -> int | None:
    nums = [int(item) for item in re.findall(r"\d+", str(base.row_value(row, "actual_score", "") or ""))[:2]]
    return nums[0] - nums[1] if len(nums) == 2 else None


def quarter_line(value: Any) -> float:
    return round(base.safe_float(value) * 4.0) / 4.0


def split_quarter_line(value: Any) -> tuple[float, float]:
    line = quarter_line(value)
    if abs(line * 4.0 - round(line * 4.0)) < 1e-9 and abs(line * 2.0 - round(line * 2.0)) > 1e-9:
        return math.floor(line * 2.0) / 2.0, math.ceil(line * 2.0) / 2.0
    return line, line


def part_units(adjusted_margin: float, side: str) -> float:
    value = adjusted_margin if side == "home" else -adjusted_margin
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


def quarter_units(row: Mapping[str, Any], side: str) -> float:
    margin = actual_margin(row)
    if margin is None or side not in SIDES:
        return 0.0
    line_a, line_b = split_quarter_line(base.row_value(row, "handicap_line", 0.0))
    return (part_units(margin + line_a, side) + part_units(margin + line_b, side)) / 2.0


def quarter_roi(row: Mapping[str, Any], side: str) -> float:
    units = quarter_units(row, side)
    if units > 0.0:
        odds = base.side_odds(row, side)
        return units * (odds - 1.0) if odds > 1.0 else units
    return units


def target_value(row: Mapping[str, Any], side: str, mode: str) -> float:
    if mode == "current_hit":
        return float(hit_for(row, side))
    units = quarter_units(row, side)
    if mode == "quarter_pos":
        return 1.0 if units > 0.0 else 0.0
    if mode == "quarter_nonloss":
        return 1.0 if units >= 0.0 else 0.0
    if mode == "quarter_units":
        return units
    if mode == "quarter_roi":
        return quarter_roi(row, side)
    return float(hit_for(row, side))


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
    }


def key_spec(spec: RoiTargetSpec) -> repair.RepairSpec:
    return repair.RepairSpec(
        spec.name,
        spec.window,
        spec.quota_share,
        spec.bucket_mode,
        0.0,
        spec.prior_weight,
        spec.min_actions,
        spec.history_weight,
        spec.alt_penalty,
        spec.score_mode,
    )


def adjusted_value(counts: Mapping[str, float], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    total = float(counts.get("total", 0.0) or 0.0)
    return (total + prior * weight) / (actions + weight), actions


def candidate_score(
    row: Mapping[str, Any],
    side: str,
    side_prob: float,
    base_side: str,
    history: Mapping[str, Mapping[str, float]],
    spec: RoiTargetSpec,
) -> tuple[float, int]:
    key = repair.bucket_key(row, side, spec.bucket_mode)
    value, actions = adjusted_value(history.get(key, {}), spec.prior_value, spec.prior_weight)
    support = min(actions / 72.0, 1.0) if actions >= spec.min_actions else 0.0
    score = rolling.prediction_score(row, base_side, side_prob, spec.score_mode)
    score += spec.history_weight * (value - spec.prior_value) * support
    if side != base_side:
        score -= spec.alt_penalty
    return score, actions


def update_history(history: dict[str, dict[str, float]], issue_rows: list[Mapping[str, Any]], spec: RoiTargetSpec) -> None:
    for row in issue_rows:
        for side in SIDES:
            key = repair.bucket_key(row, side, spec.bucket_mode)
            counts = history.setdefault(key, {"actions": 0.0, "total": 0.0})
            counts["actions"] += 1.0
            counts["total"] += target_value(row, side, spec.target_mode)


def specs() -> list[RoiTargetSpec]:
    items: list[RoiTargetSpec] = []
    prior_by_mode = {
        "current_hit": 0.58,
        "quarter_pos": 0.54,
        "quarter_nonloss": 0.60,
        "quarter_units": 0.08,
        "quarter_roi": 0.02,
    }
    for window in (300, 350):
        for quota in (0.66, 0.70, 0.71):
            for bucket_mode in ("line_side", "market_line_side", "quality_line_side", "cover_margin_side"):
                for target_mode, prior in prior_by_mode.items():
                    for prior_weight in (6.0, 18.0):
                        for min_actions in (0, 4):
                            for history_weight in (0.35, 0.70, 1.05):
                                for alt_penalty in (0.02, 0.04):
                                    name = (
                                        f"roi_target|w{window}|q{quota:.2f}|mode={bucket_mode}"
                                        f"|target={target_mode}|p{prior:.2f}|pw{prior_weight:.0f}"
                                        f"|a{min_actions}|hw{history_weight:.2f}|alt{alt_penalty:.2f}"
                                    )
                                    items.append(
                                        RoiTargetSpec(
                                            name,
                                            window,
                                            quota,
                                            bucket_mode,
                                            target_mode,
                                            prior,
                                            prior_weight,
                                            min_actions,
                                            history_weight,
                                            alt_penalty,
                                            "prob",
                                        )
                                    )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    histories: dict[str, dict[str, dict[str, float]]] = {spec.name: {} for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            for spec in all_specs:
                update_history(histories[spec.name], issue_rows, spec)
            train_rows.extend(issue_rows)
            continue

        candidates_by_window = repair.base_candidates(train_rows, issue_rows, {spec.window for spec in all_specs})
        for spec in all_specs:
            spec_stats = stats[spec.name]
            base_for_window = candidates_by_window.get(spec.window)
            if not base_for_window:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
            for row_index, row, base_side, side_prob in base_for_window:
                if base_side not in SIDES:
                    continue
                for side in (base_side, other_side(base_side)):
                    score, actions = candidate_score(row, side, side_prob, base_side, histories[spec.name], spec)
                    scored.append((score, actions, -row_index, row, side))
            scored.sort(reverse=True)
            selected: dict[int, str] = {}
            target_count = math.ceil(len(issue_rows) * spec.quota_share)
            for _score, _actions, _neg_index, row, side in scored:
                if id(row) in selected:
                    continue
                selected[id(row)] = side
                if len(selected) >= target_count:
                    break
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        for spec in all_specs:
            update_history(histories[spec.name], issue_rows, spec)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "leakage_guards": [
            "Base numeric models train only on issues before the scored issue.",
            "Target histories are updated only after each issue is scored.",
            "Alternative target labels are used only from prior issues for training signals.",
            "Current issue original handicap_actual_result is used only for final hit metrics.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({"best_ge70": report["best_with_action_share_ge_70"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
