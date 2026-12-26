from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_rolling_window_probe as rolling


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_micro_line_repair_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class MicroRepairSpec:
    name: str
    window: int
    quota_share: float
    mode: str
    line_width: float
    prior: float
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


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


def market_diff(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )


def bucket_key(row: Mapping[str, Any], side: str, spec: MicroRepairSpec) -> str:
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    line_bucket = floor_bucket(line, spec.line_width, 5.0)
    move_bucket = floor_bucket(line - initial_line, 0.05, 5.0)
    side_features = base.side_features(row, side)
    odds_bucket = floor_bucket(side_features["odds"], 0.05)
    cover_bucket = floor_bucket(side_features["cover"], 0.05)
    market_bucket = floor_bucket(market_diff(row, side), 0.05, 2.0)
    quality_bucket = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    if spec.mode == "micro_line":
        return f"line={line_bucket:.2f}|side={side}"
    if spec.mode == "micro_move":
        return f"line={line_bucket:.2f}|move={move_bucket:.2f}|side={side}"
    if spec.mode == "micro_market":
        return f"line={line_bucket:.2f}|market={market_bucket:.2f}|side={side}"
    if spec.mode == "micro_odds":
        return f"line={line_bucket:.2f}|odds={odds_bucket:.2f}|side={side}"
    if spec.mode == "micro_cover":
        return f"line={line_bucket:.2f}|cover={cover_bucket:.2f}|side={side}"
    return f"line={line_bucket:.2f}|quality={quality_bucket:.2f}|side={side}"


def adjusted_rate(counts: Mapping[str, int], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    alt_count = int(stats.get("alt_count", 0) or 0)
    alt_hits = int(stats.get("alt_hits", 0) or 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
        "alt_count": alt_count,
        "alt_hit_rate_pct": round(alt_hits / alt_count * 100.0, 2) if alt_count else 0.0,
    }


def specs() -> list[MicroRepairSpec]:
    items: list[MicroRepairSpec] = []
    for window in (300, 350):
        for quota_share in (0.66, 0.70, 0.71):
            for mode in ("micro_line", "micro_move", "micro_market", "micro_odds", "micro_cover", "micro_quality"):
                for line_width in (0.05, 0.10, 0.15):
                    for prior in (0.56, 0.59, 0.62):
                        for prior_weight in (6.0, 18.0):
                            for min_actions in (0, 4):
                                for history_weight in (0.35, 0.70):
                                    for alt_penalty in (0.02, 0.04):
                                        name = (
                                            f"micro_repair|w{window}|q{quota_share:.2f}|mode={mode}"
                                            f"|lw{line_width:.2f}|p{prior:.2f}|pw{prior_weight:.0f}"
                                            f"|a{min_actions}|hw{history_weight:.2f}|alt{alt_penalty:.2f}"
                                        )
                                        items.append(
                                            MicroRepairSpec(
                                                name,
                                                window,
                                                quota_share,
                                                mode,
                                                line_width,
                                                prior,
                                                prior_weight,
                                                min_actions,
                                                history_weight,
                                                alt_penalty,
                                                "prob",
                                            )
                                        )
    return items


def candidate_score(
    row: Mapping[str, Any],
    side: str,
    side_prob: float,
    base_side: str,
    history: Mapping[str, Mapping[str, int]],
    spec: MicroRepairSpec,
) -> tuple[float, int]:
    key = bucket_key(row, side, spec)
    rate, actions = adjusted_rate(history.get(key, {}), spec.prior, spec.prior_weight)
    support = min(actions / 50.0, 1.0) if actions >= spec.min_actions else 0.0
    base_score = rolling.prediction_score(row, base_side, side_prob, spec.score_mode)
    score = base_score + spec.history_weight * (rate - spec.prior) * support
    if side != base_side:
        score -= spec.alt_penalty
    return score, actions


def update_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]], all_specs: list[MicroRepairSpec]) -> None:
    seen_specs = {
        (spec.mode, spec.line_width, spec.prior, spec.prior_weight)
        for spec in all_specs
    }
    key_specs = [
        MicroRepairSpec("", 0, 0.0, mode, width, prior, weight, 0, 0.0, 0.0, "prob")
        for mode, width, prior, weight in seen_specs
    ]
    for row in issue_rows:
        for side in SIDES:
            row_hit = hit_for(row, side)
            for spec in key_specs:
                key = bucket_key(row, side, spec)
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += row_hit


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {
        spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0, "alt_count": 0, "alt_hits": 0}
        for spec in all_specs
    }
    history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_history(history, issue_rows, all_specs)
            train_rows.extend(issue_rows)
            continue

        candidates_by_window = repair.base_candidates(train_rows, issue_rows, {spec.window for spec in all_specs})
        for spec in all_specs:
            spec_stats = stats[spec.name]
            base_for_window = candidates_by_window.get(spec.window)
            if not base_for_window:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            scored: list[tuple[float, int, int, Mapping[str, Any], str, str]] = []
            for row_index, row, base_side, side_prob in base_for_window:
                if base_side not in SIDES:
                    continue
                for side in (base_side, other_side(base_side)):
                    score, actions = candidate_score(row, side, side_prob, base_side, history, spec)
                    scored.append((score, actions, -row_index, row, side, base_side))
            scored.sort(reverse=True)
            selected: dict[int, tuple[str, str]] = {}
            target_count = math.ceil(len(issue_rows) * spec.quota_share)
            for _score, _actions, _neg_index, row, side, base_side in scored:
                if id(row) in selected:
                    continue
                selected[id(row)] = (side, base_side)
                if len(selected) >= target_count:
                    break
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side, base_side = selected.get(id(row), ("", ""))
                if side in SIDES:
                    row_hit = hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += row_hit
                    if side != base_side:
                        spec_stats["alt_count"] += 1
                        spec_stats["alt_hits"] += row_hit
        update_history(history, issue_rows, all_specs)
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
            "Micro-line reliability histories are updated only after each issue is scored.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "Routing keys use pre-match average handicap line, move, odds, cover, market, and quality fields only.",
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
