from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_window_probe as rolling


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_rolling_repair_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class RepairSpec:
    name: str
    window: int
    quota_share: float
    bucket_mode: str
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


def league_bucket(row: Mapping[str, Any]) -> str:
    text = str(base.row_value(row, "league", "") or "").strip()
    return text[:8] if text else "unknown"


def market_diff(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )


def bucket_key(row: Mapping[str, Any], side: str, mode: str) -> str:
    features = base.side_features(row, side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    if mode == "line_side":
        return f"line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    if mode == "league_line_side":
        return f"league={league_bucket(row)}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    if mode == "quality_line_side":
        return (
            f"quality={floor_bucket(features['quality'], 0.10):.2f}"
            f"|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
        )
    if mode == "cover_margin_side":
        return (
            f"cover={floor_bucket(features['cover'], 0.05):.2f}"
            f"|margin={floor_bucket(features['margin'], 0.05, 2.0):.2f}|side={side}"
        )
    if mode == "ev_line_side":
        return f"ev={floor_bucket(features['ev'], 0.10, 5.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    return (
        f"market={floor_bucket(market_diff(row, side), 0.10, 2.0):.2f}"
        f"|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    )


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


def specs() -> list[RepairSpec]:
    items: list[RepairSpec] = []
    for window in (280, 300, 320, 340):
        for quota_share in (0.70, 0.71):
            for bucket_mode in (
                "market_line_side",
                "line_side",
                "league_line_side",
                "quality_line_side",
                "cover_margin_side",
                "ev_line_side",
            ):
                for prior in (0.50, 0.54, 0.58):
                    for prior_weight in (12.0, 24.0):
                        for min_actions in (0, 4, 8):
                            for history_weight in (0.45, 0.85, 1.25):
                                for alt_penalty in (0.02, 0.05):
                                    for score_mode in ("prob", "prob_quality"):
                                        name = (
                                            f"rolling_repair|w{window}|q{quota_share:.2f}|mode={bucket_mode}"
                                            f"|p{prior:.2f}|pw{prior_weight:.0f}|a{min_actions}"
                                            f"|hw{history_weight:.2f}|alt{alt_penalty:.2f}|{score_mode}"
                                        )
                                        items.append(
                                            RepairSpec(
                                                name,
                                                window,
                                                quota_share,
                                                bucket_mode,
                                                prior,
                                                prior_weight,
                                                min_actions,
                                                history_weight,
                                                alt_penalty,
                                                score_mode,
                                            )
                                        )
    for quota_share in (0.70, 0.705, 0.71):
        for min_actions in (0, 4, 8):
            name = (
                f"rolling_repair|w350|q{quota_share:.3f}|mode=line_side"
                "|p0.60|pw6|a{min_actions}|hw0.45|alt0.05|prob"
            ).format(min_actions=min_actions)
            items.append(
                RepairSpec(
                    name,
                    350,
                    quota_share,
                    "line_side",
                    0.60,
                    6.0,
                    min_actions,
                    0.45,
                    0.05,
                    "prob",
                )
            )
    for window in (346, 348, 350):
        for quota_share in (0.70, 0.705):
            for prior in (0.58, 0.59, 0.61):
                name = (
                    f"rolling_repair|w{window}|q{quota_share:.3f}|mode=line_side"
                    f"|p{prior:.2f}|pw3|a0|hw0.40|alt0.045|prob"
                )
                items.append(
                    RepairSpec(
                        name,
                        window,
                        quota_share,
                        "line_side",
                        prior,
                        3.0,
                        0,
                        0.40,
                        0.045,
                        "prob",
                    )
                )
    for quota_share in (0.65, 0.66, 0.67):
        for prior in (0.59, 0.60):
            name = (
                f"rolling_repair|w350|q{quota_share:.3f}|mode=line_side"
                f"|p{prior:.2f}|pw3|a0|hw0.35|alt0.04|prob"
            )
            items.append(
                RepairSpec(
                    name,
                    350,
                    quota_share,
                    "line_side",
                    prior,
                    3.0,
                    0,
                    0.35,
                    0.04,
                    "prob",
                )
            )
    return items


def base_candidates(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    windows: set[int],
) -> dict[int, list[tuple[int, Mapping[str, Any], str, float]]]:
    output: dict[int, list[tuple[int, Mapping[str, Any], str, float]]] = {}
    for window in windows:
        model = residual.fit_numeric(train_rows[-window:])
        if model is None:
            continue
        output[window] = [
            (row_index, row, *residual.base_candidate(row, model))
            for row_index, row in enumerate(issue_rows)
        ]
    return output


def candidate_score(
    row: Mapping[str, Any],
    side: str,
    side_prob: float,
    base_side: str,
    history: Mapping[str, Mapping[str, int]],
    spec: RepairSpec,
) -> tuple[float, int]:
    key = bucket_key(row, side, spec.bucket_mode)
    rate, actions = adjusted_rate(history.get(key, {}), spec.prior, spec.prior_weight)
    support = min(actions / 72.0, 1.0) if actions >= spec.min_actions else 0.0
    base_score = rolling.prediction_score(row, base_side, side_prob, spec.score_mode)
    score = base_score + spec.history_weight * (rate - spec.prior) * support
    if side != base_side:
        score -= spec.alt_penalty
    return score, actions


def update_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    modes = (
        "market_line_side",
        "line_side",
        "league_line_side",
        "quality_line_side",
        "cover_margin_side",
        "ev_line_side",
    )
    for row in issue_rows:
        for side in SIDES:
            hit = hit_for(row, side)
            for mode in modes:
                key = bucket_key(row, side, mode)
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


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
            update_history(history, issue_rows)
            train_rows.extend(issue_rows)
            continue
        candidates_by_window = base_candidates(train_rows, issue_rows, {spec.window for spec in all_specs})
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
        update_history(history, issue_rows)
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
            "Bucket histories are updated only after each issue is scored.",
            "Alternate-side repair uses only prior bucket reliability and current pre-match features.",
            "Current issue labels are used only for metrics and post-issue history updates.",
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
