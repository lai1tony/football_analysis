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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_global_threshold_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ThresholdSpec:
    name: str
    window: int
    target_action_share: float
    threshold_lookback: int
    min_threshold_samples: int
    bucket_mode: str
    prior: float
    prior_weight: float
    min_actions: int
    history_weight: float
    alt_penalty: float
    score_mode: str
    threshold_shift: float
    fallback_quota: float


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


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


def repair_spec(spec: ThresholdSpec) -> repair.RepairSpec:
    return repair.RepairSpec(
        spec.name,
        spec.window,
        spec.fallback_quota,
        spec.bucket_mode,
        spec.prior,
        spec.prior_weight,
        spec.min_actions,
        spec.history_weight,
        spec.alt_penalty,
        spec.score_mode,
    )


def quantile_threshold(scores: list[float], action_share: float) -> float:
    if not scores:
        return float("inf")
    ordered = sorted(scores)
    index = max(0, min(len(ordered) - 1, math.floor(len(ordered) * (1.0 - action_share))))
    return ordered[index]


def issue_best_scores(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
    spec: ThresholdSpec,
) -> list[tuple[float, int, Mapping[str, Any], str]]:
    base_by_window = repair.base_candidates(train_rows, issue_rows, {spec.window})
    base_for_window = base_by_window.get(spec.window, [])
    local_repair_spec = repair_spec(spec)
    output: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row, base_side, side_prob in base_for_window:
        if base_side not in SIDES:
            continue
        candidates: list[tuple[float, str]] = []
        for side in (base_side, other_side(base_side)):
            score, _actions = repair.candidate_score(row, side, side_prob, base_side, history, local_repair_spec)
            candidates.append((score, side))
        score, side = max(candidates, key=lambda item: item[0])
        output.append((score, -row_index, row, side))
    return output


def select_with_threshold(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, Mapping[str, Any], str]],
    score_history: list[float],
    spec: ThresholdSpec,
) -> dict[int, str]:
    selected: dict[int, str] = {}
    if len(score_history) >= spec.min_threshold_samples:
        pool = score_history[-spec.threshold_lookback :] if spec.threshold_lookback else score_history
        threshold = quantile_threshold(pool, spec.target_action_share) + spec.threshold_shift
        for score, _neg_index, row, side in sorted(scored, reverse=True):
            if score >= threshold:
                selected[id(row)] = side
        return selected

    target = math.ceil(len(issue_rows) * spec.fallback_quota)
    for _score, _neg_index, row, side in sorted(scored, reverse=True)[:target]:
        selected[id(row)] = side
    return selected


def specs() -> list[ThresholdSpec]:
    items: list[ThresholdSpec] = []
    for window in (300, 350):
        for target_share in (0.68, 0.70, 0.72, 0.75):
            for lookback in (240, 480, 0):
                for bucket_mode in ("line_side", "market_line_side", "quality_line_side"):
                    for prior in (0.58, 0.60):
                        for prior_weight in (3.0, 12.0):
                            for history_weight in (0.35, 0.55):
                                for alt_penalty in (0.04, 0.06):
                                    for threshold_shift in (-0.03, 0.0, 0.03):
                                        label = lookback if lookback else "all"
                                        name = (
                                            f"global_threshold|w{window}|target{target_share:.2f}|lb{label}"
                                            f"|mode={bucket_mode}|p{prior:.2f}|pw{prior_weight:.0f}"
                                            f"|hw{history_weight:.2f}|alt{alt_penalty:.2f}|shift{threshold_shift:+.2f}"
                                        )
                                        items.append(
                                            ThresholdSpec(
                                                name,
                                                window,
                                                target_share,
                                                lookback,
                                                180,
                                                bucket_mode,
                                                prior,
                                                prior_weight,
                                                0,
                                                history_weight,
                                                alt_penalty,
                                                "prob",
                                                threshold_shift,
                                                0.70,
                                            )
                                        )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    histories = {spec.name: {} for spec in all_specs}
    score_histories = {spec.name: [] for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            for spec in all_specs:
                repair.update_history(histories[spec.name], issue_rows)
            train_rows.extend(issue_rows)
            continue

        scored_by_key: dict[tuple[int, str, float, float, float, float], list[tuple[float, int, Mapping[str, Any], str]]] = {}
        for spec in all_specs:
            cache_key = (spec.window, spec.bucket_mode, spec.prior, spec.prior_weight, spec.history_weight, spec.alt_penalty)
            if cache_key not in scored_by_key:
                scored_by_key[cache_key] = issue_best_scores(train_rows, issue_rows, histories[spec.name], spec)
            scored = scored_by_key[cache_key]
            selected = select_with_threshold(issue_rows, scored, score_histories[spec.name], spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)
            score_histories[spec.name].extend(score for score, _neg_index, _row, _side in scored)

        for spec in all_specs:
            repair.update_history(histories[spec.name], issue_rows)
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
            "Global action thresholds are calibrated only from prior issue candidate scores.",
            "Repair bucket histories are updated only after each issue is scored.",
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
