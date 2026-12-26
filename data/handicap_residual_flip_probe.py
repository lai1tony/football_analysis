from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as guard


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_residual_flip_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ResidualFlipSpec:
    name: str
    quota_share: float
    bucket_mode: str
    prior_hit: float
    prior_weight: float
    min_actions: int
    flip_gap: float
    guard_weight: float
    score_mode: str


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def specs() -> list[ResidualFlipSpec]:
    items: list[ResidualFlipSpec] = []
    for mode in ("market_line_side", "quality_line_side", "line_side"):
        for prior_hit in (0.50, 0.52, 0.54):
            for prior_weight in (24.0, 36.0):
                for min_actions in (4, 8):
                    for flip_gap in (0.03, 0.06):
                        for guard_weight in (0.70, 1.05):
                            for score_mode in ("side_rate", "side_rate_prob"):
                                name = (
                                    f"residual_flip|q0.70|mode={mode}|p{prior_hit:.2f}|pw{prior_weight:.0f}"
                                    f"|a{min_actions}|gap{flip_gap:.2f}|gw{guard_weight:.2f}|{score_mode}"
                                )
                                items.append(
                                    ResidualFlipSpec(
                                        name=name,
                                        quota_share=0.70,
                                        bucket_mode=mode,
                                        prior_hit=prior_hit,
                                        prior_weight=prior_weight,
                                        min_actions=min_actions,
                                        flip_gap=flip_gap,
                                        guard_weight=guard_weight,
                                        score_mode=score_mode,
                                    )
                                )
    return items


def empty_stats() -> dict[str, float | int]:
    return {"sample_count": 0, "action_count": 0, "hit_count": 0, "total_roi": 0.0}


def add_prediction(stats: dict[str, float | int], row: Mapping[str, Any], side: str) -> None:
    stats["sample_count"] = int(stats["sample_count"]) + 1
    if side not in SIDES:
        return
    stats["action_count"] = int(stats["action_count"]) + 1
    stats["hit_count"] = int(stats["hit_count"]) + base.hit_for(row, side)
    stats["total_roi"] = float(stats["total_roi"]) + base.roi_for(row, side)


def metric_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    metrics = base.metrics_from_stats(stats)
    return {
        "sample_count": metrics["sample_count"],
        "action_count": metrics["action_count"],
        "action_share_pct": metrics["action_share_pct"],
        "hit_count": metrics["hit_count"],
        "hit_rate_pct": metrics["hit_rate_pct"],
        "roi_on_stake": metrics["roi_on_stake"],
    }


def side_prob_from_home_prob(p_home: float, side: str) -> float:
    return p_home if side == "home" else 1.0 - p_home


def adjusted_hit(counts: Mapping[str, int], spec: ResidualFlipSpec) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + spec.prior_hit * spec.prior_weight) / (actions + spec.prior_weight), actions


def choose_side(
    row: Mapping[str, Any],
    base_side: str,
    p_home: float,
    history: Mapping[str, Mapping[str, int]],
    spec: ResidualFlipSpec,
) -> tuple[str, float, str]:
    opp_side = other_side(base_side)
    base_prob = side_prob_from_home_prob(p_home, base_side)
    opp_prob = side_prob_from_home_prob(p_home, opp_side)
    base_key = guard.bucket_key(row, base_side, base_prob, spec.bucket_mode)
    opp_key = guard.bucket_key(row, opp_side, opp_prob, spec.bucket_mode)
    base_rate, base_actions = adjusted_hit(history.get(base_key, {}), spec)
    opp_rate, opp_actions = adjusted_hit(history.get(opp_key, {}), spec)

    side = base_side
    side_prob = base_prob
    reason = "base"
    if opp_actions >= spec.min_actions and opp_rate >= base_rate + spec.flip_gap:
        side = opp_side
        side_prob = opp_prob
        reason = "flip"
    selected_rate = opp_rate if side == opp_side else base_rate
    selected_actions = opp_actions if side == opp_side else base_actions
    support = min(selected_actions / 60.0, 1.0) if selected_actions > 0 else 0.35
    score = selected_rate + spec.guard_weight * (selected_rate - spec.prior_hit) * support
    if spec.score_mode == "side_rate_prob":
        score += side_prob * 0.20
    elif spec.score_mode == "side_rate_ev":
        features = base.side_features(row, side)
        score += max(features["ev"], -0.80) * 0.12 + features["margin"] * 0.10
    return side, score, reason


def update_history(
    history: dict[str, dict[str, int]],
    row: Mapping[str, Any],
    p_home: float,
    bucket_mode: str,
) -> None:
    for side in SIDES:
        side_prob = side_prob_from_home_prob(p_home, side)
        key = guard.bucket_key(row, side, side_prob, bucket_mode)
        counts = history.setdefault(key, {"actions": 0, "hits": 0})
        counts["actions"] += 1
        counts["hits"] += base.hit_for(row, side)


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    histories = {spec.name: {} for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    flip_counts = {spec.name: {"flips": 0, "flip_hits": 0} for spec in all_specs}

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        model = guard.fit_numeric(train_rows)
        if model is None:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue
        p_home_by_id = {id(row): base.logistic_predict_home(row, model) for row in issue_rows}
        base_side_by_id = {
            id(row): ("home" if p_home_by_id[id(row)] >= 0.5 else "away")
            for row in issue_rows
        }
        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str, str]] = []
            history = histories[spec.name]
            for row_index, row in enumerate(issue_rows):
                side, score, reason = choose_side(row, base_side_by_id[id(row)], p_home_by_id[id(row)], history, spec)
                scored.append((score, -row_index, row, side, reason))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.quota_share)
            selected = {id(row): (side, reason) for _score, _neg, row, side, reason in scored[:target_count]}
            for row in issue_rows:
                side, reason = selected.get(id(row), ("", ""))
                add_prediction(stats_by_name[spec.name], row, side)
                if reason == "flip" and side in SIDES:
                    flip_counts[spec.name]["flips"] += 1
                    flip_counts[spec.name]["flip_hits"] += base.hit_for(row, side)
            for row in issue_rows:
                update_history(histories[spec.name], row, p_home_by_id[id(row)], spec.bucket_mode)
        train_rows.extend(issue_rows)

    ranked = []
    spec_by_name = {spec.name: spec for spec in all_specs}
    for name, stats in stats_by_name.items():
        metrics = metric_summary(stats)
        flips = flip_counts[name]["flips"]
        flip_hits = flip_counts[name]["flip_hits"]
        metrics["flip_count"] = flips
        metrics["flip_hit_rate_pct"] = round(flip_hits / flips * 100.0, 2) if flips else 0.0
        ranked.append({"name": name, "spec": asdict(spec_by_name[name]), "metrics": metrics})
    ge70 = [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0]
    ge70_by_hit = sorted(
        ge70,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            float(item["metrics"]["roi_on_stake"]),
        ),
        reverse=True,
    )
    ranked_by_goal = sorted(ranked, key=lambda item: base.candidate_score(item["metrics"], 0.70, 0.70), reverse=True)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Residual flip probe. Both side bucket histories are learned only from previous settled issues, then used to optionally flip the base side.",
        "sample_count": int(ranked[0]["metrics"]["sample_count"]) if ranked else 0,
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "best_by_goal": ranked_by_goal[:20],
        "leakage_guards": [
            "Base model trains only on issues before the scored issue.",
            "Flip decisions read only bucket histories from previous issues.",
            "Both-side hypothetical bucket outcomes are added only after the issue is scored.",
            "No match_id side map, final recommendation, or current-issue result is used for side selection.",
        ],
    }


def main() -> int:
    report = evaluate()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_with_action_share_ge_70"] or report["best_by_goal"][0]
    metrics = best["metrics"]
    print(f"wrote {OUTPUT_PATH}")
    print(
        "best_ge70_or_goal",
        metrics["sample_count"],
        metrics["action_count"],
        f"{metrics['action_share_pct']}%",
        metrics["hit_count"],
        f"{metrics['hit_rate_pct']}%",
        "flips",
        metrics.get("flip_count"),
        "flip_hit",
        metrics.get("flip_hit_rate_pct"),
    )
    print(best["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
