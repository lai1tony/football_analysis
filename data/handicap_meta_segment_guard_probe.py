from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_issue_meta_selector_probe as meta
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_segment_stability_probe as segment
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_meta_segment_guard_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")

META_SPEC = meta.MetaSpec(
    "issue_meta|reg_extra|min12|fb=rolling_direct300_quality",
    "reg",
    "extra",
    12,
    "rolling_direct300_quality",
)


@dataclass(frozen=True)
class GuardSpec:
    name: str
    quota_share: float
    key_mode: str
    prior: float
    min_actions: int
    z_value: float
    merge: str
    history_weight: float
    base_bonus: float
    flip_penalty: float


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


def specs() -> list[GuardSpec]:
    items: list[GuardSpec] = []
    for quota_share in (0.66, 0.67, 0.68, 0.69, 0.70):
        for key_mode in ("context",):
            for prior in (0.58, 0.585, 0.59, 0.595, 0.60):
                for min_actions in (2, 4, 6):
                    for z_value in (0.30, 0.40, 0.50, 0.60, 0.70):
                        for merge in ("max_lcb",):
                            for history_weight in (1.0, 1.2, 1.4):
                                for base_bonus in (0.00, 0.01, 0.02):
                                    for flip_penalty in (0.06, 0.08, 0.10, 0.12):
                                        name = (
                                            f"meta_segment_guard|q{quota_share:.2f}|{key_mode}|p{prior:.3f}"
                                            f"|a{min_actions}|z{z_value:.2f}|{merge}|hw{history_weight:.1f}"
                                            f"|bb{base_bonus:.2f}|fp{flip_penalty:.2f}"
                                        )
                                        items.append(
                                            GuardSpec(
                                                name,
                                                quota_share,
                                                key_mode,
                                                prior,
                                                min_actions,
                                                z_value,
                                                merge,
                                                history_weight,
                                                base_bonus,
                                                flip_penalty,
                                            )
                                        )
    return items


def segment_spec(spec: GuardSpec) -> segment.SegmentSpec:
    return segment.SegmentSpec(
        spec.name,
        0,
        spec.quota_share,
        spec.key_mode,
        spec.prior,
        18.0,
        spec.min_actions,
        spec.z_value,
        spec.merge,
        spec.history_weight,
        0.0,
        0.0,
    )


def side_keys(row: Mapping[str, Any], side: str, base_side: str) -> dict[str, str]:
    prob = 0.60 if side == base_side else 0.40
    return segment.candidate_keys(row, side, base_side, prob, 0)


def update_segment_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    candidates = []
    for row_index, row in enumerate(issue_rows):
        for side in SIDES:
            candidates.append(
                {
                    "row": row,
                    "row_index": row_index,
                    "side": side,
                    "keys": side_keys(row, side, ""),
                    "prob": 0.50,
                    "market_component": 0.0,
                }
            )
    segment.update_history(history, candidates)


def build_guard_candidates(
    issue_rows: list[Mapping[str, Any]],
    base_selected: Mapping[int, str],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        base_side = base_selected.get(id(row), "")
        if base_side not in SIDES:
            continue
        for side in (base_side, other_side(base_side)):
            candidates.append(
                {
                    "row": row,
                    "row_index": row_index,
                    "side": side,
                    "base_side": base_side,
                    "keys": side_keys(row, side, base_side),
                }
            )
    return candidates


def score_candidate(
    candidate: Mapping[str, Any],
    history: Mapping[str, Mapping[str, int]],
    spec: GuardSpec,
) -> tuple[float, int]:
    side = str(candidate["side"])
    base_side = str(candidate["base_side"])
    seg_value, actions = segment.history_score(history, candidate["keys"], segment_spec(spec))
    support = min(actions / 80.0, 1.0)
    score = spec.history_weight * (seg_value - spec.prior) * support
    if side == base_side:
        score += spec.base_bonus
    else:
        score -= spec.flip_penalty
    score += 0.0005 * actions
    return score, actions


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    guard_candidates: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
    spec: GuardSpec,
) -> tuple[dict[int, str], int]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]] = []
    best_by_row: dict[int, tuple[float, int, int, Mapping[str, Any], str, str]] = {}
    flip_count = 0
    for candidate in guard_candidates:
        row = candidate["row"]
        row_id = id(row)
        side = str(candidate["side"])
        base_side = str(candidate["base_side"])
        score, actions = score_candidate(candidate, history, spec)
        item = (score, actions, -int(candidate["row_index"]), row, side, base_side)
        if row_id not in best_by_row or item > best_by_row[row_id]:
            best_by_row[row_id] = item
    scored = sorted(best_by_row.values(), reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.quota_share)
    for _score, _actions, _neg_index, row, side, base_side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if side != base_side:
            flip_count += 1
        if len(selected) >= target:
            break
    return selected, flip_count


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0, "flip_count": 0} for spec in all_specs}
    selected_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}
    side_stats = {spec.name: {"home": 0, "home_hits": 0, "away": 0, "away_hits": 0} for spec in all_specs}
    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_features,
            strategy_names,
            META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = META_SPEC.fallback if META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = build_guard_candidates(issue_rows, base_selected)

        for spec in all_specs:
            selected_counts[spec.name][strategy_name] += 1
            selected, flip_count = select_with_spec(issue_rows, guard_candidates, segment_history, spec)
            spec_stats = stats[spec.name]
            spec_stats["flip_count"] += flip_count
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(hit_for(row, side))
        update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name]) | {"flip_count": stats[spec.name]["flip_count"]}}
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
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": side_stats.get(best_name, {}),
        "best_selected_strategy_counts": dict(selected_counts.get(best_name, {})),
        "leakage_guards": [
            "Issue-meta strategy selection is trained only on completed prior issues.",
            "Segment histories are updated only after the current issue is scored.",
            "Guard compares the issue-meta side with the opposite side using only pre-match segment keys.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_side_stats": report["best_side_stats"],
                "best_selected_strategy_counts": report["best_selected_strategy_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
