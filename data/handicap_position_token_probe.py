from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_position_token_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
TARGET_SHARE = 0.70


@dataclass(frozen=True)
class PositionMode:
    name: str
    include_line: bool
    include_league: bool


MODES = (
    PositionMode("pos", False, False),
    PositionMode("pos_line", True, False),
    PositionMode("pos_line_league", True, True),
)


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


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


def quota_for(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> float:
    key = "hist_fixed70_rate_3_max"
    history = feature_histories.get(key, [])
    if len(history) < 10:
        return 0.66
    value = float(current_features.get(key, 0.0))
    low = quantile(history, 0.30)
    high = quantile(history, 0.70)
    if value <= low:
        return 0.86
    if value >= high:
        return 0.45
    return 0.66


def flip_for(current_features: Mapping[str, float], feature_histories: Mapping[str, list[float]]) -> bool:
    key = "hist_fixed70_flip_advantage_8_min"
    history = feature_histories.get(key, [])
    if len(history) < 6:
        return False
    value = float(current_features.get(key, 0.0))
    low = quantile(history, 0.30)
    high = quantile(history, 0.70)
    return low < value < high


def position_tokens(row_index: int, row: Mapping[str, Any], side: str, mode: PositionMode) -> list[str]:
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    side_line = line if side == "home" else -line
    fav = int((side == "home" and line < 0.0) or (side == "away" and line > 0.0))
    tokens = [f"pos={row_index}|side={side}"]
    if mode.include_line:
        tokens.extend(
            [
                f"pos_line={row_index}|{risk_fill.floor_bucket(line,0.25,5.0)}|side={side}",
                f"pos_sideline={row_index}|{risk_fill.floor_bucket(side_line,0.25,5.0)}|side={side}",
                f"pos_fav={row_index}|{fav}|side={side}",
            ]
        )
    if mode.include_league:
        league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
        tokens.append(f"pos_league={row_index}|{league}|side={side}")
    return tokens


def candidate_tokens(
    row_index: int,
    row: Mapping[str, Any],
    side: str,
    base_side: str,
    strategy_name: str,
    mode: PositionMode,
) -> list[str]:
    return [
        *risk_fill.side_tokens(row, side, base_side, strategy_name),
        *position_tokens(row_index, row, side, mode),
    ]


def build_candidates(
    issue_rows: list[Mapping[str, Any]],
    guard_selected: Mapping[int, str],
    base_selected: Mapping[int, str],
    strategy_name: str,
    mode: PositionMode,
) -> list[dict[str, Any]]:
    candidates: dict[tuple[int, str], dict[str, Any]] = {}
    for row_index, row in enumerate(issue_rows):
        row_id = id(row)
        guard_side = guard_selected.get(row_id, "")
        base_side = base_selected.get(row_id, "")
        for side in SIDES:
            source = "fill"
            if side == guard_side:
                source = "guard_base" if side == base_side else "guard_flip"
            elif guard_side in SIDES and side == risk_fill.other_side(guard_side):
                source = "opposite"
            candidates[(row_id, side)] = {
                "row": row,
                "row_index": row_index,
                "side": side,
                "base_side": base_side,
                "strategy": strategy_name,
                "source": source,
                "tokens": candidate_tokens(row_index, row, side, base_side, strategy_name, mode),
            }
    return list(candidates.values())


def update_side_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]], mode: PositionMode) -> None:
    seen: set[tuple[int, str, str]] = set()
    for row_index, row in enumerate(issue_rows):
        for side in SIDES:
            hit = guard.hit_for(row, side)
            for token in candidate_tokens(row_index, row, side, "", "", mode):
                identity = (id(row), side, token)
                if identity in seen:
                    continue
                seen.add(identity)
                counts = history.setdefault(token, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


def update_guard_history(
    history: dict[str, dict[str, int]],
    issue_rows: list[Mapping[str, Any]],
    guard_selected: Mapping[int, str],
    base_selected: Mapping[int, str],
    strategy_name: str,
    mode: PositionMode,
) -> None:
    for row_index, row in enumerate(issue_rows):
        side = guard_selected.get(id(row), "")
        if side not in SIDES:
            continue
        hit = guard.hit_for(row, side)
        base_side = base_selected.get(id(row), "")
        for token in candidate_tokens(row_index, row, side, base_side, strategy_name, mode):
            counts = history.setdefault(token, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit


def replay_mode(mode: PositionMode) -> dict[str, Any]:
    rows = base.load_rows()
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    quota_counts: Counter[str] = Counter()
    flip_counts: Counter[str] = Counter()
    feature_histories: dict[str, list[float]] = defaultdict(list)

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    issue_examples: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            update_side_history(side_history, issue_rows, mode)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_meta_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_meta_features,
            strategy_names,
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = build_candidates(issue_rows, guard_selected, base_selected, strategy_name, mode)
        scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)
        current_features = flip_probe.rolling_features(issue_examples)
        quota = quota_for(current_features, feature_histories)
        flip = flip_for(current_features, feature_histories)
        count = dynamic.select_count(len(issue_rows), stats, quota, TARGET_SHARE)
        stats["sample_count"] += len(issue_rows)
        quota_counts[f"{quota:.2f}"] += 1
        flip_counts["flip" if flip else "normal"] += 1
        for _score, _actions, _neg, row, side, _source in scored[:count]:
            final_side = flip_probe.other_side(side) if flip else side
            stats["action_count"] += 1
            stats["hit_count"] += guard.hit_for(row, final_side)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        for key in flip_probe.history_feature_keys():
            feature_histories[key].append(float(current_features.get(key, 0.0)))

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_meta_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        update_side_history(side_history, issue_rows, mode)
        update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name, mode)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    return {
        "mode": mode.name,
        "metrics": summarize(stats),
        "quota_counts": dict(quota_counts),
        "flip_counts": dict(flip_counts),
        "skipped_issues": skipped,
    }


def replay() -> dict[str, Any]:
    results = [replay_mode(mode) for mode in MODES]
    ranked = sorted(
        results,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(base.load_rows()),
        "best_with_action_share_ge_70": ranked[0] if ranked else {},
        "all_results": ranked,
        "quota_rule": "hist_fixed70_rate_3_max|min10|t0.30-0.70|q0.45-0.66-0.86|fade",
        "flip_rule": "hist_fixed70_flip_advantage_8_min|min6|t0.30-0.70|inside",
        "leakage_guards": [
            "Position tokens use current issue row order only, not match_id.",
            "Position-token histories are updated only after current issue scoring.",
            "Risk-fill score order, quota, and flip features are generated from prior issues only.",
            "Current issue labels are appended only after all modes score the current issue.",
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
                "all_results": report["all_results"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
