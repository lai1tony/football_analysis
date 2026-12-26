from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_segment_stability_probe as segment
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_score_signal_guard_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ScoreGuardSpec:
    name: str
    quota_share: float
    prior: float
    min_actions: int
    z_value: float
    merge: str
    history_weight: float
    base_bonus: float
    flip_penalty: float


def specs() -> list[ScoreGuardSpec]:
    items: list[ScoreGuardSpec] = []
    for prior in (0.56, 0.58, 0.60):
        for min_actions in (0, 2, 4, 8):
            for z_value in (0.0, 0.4, 0.7):
                for merge in ("max_lcb", "top2_lcb"):
                    for history_weight in (0.8, 1.2, 1.6):
                        for flip_penalty in (0.04, 0.06, 0.08):
                            name = (
                                f"score_signal_guard|q0.66|p{prior:.2f}|a{min_actions}"
                                f"|z{z_value:.2f}|{merge}|hw{history_weight:.1f}|fp{flip_penalty:.2f}"
                            )
                            items.append(
                                ScoreGuardSpec(name, 0.66, prior, min_actions, z_value, merge, history_weight, 0.0, flip_penalty)
                            )
    return items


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


def parse_score(text: Any) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\D+(\d+)", str(text or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def floor_bucket(value: float, width: float, offset: float = 0.0) -> float:
    return math.floor((value + offset) / width) * width - offset if width > 0.0 else value


def quant_margin(row: Mapping[str, Any]) -> float:
    text = str(base.row_value(row, "quant_score_candidates", "") or "")
    try:
        values = json.loads(text)
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(values, list):
        return 0.0
    total = 0.0
    margin = 0.0
    for item in values:
        if not isinstance(item, Mapping):
            continue
        score = parse_score(item.get("score", ""))
        probability = base.safe_float(item.get("probability", 0.0))
        if score and probability > 0.0:
            margin += (score[0] - score[1]) * probability
            total += probability
    return margin / total if total > 0.0 else 0.0


def score_margin(row: Mapping[str, Any]) -> float:
    score = parse_score(base.row_value(row, "predicted_score", ""))
    return float(score[0] - score[1]) if score else 0.0


def side_margin(value: float, side: str) -> float:
    return value if side == "home" else -value


def candidate_keys(row: Mapping[str, Any], side: str, base_side: str) -> dict[str, str]:
    other = guard.other_side(side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    side_line = line if side == "home" else -line
    line_bucket = floor_bucket(line, 0.25, 5.0)
    side_line_bucket = floor_bucket(side_line, 0.25, 5.0)
    pred = side_margin(score_margin(row), side)
    quant = side_margin(quant_margin(row), side)
    final_margin = base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"final_{other}_prob", 0.0)
    )
    market_margin = base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )
    cover_margin = base.cover_prob(row, side) - base.cover_prob(row, other)
    ev_margin = base.side_ev(row, side) - base.side_ev(row, other)
    league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
    return {
        "side": f"side={side}",
        "line_side": f"line={line_bucket:.2f}|side={side}",
        "score_line": f"pred={floor_bucket(pred + side_line,0.50,5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "score_cover": f"pred={floor_bucket(pred + side_line,0.50,5.0):.2f}|cover={floor_bucket(cover_margin,0.10,2.0):.2f}|side={side}",
        "quant_line": f"quant={floor_bucket(quant + side_line,0.25,5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "final_line": f"final={floor_bucket(final_margin + side_line * 0.5,0.25,5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "market_line": f"market={floor_bucket(market_margin + side_line * 0.5,0.25,5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "ev_score": f"evm={floor_bucket(ev_margin,0.25,5.0):.2f}|pred={floor_bucket(pred,0.50,5.0):.2f}|side={side}",
        "base_side": f"base={base_side}|chosen={side}|score={floor_bucket(pred + side_line,0.50,5.0):.2f}",
        "league_score": f"league={league}|score={floor_bucket(pred + side_line,0.50,5.0):.2f}|side={side}",
        "side_line": f"side_line={side_line_bucket:.2f}|side={side}",
    }


def key_names() -> tuple[str, ...]:
    return (
        "score_line",
        "score_cover",
        "quant_line",
        "final_line",
        "market_line",
        "ev_score",
        "base_side",
        "league_score",
        "line_side",
        "side_line",
        "side",
    )


def history_score(
    history: Mapping[str, Mapping[str, int]],
    keys: Mapping[str, str],
    spec: ScoreGuardSpec,
) -> tuple[float, int]:
    values: list[tuple[float, float, int]] = []
    for key_name in key_names():
        rate, actions = segment.adjusted_rate(history.get(keys[key_name], {}), spec.prior, 18.0)
        if actions < spec.min_actions:
            continue
        lower = segment.wilson_lower(rate, actions + 18, spec.z_value)
        values.append((rate, lower, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max_lcb":
        rate, lower, actions = max(values, key=lambda item: (item[1], item[2]))
        return lower, actions
    top = sorted(values, key=lambda item: (item[1], item[0], item[2]), reverse=True)[:2]
    weight = sum(max(actions, 1) for _rate, _lower, actions in top)
    return sum(lower * max(actions, 1) for _rate, lower, actions in top) / weight, sum(actions for _rate, _lower, actions in top)


def update_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    seen: set[tuple[int, str, str]] = set()
    for row in issue_rows:
        for side in SIDES:
            hit = guard.hit_for(row, side)
            keys = candidate_keys(row, side, "")
            for key in keys.values():
                identity = (id(row), side, key)
                if identity in seen:
                    continue
                seen.add(identity)
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


def build_candidates(issue_rows: list[Mapping[str, Any]], base_selected: Mapping[int, str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        base_side = base_selected.get(id(row), "")
        if base_side not in SIDES:
            continue
        for side in (base_side, guard.other_side(base_side)):
            candidates.append(
                {
                    "row": row,
                    "row_index": row_index,
                    "side": side,
                    "base_side": base_side,
                    "keys": candidate_keys(row, side, base_side),
                }
            )
    return candidates


def score_candidate(candidate: Mapping[str, Any], history: Mapping[str, Mapping[str, int]], spec: ScoreGuardSpec) -> tuple[float, int]:
    side = str(candidate["side"])
    base_side = str(candidate["base_side"])
    value, actions = history_score(history, candidate["keys"], spec)
    support = min(actions / 80.0, 1.0)
    score = spec.history_weight * (value - spec.prior) * support
    if side == base_side:
        score += spec.base_bonus
    else:
        score -= spec.flip_penalty
    score += 0.0005 * actions
    return score, actions


def select(issue_rows: list[Mapping[str, Any]], candidates: list[Mapping[str, Any]], history: Mapping[str, Mapping[str, int]], spec: ScoreGuardSpec) -> tuple[dict[int, str], int]:
    best_by_row: dict[int, tuple[float, int, int, Mapping[str, Any], str, str]] = {}
    for candidate in candidates:
        score, actions = score_candidate(candidate, history, spec)
        item = (score, actions, -int(candidate["row_index"]), candidate["row"], str(candidate["side"]), str(candidate["base_side"]))
        row_id = id(candidate["row"])
        if row_id not in best_by_row or item > best_by_row[row_id]:
            best_by_row[row_id] = item
    scored = sorted(best_by_row.values(), reverse=True)
    selected: dict[int, str] = {}
    flip_count = 0
    for _score, _actions, _neg, row, side, base_side in scored:
        selected[id(row)] = side
        flip_count += int(side != base_side)
        if len(selected) >= math.ceil(len(issue_rows) * spec.quota_share):
            break
    return selected, flip_count


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0, "flip_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    selected_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}
    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    score_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_history(score_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            train_rows.extend(issue_rows)
            continue
        predictions, residual_updates = portfolio.issue_strategy_predictions(train_rows, issue_rows, residual_history, repair_history)
        strategy_names = sorted(predictions)
        current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_features,
            strategy_names,
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        candidates = build_candidates(issue_rows, predictions[strategy_name])
        for spec in all_specs:
            selected_counts[spec.name][strategy_name] += 1
            selected, flip_count = select(issue_rows, candidates, score_history, spec)
            spec_stats = stats[spec.name]
            spec_stats["flip_count"] += flip_count
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = guard.hit_for(row, side)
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
                    strategy_histories[name].append(guard.hit_for(row, side))
        update_history(score_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {
            "name": spec.name,
            "spec": asdict(spec),
            "metrics": summarize(stats[spec.name]) | {"flip_count": stats[spec.name]["flip_count"]},
        }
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
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_selected_strategy_counts": dict(selected_counts.get(best_name, {})),
        "leakage_guards": [
            "Score-signal histories are updated only after the current issue is scored.",
            "Predicted score, quant score candidates, final probabilities, market probabilities, line and cover features are pre-match signals.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No handicap_recommendation, handicap_recommended_side, handicap_reason legacy side, match_id map, or current/future settlement result is used.",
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
