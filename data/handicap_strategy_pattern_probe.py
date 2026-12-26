from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_strategy_pattern_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class PatternSpec:
    name: str
    quota_share: float
    key_mode: str
    prior: float
    prior_weight: float
    min_actions: int
    history_weight: float
    strategy_weight: float
    vote_weight: float
    market_weight: float
    merge: str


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


def adjusted_rate(counts: Mapping[str, int], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def strategy_rate(history: deque[int], lookback: int, prior: float = 0.56, weight: float = 36.0) -> tuple[float, int]:
    values = list(history)[-lookback:] if lookback else list(history)
    actions = len(values)
    hits = sum(values)
    return (hits + prior * weight) / (actions + weight), actions


def market_diff(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )


def side_names_for(
    row: Mapping[str, Any],
    side: str,
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: list[str],
) -> tuple[str, ...]:
    row_id = id(row)
    return tuple(name for name in strategy_names if predictions[name].get(row_id, "") == side)


def side_counts_for(
    row: Mapping[str, Any],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: list[str],
) -> Counter[str]:
    row_id = id(row)
    return Counter(predictions[name].get(row_id, "") for name in strategy_names)


def pattern_keys(
    row: Mapping[str, Any],
    side: str,
    names: tuple[str, ...],
    counts: Counter[str],
    total_votes: int,
) -> dict[str, str]:
    line = floor_bucket(base.row_value(row, "handicap_line", 0.0), 0.25, 5.0)
    abs_line = floor_bucket(abs(base.safe_float(base.row_value(row, "handicap_line", 0.0))), 0.25)
    quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    confidence = floor_bucket(base.row_value(row, "handicap_confidence", 0.0), 0.10)
    market = floor_bucket(market_diff(row, side), 0.10, 2.0)
    cover_margin = floor_bucket(
        base.cover_prob(row, side) - base.cover_prob(row, other_side(side)),
        0.05,
        2.0,
    )
    vote_shape = f"{counts[side]}-{counts[other_side(side)]}-{max(total_votes - counts[side] - counts[other_side(side)], 0)}"
    name_set = "+".join(names) if names else "none"
    league = str(base.row_value(row, "league", "") or "").strip()[:8] or "unknown"
    return {
        "names": f"names={name_set}|side={side}",
        "names_line": f"names={name_set}|line={line:.2f}|side={side}",
        "names_market": f"names={name_set}|market={market:.2f}|side={side}",
        "vote": f"vote={vote_shape}|side={side}",
        "vote_line": f"vote={vote_shape}|line={line:.2f}|side={side}",
        "vote_quality": f"vote={vote_shape}|quality={quality:.2f}|side={side}",
        "line_side": f"line={line:.2f}|side={side}",
        "abs_line_side": f"abs_line={abs_line:.2f}|side={side}",
        "market_line": f"market={market:.2f}|line={line:.2f}|side={side}",
        "cover_line": f"cover={cover_margin:.2f}|line={line:.2f}|side={side}",
        "quality_line": f"quality={quality:.2f}|line={line:.2f}|side={side}",
        "confidence_line": f"conf={confidence:.2f}|line={line:.2f}|side={side}",
        "league_line": f"league={league}|line={line:.2f}|side={side}",
    }


def key_names(mode: str) -> tuple[str, ...]:
    if mode == "names":
        return ("names", "vote", "line_side")
    if mode == "names_line":
        return ("names_line", "names", "vote_line", "line_side")
    if mode == "vote_line":
        return ("vote_line", "vote", "line_side")
    if mode == "market":
        return ("names_market", "market_line", "names", "line_side")
    if mode == "cover":
        return ("cover_line", "vote_line", "line_side")
    if mode == "quality":
        return ("vote_quality", "quality_line", "confidence_line", "line_side")
    if mode == "league":
        return ("league_line", "names_line", "line_side")
    return (
        "names_line",
        "names",
        "vote_line",
        "market_line",
        "cover_line",
        "quality_line",
        "line_side",
    )


def history_score(
    history: Mapping[str, Mapping[str, int]],
    keys: Mapping[str, str],
    spec: PatternSpec,
) -> tuple[float, int]:
    values: list[tuple[float, int]] = []
    for key_name in key_names(spec.key_mode):
        rate, actions = adjusted_rate(history.get(keys[key_name], {}), spec.prior, spec.prior_weight)
        if actions >= spec.min_actions:
            values.append((rate, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max":
        return max(values, key=lambda item: (item[0], item[1]))
    if spec.merge == "top2":
        top = sorted(values, key=lambda item: (item[0], item[1]), reverse=True)[:2]
        weight_sum = sum(max(actions, 1) for _rate, actions in top)
        return sum(rate * max(actions, 1) for rate, actions in top) / weight_sum, sum(actions for _rate, actions in top)
    weight_sum = sum(max(actions, 1) for _rate, actions in values)
    return sum(rate * max(actions, 1) for rate, actions in values) / weight_sum, sum(actions for _rate, actions in values)


def candidate_score(
    candidate: Mapping[str, Any],
    strategy_histories: Mapping[str, deque[int]],
    pattern_history: Mapping[str, Mapping[str, int]],
    spec: PatternSpec,
) -> tuple[float, int]:
    keys = candidate["keys"]
    names = candidate["names"]
    rate, actions = history_score(pattern_history, keys, spec)
    support = min(actions / 80.0, 1.0)
    strategy_rates = [strategy_rate(strategy_histories.get(name, deque()), 240)[0] for name in names]
    strategy_component = sum(strategy_rates) / len(strategy_rates) - spec.prior if strategy_rates else 0.0
    score = (
        spec.history_weight * (rate - spec.prior) * support
        + spec.strategy_weight * strategy_component
        + spec.vote_weight * float(candidate["vote_component"])
        + spec.market_weight * float(candidate["market_component"])
        + 0.001 * int(candidate["vote_count"])
    )
    return score, actions


def issue_candidates(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: list[str],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        counts = side_counts_for(row, predictions, strategy_names)
        total_votes = counts["home"] + counts["away"]
        if total_votes <= 0:
            continue
        for side in SIDES:
            names = side_names_for(row, side, predictions, strategy_names)
            if not names:
                continue
            candidates.append(
                {
                    "row": row,
                    "row_id": id(row),
                    "row_index": row_index,
                    "side": side,
                    "names": names,
                    "keys": pattern_keys(row, side, names, counts, total_votes),
                    "vote_count": counts[side],
                    "vote_component": (counts[side] - counts[other_side(side)]) / max(total_votes, 1),
                    "market_component": (
                        market_diff(row, side)
                        + (base.cover_prob(row, side) - base.cover_prob(row, other_side(side)))
                        + base.side_ev(row, side)
                    ),
                }
            )
    return candidates


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    strategy_histories: Mapping[str, deque[int]],
    pattern_history: Mapping[str, Mapping[str, int]],
    spec: PatternSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for candidate in candidates:
        score, actions = candidate_score(candidate, strategy_histories, pattern_history, spec)
        scored.append((score, actions, -int(candidate["row_index"]), candidate["row"], str(candidate["side"])))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.quota_share)
    for _score, _actions, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def update_pattern_history(
    pattern_history: dict[str, dict[str, int]],
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: list[str],
) -> None:
    for row in issue_rows:
        counts = side_counts_for(row, predictions, strategy_names)
        total_votes = counts["home"] + counts["away"]
        if total_votes <= 0:
            continue
        seen: set[str] = set()
        for side in SIDES:
            names = side_names_for(row, side, predictions, strategy_names)
            if not names:
                continue
            for key in pattern_keys(row, side, names, counts, total_votes).values():
                if key in seen:
                    continue
                seen.add(key)
                item = pattern_history.setdefault(key, {"actions": 0, "hits": 0})
                item["actions"] += 1
                item["hits"] += hit_for(row, side)


def specs() -> list[PatternSpec]:
    items: list[PatternSpec] = []
    for quota in (0.66, 0.70):
        for key_mode in ("names_line", "market", "hybrid"):
            for prior in (0.58, 0.60):
                for prior_weight in (12.0, 36.0):
                    for min_actions in (0, 4):
                        for history_weight in (0.8, 1.2):
                            for strategy_weight in (0.0, 0.5):
                                for vote_weight in (0.03,):
                                    for market_weight in (0.0, 0.03):
                                        for merge in ("max", "top2"):
                                            name = (
                                                f"pattern|q{quota:.2f}|mode={key_mode}|p{prior:.2f}"
                                                f"|pw{prior_weight:.0f}|a{min_actions}|hw{history_weight:.1f}"
                                                f"|sw{strategy_weight:.1f}|vw{vote_weight:.2f}"
                                                f"|mw{market_weight:.2f}|{merge}"
                                            )
                                            items.append(
                                                PatternSpec(
                                                    name,
                                                    quota,
                                                    key_mode,
                                                    prior,
                                                    prior_weight,
                                                    min_actions,
                                                    history_weight,
                                                    strategy_weight,
                                                    vote_weight,
                                                    market_weight,
                                                    merge,
                                                )
                                            )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    pattern_history: dict[str, dict[str, int]] = {}
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            repair.update_history(repair_history, issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        candidates = issue_candidates(issue_rows, predictions, strategy_names)

        for spec in all_specs:
            selected = select_with_spec(
                issue_rows,
                candidates,
                strategy_histories,
                pattern_history,
                spec,
            )
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(hit_for(row, side))
        update_pattern_history(pattern_history, issue_rows, predictions, strategy_names)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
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
            "Underlying portfolio strategies train only on issues before the scored issue.",
            "Pattern reliability and strategy histories are updated only after each issue is scored.",
            "Each match receives at most one side; two-sided candidate pools are ranked before scoring.",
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
