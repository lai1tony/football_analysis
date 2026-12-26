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
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_risk_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")

GUARD_SPEC = guard.GuardSpec(
    "meta_segment_guard|q0.66|context|p0.585|a2|z0.70|max_lcb|hw1.2|bb0.00|fp0.06",
    0.66,
    "context",
    0.585,
    2,
    0.70,
    "max_lcb",
    1.2,
    0.0,
    0.06,
)


@dataclass(frozen=True)
class RiskFillSpec:
    name: str
    target_share: float
    prior: float
    prior_weight: float
    min_actions: int
    z_value: float
    merge: str
    side_weight: float
    guard_weight: float
    base_bonus: float
    flip_penalty: float
    fill_penalty: float
    market_weight: float


def specs() -> list[RiskFillSpec]:
    items: list[RiskFillSpec] = []
    for prior in (0.56,):
        for min_actions in (5,):
            for z_value in (0.0,):
                for merge in ("max_lcb",):
                    for side_weight in (0.8,):
                        for guard_weight in (0.6,):
                            for base_bonus in (0.03, 0.05, 0.07, 0.09):
                                for flip_penalty in (0.04, 0.06, 0.08):
                                    for fill_penalty in (0.02, 0.04, 0.06, 0.08, 0.10):
                                        for market_weight in (0.00,):
                                            name = (
                                                f"guard_risk_fill|p{prior:.2f}|a{min_actions}|z{z_value:.1f}|{merge}"
                                                f"|sw{side_weight:.1f}|gw{guard_weight:.1f}|bb{base_bonus:.2f}"
                                                f"|flp{flip_penalty:.2f}|fp{fill_penalty:.2f}|mw{market_weight:.2f}"
                                            )
                                            items.append(
                                                RiskFillSpec(
                                                    name,
                                                    0.70,
                                                    prior,
                                                    12.0,
                                                    min_actions,
                                                    z_value,
                                                    merge,
                                                    side_weight,
                                                    guard_weight,
                                                    base_bonus,
                                                    flip_penalty,
                                                    fill_penalty,
                                                    market_weight,
                                                )
                                            )
    return items


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> str:
    number = base.safe_float(value)
    return f"{(math.floor((number + offset) / width) * width - offset):.2f}" if width > 0 else f"{number:.3f}"


def payload(row: Mapping[str, Any]) -> dict[str, Any]:
    text = str(base.row_value(row, "feature_payload", "") or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def pnum(data: Mapping[str, Any], path: tuple[str, ...]) -> float:
    value: Any = data
    for part in path:
        if not isinstance(value, Mapping):
            return 0.0
        value = value.get(part, 0.0)
    return base.safe_float(value)


def side_tokens(row: Mapping[str, Any], side: str, base_side: str, strategy_name: str) -> list[str]:
    other = other_side(side)
    data = payload(row)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    side_line = line if side == "home" else -line
    move = (line - initial_line) if side == "home" else (initial_line - line)
    league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
    fav = int((side == "home" and line < 0.0) or (side == "away" and line > 0.0))
    side_sign = 1.0 if side == "home" else -1.0
    rating = side_sign * (
        base.safe_float(base.row_value(row, "home_rating", 0.0))
        - base.safe_float(base.row_value(row, "away_rating", 0.0))
    )
    recent = side_sign * (
        base.safe_float(base.row_value(row, "recent_home_ppg", 0.0))
        - base.safe_float(base.row_value(row, "recent_away_ppg", 0.0))
    )
    split = side_sign * (
        base.safe_float(base.row_value(row, "home_split_ppg", 0.0))
        - base.safe_float(base.row_value(row, "away_split_ppg", 0.0))
    )
    xg = side_sign * (pnum(data, ("xg", "home_xg_per_game")) - pnum(data, ("xg", "away_xg_per_game")))
    market_value = side_sign * pnum(data, ("market_value", "gap_eur_m"))
    return [
        f"side={side}",
        f"base={base_side}|side={side}",
        f"strategy={strategy_name}|side={side}",
        f"line={floor_bucket(line,0.25,5.0)}|side={side}",
        f"sideline={floor_bucket(side_line,0.25,5.0)}|side={side}",
        f"absline={floor_bucket(abs(line),0.25)}|side={side}",
        f"fav={fav}|side={side}",
        f"move={floor_bucket(move,0.25,5.0)}|side={side}",
        f"league={league}|side={side}",
        f"league_line={league}|{floor_bucket(line,0.25,5.0)}|side={side}",
        f"quality={floor_bucket(base.row_value(row,'quality_score',0.0),0.10)}|side={side}",
        f"conf={floor_bucket(base.row_value(row,'handicap_confidence',0.0),0.10)}|side={side}",
        f"cover={floor_bucket(base.cover_prob(row,side)-base.cover_prob(row,other),0.05,2.0)}|side={side}",
        f"ev={floor_bucket(base.side_ev(row,side)-base.side_ev(row,other),0.10,5.0)}|side={side}",
        (
            f"market={floor_bucket(base.safe_float(base.row_value(row,f'market_{side}_prob',0.0)) - base.safe_float(base.row_value(row,f'market_{other}_prob',0.0)),0.10,5.0)}"
            f"|side={side}"
        ),
        (
            f"final={floor_bucket(base.safe_float(base.row_value(row,f'final_{side}_prob',0.0)) - base.safe_float(base.row_value(row,f'final_{other}_prob',0.0)),0.10,5.0)}"
            f"|side={side}"
        ),
        f"rating={floor_bucket(rating,50.0,1000.0)}|side={side}",
        f"recent={floor_bucket(recent,0.25,5.0)}|side={side}",
        f"split={floor_bucket(split,0.25,5.0)}|side={side}",
        f"xg={floor_bucket(xg,0.10,5.0)}|side={side}",
        f"mv={floor_bucket(market_value,10.0,1000.0)}|side={side}",
    ]


def adjusted_rate(counts: Mapping[str, int], spec: RiskFillSpec) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight), actions


def wilson_lower(rate: float, actions: int, z_value: float) -> float:
    if actions <= 0 or z_value <= 0.0:
        return rate
    z2 = z_value * z_value
    denom = 1.0 + z2 / actions
    center = rate + z2 / (2.0 * actions)
    margin = z_value * math.sqrt(max((rate * (1.0 - rate) + z2 / (4.0 * actions)) / actions, 0.0))
    return (center - margin) / denom


def history_score(
    history: Mapping[str, Mapping[str, int]],
    tokens: list[str],
    spec: RiskFillSpec,
) -> tuple[float, int]:
    values: list[tuple[float, float, int]] = []
    for token in tokens:
        rate, actions = adjusted_rate(history.get(token, {}), spec)
        if actions < spec.min_actions:
            continue
        lower = wilson_lower(rate, actions + int(spec.prior_weight), spec.z_value)
        values.append((rate, lower, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max_lcb":
        rate, lower, actions = max(values, key=lambda item: (item[1], item[2]))
        return lower, actions
    top = sorted(values, key=lambda item: (item[1], item[0], item[2]), reverse=True)[:2]
    weight = sum(max(actions, 1) for _rate, _lower, actions in top)
    return sum(lower * max(actions, 1) for _rate, lower, actions in top) / weight, sum(
        actions for _rate, _lower, actions in top
    )


def market_component(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return (
        max(min(base.cover_prob(row, side) - base.cover_prob(row, other), 1.0), -1.0)
        + max(min(base.side_ev(row, side), 0.8), -0.8)
    )


def build_candidates(
    issue_rows: list[Mapping[str, Any]],
    guard_selected: Mapping[int, str],
    base_selected: Mapping[int, str],
    strategy_name: str,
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
            elif guard_side in SIDES and side == other_side(guard_side):
                source = "opposite"
            item = {
                "row": row,
                "row_index": row_index,
                "side": side,
                "base_side": base_side,
                "strategy": strategy_name,
                "source": source,
                "tokens": side_tokens(row, side, base_side, strategy_name),
            }
            candidates[(row_id, side)] = item
    return list(candidates.values())


def candidate_score(
    candidate: Mapping[str, Any],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    spec: RiskFillSpec,
) -> tuple[float, int]:
    tokens = list(candidate["tokens"])
    side_value, side_actions = history_score(side_history, tokens, spec)
    guard_value, guard_actions = history_score(guard_history, tokens, spec)
    side_support = min(side_actions / 80.0, 1.0)
    guard_support = min(guard_actions / 80.0, 1.0)
    score = spec.side_weight * (side_value - spec.prior) * side_support
    score += spec.guard_weight * (guard_value - spec.prior) * guard_support
    source = str(candidate["source"])
    if source == "guard_base":
        score += spec.base_bonus
    elif source == "guard_flip":
        score += spec.base_bonus - spec.flip_penalty
    elif source == "opposite":
        score -= spec.flip_penalty + spec.fill_penalty
    else:
        score -= spec.fill_penalty
    score += spec.market_weight * market_component(candidate["row"], str(candidate["side"]))
    score += 0.0003 * (side_actions + guard_actions)
    return score, side_actions + guard_actions


def update_side_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    seen: set[tuple[int, str, str]] = set()
    for row in issue_rows:
        for side in SIDES:
            hit = guard.hit_for(row, side)
            for token in side_tokens(row, side, "", ""):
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
) -> None:
    for row in issue_rows:
        side = guard_selected.get(id(row), "")
        if side not in SIDES:
            continue
        hit = guard.hit_for(row, side)
        for token in side_tokens(row, side, base_selected.get(id(row), ""), strategy_name):
            counts = history.setdefault(token, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    spec: RiskFillSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for candidate in candidates:
        score, actions = candidate_score(candidate, side_history, guard_history, spec)
        scored.append((score, actions, -int(candidate["row_index"]), candidate["row"], str(candidate["side"])))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.target_share)
    for _score, _actions, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    source_stats = {spec.name: Counter() for spec in all_specs}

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

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            update_side_history(side_history, issue_rows)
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
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, GUARD_SPEC)
        pool_candidates = build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        source_by_row_side = {(id(item["row"]), str(item["side"])): str(item["source"]) for item in pool_candidates}

        for spec in all_specs:
            selected = select_with_spec(issue_rows, pool_candidates, side_history, selected_guard_history, spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = guard.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit
                    source_stats[spec.name][source_by_row_side.get((id(row), side), "unknown")] += 1

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        update_side_history(side_history, issue_rows)
        update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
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
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_source_stats": dict(source_stats.get(best_name, {})),
        "leakage_guards": [
            "Meta strategy, guard selection, and histories are trained only on completed prior issues.",
            "Risk-fill histories are updated only after the current issue is scored.",
            "Candidate tokens use pre-match dimensions only.",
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
                "best_source_stats": report["best_source_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
