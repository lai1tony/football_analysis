from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_feature_risk_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class FeatureRiskFillSpec:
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
    token_mode: str


def specs() -> list[FeatureRiskFillSpec]:
    items: list[FeatureRiskFillSpec] = []
    for token_mode in ("form", "context", "odds", "all"):
        for min_actions in (5, 8, 12):
            for side_weight, guard_weight in ((0.8, 0.6), (1.0, 0.4)):
                for base_bonus in (0.03, 0.05):
                    for flip_penalty in (0.04, 0.06):
                        for fill_penalty in (0.04, 0.06, 0.08):
                            name = (
                                f"guard_feature_risk_fill|mode={token_mode}|a{min_actions}"
                                f"|sw{side_weight:.1f}|gw{guard_weight:.1f}|bb{base_bonus:.2f}"
                                f"|flp{flip_penalty:.2f}|fp{fill_penalty:.2f}"
                            )
                            items.append(
                                FeatureRiskFillSpec(
                                    name,
                                    0.70,
                                    0.56,
                                    12.0,
                                    min_actions,
                                    0.0,
                                    "max_lcb",
                                    side_weight,
                                    guard_weight,
                                    base_bonus,
                                    flip_penalty,
                                    fill_penalty,
                                    0.0,
                                    token_mode,
                                )
                            )
    return items


def risk_spec(spec: FeatureRiskFillSpec) -> risk_fill.RiskFillSpec:
    return risk_fill.RiskFillSpec(
        spec.name,
        spec.target_share,
        spec.prior,
        spec.prior_weight,
        spec.min_actions,
        spec.z_value,
        spec.merge,
        spec.side_weight,
        spec.guard_weight,
        spec.base_bonus,
        spec.flip_penalty,
        spec.fill_penalty,
        spec.market_weight,
    )


def bucket(value: Any, width: float, offset: float = 0.0) -> str:
    return risk_fill.floor_bucket(value, width, offset)


def sign(side: str) -> float:
    return 1.0 if side == "home" else -1.0


def payload_num(row: Mapping[str, Any], path: tuple[str, ...]) -> float:
    return risk_fill.pnum(risk_fill.payload(row), path)


def diff_token(row: Mapping[str, Any], side: str, label: str, home_path: tuple[str, ...], away_path: tuple[str, ...], width: float) -> str:
    value = sign(side) * (payload_num(row, home_path) - payload_num(row, away_path))
    return f"{label}={bucket(value, width, 5.0)}|side={side}"


def side_num(row: Mapping[str, Any], side: str, home_key: str, away_key: str) -> float:
    key = home_key if side == "home" else away_key
    return base.safe_float(base.row_value(row, key, 0.0))


def extra_tokens(row: Mapping[str, Any], side: str, token_mode: str) -> list[str]:
    other = risk_fill.other_side(side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    home_rank = payload_num(row, ("strength_home", "rank"))
    away_rank = payload_num(row, ("strength_away", "rank"))
    home_points = payload_num(row, ("strength_home", "points"))
    away_points = payload_num(row, ("strength_away", "points"))
    side_line = line if side == "home" else -line
    side_handicap_odds = base.safe_float(base.row_value(row, f"handicap_{side}_odds", 0.0))
    other_handicap_odds = base.safe_float(base.row_value(row, f"handicap_{other}_odds", 0.0))
    initial_side_odds = base.safe_float(base.row_value(row, f"handicap_initial_{side}_odds", 0.0))
    market_side = "home" if base.safe_float(base.row_value(row, "market_home_prob", 0.0)) >= base.safe_float(base.row_value(row, "market_away_prob", 0.0)) else "away"
    tokens: list[str] = []

    if token_mode in {"form", "all"}:
        tokens.extend(
            [
                diff_token(row, side, "recent_win", ("recent_home", "win_rate"), ("recent_away", "win_rate"), 0.10),
                diff_token(
                    row,
                    side,
                    "recent_handicap",
                    ("recent_home", "handicap_rate"),
                    ("recent_away", "handicap_rate"),
                    0.10,
                ),
                diff_token(row, side, "recent_over", ("recent_home", "over_rate"), ("recent_away", "over_rate"), 0.10),
                diff_token(
                    row,
                    side,
                    "recent_gd",
                    ("recent_home", "goal_diff_per_game"),
                    ("recent_away", "goal_diff_per_game"),
                    0.25,
                ),
                diff_token(
                    row,
                    side,
                    "recent_gf",
                    ("recent_home", "goals_for_per_game"),
                    ("recent_away", "goals_for_per_game"),
                    0.25,
                ),
                diff_token(
                    row,
                    side,
                    "recent_ga",
                    ("recent_away", "goals_against_per_game"),
                    ("recent_home", "goals_against_per_game"),
                    0.25,
                ),
                f"h2h={bucket(sign(side) * base.safe_float(base.row_value(row, 'h2h_edge', 0.0)), 0.10, 5.0)}|side={side}",
            ]
        )

    if token_mode in {"context", "all"}:
        rank_gap = sign(side) * (away_rank - home_rank)
        point_gap = sign(side) * (home_points - away_points)
        lineup_gap = side_num(row, side, "lineup_home_availability", "lineup_away_availability") - side_num(
            row, other, "lineup_home_availability", "lineup_away_availability"
        )
        absence_gap = side_num(row, other, "home_absence_impact", "away_absence_impact") - side_num(
            row, side, "home_absence_impact", "away_absence_impact"
        )
        rest_gap = side_num(row, side, "rest_days_home", "rest_days_away") - side_num(row, other, "rest_days_home", "rest_days_away")
        load_gap = side_num(row, other, "schedule_load_home", "schedule_load_away") - side_num(
            row, side, "schedule_load_home", "schedule_load_away"
        )
        tokens.extend(
            [
                f"rank_gap={bucket(rank_gap, 4.0, 100.0)}|side={side}",
                f"point_gap={bucket(point_gap, 8.0, 200.0)}|side={side}",
                f"mv_ratio={bucket(sign(side) * payload_num(row, ('market_value', 'log_gap')), 0.25, 5.0)}|side={side}",
                f"lineup_gap={bucket(lineup_gap, 0.10, 2.0)}|side={side}",
                f"absence_gap={bucket(absence_gap, 0.25, 5.0)}|side={side}",
                f"rest_gap={bucket(rest_gap, 30.0, 400.0)}|side={side}",
                f"load_gap={bucket(load_gap, 1.0, 20.0)}|side={side}",
            ]
        )

    if token_mode in {"odds", "all"}:
        side_move = (line - initial_line) if side == "home" else (initial_line - line)
        tokens.extend(
            [
                f"side_line2={bucket(side_line, 0.125, 5.0)}|side={side}",
                f"move2={bucket(side_move, 0.125, 5.0)}|side={side}",
                f"ah_odds={bucket(side_handicap_odds, 0.05)}|side={side}",
                f"ah_odds_gap={bucket(side_handicap_odds - other_handicap_odds, 0.10, 5.0)}|side={side}",
                f"ah_odds_move={bucket(side_handicap_odds - initial_side_odds, 0.10, 5.0)}|side={side}",
                f"market_side={market_side}|side={side}",
                f"market_align={int(market_side == side)}|side={side}",
                f"list_heat={bucket(sign(side) * (base.safe_float(base.row_value(row, 'list_heat_win', 0.0)) - base.safe_float(base.row_value(row, 'list_heat_loss', 0.0))), 0.10, 5.0)}|side={side}",
            ]
        )

    return tokens


def side_tokens(row: Mapping[str, Any], side: str, base_side: str, strategy_name: str, token_mode: str) -> list[str]:
    tokens = risk_fill.side_tokens(row, side, base_side, strategy_name)
    tokens.extend(extra_tokens(row, side, token_mode))
    return tokens


def build_candidates(
    issue_rows: list[Mapping[str, Any]],
    guard_selected: Mapping[int, str],
    base_selected: Mapping[int, str],
    strategy_name: str,
    token_mode: str,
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
                "tokens": side_tokens(row, side, base_side, strategy_name, token_mode),
            }
    return list(candidates.values())


def update_side_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]], token_mode: str) -> None:
    seen: set[tuple[int, str, str]] = set()
    for row in issue_rows:
        for side in SIDES:
            hit = guard.hit_for(row, side)
            for token in side_tokens(row, side, "", "", token_mode):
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
    token_mode: str,
) -> None:
    for row in issue_rows:
        side = guard_selected.get(id(row), "")
        if side not in SIDES:
            continue
        hit = guard.hit_for(row, side)
        for token in side_tokens(row, side, base_selected.get(id(row), ""), strategy_name, token_mode):
            counts = history.setdefault(token, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    spec: FeatureRiskFillSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    base_spec = risk_spec(spec)
    for candidate in candidates:
        score, actions = risk_fill.candidate_score(candidate, side_history, guard_history, base_spec)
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
    side_histories: dict[str, dict[str, dict[str, int]]] = {mode: {} for mode in {"form", "context", "odds", "all"}}
    guard_histories: dict[str, dict[str, dict[str, int]]] = {mode: {} for mode in {"form", "context", "odds", "all"}}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    specs_by_mode: dict[str, list[FeatureRiskFillSpec]] = defaultdict(list)
    for spec in all_specs:
        specs_by_mode[spec.token_mode].append(spec)

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            for mode in side_histories:
                update_side_history(side_histories[mode], issue_rows, mode)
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
        guard_selected, _flip_count = guard.select_with_spec(
            issue_rows,
            guard_candidates,
            segment_history,
            risk_fill.GUARD_SPEC,
        )

        for mode, mode_specs in specs_by_mode.items():
            pool_candidates = build_candidates(issue_rows, guard_selected, base_selected, strategy_name, mode)
            source_by_row_side = {(id(item["row"]), str(item["side"])): str(item["source"]) for item in pool_candidates}
            for spec in mode_specs:
                selected = select_with_spec(issue_rows, pool_candidates, side_histories[mode], guard_histories[mode], spec)
                spec_stats = stats[spec.name]
                for row in issue_rows:
                    spec_stats["sample_count"] += 1
                    side = selected.get(id(row), "")
                    if side in SIDES:
                        hit = guard.hit_for(row, side)
                        source = source_by_row_side.get((id(row), side), "unknown")
                        spec_stats["action_count"] += 1
                        spec_stats["hit_count"] += hit
                        side_stats[spec.name][side] += 1
                        side_stats[spec.name][f"{side}_hits"] += hit
                        source_stats[spec.name][source] += 1
                        source_stats[spec.name][f"{source}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        for mode in side_histories:
            update_side_history(side_histories[mode], issue_rows, mode)
            update_guard_history(guard_histories[mode], issue_rows, guard_selected, base_selected, strategy_name, mode)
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
            "Feature token histories are updated only after the current issue is scored.",
            "Extra tokens use pre-match dimensions from feature_payload and market fields only.",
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
