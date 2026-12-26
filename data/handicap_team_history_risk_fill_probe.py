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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_team_history_risk_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
BASE_SPEC = risk_fill.RiskFillSpec(
    "guard_risk_fill|p0.56|a5|z0.0|max_lcb|sw0.8|gw0.6|bb0.03|flp0.06|fp0.06|mw0.00",
    0.70,
    0.56,
    12.0,
    5,
    0.0,
    "max_lcb",
    0.8,
    0.6,
    0.03,
    0.06,
    0.06,
    0.0,
)


@dataclass(frozen=True)
class TeamSpec:
    name: str
    target_share: float
    prior: float
    prior_weight: float
    min_actions: int
    team_weight: float
    merge: str
    market_weight: float


def specs() -> list[TeamSpec]:
    items: list[TeamSpec] = []
    for min_actions in (1, 2, 4):
        for team_weight in (0.04, 0.08, 0.12, 0.18, 0.25):
            for merge in ("max", "top3"):
                for market_weight in (0.0, 0.02):
                    name = (
                        f"team_risk_fill|a{min_actions}|tw{team_weight:.2f}"
                        f"|{merge}|mw{market_weight:.2f}"
                    )
                    items.append(TeamSpec(name, 0.70, 0.56, 10.0, min_actions, team_weight, merge, market_weight))
    return items


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def clean(value: Any) -> str:
    return str(value or "").strip().lower()[:28] or "unknown"


def bucket(value: Any, width: float, offset: float = 0.0) -> str:
    number = base.safe_float(value)
    return f"{(math.floor((number + offset) / width) * width - offset):.2f}"


def team_tokens(row: Mapping[str, Any], side: str) -> list[str]:
    other = other_side(side)
    team = clean(base.row_value(row, f"{side}_team", ""))
    opponent = clean(base.row_value(row, f"{other}_team", ""))
    league = clean(base.row_value(row, "league", ""))[:12]
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    side_line = line if side == "home" else -line
    fav = int((side == "home" and line < 0.0) or (side == "away" and line > 0.0))
    return [
        f"team={team}",
        f"team={team}|side={side}",
        f"team={team}|league={league}",
        f"team={team}|fav={fav}",
        f"team={team}|sideline={bucket(side_line, 0.25, 5.0)}",
        f"opponent={opponent}|side={side}",
        f"league={league}|side={side}",
        f"league={league}|fav={fav}|side={side}",
        f"league={league}|sideline={bucket(side_line, 0.25, 5.0)}|side={side}",
    ]


def adjusted_rate(counts: Mapping[str, int], spec: TeamSpec) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight), actions


def team_history_score(
    history: Mapping[str, Mapping[str, int]],
    row: Mapping[str, Any],
    side: str,
    spec: TeamSpec,
) -> tuple[float, int]:
    values: list[tuple[float, int]] = []
    for token in team_tokens(row, side):
        rate, actions = adjusted_rate(history.get(token, {}), spec)
        if actions >= spec.min_actions:
            values.append((rate, actions))
    if not values:
        return 0.0, 0
    if spec.merge == "max":
        rate, actions = max(values, key=lambda item: (item[0], item[1]))
        support = min(actions / 20.0, 1.0)
        return (rate - spec.prior) * support, actions
    top = sorted(values, key=lambda item: (item[0], item[1]), reverse=True)[:3]
    weight = sum(max(actions, 1) for _rate, actions in top)
    blended = sum((rate - spec.prior) * max(actions, 1) for rate, actions in top) / weight
    return blended * min(weight / 48.0, 1.0), weight


def market_component(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return (base.cover_prob(row, side) - base.cover_prob(row, other)) + max(min(base.side_ev(row, side), 0.8), -0.8)


def update_team_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    for row in issue_rows:
        for side in SIDES:
            hit = guard.hit_for(row, side)
            for token in set(team_tokens(row, side)):
                counts = history.setdefault(token, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    team_history: Mapping[str, Mapping[str, int]],
    spec: TeamSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for candidate in candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        risk_score, risk_actions = risk_fill.candidate_score(candidate, side_history, guard_history, BASE_SPEC)
        team_score, team_actions = team_history_score(team_history, row, side, spec)
        score = risk_score + spec.team_weight * team_score + spec.market_weight * market_component(row, side)
        scored.append((score, risk_actions + team_actions, -int(candidate["row_index"]), row, side))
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

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    team_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            update_team_history(team_history, issue_rows)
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
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)

        for spec in all_specs:
            selected = select_with_spec(
                issue_rows,
                pool_candidates,
                side_history,
                selected_guard_history,
                team_history,
                spec,
            )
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

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        update_team_history(team_history, issue_rows)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ranked = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    ge70 = [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0]
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "baseline": BASE_SPEC.name,
        "leakage_guards": [
            "Risk-fill and team histories are updated only after each issue is scored.",
            "Team tokens use team/opponent names, league, line, side, and favorite status available before kickoff.",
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
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
