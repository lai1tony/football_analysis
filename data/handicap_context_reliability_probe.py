from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_context_reliability_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ContextSpec:
    name: str
    quota_share: float
    mode: str
    prior: float
    prior_weight: float
    min_actions: int
    strength_weight: float
    merge: str


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def clean_text(value: Any, fallback: str = "unknown") -> str:
    text = str(value or "").strip()
    return text[:18] if text else fallback


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


def adjusted_rate(counts: Mapping[str, int], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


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


def market_diff(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )


def team_for_side(row: Mapping[str, Any], side: str) -> str:
    return clean_text(base.row_value(row, f"{side}_team", ""))


def opponent_for_side(row: Mapping[str, Any], side: str) -> str:
    return team_for_side(row, other_side(side))


def context_keys(row: Mapping[str, Any], side: str) -> dict[str, str]:
    league = clean_text(base.row_value(row, "league", "unknown"), "unknown")
    team = team_for_side(row, side)
    opponent = opponent_for_side(row, side)
    line = floor_bucket(base.row_value(row, "handicap_line", 0.0), 0.25, 5.0)
    abs_line = floor_bucket(abs(base.safe_float(base.row_value(row, "handicap_line", 0.0))), 0.25)
    market = floor_bucket(market_diff(row, side), 0.10, 2.0)
    quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    confidence = floor_bucket(base.row_value(row, "handicap_confidence", 0.0), 0.10)
    features = base.side_features(row, side)
    cover = floor_bucket(features["cover"], 0.05)
    margin = floor_bucket(features["margin"], 0.05, 2.0)
    ev = floor_bucket(features["ev"], 0.10, 5.0)
    return {
        "side": f"side={side}",
        "line": f"line={line:.2f}|side={side}",
        "absline": f"absline={abs_line:.2f}|side={side}",
        "market_line": f"market={market:.2f}|line={line:.2f}|side={side}",
        "quality_line": f"quality={quality:.2f}|line={line:.2f}|side={side}",
        "confidence_line": f"conf={confidence:.2f}|line={line:.2f}|side={side}",
        "cover_margin": f"cover={cover:.2f}|margin={margin:.2f}|side={side}",
        "ev_line": f"ev={ev:.2f}|line={line:.2f}|side={side}",
        "league": f"league={league}|side={side}",
        "league_line": f"league={league}|line={line:.2f}|side={side}",
        "team": f"team={team}|side={side}",
        "team_league": f"team={team}|league={league}|side={side}",
        "team_line": f"team={team}|line={line:.2f}|side={side}",
        "opponent": f"opponent={opponent}|side={side}",
    }


def mode_keys(mode: str) -> tuple[str, ...]:
    if mode == "market":
        return ("market_line", "line", "side")
    if mode == "league":
        return ("league_line", "league", "line", "side")
    if mode == "team":
        return ("team_line", "team_league", "team", "league", "side")
    if mode == "shape":
        return ("cover_margin", "ev_line", "quality_line", "confidence_line", "line", "side")
    if mode == "team_market":
        return ("team_line", "market_line", "team", "league_line", "side")
    return (
        "team_line",
        "team",
        "league_line",
        "market_line",
        "quality_line",
        "confidence_line",
        "cover_margin",
        "line",
        "side",
    )


def context_reliability(
    history: Mapping[str, Mapping[str, int]],
    keys: Mapping[str, str],
    spec: ContextSpec,
) -> tuple[float, int]:
    values: list[tuple[float, int]] = []
    for key_name in mode_keys(spec.mode):
        rate, actions = adjusted_rate(history.get(keys[key_name], {}), spec.prior, spec.prior_weight)
        if actions >= spec.min_actions:
            values.append((rate, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max":
        return max(values, key=lambda item: (item[0], item[1]))
    if spec.merge == "top2":
        top = sorted(values, key=lambda item: (item[0], item[1]), reverse=True)[:2]
        total_weight = sum(max(actions, 1) for _rate, actions in top)
        return sum(rate * max(actions, 1) for rate, actions in top) / total_weight, sum(actions for _rate, actions in top)
    total_weight = sum(max(actions, 1) for _rate, actions in values)
    return sum(rate * max(actions, 1) for rate, actions in values) / total_weight, sum(actions for _rate, actions in values)


def side_strength(row: Mapping[str, Any], side: str) -> float:
    features = base.side_features(row, side)
    return (
        features["cover"] * 0.40
        + max(min(features["ev"], 0.60), -0.60) * 0.20
        + features["confidence"] * 0.15
        + features["quality"] * 0.15
        + features["margin"] * 0.10
    )


def select_issue(
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
    spec: ContextSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side_scores: list[tuple[float, str]] = []
        for side in SIDES:
            rate, actions = context_reliability(history, context_keys(row, side), spec)
            support = min(actions / 80.0, 1.0)
            score = rate + spec.strength_weight * side_strength(row, side) + 0.015 * support
            side_scores.append((score, side))
        side_scores.sort(reverse=True)
        scored.append((side_scores[0][0], -row_index, row, side_scores[0][1]))
    scored.sort(reverse=True)
    return {
        id(row): side
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * spec.quota_share)]
    }


def update_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    for row in issue_rows:
        for side in SIDES:
            for key in context_keys(row, side).values():
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit_for(row, side)


def specs() -> list[ContextSpec]:
    items: list[ContextSpec] = []
    for quota in (0.70, 0.71):
        for mode in ("market", "team", "shape", "hybrid"):
            for prior in (0.50, 0.54, 0.58):
                for weight in (12.0, 24.0):
                    for min_actions in (0, 4):
                        for strength_weight in (0.0, 0.025):
                            for merge in ("max", "top2"):
                                name = (
                                    f"context|q{quota:.2f}|mode={mode}|p{prior:.2f}|pw{weight:.0f}"
                                    f"|a{min_actions}|sw{strength_weight:.3f}|{merge}"
                                )
                                items.append(
                                    ContextSpec(
                                        name,
                                        quota,
                                        mode,
                                        prior,
                                        weight,
                                        min_actions,
                                        strength_weight,
                                        merge,
                                    )
                                )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            update_history(history, issue_rows)
            continue
        for spec in all_specs:
            selected = select_issue(issue_rows, history, spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)
        update_history(history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ranked_ge70 = sorted(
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
        "best_with_action_share_ge_70": ranked_ge70[0] if ranked_ge70 else {},
        "top_with_action_share_ge_70": ranked_ge70[:25],
        "leakage_guards": [
            "Context histories are updated only after an issue is scored.",
            "Each side score uses only prior issue outcomes and current pre-match features.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final strategy recommendation, or future settlement result is used.",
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
