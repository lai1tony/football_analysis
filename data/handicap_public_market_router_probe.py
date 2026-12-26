from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_public_market_router_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
STRATEGIES = (
    "rolling_repair_best",
    "rolling_direct300_quality",
    "rolling_direct320_quality",
    "rolling_direct340_prob",
    "residual_best",
    "numeric_all",
)


@dataclass(frozen=True)
class PublicSpec:
    name: str
    quota_share: float
    mode: str
    prior: float
    prior_weight: float
    min_actions: int
    history_weight: float
    consensus_weight: float
    public_weight: float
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


def parse_betting_ratios(row: Mapping[str, Any]) -> tuple[float, float, float] | None:
    text = str(base.row_value(row, "betting_ratio_summary", "") or "") or str(
        base.row_value(row, "betting_heat_summary", "") or ""
    )
    values = [float(item) for item in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)]
    return (values[0] / 100.0, values[1] / 100.0, values[2] / 100.0) if len(values) >= 3 else None


def parse_euro_move(row: Mapping[str, Any]) -> tuple[float, float] | None:
    text = str(base.row_value(row, "european_odds_movement_summary", "") or "")
    values = [float(item) for item in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]
    if len(values) >= 9:
        return values[6], values[8]
    if len(values) >= 6:
        return values[3] - values[0], values[5] - values[2]
    return None


def public_best(row: Mapping[str, Any]) -> str:
    ratios = parse_betting_ratios(row)
    if not ratios:
        return ""
    return "home" if ratios[0] >= ratios[2] else "away"


def public_fade(row: Mapping[str, Any]) -> str:
    side = public_best(row)
    return other_side(side) if side in SIDES else ""


def overbet_fade(row: Mapping[str, Any]) -> str:
    ratios = parse_betting_ratios(row)
    if not ratios:
        return ""
    home_gap = ratios[0] - base.safe_float(base.row_value(row, "market_home_prob", 0.0))
    away_gap = ratios[2] - base.safe_float(base.row_value(row, "market_away_prob", 0.0))
    return "away" if home_gap >= away_gap else "home"


def euro_steam(row: Mapping[str, Any]) -> str:
    moves = parse_euro_move(row)
    if not moves:
        return ""
    home_move, away_move = moves
    return "home" if home_move <= away_move else "away"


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


def public_features(row: Mapping[str, Any], side: str) -> dict[str, Any]:
    ratios = parse_betting_ratios(row)
    moves = parse_euro_move(row)
    public_side = public_best(row)
    fade_side = other_side(public_side) if public_side in SIDES else ""
    overbet_side = overbet_fade(row)
    steam_side = euro_steam(row)
    if ratios:
        public_gap = ratios[0] - ratios[2]
        side_ratio = ratios[0] if side == "home" else ratios[2]
        side_overbet = side_ratio - base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0))
    else:
        public_gap = 0.0
        side_ratio = 0.0
        side_overbet = 0.0
    if moves:
        side_move = moves[0] if side == "home" else moves[1]
    else:
        side_move = 0.0
    return {
        "public_side": public_side,
        "fade_side": fade_side,
        "overbet_side": overbet_side,
        "steam_side": steam_side,
        "public_gap": public_gap,
        "side_ratio": side_ratio,
        "side_overbet": side_overbet,
        "side_move": side_move,
    }


def candidate_keys(row: Mapping[str, Any], side: str, source: str) -> dict[str, str]:
    features = public_features(row, side)
    line = floor_bucket(base.row_value(row, "handicap_line", 0.0), 0.10, 5.0)
    public_gap = floor_bucket(features["public_gap"], 0.10, 2.0)
    side_ratio = floor_bucket(features["side_ratio"], 0.10)
    overbet = floor_bucket(features["side_overbet"], 0.10, 2.0)
    move = floor_bucket(features["side_move"], 0.10, 5.0)
    return {
        "source": f"source={source}|side={side}",
        "source_line": f"source={source}|line={line:.2f}|side={side}",
        "public_side": f"public={features['public_side']}|side={side}",
        "fade_side": f"fade={features['fade_side']}|side={side}",
        "overbet_side": f"overbet={features['overbet_side']}|side={side}",
        "steam_side": f"steam={features['steam_side']}|side={side}",
        "public_gap": f"public_gap={public_gap:.2f}|side={side}",
        "side_ratio": f"side_ratio={side_ratio:.2f}|side={side}",
        "overbet": f"overbet={overbet:.2f}|side={side}",
        "move": f"move={move:.2f}|side={side}",
        "line": f"line={line:.2f}|side={side}",
    }


def mode_keys(mode: str) -> tuple[str, ...]:
    if mode == "public":
        return ("public_side", "fade_side", "public_gap", "source")
    if mode == "overbet":
        return ("overbet_side", "overbet", "public_gap", "source")
    if mode == "steam":
        return ("steam_side", "move", "source")
    if mode == "source":
        return ("source_line", "source", "line")
    return ("source_line", "public_side", "overbet_side", "steam_side", "public_gap", "overbet", "move", "source")


def history_score(history: Mapping[str, Mapping[str, int]], keys: Mapping[str, str], spec: PublicSpec) -> tuple[float, int]:
    values: list[tuple[float, int]] = []
    for key_name in mode_keys(spec.mode):
        rate, actions = adjusted_rate(history.get(keys[key_name], {}), spec.prior, spec.prior_weight)
        if actions >= spec.min_actions:
            values.append((rate, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max":
        return max(values, key=lambda item: (item[0], item[1]))
    top = sorted(values, key=lambda item: (item[0], item[1]), reverse=True)[:2]
    weight_sum = sum(max(actions, 1) for _rate, actions in top)
    return sum(rate * max(actions, 1) for rate, actions in top) / weight_sum, sum(actions for _rate, actions in top)


def source_candidates(row: Mapping[str, Any], predictions: Mapping[str, Mapping[int, str]]) -> list[tuple[str, str]]:
    row_id = id(row)
    output = [(name, predictions[name].get(row_id, "")) for name in STRATEGIES]
    output.extend(
        [
            ("public_fade", public_fade(row)),
            ("overbet_fade", overbet_fade(row)),
            ("euro_steam", euro_steam(row)),
            ("euro_fade", other_side(euro_steam(row)) if euro_steam(row) in SIDES else ""),
        ]
    )
    return [(name, side) for name, side in output if side in SIDES]


def specs() -> list[PublicSpec]:
    items: list[PublicSpec] = []
    for quota in (0.70, 0.71):
        for mode in ("public", "overbet", "hybrid"):
            for prior in (0.59,):
                for prior_weight in (12.0,):
                    for min_actions in (0, 6):
                        for history_weight in (1.0, 1.4):
                            for consensus_weight in (0.04,):
                                for public_weight in (0.0, 0.04):
                                    for merge in ("max", "top2"):
                                        name = (
                                            f"public_router|q{quota:.2f}|mode={mode}|p{prior:.2f}"
                                            f"|pw{prior_weight:.0f}|a{min_actions}|hw{history_weight:.1f}"
                                            f"|cw{consensus_weight:.2f}|pub{public_weight:.2f}|{merge}"
                                        )
                                        items.append(
                                            PublicSpec(
                                                name,
                                                quota,
                                                mode,
                                                prior,
                                                prior_weight,
                                                min_actions,
                                                history_weight,
                                                consensus_weight,
                                                public_weight,
                                                merge,
                                            )
                                        )
    return items


def candidate_score(
    candidate: Mapping[str, Any],
    history: Mapping[str, Mapping[str, int]],
    spec: PublicSpec,
) -> float:
    keys = candidate["keys"]
    rate, actions = history_score(history, keys, spec)
    support = min(actions / 80.0, 1.0)
    return (
        spec.history_weight * (rate - spec.prior) * support
        + spec.consensus_weight * float(candidate["consensus"])
        + spec.public_weight * float(candidate["public_component"])
    )


def update_history(
    history: dict[str, dict[str, int]],
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
) -> None:
    for row in issue_rows:
        candidates = source_candidates(row, predictions)
        for source, side in candidates:
            for key in candidate_keys(row, side, source).values():
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit_for(row, side)


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    history: dict[str, dict[str, int]] = {}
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
        predictions, residual_updates = portfolio.issue_strategy_predictions(train_rows, issue_rows, residual_history, repair_history)
        issue_candidates: list[dict[str, Any]] = []
        for row_index, row in enumerate(issue_rows):
            candidates = source_candidates(row, predictions)
            vote_counts = Counter(side for _source, side in candidates)
            for source, side in candidates:
                features = public_features(row, side)
                public_component = 0.0
                if side == features["fade_side"]:
                    public_component += 1.0
                if side == features["overbet_side"]:
                    public_component += 0.7
                if side == features["steam_side"]:
                    public_component -= 0.4
                issue_candidates.append(
                    {
                        "row": row,
                        "neg_index": -row_index,
                        "side": side,
                        "source": source,
                        "keys": candidate_keys(row, side, source),
                        "consensus": (vote_counts[side] - vote_counts[other_side(side)])
                        / max(vote_counts["home"] + vote_counts["away"], 1),
                        "public_component": public_component,
                    }
                )
        for spec in all_specs:
            scored = [
                (
                    candidate_score(candidate, history, spec),
                    int(candidate["neg_index"]),
                    candidate["row"],
                    str(candidate["side"]),
                )
                for candidate in issue_candidates
            ]
            scored.sort(reverse=True)
            selected: dict[int, str] = {}
            target = math.ceil(len(issue_rows) * spec.quota_share)
            for _score, _neg_index, row, side in scored:
                if id(row) in selected:
                    continue
                selected[id(row)] = side
                if len(selected) >= target:
                    break
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)
        update_history(history, issue_rows, predictions)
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
            "Base strategies train only on issues before the scored issue.",
            "Public-market reliability history is updated only after each issue is fully scored.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "Routing keys use pre-match betting ratio, European odds movement, market probabilities, and strategy candidates.",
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
