from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_segment_strategy_router_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
STRATEGIES = (
    "rolling_repair_best",
    "rolling_direct300_quality",
    "rolling_direct320_quality",
    "rolling_direct340_prob",
    "residual_best",
    "numeric_all",
    "provider_ev",
    "provider_cover",
)


@dataclass(frozen=True)
class RouterSpec:
    name: str
    quota_share: float
    mode: str
    prior: float
    prior_weight: float
    min_actions: int
    segment_weight: float
    consensus_weight: float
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


def market_diff(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )


def source_bucket(row: Mapping[str, Any]) -> str:
    text = (
        str(base.row_value(row, "collected_sources", "") or "")
        + "\n"
        + str(base.row_value(row, "collection_quality_summary", "") or "")
    ).lower()
    if "anysearch" in text or "搜索" in text:
        return "search"
    if "playwright" in text:
        return "playwright"
    if "500" in text:
        return "500"
    return "unknown"


def candidate_keys(row: Mapping[str, Any], strategy_name: str, side: str, vote_counts: Counter[str]) -> dict[str, str]:
    line = floor_bucket(base.row_value(row, "handicap_line", 0.0), 0.25, 5.0)
    abs_line = floor_bucket(abs(base.safe_float(base.row_value(row, "handicap_line", 0.0))), 0.25)
    quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    confidence = floor_bucket(base.row_value(row, "handicap_confidence", 0.0), 0.10)
    league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
    market = floor_bucket(market_diff(row, side), 0.10, 2.0)
    vote_shape = f"{vote_counts[side]}-{vote_counts[other_side(side)]}"
    return {
        "strategy": f"strategy={strategy_name}|side={side}",
        "strategy_line": f"strategy={strategy_name}|line={line:.2f}|side={side}",
        "strategy_abs_line": f"strategy={strategy_name}|abs_line={abs_line:.2f}|side={side}",
        "strategy_quality_line": f"strategy={strategy_name}|quality={quality:.2f}|line={line:.2f}|side={side}",
        "strategy_conf_line": f"strategy={strategy_name}|conf={confidence:.2f}|line={line:.2f}|side={side}",
        "strategy_league_line": f"strategy={strategy_name}|league={league}|line={line:.2f}|side={side}",
        "strategy_market_line": f"strategy={strategy_name}|market={market:.2f}|line={line:.2f}|side={side}",
        "strategy_source_line": f"strategy={strategy_name}|source={source_bucket(row)}|line={line:.2f}|side={side}",
        "vote": f"vote={vote_shape}|side={side}",
        "vote_line": f"vote={vote_shape}|line={line:.2f}|side={side}",
        "line_side": f"line={line:.2f}|side={side}",
        "quality_line_side": f"quality={quality:.2f}|line={line:.2f}|side={side}",
        "league_line_side": f"league={league}|line={line:.2f}|side={side}",
    }


def mode_keys(mode: str) -> tuple[str, ...]:
    if mode == "line":
        return ("strategy_line", "strategy", "line_side")
    if mode == "quality":
        return ("strategy_quality_line", "strategy_line", "quality_line_side", "strategy")
    if mode == "league":
        return ("strategy_league_line", "league_line_side", "strategy_line", "strategy")
    if mode == "market":
        return ("strategy_market_line", "strategy_line", "strategy", "line_side")
    if mode == "source":
        return ("strategy_source_line", "strategy_line", "strategy", "line_side")
    if mode == "vote":
        return ("vote_line", "vote", "strategy_line", "strategy")
    return (
        "strategy_quality_line",
        "strategy_market_line",
        "strategy_league_line",
        "strategy_line",
        "vote_line",
        "strategy",
        "line_side",
    )


def history_score(history: Mapping[str, Mapping[str, int]], keys: Mapping[str, str], spec: RouterSpec) -> tuple[float, int]:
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
        weight_sum = sum(max(actions, 1) for _rate, actions in top)
        return sum(rate * max(actions, 1) for rate, actions in top) / weight_sum, sum(actions for _rate, actions in top)
    weight_sum = sum(max(actions, 1) for _rate, actions in values)
    return sum(rate * max(actions, 1) for rate, actions in values) / weight_sum, sum(actions for _rate, actions in values)


def candidate_score(
    candidate: Mapping[str, Any],
    history: Mapping[str, Mapping[str, int]],
    spec: RouterSpec,
) -> float:
    keys = candidate["keys"]
    rate, actions = history_score(history, keys, spec)
    support = min(actions / 80.0, 1.0)
    return (
        spec.segment_weight * (rate - spec.prior) * support
        + spec.consensus_weight * float(candidate["consensus"])
        + spec.market_weight * float(candidate["market_component"])
        + 0.001 * int(candidate["vote_count"])
    )


def issue_candidates(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        row_id = id(row)
        vote_counts = Counter(predictions[name].get(row_id, "") for name in strategy_names)
        for strategy_name in strategy_names:
            side = predictions[strategy_name].get(row_id, "")
            if side not in SIDES:
                continue
            side_features = base.side_features(row, side)
            output.append(
                {
                    "row": row,
                    "row_index": row_index,
                    "side": side,
                    "strategy": strategy_name,
                    "vote_counts": vote_counts,
                    "vote_count": vote_counts[side],
                    "consensus": (vote_counts[side] - vote_counts[other_side(side)])
                    / max(vote_counts["home"] + vote_counts["away"], 1),
                    "market_component": market_diff(row, side) + side_features["margin"] + max(side_features["ev"], -0.80),
                    "keys": candidate_keys(row, strategy_name, side, vote_counts),
                }
            )
    return output


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
    spec: RouterSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for candidate in candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        score = candidate_score(candidate, history, spec)
        scored.append((score, -int(candidate["row_index"]), row, side))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.quota_share)
    for _score, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def update_history(
    history: dict[str, dict[str, int]],
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: tuple[str, ...],
) -> None:
    for row in issue_rows:
        row_id = id(row)
        vote_counts = Counter(predictions[name].get(row_id, "") for name in strategy_names)
        seen: set[str] = set()
        for strategy_name in strategy_names:
            side = predictions[strategy_name].get(row_id, "")
            if side not in SIDES:
                continue
            for key in candidate_keys(row, strategy_name, side, vote_counts).values():
                if key in seen:
                    continue
                seen.add(key)
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit_for(row, side)


def specs() -> list[RouterSpec]:
    items: list[RouterSpec] = []
    for quota_share in (0.70, 0.71):
        for mode in ("line", "quality", "market", "hybrid"):
            for prior in (0.58, 0.60):
                for prior_weight in (12.0,):
                    for min_actions in (0, 6):
                        for segment_weight in (1.0, 1.4):
                            for consensus_weight in (0.04,):
                                for market_weight in (0.0, 0.03):
                                    for merge in ("max", "top2"):
                                        name = (
                                            f"segment_router|q{quota_share:.2f}|mode={mode}|p{prior:.2f}"
                                            f"|pw{prior_weight:.0f}|a{min_actions}|seg{segment_weight:.1f}"
                                            f"|cw{consensus_weight:.2f}|mw{market_weight:.2f}|{merge}"
                                        )
                                        items.append(
                                            RouterSpec(
                                                name,
                                                quota_share,
                                                mode,
                                                prior,
                                                prior_weight,
                                                min_actions,
                                                segment_weight,
                                                consensus_weight,
                                                market_weight,
                                                merge,
                                            )
                                        )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    segment_history: dict[str, dict[str, int]] = {}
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
        candidates = issue_candidates(issue_rows, predictions, STRATEGIES)
        for spec in all_specs:
            selected = select_with_spec(issue_rows, candidates, segment_history, spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        update_history(segment_history, issue_rows, predictions, STRATEGIES)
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
            "Segment reliability history is updated only after each issue is fully scored.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "Routing keys use pre-match line, quality, league, source, market, and vote-shape fields only.",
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
