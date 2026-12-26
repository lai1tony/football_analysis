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
import handicap_micro_line_repair_probe as micro
import handicap_public_market_router_probe as public_market
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_pattern_probe as pattern
import handicap_strategy_portfolio_probe as portfolio
import handicap_structural_segment_router_probe as structural


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_cross_strategy_pool_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


PORTFOLIO_SPEC = portfolio.PortfolioSpec(
    "portfolio|issue_best|lb240|p0.54|pw24|a160|q0.70",
    "issue_best",
    240,
    0.54,
    24.0,
    160,
    0.70,
)
META_SPEC = meta.MetaSpec(
    "issue_meta|reg_extra|min12|fb=rolling_direct300_quality",
    "reg",
    "extra",
    12,
    "rolling_direct300_quality",
)
PATTERN_SPEC = pattern.PatternSpec(
    "pattern|q0.70|mode=market|p0.58|pw12|a0|hw1.2|sw0.0|vw0.03|mw0.00|max",
    0.70,
    "market",
    0.58,
    12.0,
    0,
    1.2,
    0.0,
    0.03,
    0.0,
    "max",
)
MICRO_SPEC = micro.MicroRepairSpec(
    "micro_repair|w350|q0.70|mode=micro_move|lw0.10|p0.62|pw18|a0|hw0.35|alt0.04",
    350,
    0.70,
    "micro_move",
    0.10,
    0.62,
    18.0,
    0,
    0.35,
    0.04,
    "prob",
)
STRUCTURAL_SPEC = structural.StructuralSpec(
    "struct_router|q0.71|mode=form|p0.58|a6|hw1.0|cw0.04|max",
    0.71,
    "form",
    0.58,
    12.0,
    6,
    1.0,
    0.04,
    "max",
)
PUBLIC_SPEC = public_market.PublicSpec(
    "public_router|q0.70|mode=hybrid|p0.59|pw12|a6|hw1.0|cw0.04|pub0.00|top2",
    0.70,
    "hybrid",
    0.59,
    12.0,
    6,
    1.0,
    0.04,
    0.0,
    "top2",
)


@dataclass(frozen=True)
class PoolSpec:
    name: str
    mode: str
    quota_share: float
    lookback_actions: int
    prior: float
    prior_weight: float
    min_actions: int
    margin_weight: float
    count_weight: float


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


def strategy_rate(history: deque[int], spec: PoolSpec) -> tuple[float, int]:
    values = list(history)[-spec.lookback_actions :] if spec.lookback_actions else list(history)
    actions = len(values)
    hits = sum(values)
    return (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight), actions


def pool_specs() -> list[PoolSpec]:
    items: list[PoolSpec] = []
    for mode in ("issue_best", "weighted_vote", "weighted_vote_top"):
        for quota_share in (0.70, 0.71):
            for lookback in (120, 240, 480, 0):
                for prior in (0.54, 0.58, 0.62):
                    for min_actions in (0, 80, 160):
                        for margin_weight in (0.0, 0.04):
                            for count_weight in (0.0, 0.01):
                                label = lookback if lookback else "all"
                                name = (
                                    f"cross_pool|{mode}|q{quota_share:.2f}|lb{label}"
                                    f"|p{prior:.2f}|a{min_actions}|mw{margin_weight:.2f}|cw{count_weight:.2f}"
                                )
                                items.append(
                                    PoolSpec(
                                        name,
                                        mode,
                                        quota_share,
                                        lookback,
                                        prior,
                                        36.0,
                                        min_actions,
                                        margin_weight,
                                        count_weight,
                                    )
                                )
    return items


def select_micro(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> dict[int, str]:
    candidates_by_window = repair.base_candidates(train_rows, issue_rows, {MICRO_SPEC.window})
    base_for_window = candidates_by_window.get(MICRO_SPEC.window, [])
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for row_index, row, base_side, side_prob in base_for_window:
        if base_side not in SIDES:
            continue
        for side in (base_side, other_side(base_side)):
            score, actions = micro.candidate_score(row, side, side_prob, base_side, history, MICRO_SPEC)
            scored.append((score, actions, -row_index, row, side))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * MICRO_SPEC.quota_share)
    for _score, _actions, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def structural_candidates(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        row_id = id(row)
        vote_counts = Counter(predictions[name].get(row_id, "") for name in structural.STRATEGIES)
        for strategy_name in structural.STRATEGIES:
            side = predictions[strategy_name].get(row_id, "")
            if side not in SIDES:
                continue
            candidates.append(
                {
                    "row": row,
                    "neg_index": -row_index,
                    "side": side,
                    "keys": structural.candidate_keys(row, side, strategy_name, vote_counts),
                    "consensus": (vote_counts[side] - vote_counts[other_side(side)])
                    / max(vote_counts["home"] + vote_counts["away"], 1),
                }
            )
    return candidates


def select_structural(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> dict[int, str]:
    scored = []
    for candidate in candidates:
        rate, actions = structural.history_score(history, candidate["keys"], STRUCTURAL_SPEC)
        support = min(actions / 80.0, 1.0)
        score = (
            STRUCTURAL_SPEC.history_weight * (rate - STRUCTURAL_SPEC.prior) * support
            + STRUCTURAL_SPEC.consensus_weight * float(candidate["consensus"])
        )
        scored.append((score, int(candidate["neg_index"]), candidate["row"], str(candidate["side"])))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * STRUCTURAL_SPEC.quota_share)
    for _score, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def update_structural_history(
    history: dict[str, dict[str, int]],
    candidates: list[Mapping[str, Any]],
) -> None:
    for candidate in candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        for key in candidate["keys"].values():
            counts = history.setdefault(key, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit_for(row, side)


def public_candidates(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        source_sides = public_market.source_candidates(row, predictions)
        vote_counts = Counter(side for _source, side in source_sides)
        for source, side in source_sides:
            features = public_market.public_features(row, side)
            public_component = 0.0
            if side == features["fade_side"]:
                public_component += 1.0
            if side == features["overbet_side"]:
                public_component += 0.7
            if side == features["steam_side"]:
                public_component -= 0.4
            candidates.append(
                {
                    "row": row,
                    "neg_index": -row_index,
                    "side": side,
                    "source": source,
                    "keys": public_market.candidate_keys(row, side, source),
                    "consensus": (vote_counts[side] - vote_counts[other_side(side)])
                    / max(vote_counts["home"] + vote_counts["away"], 1),
                    "public_component": public_component,
                }
            )
    return candidates


def select_public(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> dict[int, str]:
    scored = [
        (
            public_market.candidate_score(candidate, history, PUBLIC_SPEC),
            int(candidate["neg_index"]),
            candidate["row"],
            str(candidate["side"]),
        )
        for candidate in candidates
    ]
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * PUBLIC_SPEC.quota_share)
    for _score, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def choose_pool_strategy(
    pool_predictions: Mapping[str, Mapping[int, str]],
    histories: Mapping[str, deque[int]],
    spec: PoolSpec,
) -> str:
    ranked = []
    for name in pool_predictions:
        rate, actions = strategy_rate(histories.get(name, deque()), spec)
        if actions < spec.min_actions:
            rate = spec.prior
        ranked.append((rate, actions, name))
    ranked.sort(reverse=True)
    return ranked[0][2] if ranked else ""


def weighted_pool_selection(
    issue_rows: list[Mapping[str, Any]],
    pool_predictions: Mapping[str, Mapping[int, str]],
    histories: Mapping[str, deque[int]],
    spec: PoolSpec,
) -> dict[int, str]:
    weights: dict[str, float] = {}
    for name in pool_predictions:
        rate, actions = strategy_rate(histories.get(name, deque()), spec)
        if actions < spec.min_actions:
            rate = spec.prior
        weights[name] = max(rate - 0.48, 0.01)
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side_scores = {"home": 0.0, "away": 0.0}
        side_counts = {"home": 0, "away": 0}
        for name, selected in pool_predictions.items():
            side = selected.get(id(row), "")
            if side in SIDES:
                side_scores[side] += weights[name]
                side_counts[side] += 1
        if not side_counts["home"] and not side_counts["away"]:
            continue
        side = "home" if side_scores["home"] >= side_scores["away"] else "away"
        margin = abs(side_scores["home"] - side_scores["away"])
        count_gap = abs(side_counts["home"] - side_counts["away"])
        if spec.mode == "weighted_vote_top":
            score = max(side_scores.values()) + spec.margin_weight * margin + spec.count_weight * count_gap
        else:
            score = margin + spec.count_weight * count_gap
        scored.append((score, -row_index, row, side))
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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = pool_specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    pool_strategy_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"sample_count": 0, "action_count": 0, "hit_count": 0})
    selected_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}

    base_strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    pool_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    pattern_history: dict[str, dict[str, int]] = {}
    micro_history: dict[str, dict[str, int]] = {}
    structural_history: dict[str, dict[str, int]] = {}
    public_history: dict[str, dict[str, int]] = {}
    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            micro.update_history(micro_history, issue_rows, [MICRO_SPEC])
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
        current_features = meta.issue_features(issue_rows, base_strategy_histories, strategy_names)
        meta_strategy = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_features,
            strategy_names,
            META_SPEC,
        )
        if meta_strategy not in predictions:
            meta_strategy = META_SPEC.fallback if META_SPEC.fallback in predictions else strategy_names[0]

        pattern_candidates = pattern.issue_candidates(issue_rows, predictions, strategy_names)
        struct_candidates = structural_candidates(issue_rows, predictions)
        pub_candidates = public_candidates(issue_rows, predictions)

        pool_predictions: dict[str, Mapping[int, str]] = {
            f"base:{name}": selected for name, selected in predictions.items()
        }
        portfolio_strategy = portfolio.choose_issue_strategy(base_strategy_histories, strategy_names, PORTFOLIO_SPEC)
        if portfolio_strategy in predictions:
            pool_predictions["portfolio_best"] = predictions[portfolio_strategy]
        pool_predictions["issue_meta_best"] = predictions[meta_strategy]
        pool_predictions["pattern_best"] = pattern.select_with_spec(
            issue_rows,
            pattern_candidates,
            base_strategy_histories,
            pattern_history,
            PATTERN_SPEC,
        )
        pool_predictions["micro_best"] = select_micro(train_rows, issue_rows, micro_history)
        pool_predictions["structural_best"] = select_structural(issue_rows, struct_candidates, structural_history)
        pool_predictions["public_best"] = select_public(issue_rows, pub_candidates, public_history)

        for spec in all_specs:
            if spec.mode == "issue_best":
                strategy_name = choose_pool_strategy(pool_predictions, pool_histories, spec)
                selected = pool_predictions.get(strategy_name, {})
                selected_counts[spec.name][strategy_name] += 1
            else:
                selected = weighted_pool_selection(issue_rows, pool_predictions, pool_histories, spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        for name, selected in pool_predictions.items():
            for row in issue_rows:
                pool_strategy_stats[name]["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    row_hit = hit_for(row, side)
                    pool_strategy_stats[name]["action_count"] += 1
                    pool_strategy_stats[name]["hit_count"] += row_hit
                    pool_histories[name].append(row_hit)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    base_strategy_histories[name].append(hit_for(row, side))

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        pattern.update_pattern_history(pattern_history, issue_rows, predictions, strategy_names)
        micro.update_history(micro_history, issue_rows, [MICRO_SPEC])
        update_structural_history(structural_history, struct_candidates)
        public_market.update_history(public_history, issue_rows, predictions)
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
    strategy_summary = {
        name: summarize(values)
        for name, values in sorted(pool_strategy_stats.items())
    }
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "pool_strategy_summary": strategy_summary,
        "best_selected_strategy_counts": dict(selected_counts.get(best_name, {})),
        "leakage_guards": [
            "All pool members score each issue before that issue updates their histories.",
            "Underlying numeric, repair, pattern, structural, public, portfolio, and meta selectors use only prior issues.",
            "Cross-pool issue_best and weighted_vote selectors read only prior pool hit histories.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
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
                "best_selected_strategy_counts": report["best_selected_strategy_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
