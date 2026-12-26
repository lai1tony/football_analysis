from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_clean_dual_coverage_strategy as clean
from handicap_dual_stream import StreamPerformance


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_clean_dual_frontier_probe_latest.json")
SIDES = {"home", "away"}


@dataclass(frozen=True)
class IssueState:
    issue: str
    rows: list[Mapping[str, Any]]
    combo_selections: Mapping[str, Mapping[int, tuple[str, str]]]
    combo_global_history: Mapping[str, Mapping[str, int]]
    combo_segment_history: Mapping[str, Mapping[str, Mapping[str, int]]]


@dataclass(frozen=True)
class PairConfig:
    global_name: str
    segment_name: str
    policy: str
    gap: float
    min_stream_actions: int


def metric_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    metrics = base.metrics_from_stats(stats)
    return {
        "sample_count": metrics["sample_count"],
        "action_count": metrics["action_count"],
        "action_share_pct": metrics["action_share_pct"],
        "hit_count": metrics["hit_count"],
        "hit_rate_pct": metrics["hit_rate_pct"],
        "roi_on_stake": metrics["roi_on_stake"],
    }


def empty_stats() -> dict[str, float | int]:
    return {"sample_count": 0, "action_count": 0, "hit_count": 0, "total_roi": 0.0}


def add_prediction(stats: dict[str, float | int], row: Mapping[str, Any], side: str) -> None:
    stats["sample_count"] = int(stats["sample_count"]) + 1
    if side not in SIDES:
        return
    stats["action_count"] = int(stats["action_count"]) + 1
    stats["hit_count"] = int(stats["hit_count"]) + base.hit_for(row, side)
    stats["total_roi"] = float(stats["total_roi"]) + base.roi_for(row, side)


def build_issue_states(rows: list[Mapping[str, Any]]) -> tuple[list[IssueState], list[dict[str, Any]]]:
    states: list[IssueState] = []
    skipped: list[dict[str, Any]] = []
    train_rows: list[Mapping[str, Any]] = []
    combos = clean.load_strategy_combos()
    filters_by_name = {item.name: item for combo in combos for item in (combo.primary, combo.secondary)}
    filter_history = {name: {} for name in filters_by_name}
    combo_global_history = {combo.name: {"actions": 0, "hits": 0} for combo in combos}
    combo_segment_history = {combo.name: {} for combo in combos}

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < clean.MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        combo_selections, selections_by_gate = clean._issue_state(combos, issue_rows, train_rows, filter_history)
        if not combo_selections:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue
        states.append(
            IssueState(
                issue=issue,
                rows=issue_rows,
                combo_selections=combo_selections,
                combo_global_history=copy.deepcopy(combo_global_history),
                combo_segment_history=copy.deepcopy(combo_segment_history),
            )
        )
        clean.update_histories(
            combos,
            issue_rows,
            combo_selections,
            selections_by_gate,
            combo_global_history,
            combo_segment_history,
            filter_history,
        )
        train_rows.extend(issue_rows)
    return states, skipped


def global_strategies() -> list[clean.VoteStrategy]:
    items: list[clean.VoteStrategy] = []
    for share in (0.66, 0.70, 0.74, 0.78, 0.82):
        for min_actions in (0, 8, 16, 24):
            for min_hit in (0.00, 0.30, 0.40, 0.46):
                for weight_mode in ("sqrt_support", "edge_support", "rate"):
                    for score_mode in ("max", "top2"):
                        name = (
                            f"g|share{share:.2f}|a{min_actions}|h{min_hit:.2f}"
                            f"|w{weight_mode}|s{score_mode}"
                        )
                        items.append(clean.VoteStrategy(name, share, weight_mode, score_mode, min_actions, min_hit))
    return items


def segment_strategies() -> list[clean.SegmentVoteStrategy]:
    items: list[clean.SegmentVoteStrategy] = []
    modes = (
        "league_side",
        "line_side",
        "ev_side",
        "side",
    )
    for share in (0.72, 0.76, 0.80, 0.84):
        for mode in modes:
            for min_actions in (0, 8, 16, 28):
                for min_hit in (0.00, 0.30, 0.40, 0.48):
                    for segment_min in (0, 8):
                        name = (
                            f"s|share{share:.2f}|mode{mode}|a{min_actions}"
                            f"|h{min_hit:.2f}|seg{segment_min}"
                        )
                        items.append(clean.SegmentVoteStrategy(name, share, mode, min_actions, min_hit, segment_min))
    return items


def choices_for_global(
    states: list[IssueState],
    strategy: clean.VoteStrategy,
) -> list[Mapping[int, tuple[str, float, str]]]:
    return [
        clean.choose_by_votes(
            strategy,
            list(state.rows),
            state.combo_selections,
            state.combo_global_history,
        )
        for state in states
    ]


def choices_for_segment(
    states: list[IssueState],
    strategy: clean.SegmentVoteStrategy,
) -> list[Mapping[int, tuple[str, float, str]]]:
    return [
        clean.choose_by_segment_votes(
            strategy,
            list(state.rows),
            state.combo_selections,
            state.combo_global_history,
            state.combo_segment_history,
        )
        for state in states
    ]


def evaluate_single(
    states: list[IssueState],
    choices_by_issue: list[Mapping[int, tuple[str, float, str]]],
) -> dict[str, Any]:
    stats = empty_stats()
    for state, choices in zip(states, choices_by_issue):
        for row in state.rows:
            add_prediction(stats, row, choices.get(id(row), ("", 0.0, ""))[0])
    return metric_summary(stats)


def rank_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        items,
        key=lambda item: base.candidate_score(item["metrics"], 0.70, 0.70),
        reverse=True,
    )


def select_diverse(items: list[dict[str, Any]], limit: int, mandatory_names: set[str] | None = None) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    by_name = {item["name"]: item for item in items}
    ordered: list[dict[str, Any]] = []
    for name in sorted(mandatory_names or set()):
        if name in by_name:
            ordered.append(by_name[name])
    ordered.extend(rank_items(items))
    ordered.extend(
        sorted(
            items,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
                float(item["metrics"]["roi_on_stake"]),
            ),
            reverse=True,
        )
    )
    ordered.extend(
        sorted(
            items,
            key=lambda item: (
                min(float(item["metrics"]["action_share_pct"]), 70.0)
                + min(float(item["metrics"]["hit_rate_pct"]), 70.0),
                float(item["metrics"]["action_share_pct"]),
            ),
            reverse=True,
        )
    )
    for item in ordered:
        key = item["name"]
        if key in seen:
            continue
        selected.append(item)
        seen.add(key)
        if len(selected) >= limit:
            break
    return selected


def pair_side(policy: str, global_side: str, segment_side: str, global_perf: StreamPerformance, segment_perf: StreamPerformance, gap: float) -> str:
    global_side = global_side if global_side in SIDES else ""
    segment_side = segment_side if segment_side in SIDES else ""
    if policy == "global_only":
        return global_side
    if policy == "segment_only":
        return segment_side
    if global_side and segment_side and global_side == segment_side:
        return global_side
    if policy == "prefer_global":
        return global_side or segment_side
    if policy == "prefer_segment":
        return segment_side or global_side
    if policy == "leader_else_global":
        if segment_side and segment_perf.hit_rate >= global_perf.hit_rate + gap:
            return segment_side
        return global_side or segment_side
    if policy == "leader_else_segment":
        if global_side and global_perf.hit_rate >= segment_perf.hit_rate + gap:
            return global_side
        return segment_side or global_side
    if policy == "leader_no_fill":
        if global_side and global_perf.hit_rate >= segment_perf.hit_rate + gap:
            return global_side
        if segment_side and segment_perf.hit_rate >= global_perf.hit_rate + gap:
            return segment_side
        return ""
    return ""


def evaluate_pair(
    states: list[IssueState],
    global_choices: list[Mapping[int, tuple[str, float, str]]],
    segment_choices: list[Mapping[int, tuple[str, float, str]]],
    config: PairConfig,
) -> dict[str, Any]:
    stats = empty_stats()
    global_perf = StreamPerformance()
    segment_perf = StreamPerformance()
    for state, g_choices, s_choices in zip(states, global_choices, segment_choices):
        frozen_global = StreamPerformance(global_perf.actions, global_perf.hits)
        frozen_segment = StreamPerformance(segment_perf.actions, segment_perf.hits)
        updates: list[tuple[str, str, str]] = []
        for row in state.rows:
            g_side = g_choices.get(id(row), ("", 0.0, ""))[0]
            s_side = s_choices.get(id(row), ("", 0.0, ""))[0]
            if global_perf.actions < config.min_stream_actions or segment_perf.actions < config.min_stream_actions:
                side = pair_side(config.policy, g_side, s_side, StreamPerformance(), StreamPerformance(), config.gap)
            else:
                side = pair_side(config.policy, g_side, s_side, frozen_global, frozen_segment, config.gap)
            add_prediction(stats, row, side)
            updates.append((g_side, s_side, base.actual_side(row)))
        for g_side, s_side, actual in updates:
            if g_side in SIDES and actual in SIDES:
                global_perf.actions += 1
                global_perf.hits += int(g_side == actual)
            if s_side in SIDES and actual in SIDES:
                segment_perf.actions += 1
                segment_perf.hits += int(s_side == actual)
    return metric_summary(stats)


def main() -> int:
    rows = base.load_rows()
    states, skipped = build_issue_states(rows)
    print(f"states={len(states)} skipped={len(skipped)} samples={sum(len(state.rows) for state in states)}", flush=True)
    global_items: list[dict[str, Any]] = []
    global_choice_cache: dict[str, list[Mapping[int, tuple[str, float, str]]]] = {}
    global_grid = global_strategies()
    print(f"global_grid={len(global_grid)}", flush=True)
    for strategy in global_grid:
        choices = choices_for_global(states, strategy)
        metrics = evaluate_single(states, choices)
        global_choice_cache[strategy.name] = choices
        global_items.append(
            {
                "name": strategy.name,
                "kind": "global",
                "signature": f"{strategy.weight_mode}|{strategy.score_mode}|{strategy.target_share}",
                "strategy": asdict(strategy),
                "metrics": metrics,
            }
        )

    segment_items: list[dict[str, Any]] = []
    segment_choice_cache: dict[str, list[Mapping[int, tuple[str, float, str]]]] = {}
    segment_grid = segment_strategies()
    print(f"segment_grid={len(segment_grid)}", flush=True)
    for strategy in segment_grid:
        choices = choices_for_segment(states, strategy)
        metrics = evaluate_single(states, choices)
        segment_choice_cache[strategy.name] = choices
        segment_items.append(
            {
                "name": strategy.name,
                "kind": "segment",
                "signature": f"{strategy.segment_mode}|{strategy.target_share}|{strategy.segment_min_actions}",
                "strategy": asdict(strategy),
                "metrics": metrics,
            }
        )

    baseline_global = "g|share0.66|a24|h0.46|wsqrt_support|smax"
    baseline_segment = "s|share0.72|modeleague_side|a28|h0.48|seg8"
    selected_globals = select_diverse(global_items, 20, {baseline_global})
    selected_segments = select_diverse(segment_items, 20, {baseline_segment})
    print(f"pair_grid={len(selected_globals) * len(selected_segments) * 4 * 2 * 2}", flush=True)
    pair_items: list[dict[str, Any]] = []
    policies = ("prefer_global", "prefer_segment", "leader_else_global", "leader_else_segment")
    for global_item in selected_globals:
        for segment_item in selected_segments:
            for policy in policies:
                for gap in (0.0, 0.02):
                    for min_stream_actions in (0, 160):
                        config = PairConfig(global_item["name"], segment_item["name"], policy, gap, min_stream_actions)
                        metrics = evaluate_pair(
                            states,
                            global_choice_cache[config.global_name],
                            segment_choice_cache[config.segment_name],
                            config,
                        )
                        pair_items.append({"name": "|".join(map(str, asdict(config).values())), "config": asdict(config), "metrics": metrics})

    ranked_pairs = rank_items(pair_items)
    frontier_ge_70 = [
        item
        for item in ranked_pairs
        if float(item["metrics"]["action_share_pct"]) >= 70.0
    ]
    frontier_ge_70_by_hit = sorted(
        frontier_ge_70,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            float(item["metrics"]["roi_on_stake"]),
        ),
        reverse=True,
    )
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Final vote/stream frontier probe for Clean Dual Coverage. Candidate choices are made issue-by-issue from previous-issue model histories; labels are used only after each issue to update histories and score validation metrics.",
        "sample_count": sum(len(state.rows) for state in states),
        "state_count": len(states),
        "skipped_issues": skipped,
        "global_strategy_count": len(global_items),
        "segment_strategy_count": len(segment_items),
        "pair_strategy_count": len(pair_items),
        "best_global": rank_items(global_items)[:10],
        "best_segment": rank_items(segment_items)[:10],
        "best_pairs": ranked_pairs[:20],
        "top_global_by_action_share": sorted(
            global_items,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
            ),
            reverse=True,
        )[:10],
        "top_segment_by_action_share": sorted(
            segment_items,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
            ),
            reverse=True,
        )[:10],
        "top_pairs_by_action_share": sorted(
            pair_items,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
            ),
            reverse=True,
        )[:20],
        "best_pair_with_action_share_ge_70": frontier_ge_70_by_hit[0] if frontier_ge_70_by_hit else {},
        "top_pairs_with_action_share_ge_70": frontier_ge_70_by_hit[:20],
        "leakage_guards": [
            "No match_id side map or current-issue settled label is used for side selection.",
            "Each issue's vote histories are snapshots from earlier issues only.",
            "Actual handicap labels are applied after issue prediction only for history updates and metric scoring.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_pair_with_action_share_ge_70"] or ranked_pairs[0]
    metrics = best["metrics"]
    print(f"wrote {OUTPUT_PATH}")
    print(
        "best_ge70_or_overall",
        metrics["sample_count"],
        metrics["action_count"],
        f"{metrics['action_share_pct']}%",
        metrics["hit_count"],
        f"{metrics['hit_rate_pct']}%",
    )
    print(best["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
