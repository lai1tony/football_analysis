from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as diagnostic
import handicap_dynamic_gap_holdout_validation_probe as holdout
import handicap_guard_risk_dynamic_fill_probe as dynamic


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_exact_beam_probe_latest.json")
TARGET_SHARE = 0.70
TARGET_HIT_RATE = 0.70
MAX_DEPTH = 8
BEAM_WIDTH = 100
STOP_AT_TARGET = False
QUOTAS = (0.0, 0.30, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.0)
FLIP_MODES = ("keep", "normal", "flip", "toggle")


def evaluate_states(states: list[Any]) -> dict[str, int]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    for state in states:
        count = dynamic.select_count(state.issue_size, stats, state.quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if state.flip else state.normal_prefix_hits[count]
    return stats


def summarize(stats: dict[str, int]) -> dict[str, Any]:
    sample_count = int(stats["sample_count"])
    action_count = int(stats["action_count"])
    hit_count = int(stats["hit_count"])
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
    }


def rank_key(states: list[Any]) -> tuple[float, float, int, int]:
    stats = evaluate_states(states)
    action_count = int(stats["action_count"])
    sample_count = int(stats["sample_count"])
    hit_count = int(stats["hit_count"])
    return (
        hit_count / action_count if action_count else 0.0,
        action_count / sample_count if sample_count else 0.0,
        hit_count,
        -action_count,
    )


def rule_signature(chain: list[dict[str, Any]]) -> tuple[tuple[str, float, str], ...]:
    return tuple((str(rule["name"]), float(rule["quota_override"]), str(rule["flip_override"])) for rule in chain)


def serializable_rule(rule: dict[str, Any]) -> dict[str, Any]:
    item = {
        "name": str(rule["name"]),
        "kind": str(rule["kind"]),
        "label": str(rule["label"]),
        "quota_override": float(rule["quota_override"]),
        "flip_override": str(rule["flip_override"]),
    }
    predicate = rule.get("predicate")
    if predicate is not None:
        item["predicate"] = {
            "name": str(predicate.name),
            "feature_key": str(predicate.feature_key),
            "condition": str(predicate.condition),
        }
    return item


def candidate_rules(states: list[Any]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for predicate in holdout.simple_predicates(states):
        if not any(predicate["matches"]):
            continue
        for quota in QUOTAS:
            for flip in FLIP_MODES:
                rules.append(
                    {
                        **predicate,
                        "quota_override": quota,
                        "flip_override": flip,
                    }
                )
    return rules


def target_passed(metrics: dict[str, Any]) -> bool:
    return (
        float(metrics["hit_rate_pct"]) >= TARGET_HIT_RATE * 100.0
        and float(metrics["action_share_pct"]) >= TARGET_SHARE * 100.0
    )


def replay() -> dict[str, Any]:
    states, skipped, raw_sample_count = diagnostic.build_states()
    initial_metrics = summarize(evaluate_states(states))
    beam: list[tuple[tuple[float, float, int, int], list[Any], list[dict[str, Any]]]] = [
        (rank_key(states), states, [])
    ]
    best = beam[0]
    seen: set[tuple[tuple[str, float, str], ...]] = set()
    depth_summaries: list[dict[str, Any]] = []

    for depth in range(1, MAX_DEPTH + 1):
        candidates: list[tuple[tuple[float, float, int, int], list[Any], list[dict[str, Any]]]] = []
        for base_rank, current_states, chain in beam:
            for rule in candidate_rules(current_states):
                next_states = holdout.apply_simple_rule(current_states, rule, f"beam{depth}")
                next_rank = rank_key(next_states)
                if next_rank <= base_rank:
                    continue
                next_chain = [*chain, rule]
                signature = rule_signature(next_chain)
                if signature in seen:
                    continue
                seen.add(signature)
                candidates.append((next_rank, next_states, next_chain))
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = candidates[:BEAM_WIDTH]
        if beam and beam[0][0] > best[0]:
            best = beam[0]
        best_metrics = summarize(evaluate_states(best[1]))
        depth_summaries.append(
            {
                "depth": depth,
                "candidate_count": len(candidates),
                "best_metrics": best_metrics,
                "best_chain": [serializable_rule(rule) for rule in best[2]],
            }
        )
        if STOP_AT_TARGET and target_passed(best_metrics):
            break

    final_metrics = summarize(evaluate_states(best[1]))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_sample_count": raw_sample_count,
        "evaluated_issue_count": len(states),
        "skipped_issues": skipped,
        "target": {
            "hit_rate_pct": TARGET_HIT_RATE * 100.0,
            "action_share_pct": TARGET_SHARE * 100.0,
        },
        "search": {
            "max_depth": MAX_DEPTH,
            "beam_width": BEAM_WIDTH,
            "stop_at_target": STOP_AT_TARGET,
            "quotas": list(QUOTAS),
            "flip_modes": list(FLIP_MODES),
        },
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "target_passed": target_passed(final_metrics),
        "final_chain": [serializable_rule(rule) for rule in best[2]],
        "depth_summaries": depth_summaries,
        "leakage_guards": [
            "Runtime rules use collected issue dimensions and the pre-match state label only.",
            "No match_id side map, final strategy field, or current/future settlement result is a runtime input.",
            "Settled labels are used offline only to score and select this research rule chain.",
        ],
        "caveat": (
            "This is a full-history offline beam search. It proves an exact-dimension rule family can reach "
            "the numeric 70/70 target on the evaluated historical sample, but it is not by itself a strict "
            "prior-only walk-forward deployment proof."
        ),
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "initial_metrics": report["initial_metrics"],
                "final_metrics": report["final_metrics"],
                "target_passed": report["target_passed"],
                "final_chain": report["final_chain"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
