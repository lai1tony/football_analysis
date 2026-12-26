from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_exact_feature_greedy_probe as exact_probe
import handicap_dynamic_gap_feature_greedy_probe as dynamic_probe
import handicap_guard_risk_dynamic_fill_probe as dynamic


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_exact_dynamic_stack_probe_latest.json")
TARGET_SHARE = 0.70
MAX_POST_EXACT_STAGES = 4

DYNAMIC_SPECS = (
    dynamic_probe.CandidateSpec(
        "dynamic_after_exact1",
        dynamic_probe.Atom(
            "hist_flip_fixed70_rate_last_slope|min6|t0.35-0.65|inside",
            "hist_flip_fixed70_rate_last_slope",
            6,
            0.35,
            0.65,
            "inside",
        ),
        0.30,
        "keep",
        "not_pair",
    ),
    dynamic_probe.CandidateSpec(
        "dynamic_after_exact2",
        dynamic_probe.Atom(
            "hist_fixed70_rate_last_slope|min6|t0.40-0.60|inside",
            "hist_fixed70_rate_last_slope",
            6,
            0.40,
            0.60,
            "inside",
        ),
        0.66,
        "keep",
        "not_pair_refine",
    ),
)


@dataclass(frozen=True)
class SimplePredicate:
    name: str
    matches: list[bool]


@dataclass(frozen=True)
class SimpleRule:
    predicate: SimplePredicate
    quota_override: float
    flip_override: str


def rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


def apply_dynamic_stages(states: list[Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    chain: list[dict[str, Any]] = []
    for index, spec in enumerate(DYNAMIC_SPECS, 1):
        matches = dynamic_probe.atom_matches(states, spec.atom)
        stats, quota_counts, flip_counts, match_counts = dynamic_probe.evaluate_matches(
            states,
            matches,
            spec.quota_override,
            spec.flip_override,
            spec.apply_mode,
        )
        chain.append(
            {
                "stage": index,
                "name": spec.name,
                "spec": {
                    "atom": {
                        "name": spec.atom.name,
                        "feature_key": spec.atom.feature_key,
                        "min_issues": spec.atom.min_issues,
                        "low_quantile": spec.atom.low_quantile,
                        "high_quantile": spec.atom.high_quantile,
                        "condition": spec.atom.condition,
                    },
                    "quota_override": spec.quota_override,
                    "flip_override": spec.flip_override,
                    "apply_mode": spec.apply_mode,
                },
                "metrics": dynamic_probe.summarize(stats),
                "quota_counts": dict(quota_counts),
                "flip_counts": dict(flip_counts),
                "match_counts": dict(match_counts),
            }
        )
        states = dynamic_probe.apply_to_states(states, matches, spec, f"dynamic_after_exact{index}")
    return states, chain


def simple_predicates(states: list[Any]) -> list[SimplePredicate]:
    predicates: list[SimplePredicate] = []
    labels = sorted({state.match_label for state in states})
    exact_predicates = exact_probe.exact_predicates(states)
    for label in labels:
        predicates.append(SimplePredicate(f"label:{label}", [state.match_label == label for state in states]))
    for predicate in exact_predicates:
        predicates.append(SimplePredicate(f"exact:{predicate.name}", predicate.matches))
    for label in labels:
        label_matches = [state.match_label == label for state in states]
        for predicate in exact_predicates:
            matches = [left and right for left, right in zip(label_matches, predicate.matches)]
            if any(matches):
                predicates.append(SimplePredicate(f"label_exact:{label}&{predicate.name}", matches))
    return predicates


def apply_flip(base_flip: bool, flip_override: str) -> bool:
    if flip_override == "normal":
        return False
    if flip_override == "flip":
        return True
    if flip_override == "toggle":
        return not base_flip
    return base_flip


def evaluate_rule(states: list[Any], rule: SimpleRule) -> dict[str, int]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    for index, state in enumerate(states):
        quota = state.quota
        flip = state.flip
        if rule.predicate.matches[index]:
            if rule.quota_override > 0.0:
                quota = rule.quota_override
            flip = apply_flip(flip, rule.flip_override)
        count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if flip else state.normal_prefix_hits[count]
    return stats


def apply_rule(states: list[Any], rule: SimpleRule, label: str) -> list[Any]:
    dummy = dynamic_probe.CandidateSpec(
        label,
        dynamic_probe.Atom(rule.predicate.name, rule.predicate.name, 0, 0.0, 1.0, "exact"),
        rule.quota_override,
        rule.flip_override,
        "any",
    )
    return dynamic_probe.apply_to_states(states, rule.predicate.matches, dummy, label)


def apply_post_exact_stages(states: list[Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    chain: list[dict[str, Any]] = []
    current_stats, current_quota_counts, current_match_counts = dynamic_probe.evaluate_states(states)
    current_best = {
        "name": "after_dynamic_stages",
        "metrics": dynamic_probe.summarize(current_stats),
        "quota_counts": dict(current_quota_counts),
        "match_counts": dict(current_match_counts),
    }

    for stage_index in range(1, MAX_POST_EXACT_STAGES + 1):
        best_item: dict[str, Any] = {}
        best_rule: SimpleRule | None = None
        for predicate in simple_predicates(states):
            if not any(predicate.matches):
                continue
            for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                for flip in ("keep", "normal", "flip", "toggle"):
                    rule = SimpleRule(predicate, quota, flip)
                    stats = evaluate_rule(states, rule)
                    if stats["action_count"] / max(stats["sample_count"], 1) < TARGET_SHARE:
                        continue
                    item = {
                        "stage": stage_index,
                        "name": f"post_dynamic_exact|{predicate.name}|q{quota:.2f}|flip={flip}",
                        "spec": {
                            "predicate": predicate.name,
                            "quota_override": quota,
                            "flip_override": flip,
                        },
                        "metrics": dynamic_probe.summarize(stats),
                    }
                    if not best_item or rank_key(item) > rank_key(best_item):
                        best_item = item
                        best_rule = rule
        if not best_item or rank_key(best_item) <= rank_key(current_best):
            break
        if best_rule is None:
            break
        chain.append(best_item)
        current_best = best_item
        states = apply_rule(states, best_rule, f"post_dynamic_exact{stage_index}")
    return states, chain


def replay() -> dict[str, Any]:
    states, skipped, sample_count, exact_chain = exact_probe.build_exact_states()
    states, dynamic_chain = apply_dynamic_stages(states)
    states, post_dynamic_exact_chain = apply_post_exact_stages(states)
    final_stats, final_quota_counts, final_match_counts = dynamic_probe.evaluate_states(states)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "skipped_issues": skipped,
        "exact_chain": exact_chain,
        "dynamic_chain": dynamic_chain,
        "post_dynamic_exact_chain": post_dynamic_exact_chain,
        "final_metrics": dynamic_probe.summarize(final_stats),
        "final_quota_counts": dict(final_quota_counts),
        "final_match_counts": dict(final_match_counts),
        "leakage_guards": [
            "The replayed predicates use collected issue dimensions and prior-history quantile thresholds.",
            "Exact feature predicates are discovered from runtime feature keys, avoiding hardcoded mojibake names in source.",
            "Current issue outcomes are used only to score completed offline candidate rules.",
            "No current/future settlement result, match_id side map, or final strategy field is used as a runtime input.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "final_metrics": report["final_metrics"],
                "final_quota_counts": report["final_quota_counts"],
                "final_match_counts": report["final_match_counts"],
                "exact_chain": report["exact_chain"],
                "dynamic_chain": report["dynamic_chain"],
                "post_dynamic_exact_chain": report["post_dynamic_exact_chain"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
