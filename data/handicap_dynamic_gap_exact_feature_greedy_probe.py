from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as dynamic_diag
import handicap_dynamic_gap_feature_greedy_probe as dynamic_probe


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_exact_feature_greedy_probe_latest.json")
TARGET_SHARE = 0.70
MAX_EXTRA_STAGES = 8


@dataclass(frozen=True)
class ExactPredicate:
    name: str
    feature_key: str
    condition: str
    matches: list[bool]


@dataclass(frozen=True)
class ExactSpec:
    predicate: ExactPredicate
    quota_override: float
    flip_override: str
    apply_mode: str


def rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


def exact_predicates(states: list[Any]) -> list[ExactPredicate]:
    predicates: list[ExactPredicate] = []
    feature_keys = sorted({key for state in states for key in state.features})
    for feature_key in feature_keys:
        values = [float(state.features.get(feature_key, 0.0)) for state in states]
        value_set = set(values)
        if feature_key.startswith("strategy_name=") and value_set <= {0.0, 1.0} and 1.0 in value_set:
            predicates.append(
                ExactPredicate(
                    f"{feature_key}=1",
                    feature_key,
                    "positive",
                    [value >= 0.5 for value in values],
                )
            )
        elif feature_key.startswith("league_share=") and any(value > 0.0 for value in values):
            predicates.append(
                ExactPredicate(
                    f"{feature_key}>0",
                    feature_key,
                    "positive",
                    [value > 0.0 for value in values],
                )
            )
            if any(value >= 0.5 for value in values):
                predicates.append(
                    ExactPredicate(
                        f"{feature_key}>=0.5",
                        feature_key,
                        "major",
                        [value >= 0.5 for value in values],
                    )
                )
    return predicates


def apply_exact(states: list[Any], spec: ExactSpec, label: str) -> list[Any]:
    dummy = dynamic_probe.CandidateSpec(
        label,
        dynamic_probe.Atom(spec.predicate.name, spec.predicate.feature_key, 0, 0.0, 1.0, spec.predicate.condition),
        spec.quota_override,
        spec.flip_override,
        spec.apply_mode,
    )
    return dynamic_probe.apply_to_states(states, spec.predicate.matches, dummy, label)


def evaluate_exact(states: list[Any], spec: ExactSpec) -> tuple[dict[str, int], Any, Any, Any]:
    return dynamic_probe.evaluate_matches(
        states,
        spec.predicate.matches,
        spec.quota_override,
        spec.flip_override,
        spec.apply_mode,
    )


def build_exact_states() -> tuple[list[Any], list[dict[str, Any]], int, list[dict[str, Any]]]:
    states, skipped, sample_count = dynamic_diag.build_states()
    predicates = exact_predicates(states)
    chain: list[dict[str, Any]] = []
    current_stats, current_quota_counts, current_match_counts = dynamic_probe.evaluate_states(states)
    current_best = {
        "name": "dynamic1_initial",
        "metrics": dynamic_probe.summarize(current_stats),
        "quota_counts": dict(current_quota_counts),
        "match_counts": dict(current_match_counts),
    }

    for stage_index in range(1, MAX_EXTRA_STAGES + 1):
        best_item: dict[str, Any] = {}
        best_spec: ExactSpec | None = None
        best_counts: tuple[Any, Any, Any] | None = None
        for predicate in predicates:
            if not any(predicate.matches):
                continue
            for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                for flip in ("keep", "normal", "flip", "toggle"):
                    for apply_mode in ("base_only", "not_pair", "not_pair_refine", "not_followup", "any"):
                        spec = ExactSpec(predicate, quota, flip, apply_mode)
                        stats, quota_counts, flip_counts, match_counts = evaluate_exact(states, spec)
                        if stats["action_count"] / max(stats["sample_count"], 1) < TARGET_SHARE:
                            continue
                        item = {
                            "stage": stage_index,
                            "name": (
                                f"exact_feature|{predicate.name}|q{quota:.2f}"
                                f"|flip={flip}|{apply_mode}"
                            ),
                            "spec": {
                                "predicate": predicate.name,
                                "feature_key": predicate.feature_key,
                                "condition": predicate.condition,
                                "quota_override": quota,
                                "flip_override": flip,
                                "apply_mode": apply_mode,
                            },
                            "metrics": dynamic_probe.summarize(stats),
                        }
                        if not best_item or rank_key(item) > rank_key(best_item):
                            best_item = item
                            best_spec = spec
                            best_counts = (quota_counts, flip_counts, match_counts)
        if not best_item or rank_key(best_item) <= rank_key(current_best):
            break
        if best_spec is None or best_counts is None:
            break
        quota_counts, flip_counts, match_counts = best_counts
        best_item["quota_counts"] = dict(quota_counts)
        best_item["flip_counts"] = dict(flip_counts)
        best_item["match_counts"] = dict(match_counts)
        chain.append(best_item)
        current_best = best_item
        states = apply_exact(states, best_spec, f"exact{stage_index}")

    return states, skipped, sample_count, chain


def replay() -> dict[str, Any]:
    states, skipped, sample_count, chain = build_exact_states()
    final_stats, final_quota_counts, final_match_counts = dynamic_probe.evaluate_states(states)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "max_extra_stages": MAX_EXTRA_STAGES,
        "skipped_issues": skipped,
        "chain": chain,
        "final_metrics": dynamic_probe.summarize(final_stats),
        "final_quota_counts": dict(final_quota_counts),
        "final_match_counts": dict(final_match_counts),
        "leakage_guards": [
            "Exact predicates are discovered from runtime feature keys, avoiding hardcoded mojibake league names.",
            "Predicate values are current issue collected dimensions; current issue outcomes are used only to score completed candidate rules.",
            "Base dynamic1 state remains strict walk-forward before this offline research overlay.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used as a runtime input.",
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
                "chain": report["chain"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
