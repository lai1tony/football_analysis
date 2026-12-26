from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as diagnostic
import handicap_dynamic_gap_exact_feature_greedy_probe as exact_probe
import handicap_dynamic_gap_exact_dynamic_stack_probe as stack_probe
import handicap_dynamic_gap_feature_greedy_probe as dynamic_probe
import handicap_guard_risk_dynamic_fill_probe as dynamic


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_holdout_validation_probe_latest.json")
TARGET_SHARE = 0.70
SPLITS = (0.50, 0.60, 0.70)
MAX_EXACT_STAGES = 4
MAX_POST_STAGES = 4


def rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


def evaluate_states(states: list[Any]) -> dict[str, Any]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    for state in states:
        count = dynamic.select_count(state.issue_size, stats, state.quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if state.flip else state.normal_prefix_hits[count]
    return dynamic_probe.summarize(stats)


def exact_matches_state(state: Any, predicate: exact_probe.ExactPredicate) -> bool:
    value = float(state.features.get(predicate.feature_key, 0.0))
    return value >= 0.5 if predicate.condition == "major" else value > 0.0


def apply_exact_rule_to_state(state: Any, rule: exact_probe.ExactSpec, label: str) -> Any:
    dummy = dynamic_probe.CandidateSpec(
        label,
        dynamic_probe.Atom(rule.predicate.name, rule.predicate.feature_key, 0, 0.0, 1.0, rule.predicate.condition),
        rule.quota_override,
        rule.flip_override,
        rule.apply_mode,
    )
    return dynamic_probe.apply_to_states([state], [exact_matches_state(state, rule.predicate)], dummy, label)[0]


def train_exact_rules(train_states: list[Any]) -> tuple[list[exact_probe.ExactSpec], list[Any], list[dict[str, Any]]]:
    states = list(train_states)
    rules: list[exact_probe.ExactSpec] = []
    chain: list[dict[str, Any]] = []
    current_best = {"metrics": evaluate_states(states)}
    for stage_index in range(1, MAX_EXACT_STAGES + 1):
        best_item: dict[str, Any] = {}
        best_rule: exact_probe.ExactSpec | None = None
        for predicate in exact_probe.exact_predicates(states):
            if not any(predicate.matches):
                continue
            for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                for flip in ("keep", "normal", "flip", "toggle"):
                    for apply_mode in ("base_only", "not_pair", "not_pair_refine", "not_followup", "any"):
                        rule = exact_probe.ExactSpec(predicate, quota, flip, apply_mode)
                        stats, _quota_counts, _flip_counts, _match_counts = exact_probe.evaluate_exact(states, rule)
                        if stats["action_count"] / max(stats["sample_count"], 1) < TARGET_SHARE:
                            continue
                        item = {
                            "stage": stage_index,
                            "name": f"train_exact|{predicate.name}|q{quota:.2f}|flip={flip}|{apply_mode}",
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
                            best_rule = rule
        if not best_item or rank_key(best_item) <= rank_key(current_best):
            break
        if best_rule is None:
            break
        rules.append(best_rule)
        chain.append(best_item)
        current_best = best_item
        states = exact_probe.apply_exact(states, best_rule, f"train_exact{stage_index}")
    return rules, states, chain


def apply_exact_rules(states: list[Any], rules: list[exact_probe.ExactSpec]) -> list[Any]:
    output: list[Any] = []
    for state in states:
        next_state = state
        for stage_index, rule in enumerate(rules, 1):
            next_state = apply_exact_rule_to_state(next_state, rule, f"train_exact{stage_index}")
        output.append(next_state)
    return output


def apply_dynamic_train(states: list[Any]) -> list[Any]:
    output = list(states)
    for stage_index, spec in enumerate(stack_probe.DYNAMIC_SPECS, 1):
        output = dynamic_probe.apply_to_states(
            output,
            dynamic_probe.atom_matches(output, spec.atom),
            spec,
            f"train_dynamic{stage_index}",
        )
    return output


def apply_dynamic_holdout(train_history: list[Any], holdout_states: list[Any]) -> list[Any]:
    history = list(train_history)
    output: list[Any] = []
    for state in holdout_states:
        next_state = state
        for stage_index, spec in enumerate(stack_probe.DYNAMIC_SPECS, 1):
            combined = history + [next_state]
            matched = dynamic_probe.atom_matches(combined, spec.atom)[-1]
            next_state = dynamic_probe.apply_to_states([next_state], [matched], spec, f"train_dynamic{stage_index}")[0]
        output.append(next_state)
        history.append(next_state)
    return output


def simple_predicates(states: list[Any]) -> list[dict[str, Any]]:
    predicates: list[dict[str, Any]] = []
    labels = sorted({state.match_label for state in states})
    exact_predicates = exact_probe.exact_predicates(states)
    for label in labels:
        predicates.append(
            {
                "name": f"label:{label}",
                "kind": "label",
                "label": label,
                "predicate": None,
                "matches": [state.match_label == label for state in states],
            }
        )
    for predicate in exact_predicates:
        predicates.append(
            {
                "name": f"exact:{predicate.name}",
                "kind": "exact",
                "label": "",
                "predicate": predicate,
                "matches": predicate.matches,
            }
        )
    for label in labels:
        label_matches = [state.match_label == label for state in states]
        for predicate in exact_predicates:
            matches = [left and right for left, right in zip(label_matches, predicate.matches)]
            if any(matches):
                predicates.append(
                    {
                        "name": f"label_exact:{label}&{predicate.name}",
                        "kind": "label_exact",
                        "label": label,
                        "predicate": predicate,
                        "matches": matches,
                    }
                )
    return predicates


def simple_matches_state(state: Any, rule: dict[str, Any]) -> bool:
    if rule["kind"] == "label":
        return state.match_label == rule["label"]
    if rule["kind"] == "exact":
        return exact_matches_state(state, rule["predicate"])
    return state.match_label == rule["label"] and exact_matches_state(state, rule["predicate"])


def apply_simple_rule(states: list[Any], rule: dict[str, Any], label: str) -> list[Any]:
    matches = [simple_matches_state(state, rule) for state in states]
    dummy = dynamic_probe.CandidateSpec(
        label,
        dynamic_probe.Atom(str(rule["name"]), str(rule["name"]), 0, 0.0, 1.0, "exact"),
        float(rule["quota_override"]),
        str(rule["flip_override"]),
        "any",
    )
    return dynamic_probe.apply_to_states(states, matches, dummy, label)


def train_post_rules(train_states: list[Any]) -> tuple[list[dict[str, Any]], list[Any], list[dict[str, Any]]]:
    states = list(train_states)
    rules: list[dict[str, Any]] = []
    chain: list[dict[str, Any]] = []
    current_best = {"metrics": evaluate_states(states)}
    for stage_index in range(1, MAX_POST_STAGES + 1):
        best_item: dict[str, Any] = {}
        best_rule: dict[str, Any] | None = None
        for predicate in simple_predicates(states):
            if not any(predicate["matches"]):
                continue
            for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                for flip in ("keep", "normal", "flip", "toggle"):
                    rule = {
                        "kind": predicate["kind"],
                        "label": predicate["label"],
                        "predicate": predicate["predicate"],
                        "name": predicate["name"],
                        "quota_override": quota,
                        "flip_override": flip,
                    }
                    candidate_states = apply_simple_rule(states, rule, "candidate_post")
                    metrics = evaluate_states(candidate_states)
                    if metrics["action_share_pct"] < 70.0:
                        continue
                    item = {
                        "stage": stage_index,
                        "name": f"train_post|{predicate['name']}|q{quota:.2f}|flip={flip}",
                        "spec": {
                            "predicate": predicate["name"],
                            "quota_override": quota,
                            "flip_override": flip,
                        },
                        "metrics": metrics,
                    }
                    if not best_item or rank_key(item) > rank_key(best_item):
                        best_item = item
                        best_rule = rule
        if not best_item or rank_key(best_item) <= rank_key(current_best):
            break
        if best_rule is None:
            break
        rules.append(best_rule)
        chain.append(best_item)
        current_best = best_item
        states = apply_simple_rule(states, best_rule, f"train_post{stage_index}")
    return rules, states, chain


def replay() -> dict[str, Any]:
    states, skipped, sample_count = diagnostic.build_states()
    split_reports: list[dict[str, Any]] = []
    for split_ratio in SPLITS:
        split_index = int(len(states) * split_ratio)
        train_states = list(states[:split_index])
        holdout_states = list(states[split_index:])
        exact_rules, train_after_exact, exact_chain = train_exact_rules(train_states)
        train_after_dynamic = apply_dynamic_train(train_after_exact)
        post_rules, train_final, post_chain = train_post_rules(train_after_dynamic)

        holdout_after_exact = apply_exact_rules(holdout_states, exact_rules)
        holdout_after_dynamic = apply_dynamic_holdout(train_after_exact, holdout_after_exact)
        holdout_final = list(holdout_after_dynamic)
        for stage_index, rule in enumerate(post_rules, 1):
            holdout_final = apply_simple_rule(holdout_final, rule, f"train_post{stage_index}")

        split_reports.append(
            {
                "split_ratio": split_ratio,
                "train_issue_count": len(train_states),
                "holdout_issue_count": len(holdout_states),
                "train_metrics": evaluate_states(train_final),
                "holdout_metrics": evaluate_states(holdout_final),
                "exact_chain": exact_chain,
                "post_chain": post_chain,
                "note": "Rules are selected on the train segment only, then applied to the later holdout segment.",
            }
        )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "skipped_issues": skipped,
        "splits": split_reports,
        "leakage_guards": [
            "Each split selects exact and post-exact rules only on the earlier train segment.",
            "The later holdout segment is not used for rule selection.",
            "Dynamic quantile predicates on holdout issues are evaluated using train/history states plus the current issue feature value.",
            "Current issue settlement labels are used only to score completed holdout predictions.",
            "No match_id side map, final strategy field, or future settlement result is used as runtime input.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "splits": [
                    {
                        "split_ratio": item["split_ratio"],
                        "train_metrics": item["train_metrics"],
                        "holdout_metrics": item["holdout_metrics"],
                        "exact_stage_count": len(item["exact_chain"]),
                        "post_stage_count": len(item["post_chain"]),
                    }
                    for item in report["splits"]
                ]
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
