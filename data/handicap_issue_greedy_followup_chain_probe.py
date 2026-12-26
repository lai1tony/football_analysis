from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_issue_override_fifth_fast_probe as fifth
import handicap_issue_pair_followup_fast_probe as pair_followup


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_greedy_followup_chain_probe_latest.json")
TARGET_SHARE = 0.70
MAX_EXTRA_STAGES = 10

FIXED_FOLLOWUP_SPEC = fifth.fourth.FourthSpec(
    "fixed_followup",
    "row_max_ev_std",
    6,
    0.15,
    0.85,
    "low",
    0.56,
    "keep",
    "not_pair",
)


def specs() -> list[fifth.fourth.FourthSpec]:
    items: list[fifth.fourth.FourthSpec] = []
    thresholds = (
        (0.15, 0.85),
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.35, 0.65),
        (0.40, 0.60),
    )
    for feature_key in fifth.fourth.FOURTH_FEATURE_KEYS:
        safe_key = feature_key.replace("|", "_")
        for min_issues in (6, 8, 10, 12, 16):
            for low_q, high_q in thresholds:
                for condition in ("low", "high", "outside", "inside"):
                    for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                        for flip in ("keep", "normal", "flip", "toggle"):
                            for apply_mode in ("base_only", "not_pair", "not_followup", "any"):
                                name = (
                                    f"greedy_followup|{safe_key}|min{min_issues}"
                                    f"|t{low_q:.2f}-{high_q:.2f}|{condition}"
                                    f"|q{quota:.2f}|flip={flip}|{apply_mode}"
                                )
                                items.append(
                                    fifth.fourth.FourthSpec(
                                        name,
                                        feature_key,
                                        min_issues,
                                        low_q,
                                        high_q,
                                        condition,
                                        quota,
                                        flip,
                                        apply_mode,
                                    )
                                )
    return items


def summarize(stats: dict[str, int]) -> dict[str, Any]:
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


def rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


def mode_allows(match_label: str, spec: fifth.fourth.FourthSpec) -> bool:
    if spec.apply_mode == "base_only":
        return match_label == "base"
    if spec.apply_mode == "not_pair":
        return match_label != "pair"
    if spec.apply_mode == "not_followup":
        return match_label != "followup"
    return True


def apply_spec(state: fifth.fourth.IssueState, spec: fifth.fourth.FourthSpec) -> tuple[float, bool, bool]:
    if not mode_allows(state.match_label, spec):
        return state.quota, state.flip, False
    if not fifth.fourth.condition_matches(state, spec):
        return state.quota, state.flip, False

    quota = state.quota
    flip = state.flip
    if spec.quota_override > 0.0:
        quota = spec.quota_override
    if spec.flip_override == "normal":
        flip = False
    elif spec.flip_override == "flip":
        flip = True
    elif spec.flip_override == "toggle":
        flip = not flip
    return quota, flip, True


def apply_to_states(
    states: list[fifth.fourth.IssueState],
    spec: fifth.fourth.FourthSpec,
    label: str,
) -> list[fifth.fourth.IssueState]:
    output: list[fifth.fourth.IssueState] = []
    for state in states:
        quota, flip, matched = apply_spec(state, spec)
        output.append(
            fifth.fourth.IssueState(
                issue=state.issue,
                issue_size=state.issue_size,
                features=state.features,
                history_counts=state.history_counts,
                thresholds=state.thresholds,
                quota=quota,
                flip=flip,
                match_label=label if matched else state.match_label,
                normal_prefix_hits=state.normal_prefix_hits,
                flip_prefix_hits=state.flip_prefix_hits,
            )
        )
    return output


def build_initial_states() -> tuple[list[fifth.fourth.IssueState], list[dict[str, Any]], int]:
    states, skipped, sample_count = pair_followup.build_pair_states()
    return apply_to_states(states, FIXED_FOLLOWUP_SPEC, "followup"), skipped, sample_count


def evaluate_states(states: list[fifth.fourth.IssueState]) -> tuple[dict[str, int], Counter[str], Counter[str]]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    quota_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()
    for state in states:
        count = dynamic.select_count(state.issue_size, stats, state.quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if state.flip else state.normal_prefix_hits[count]
        quota_counts[f"{state.quota:.2f}"] += 1
        match_counts[state.match_label] += 1
    return stats, quota_counts, match_counts


def evaluate_spec(states: list[fifth.fourth.IssueState], spec: fifth.fourth.FourthSpec) -> tuple[dict[str, int], Counter[str], Counter[str], Counter[str]]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    quota_counts: Counter[str] = Counter()
    flip_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()

    for state in states:
        quota, flip, matched = apply_spec(state, spec)
        count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if flip else state.normal_prefix_hits[count]
        quota_counts[f"{quota:.2f}"] += 1
        flip_counts["flip" if flip else "normal"] += 1
        match_counts["candidate" if matched else state.match_label] += 1
    return stats, quota_counts, flip_counts, match_counts


def replay() -> dict[str, Any]:
    states, skipped, sample_count = build_initial_states()
    all_specs = specs()
    chain: list[dict[str, Any]] = []
    base_stats, base_quota_counts, base_match_counts = evaluate_states(states)
    current_best = {
        "name": "initial_pair_followup",
        "metrics": summarize(base_stats),
        "quota_counts": dict(base_quota_counts),
        "match_counts": dict(base_match_counts),
    }

    for stage_index in range(1, MAX_EXTRA_STAGES + 1):
        best_item: dict[str, Any] = {}
        best_spec: fifth.fourth.FourthSpec | None = None
        best_counts: tuple[Counter[str], Counter[str], Counter[str]] = (Counter(), Counter(), Counter())
        for spec in all_specs:
            stats, quota_counts, flip_counts, match_counts = evaluate_spec(states, spec)
            item = {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats)}
            if float(item["metrics"]["action_share_pct"]) < 70.0:
                continue
            if not best_item or rank_key(item) > rank_key(best_item):
                best_item = item
                best_spec = spec
                best_counts = (quota_counts, flip_counts, match_counts)

        if not best_item or rank_key(best_item) <= rank_key(current_best):
            break

        quota_counts, flip_counts, match_counts = best_counts
        chain.append(
            {
                "stage": stage_index,
                "selected": best_item,
                "quota_counts": dict(quota_counts),
                "flip_counts": dict(flip_counts),
                "match_counts": dict(match_counts),
            }
        )
        current_best = best_item
        if best_spec is None:
            break
        states = apply_to_states(states, best_spec, f"stage{stage_index}")

    final_stats, final_quota_counts, final_match_counts = evaluate_states(states)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "spec_count_per_stage": len(all_specs),
        "max_extra_stages": MAX_EXTRA_STAGES,
        "skipped_issues": skipped,
        "initial": current_best if not chain else chain[0],
        "chain": chain,
        "final_metrics": summarize(final_stats),
        "final_quota_counts": dict(final_quota_counts),
        "final_match_counts": dict(final_match_counts),
        "fixed_stack": [
            "first: hist_all_flip_advantage_12_max|min20|low0.20|q0.76|flip=flip",
            "second: hist_all_rate_last_delta_all|min8|low0.20|q0.30|flip=keep|base_only",
            "third: hist_all_rate_3_mean_delta_all|min8|low0.35|q0.86|flip=keep|base_only",
            "fourth: row_max_ev_q10|min16|inside0.40-0.60|q0.86|flip=keep|any",
            "pair: row_quality_q25 low AND recent_ppg_diff_min outside|q0.30|flip=keep|base_only",
            "followup: row_max_ev_std|min6|low0.15|q0.56|flip=keep|not_pair",
        ],
        "leakage_guards": [
            "Each greedy stage selects from predicates based on prior issue feature-history thresholds.",
            "Current issue labels and hit prefixes are used only to score completed candidate rules.",
            "The output is an offline greedy research chain; production integration would need a separate safety pass.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used as an input.",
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
