from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_issue_override_fifth_fast_probe as fifth
import handicap_issue_pair_override_fast_probe as pair_probe


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_pair_followup_fast_probe_latest.json")
TARGET_SHARE = 0.70

FIXED_PAIR_LEFT = pair_probe.Atom("fixed_left", "row_quality_q25", 16, 0.40, 0.60, "low")
FIXED_PAIR_RIGHT = pair_probe.Atom("fixed_right", "recent_ppg_diff_min", 16, 0.15, 0.85, "outside")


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
                            for apply_mode in ("base_only", "base_or_third", "not_pair", "any"):
                                name = (
                                    f"issue_pair_followup|{safe_key}|min{min_issues}"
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


def add_top(items: list[dict[str, Any]], item: dict[str, Any], limit: int = 25) -> None:
    items.append(item)
    if len(items) > limit * 2:
        items.sort(key=rank_key, reverse=True)
        del items[limit:]


def build_pair_states() -> tuple[list[fifth.fourth.IssueState], list[dict[str, Any]], int]:
    states, skipped, sample_count = fifth.build_states()
    output: list[fifth.fourth.IssueState] = []
    for state in states:
        pair_matched = pair_probe.atom_matches(state, FIXED_PAIR_LEFT) and pair_probe.atom_matches(state, FIXED_PAIR_RIGHT)
        quota, flip, override_matched = pair_probe.apply_override(state, pair_matched, 0.30, "keep", "base_only")
        output.append(
            fifth.fourth.IssueState(
                issue=state.issue,
                issue_size=state.issue_size,
                features=state.features,
                history_counts=state.history_counts,
                thresholds=state.thresholds,
                quota=quota,
                flip=flip,
                match_label="pair" if override_matched else state.match_label,
                normal_prefix_hits=state.normal_prefix_hits,
                flip_prefix_hits=state.flip_prefix_hits,
            )
        )
    return output, skipped, sample_count


def mode_allows(match_label: str, spec: fifth.fourth.FourthSpec) -> bool:
    if spec.apply_mode == "base_only":
        return match_label == "base"
    if spec.apply_mode == "base_or_third":
        return match_label in {"base", "third"}
    if spec.apply_mode == "not_pair":
        return match_label != "pair"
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


def evaluate_spec(states: list[fifth.fourth.IssueState], spec: fifth.fourth.FourthSpec) -> tuple[dict[str, int], Counter[str], Counter[str], Counter[str]]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    quota_counts: Counter[str] = Counter()
    flip_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()

    for state in states:
        quota, flip, followup_matched = apply_spec(state, spec)
        count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if flip else state.normal_prefix_hits[count]
        quota_counts[f"{quota:.2f}"] += 1
        flip_counts["flip" if flip else "normal"] += 1
        match_counts["followup" if followup_matched else state.match_label] += 1

    return stats, quota_counts, flip_counts, match_counts


def replay() -> dict[str, Any]:
    states, skipped, sample_count = build_pair_states()
    all_specs = specs()
    top_overall: list[dict[str, Any]] = []
    top_ge70: list[dict[str, Any]] = []
    best_ge70: dict[str, Any] = {}
    best_counts: tuple[Counter[str], Counter[str], Counter[str]] = (Counter(), Counter(), Counter())

    for spec in all_specs:
        stats, quota_counts, flip_counts, match_counts = evaluate_spec(states, spec)
        item = {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats)}
        add_top(top_overall, item)
        if float(item["metrics"]["action_share_pct"]) >= 70.0:
            add_top(top_ge70, item)
            if not best_ge70 or rank_key(item) > rank_key(best_ge70):
                best_ge70 = item
                best_counts = (quota_counts, flip_counts, match_counts)

    top_overall.sort(key=rank_key, reverse=True)
    top_ge70.sort(key=rank_key, reverse=True)
    quota_counts, flip_counts, match_counts = best_counts
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": best_ge70,
        "top_with_action_share_ge_70": top_ge70[:25],
        "top_overall": top_overall[:25],
        "best_quota_counts": dict(quota_counts),
        "best_flip_counts": dict(flip_counts),
        "best_match_counts": dict(match_counts),
        "fixed_stack": [
            "first: hist_all_flip_advantage_12_max|min20|low0.20|q0.76|flip=flip",
            "second: hist_all_rate_last_delta_all|min8|low0.20|q0.30|flip=keep|base_only",
            "third: hist_all_rate_3_mean_delta_all|min8|low0.35|q0.86|flip=keep|base_only",
            "fourth: row_max_ev_q10|min16|inside0.40-0.60|q0.86|flip=keep|any",
            "pair: row_quality_q25 low AND recent_ppg_diff_min outside|q0.30|flip=keep|base_only",
        ],
        "leakage_guards": [
            "Follow-up thresholds use only prior issue feature histories stored in each issue state.",
            "Fixed first through pair overrides use only prior issue histories.",
            "Current issue labels and hit prefixes are used only to score completed rules, not as rule inputs.",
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
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_quota_counts": report["best_quota_counts"],
                "best_flip_counts": report["best_flip_counts"],
                "best_match_counts": report["best_match_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
