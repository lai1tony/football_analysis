from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_issue_override_fifth_fast_probe as fifth
import handicap_pair_refined_greedy_chain_probe as pair_refined


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_feature_greedy_probe_latest.json")
DIAGNOSTIC_PATH = Path(__file__).resolve().with_name("handicap_greedy_chain_gap_diagnostic_latest.json")
TARGET_SHARE = 0.70
MAX_EXTRA_STAGES = 4
MAX_FEATURE_KEYS = 200


@dataclass(frozen=True)
class Atom:
    name: str
    feature_key: str
    min_issues: int
    low_quantile: float
    high_quantile: float
    condition: str


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    atom: Atom
    quota_override: float
    flip_override: str
    apply_mode: str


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


def quantile(values: list[float], q_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.floor((len(ordered) - 1) * q_value)))
    return ordered[index]


def feature_keys_from_diagnostic(states: list[fifth.fourth.IssueState]) -> list[str]:
    available = {key for state in states for key in state.features}
    if not DIAGNOSTIC_PATH.exists():
        return sorted(available)[:MAX_FEATURE_KEYS]
    report = json.loads(DIAGNOSTIC_PATH.read_text(encoding="utf-8"))
    seen: list[str] = []
    for label_key in ("delta_quota_hits", "delta_flip_hits", "delta_quota_count", "oracle_quota"):
        for item in report.get("target_correlations", {}).get(label_key, []):
            feature_key = str(item.get("feature", ""))
            if feature_key in available and feature_key not in seen and feature_key not in {"issue_number", "issue_mod100"}:
                seen.append(feature_key)
            if len(seen) >= MAX_FEATURE_KEYS:
                return seen
    return seen


def atoms(feature_keys: list[str]) -> list[Atom]:
    items: list[Atom] = []
    thresholds = (
        (0.10, 0.90),
        (0.15, 0.85),
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.35, 0.65),
        (0.40, 0.60),
    )
    for feature_key in feature_keys:
        safe_key = feature_key.replace("|", "_")
        for min_issues in (6, 10, 16):
            for low_q, high_q in thresholds:
                for condition in ("low", "high", "outside", "inside"):
                    items.append(
                        Atom(
                            f"{safe_key}|min{min_issues}|t{low_q:.2f}-{high_q:.2f}|{condition}",
                            feature_key,
                            min_issues,
                            low_q,
                            high_q,
                            condition,
                        )
                    )
    return items


def atom_matches(states: list[fifth.fourth.IssueState], atom: Atom) -> list[bool]:
    history: list[float] = []
    matches: list[bool] = []
    for state in states:
        value = float(state.features.get(atom.feature_key, 0.0))
        if len(history) < atom.min_issues:
            matches.append(False)
        else:
            low = quantile(history, atom.low_quantile)
            high = quantile(history, atom.high_quantile)
            if atom.condition == "low":
                matches.append(value <= low)
            elif atom.condition == "high":
                matches.append(value >= high)
            elif atom.condition == "outside":
                matches.append(value <= low or value >= high)
            else:
                matches.append(low < value < high)
        history.append(value)
    return matches


def mode_allows(match_label: str, apply_mode: str) -> bool:
    if apply_mode == "base_only":
        return match_label == "base"
    if apply_mode == "not_pair":
        return match_label != "pair"
    if apply_mode == "not_pair_refine":
        return match_label != "pair_refine"
    if apply_mode == "not_followup":
        return match_label != "followup"
    return True


def apply_override(
    state: fifth.fourth.IssueState,
    matched: bool,
    quota_override: float,
    flip_override: str,
    apply_mode: str,
) -> tuple[float, bool, bool]:
    if not matched or not mode_allows(state.match_label, apply_mode):
        return state.quota, state.flip, False
    quota = quota_override if quota_override > 0.0 else state.quota
    flip = state.flip
    if flip_override == "normal":
        flip = False
    elif flip_override == "flip":
        flip = True
    elif flip_override == "toggle":
        flip = not flip
    return quota, flip, True


def evaluate_matches(
    states: list[fifth.fourth.IssueState],
    matches: list[bool],
    quota_override: float,
    flip_override: str,
    apply_mode: str,
) -> tuple[dict[str, int], Counter[str], Counter[str], Counter[str]]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    quota_counts: Counter[str] = Counter()
    flip_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()

    for index, state in enumerate(states):
        quota, flip, matched = apply_override(state, matches[index], quota_override, flip_override, apply_mode)
        count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if flip else state.normal_prefix_hits[count]
        quota_counts[f"{quota:.2f}"] += 1
        flip_counts["flip" if flip else "normal"] += 1
        match_counts["dynamic" if matched else state.match_label] += 1
    return stats, quota_counts, flip_counts, match_counts


def apply_to_states(
    states: list[fifth.fourth.IssueState],
    matches: list[bool],
    spec: CandidateSpec,
    label: str,
) -> list[fifth.fourth.IssueState]:
    output: list[fifth.fourth.IssueState] = []
    for index, state in enumerate(states):
        quota, flip, matched = apply_override(state, matches[index], spec.quota_override, spec.flip_override, spec.apply_mode)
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


def replay() -> dict[str, Any]:
    states, skipped, sample_count = pair_refined.build_initial_states()
    feature_keys = feature_keys_from_diagnostic(states)
    all_atoms = atoms(feature_keys)
    chain: list[dict[str, Any]] = []
    current_stats, current_quota_counts, current_match_counts = evaluate_states(states)
    current_best = {
        "name": "pair_refined_dynamic_initial",
        "metrics": summarize(current_stats),
        "quota_counts": dict(current_quota_counts),
        "match_counts": dict(current_match_counts),
    }

    for stage_index in range(1, MAX_EXTRA_STAGES + 1):
        best_item: dict[str, Any] = {}
        best_spec: CandidateSpec | None = None
        best_matches: list[bool] = []
        best_counts: tuple[Counter[str], Counter[str], Counter[str]] = (Counter(), Counter(), Counter())
        for atom in all_atoms:
            matches = atom_matches(states, atom)
            if not any(matches):
                continue
            for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                for flip in ("keep", "normal", "flip", "toggle"):
                    for apply_mode in ("base_only", "not_pair", "not_pair_refine", "not_followup", "any"):
                        stats, quota_counts, flip_counts, match_counts = evaluate_matches(states, matches, quota, flip, apply_mode)
                        if stats["action_count"] / max(stats["sample_count"], 1) < TARGET_SHARE:
                            continue
                        spec = CandidateSpec(
                            f"dynamic_gap|{atom.name}|q{quota:.2f}|flip={flip}|{apply_mode}",
                            atom,
                            quota,
                            flip,
                            apply_mode,
                        )
                        item = {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats)}
                        if not best_item or rank_key(item) > rank_key(best_item):
                            best_item = item
                            best_spec = spec
                            best_matches = matches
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
        states = apply_to_states(states, best_matches, best_spec, f"dynamic{stage_index}")

    final_stats, final_quota_counts, final_match_counts = evaluate_states(states)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "feature_count": len(feature_keys),
        "atom_count": len(all_atoms),
        "max_extra_stages": MAX_EXTRA_STAGES,
        "skipped_issues": skipped,
        "initial": current_best if not chain else chain[0],
        "chain": chain,
        "final_metrics": summarize(final_stats),
        "final_quota_counts": dict(final_quota_counts),
        "final_match_counts": dict(final_match_counts),
        "feature_keys": feature_keys,
        "leakage_guards": [
            "Dynamic feature keys are selected from a diagnostic, but each predicate uses only prior issue feature-history thresholds at replay time.",
            "Current issue labels and hit prefixes are used only to score completed candidate rules.",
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
                "chain": report["chain"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
