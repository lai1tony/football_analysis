from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_issue_override_fifth_fast_probe as fifth


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_pair_override_fast_probe_latest.json")
TARGET_SHARE = 0.70
TOP_ATOM_COUNT = 80

PAIR_FEATURE_KEYS = (
    "abs_ev_diff_min",
    "row_abs_ev_diff_min",
    "row_abs_ev_diff_q10",
    "row_max_ev_min",
    "row_max_ev_q10",
    "row_max_ev_std",
    "abs_cover_diff_min",
    "row_abs_cover_diff_min",
    "row_abs_cover_diff_q10",
    "row_max_cover_min",
    "risk_score_top50_std",
    "all_source_share=opposite",
    "rating_diff_min",
    "recent_ppg_diff_min",
    "row_quality_q25",
)


@dataclass(frozen=True)
class Atom:
    name: str
    feature_key: str
    min_issues: int
    low_quantile: float
    high_quantile: float
    condition: str


@dataclass(frozen=True)
class PairSpec:
    name: str
    first_atom: Atom
    second_atom: Atom
    quota_override: float
    flip_override: str
    apply_mode: str


def atoms() -> list[Atom]:
    items: list[Atom] = []
    thresholds = (
        (0.15, 0.85),
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.35, 0.65),
        (0.40, 0.60),
    )
    for feature_key in PAIR_FEATURE_KEYS:
        safe_key = feature_key.replace("|", "_")
        for min_issues in (6, 8, 12, 16):
            for low_q, high_q in thresholds:
                for condition in ("low", "high", "outside", "inside"):
                    name = f"{safe_key}|min{min_issues}|t{low_q:.2f}-{high_q:.2f}|{condition}"
                    items.append(Atom(name, feature_key, min_issues, low_q, high_q, condition))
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


def mode_allows(match_label: str, apply_mode: str) -> bool:
    if apply_mode == "base_only":
        return match_label == "base"
    if apply_mode == "base_or_third":
        return match_label in {"base", "third"}
    if apply_mode == "not_fourth":
        return match_label != "fourth"
    return True


def atom_matches(state: fifth.fourth.IssueState, atom: Atom) -> bool:
    if state.history_counts.get(atom.feature_key, 0) < atom.min_issues:
        return False
    value = float(state.features.get(atom.feature_key, 0.0))
    low = state.thresholds.get((atom.feature_key, atom.low_quantile), 0.0)
    high = state.thresholds.get((atom.feature_key, atom.high_quantile), 0.0)
    if atom.condition == "low":
        return value <= low
    if atom.condition == "high":
        return value >= high
    if atom.condition == "outside":
        return value <= low or value >= high
    return low < value < high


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
        quota, flip, override_matched = apply_override(state, matches[index], quota_override, flip_override, apply_mode)
        count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += count
        stats["hit_count"] += state.flip_prefix_hits[count] if flip else state.normal_prefix_hits[count]
        quota_counts[f"{quota:.2f}"] += 1
        flip_counts["flip" if flip else "normal"] += 1
        match_counts["pair" if override_matched else state.match_label] += 1

    return stats, quota_counts, flip_counts, match_counts


def best_single_atoms(
    states: list[fifth.fourth.IssueState],
    all_atoms: list[Atom],
    atom_match_rows: list[list[bool]],
) -> list[int]:
    ranked: list[tuple[tuple[float, float, int], int]] = []
    for atom_index, matches in enumerate(atom_match_rows):
        best_item: dict[str, Any] = {}
        for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95):
            for flip in ("keep", "normal", "flip", "toggle"):
                for apply_mode in ("base_only", "base_or_third", "not_fourth", "any"):
                    stats, _quota_counts, _flip_counts, _match_counts = evaluate_matches(states, matches, quota, flip, apply_mode)
                    item = {"name": all_atoms[atom_index].name, "metrics": summarize(stats)}
                    if not best_item or rank_key(item) > rank_key(best_item):
                        best_item = item
        ranked.append((rank_key(best_item), atom_index))
    ranked.sort(reverse=True)
    return [atom_index for _key, atom_index in ranked[:TOP_ATOM_COUNT]]


def replay() -> dict[str, Any]:
    states, skipped, sample_count = fifth.build_states()
    all_atoms = atoms()
    atom_match_rows = [[atom_matches(state, atom) for state in states] for atom in all_atoms]
    selected_atom_indices = best_single_atoms(states, all_atoms, atom_match_rows)

    top_overall: list[dict[str, Any]] = []
    top_ge70: list[dict[str, Any]] = []
    best_ge70: dict[str, Any] = {}
    best_counts: tuple[Counter[str], Counter[str], Counter[str]] = (Counter(), Counter(), Counter())

    for left_pos, left_index in enumerate(selected_atom_indices):
        for right_index in selected_atom_indices[left_pos + 1 :]:
            pair_matches = [
                atom_match_rows[left_index][state_index] and atom_match_rows[right_index][state_index]
                for state_index in range(len(states))
            ]
            if not any(pair_matches):
                continue
            for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95):
                for flip in ("keep", "normal", "flip", "toggle"):
                    for apply_mode in ("base_only", "base_or_third", "not_fourth", "any"):
                        stats, quota_counts, flip_counts, match_counts = evaluate_matches(states, pair_matches, quota, flip, apply_mode)
                        left_atom = all_atoms[left_index]
                        right_atom = all_atoms[right_index]
                        spec = PairSpec(
                            f"issue_pair_override|{left_atom.name}&{right_atom.name}|q{quota:.2f}|flip={flip}|{apply_mode}",
                            left_atom,
                            right_atom,
                            quota,
                            flip,
                            apply_mode,
                        )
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
        "atom_count": len(all_atoms),
        "selected_atom_count": len(selected_atom_indices),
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
            "fifth: abs_ev_diff_min|min6|inside0.15-0.85|q=keep|flip=normal|base_only",
        ],
        "leakage_guards": [
            "Pair atom thresholds use only prior issue feature histories stored in each issue state.",
            "Atom preselection is an offline research search over deployable prior-history predicates.",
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
