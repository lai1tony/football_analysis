from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as dynamic_diag
import handicap_dynamic_gap_feature_greedy_probe as dynamic_probe
import handicap_guard_risk_dynamic_fill_probe as dynamic


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_pair_followup_probe_latest.json")
DIAGNOSTIC_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_chain_diagnostic_latest.json")
TARGET_SHARE = 0.70
MAX_FEATURE_KEYS = 16
TOP_ATOM_COUNT = 60


@dataclass(frozen=True)
class PairSpec:
    name: str
    left_atom: dynamic_probe.Atom
    right_atom: dynamic_probe.Atom
    operation: str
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


def add_top(items: list[dict[str, Any]], item: dict[str, Any], limit: int = 25) -> None:
    items.append(item)
    if len(items) > limit * 2:
        items.sort(key=rank_key, reverse=True)
        del items[limit:]


def feature_keys_from_diagnostic(states: list[Any]) -> list[str]:
    available = {key for state in states for key in state.features}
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


def local_gain_labels(states: list[Any]) -> list[int]:
    stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    labels: list[int] = []
    for state in states:
        current_count = dynamic.select_count(state.issue_size, stats, state.quota, TARGET_SHARE)
        current_hits = state.flip_prefix_hits[current_count] if state.flip else state.normal_prefix_hits[current_count]
        best_hits = current_hits
        for quota in (0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
            for flip in (False, True):
                count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
                hits = state.flip_prefix_hits[count] if flip else state.normal_prefix_hits[count]
                if hits > best_hits:
                    best_hits = hits
        labels.append(best_hits - current_hits)
        stats["sample_count"] += state.issue_size
        stats["action_count"] += current_count
        stats["hit_count"] += current_hits
    return labels


def select_atoms(
    states: list[Any],
    atoms: list[dynamic_probe.Atom],
    atom_matches: list[list[bool]],
) -> list[int]:
    gains = local_gain_labels(states)
    ranked: list[tuple[tuple[int, float, int], int]] = []
    for atom_index, matches in enumerate(atom_matches):
        matched_count = sum(1 for matched in matches if matched)
        if matched_count < 2:
            continue
        positive_gain = sum(gain for gain, matched in zip(gains, matches) if matched and gain > 0)
        if positive_gain <= 0:
            continue
        gain_rate = positive_gain / matched_count
        ranked.append(((positive_gain, gain_rate, -matched_count), atom_index))
    ranked.sort(reverse=True)
    return [atom_index for _key, atom_index in ranked[:TOP_ATOM_COUNT]]


def combine_matches(left: list[bool], right: list[bool], operation: str) -> list[bool]:
    if operation == "or":
        return [left_item or right_item for left_item, right_item in zip(left, right)]
    return [left_item and right_item for left_item, right_item in zip(left, right)]


def replay() -> dict[str, Any]:
    states, skipped, sample_count = dynamic_diag.build_states()
    feature_keys = feature_keys_from_diagnostic(states)
    all_atoms = dynamic_probe.atoms(feature_keys)
    atom_match_rows = [dynamic_probe.atom_matches(states, atom) for atom in all_atoms]
    selected_atom_indices = select_atoms(states, all_atoms, atom_match_rows)

    baseline_stats, baseline_quota_counts, baseline_match_counts = dynamic_probe.evaluate_states(states)
    baseline = {
        "name": "dynamic1_baseline",
        "metrics": dynamic_probe.summarize(baseline_stats),
        "quota_counts": dict(baseline_quota_counts),
        "match_counts": dict(baseline_match_counts),
    }
    top_ge70: list[dict[str, Any]] = []
    top_overall: list[dict[str, Any]] = []
    best_ge70: dict[str, Any] = {}
    best_counts: tuple[Counter[str], Counter[str], Counter[str]] = (Counter(), Counter(), Counter())

    for left_pos, left_index in enumerate(selected_atom_indices):
        for right_index in selected_atom_indices[left_pos + 1 :]:
            for operation in ("and", "or"):
                matches = combine_matches(atom_match_rows[left_index], atom_match_rows[right_index], operation)
                if not any(matches):
                    continue
                for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                    for flip in ("keep", "normal", "flip", "toggle"):
                        for apply_mode in ("base_only", "not_pair", "not_pair_refine", "not_followup", "any"):
                            stats, quota_counts, flip_counts, match_counts = dynamic_probe.evaluate_matches(
                                states, matches, quota, flip, apply_mode
                            )
                            left_atom = all_atoms[left_index]
                            right_atom = all_atoms[right_index]
                            spec = PairSpec(
                                (
                                    f"dynamic_gap_pair|{left_atom.name}&{right_atom.name}"
                                    f"|{operation}|q{quota:.2f}|flip={flip}|{apply_mode}"
                                ),
                                left_atom,
                                right_atom,
                                operation,
                                quota,
                                flip,
                                apply_mode,
                            )
                            item = {"name": spec.name, "spec": asdict(spec), "metrics": dynamic_probe.summarize(stats)}
                            add_top(top_overall, item)
                            if stats["action_count"] / max(stats["sample_count"], 1) >= TARGET_SHARE:
                                add_top(top_ge70, item)
                                if not best_ge70 or rank_key(item) > rank_key(best_ge70):
                                    best_ge70 = item
                                    best_counts = (quota_counts, flip_counts, match_counts)

    top_ge70.sort(key=rank_key, reverse=True)
    top_overall.sort(key=rank_key, reverse=True)
    quota_counts, flip_counts, match_counts = best_counts
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "feature_count": len(feature_keys),
        "atom_count": len(all_atoms),
        "selected_atom_count": len(selected_atom_indices),
        "skipped_issues": skipped,
        "baseline": baseline,
        "best_with_action_share_ge_70": best_ge70,
        "top_with_action_share_ge_70": top_ge70[:25],
        "top_overall": top_overall[:25],
        "best_quota_counts": dict(quota_counts),
        "best_flip_counts": dict(flip_counts),
        "best_match_counts": dict(match_counts),
        "feature_keys": feature_keys,
        "leakage_guards": [
            "Pair predicates use only prior issue feature-history thresholds at replay time.",
            "Atom preselection is an offline research search over deployable prior-history predicates.",
            "Current issue labels and hit prefixes are used only to score completed candidate rules.",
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
                "baseline": report["baseline"],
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
