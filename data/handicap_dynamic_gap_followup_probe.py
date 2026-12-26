from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as dynamic_diag
import handicap_dynamic_gap_feature_greedy_probe as dynamic_probe
import handicap_issue_override_fifth_fast_probe as fifth


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_followup_probe_latest.json")
DIAGNOSTIC_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_chain_diagnostic_latest.json")
MAX_FEATURE_KEYS = 200
MAX_EXTRA_STAGES = 4


def rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


def feature_keys_from_diagnostic(states: list[fifth.fourth.IssueState]) -> list[str]:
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


def replay() -> dict[str, Any]:
    states, skipped, sample_count = dynamic_diag.build_states()
    feature_keys = feature_keys_from_diagnostic(states)
    all_atoms = dynamic_probe.atoms(feature_keys)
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
        best_spec: dynamic_probe.CandidateSpec | None = None
        best_matches: list[bool] = []
        best_counts: tuple[Counter[str], Counter[str], Counter[str]] = (Counter(), Counter(), Counter())
        for atom in all_atoms:
            matches = dynamic_probe.atom_matches(states, atom)
            if not any(matches):
                continue
            for quota in (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00):
                for flip in ("keep", "normal", "flip", "toggle"):
                    for apply_mode in ("base_only", "not_pair", "not_pair_refine", "not_followup", "any"):
                        stats, quota_counts, flip_counts, match_counts = dynamic_probe.evaluate_matches(states, matches, quota, flip, apply_mode)
                        if stats["action_count"] / max(stats["sample_count"], 1) < dynamic_probe.TARGET_SHARE:
                            continue
                        spec = dynamic_probe.CandidateSpec(
                            f"dynamic_gap_followup|{atom.name}|q{quota:.2f}|flip={flip}|{apply_mode}",
                            atom,
                            quota,
                            flip,
                            apply_mode,
                        )
                        item = {"name": spec.name, "spec": dynamic_probe.asdict(spec), "metrics": dynamic_probe.summarize(stats)}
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
        states = dynamic_probe.apply_to_states(states, best_matches, best_spec, f"dynamic_followup{stage_index}")

    final_stats, final_quota_counts, final_match_counts = dynamic_probe.evaluate_states(states)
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
        "final_metrics": dynamic_probe.summarize(final_stats),
        "final_quota_counts": dict(final_quota_counts),
        "final_match_counts": dict(final_match_counts),
        "feature_keys": feature_keys,
        "leakage_guards": [
            "Follow-up feature keys come from a diagnostic, but runtime predicates use only prior issue histories.",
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
