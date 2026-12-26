from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_greedy_followup_chain_probe as chain_probe
import handicap_issue_meta_selector_probe as meta
import handicap_issue_override_combo_probe as combo
import handicap_issue_override_fifth_fast_probe as fifth
import handicap_issue_override_fourth_fast_probe as fourth
import handicap_issue_override_rule_probe as override_base
import handicap_issue_pair_followup_fast_probe as pair_followup
import handicap_issue_pair_override_fast_probe as pair_probe
import handicap_issue_quality_quota_probe as issue_quality
import handicap_lowdim_risk_model_probe as lowdim
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_greedy_chain_row_flip_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")

CHAIN_STAGE_SPECS = (
    fifth.fourth.FourthSpec("stage1", "row_max_ev_q10", 10, 0.40, 0.60, "inside", 0.95, "keep", "base_only"),
    fifth.fourth.FourthSpec("stage2", "row_max_ev_std", 6, 0.15, 0.85, "low", 0.0, "flip", "not_followup"),
    fifth.fourth.FourthSpec("stage3", "top70_source_share=guard_base", 6, 0.30, 0.70, "inside", 0.86, "keep", "not_pair"),
    fifth.fourth.FourthSpec("stage4", "line_move_min", 10, 0.40, 0.60, "inside", 0.76, "keep", "not_followup"),
    fifth.fourth.FourthSpec("stage5", "hist_flip_top50_rate_3_mean_delta_all", 10, 0.15, 0.85, "low", 0.45, "keep", "not_followup"),
    fifth.fourth.FourthSpec("stage6", "row_max_ev_std", 6, 0.15, 0.85, "low", 0.86, "keep", "not_followup"),
    fifth.fourth.FourthSpec("stage7", "abs_ev_diff_min", 6, 0.15, 0.85, "low", 0.30, "keep", "base_only"),
    fifth.fourth.FourthSpec("stage8", "abs_line_min", 10, 0.35, 0.65, "inside", 0.56, "keep", "base_only"),
)


@dataclass(frozen=True)
class RowFlipSpec:
    name: str
    model_kind: str
    train_window: int
    flip_gap: float


def specs() -> list[RowFlipSpec]:
    items: list[RowFlipSpec] = []
    for model_kind in ("logit", "extra_d4", "extra_d6", "hist"):
        for train_window in (0, 720, 1200):
            for flip_gap in (0.00, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16):
                label = train_window if train_window else "all"
                items.append(RowFlipSpec(f"greedy_chain_row_flip|{model_kind}|w{label}|gap{flip_gap:.2f}", model_kind, train_window, flip_gap))
    return items


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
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


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def apply_to_state(state: fifth.fourth.IssueState, spec: fifth.fourth.FourthSpec, label: str) -> fifth.fourth.IssueState:
    quota, flip, matched = chain_probe.apply_spec(state, spec)
    return fifth.fourth.IssueState(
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


def apply_issue_chain(state: fifth.fourth.IssueState) -> fifth.fourth.IssueState:
    fixed_fourth_quota, fixed_fourth_flip, fourth_matched = fifth.fourth.apply_fourth(state, fifth.FIXED_FOURTH_SPEC)
    state = fifth.fourth.IssueState(
        state.issue,
        state.issue_size,
        state.features,
        state.history_counts,
        state.thresholds,
        fixed_fourth_quota,
        fixed_fourth_flip,
        "fourth" if fourth_matched else state.match_label,
        state.normal_prefix_hits,
        state.flip_prefix_hits,
    )
    pair_matched = pair_probe.atom_matches(state, pair_followup.FIXED_PAIR_LEFT) and pair_probe.atom_matches(state, pair_followup.FIXED_PAIR_RIGHT)
    pair_quota, pair_flip, pair_override = pair_probe.apply_override(state, pair_matched, 0.30, "keep", "base_only")
    state = fifth.fourth.IssueState(
        state.issue,
        state.issue_size,
        state.features,
        state.history_counts,
        state.thresholds,
        pair_quota,
        pair_flip,
        "pair" if pair_override else state.match_label,
        state.normal_prefix_hits,
        state.flip_prefix_hits,
    )
    state = apply_to_state(state, chain_probe.FIXED_FOLLOWUP_SPEC, "followup")
    for index, spec in enumerate(CHAIN_STAGE_SPECS, start=1):
        state = apply_to_state(state, spec, f"stage{index}")
    return state


def build_pre_fourth_state(
    issue: str,
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, int, Mapping[str, Any], str, str]],
    current_features: dict[str, float],
    feature_histories: Mapping[str, list[float]],
    base_quota: float,
    base_flip: bool,
    first_matched: bool,
    second_matched: bool,
    third_matched: bool,
) -> fifth.fourth.IssueState:
    if first_matched:
        match_label = "first"
    elif second_matched:
        match_label = "second"
    elif third_matched:
        match_label = "third"
    else:
        match_label = "base"
    normal_prefix, flip_prefix = fourth.prefix_hits(scored)
    thresholds = {
        (key, q_value): fourth.quantile(feature_histories.get(key, []), q_value)
        for key in fourth.FOURTH_FEATURE_KEYS
        for q_value in fourth.QUANTILES
    }
    history_counts = {key: len(feature_histories.get(key, [])) for key in fourth.FOURTH_FEATURE_KEYS}
    return fifth.fourth.IssueState(
        issue=str(issue),
        issue_size=len(issue_rows),
        features={key: float(value) for key, value in current_features.items() if math.isfinite(float(value))},
        history_counts=history_counts,
        thresholds=thresholds,
        quota=base_quota,
        flip=base_flip,
        match_label=match_label,
        normal_prefix_hits=normal_prefix,
        flip_prefix_hits=flip_prefix,
    )


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    flip_counts = {spec.name: Counter() for spec in all_specs}
    issue_label_counts = Counter()

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    train_examples: list[dict[str, Any]] = []
    issue_examples: list[dict[str, Any]] = []
    feature_histories: dict[str, list[float]] = defaultdict(list)
    skipped: list[dict[str, Any]] = []
    history_keys = set(override_base.FEATURE_KEYS) | set(flip_probe.history_feature_keys()) | set(fourth.FOURTH_FEATURE_KEYS)

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(train_rows, issue_rows, residual_history, repair_history)
        strategy_names = sorted(predictions)
        current_meta_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(issue_feature_history, label_history, metric_history, current_meta_features, strategy_names, guard.META_SPEC)
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)
        row_examples = lowdim.build_examples(issue_rows, pool_candidates, side_history, selected_guard_history)
        current_features = issue_quality.issue_quality_features(issue_rows, scored, current_meta_features, strategy_name)
        current_features.update(flip_probe.rolling_features(issue_examples))

        base_quota = override_base.baseline_quota(current_features, feature_histories)
        base_flip = override_base.baseline_flip(current_features, feature_histories)
        first_quota, first_flip, first_matched = combo.first_override(base_quota, base_flip, current_features, feature_histories)
        second_quota, second_flip, second_matched = fourth.apply_fixed_second(first_quota, first_flip, first_matched, current_features, feature_histories)
        third_quota, third_flip, third_matched = fourth.apply_fixed_third(
            second_quota,
            second_flip,
            first_matched or second_matched,
            current_features,
            feature_histories,
        )
        state = build_pre_fourth_state(
            str(issue),
            issue_rows,
            scored,
            current_features,
            feature_histories,
            third_quota,
            third_flip,
            first_matched,
            second_matched,
            third_matched,
        )
        state = apply_issue_chain(state)
        issue_label_counts[state.match_label] += 1

        model_cache: dict[tuple[str, int], dict[tuple[int, str], float] | None] = {}
        for spec in all_specs:
            model_key = (spec.model_kind, spec.train_window)
            if model_key not in model_cache:
                scoped_examples = train_examples[-spec.train_window :] if spec.train_window else train_examples
                fitted = lowdim.fit_model(spec.model_kind, scoped_examples)
                if fitted is None:
                    model_cache[model_key] = None
                else:
                    probabilities = lowdim.predict_probabilities(fitted, row_examples)
                    model_cache[model_key] = {
                        (id(example["row"]), str(example["side"])): probability
                        for example, probability in zip(row_examples, probabilities)
                    }
            probability_by_key = model_cache[model_key]
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, state.quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            for _score, _actions, _neg, row, side, _source in scored[:count]:
                chain_side = other_side(side) if state.flip else side
                final_side = chain_side
                if probability_by_key is not None:
                    other = other_side(chain_side)
                    normal_prob = probability_by_key.get((id(row), chain_side), 0.5)
                    flip_prob = probability_by_key.get((id(row), other), 0.5)
                    if flip_prob - normal_prob >= spec.flip_gap:
                        final_side = other
                flip_counts[spec.name]["row_flip" if final_side != chain_side else "chain"] += 1
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, final_side)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": current_features, "labels": labels})
        for key in history_keys:
            feature_histories[key].append(float(current_features.get(key, 0.0)))
        train_examples.extend(row_examples)

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_meta_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [{"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])} for spec in all_specs]
    top_overall = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    ge70 = [item for item in top_overall if float(item["metrics"]["action_share_pct"]) >= 70.0]
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "train_example_count": len(train_examples),
        "issue_label_counts": dict(issue_label_counts),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": top_overall[:25],
        "best_flip_counts": dict(flip_counts.get(best_name, {})),
        "leakage_guards": [
            "Issue-level chain predicates use only prior issue feature-history thresholds.",
            "Row flip models train only on prior issue candidate examples.",
            "Current issue row labels are appended only after all specs score the current issue.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used.",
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
                "best_flip_counts": report["best_flip_counts"],
                "issue_label_counts": report["issue_label_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
