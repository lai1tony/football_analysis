from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_greedy_chain_row_flip_probe as row_flip
import handicap_issue_meta_selector_probe as meta
import handicap_issue_override_combo_probe as combo
import handicap_issue_override_fourth_fast_probe as fourth
import handicap_issue_override_rule_probe as override_base
import handicap_issue_quality_quota_probe as issue_quality
import handicap_lowdim_risk_model_probe as lowdim
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_greedy_chain_row_rerank_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
TARGET_SHARE = 0.70
SIDES = ("home", "away")


@dataclass(frozen=True)
class RerankSpec:
    name: str
    model_kind: str
    train_window: int
    score_mode: str
    chain_bonus: float


def specs() -> list[RerankSpec]:
    items: list[RerankSpec] = []
    for model_kind in ("logit", "extra_d4", "extra_d6", "hist"):
        for train_window in (0, 720, 1200):
            for score_mode in ("prob", "prob_risk", "prob_margin", "prob_cover"):
                for chain_bonus in (0.0, 0.02, 0.05, 0.10):
                    label = train_window if train_window else "all"
                    items.append(
                        RerankSpec(
                            f"greedy_chain_row_rerank|{model_kind}|w{label}|{score_mode}|bonus{chain_bonus:.2f}",
                            model_kind,
                            train_window,
                            score_mode,
                            chain_bonus,
                        )
                    )
    return items


def select_with_model(
    issue_examples: list[Mapping[str, Any]],
    probabilities: list[float],
    chain_side_by_row: Mapping[int, str],
    count: int,
    spec: RerankSpec,
) -> list[tuple[Mapping[str, Any], str]]:
    model_spec = lowdim.ModelSpec("row_rerank", spec.model_kind, spec.train_window, 0.70, spec.score_mode)
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for example, probability in zip(issue_examples, probabilities):
        side = str(example["side"])
        row = example["row"]
        bonus = spec.chain_bonus if chain_side_by_row.get(id(row), "") == side else 0.0
        scored.append((lowdim.score_candidate(example, probability, model_spec) + bonus, -int(example["row_index"]), row, side))
    scored.sort(reverse=True)
    selected: list[tuple[Mapping[str, Any], str]] = []
    seen: set[int] = set()
    for _score, _neg_index, row, side in scored:
        row_id = id(row)
        if row_id in seen:
            continue
        seen.add(row_id)
        selected.append((row, side))
        if len(selected) >= count:
            break
    return selected


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    source_counts = {spec.name: Counter() for spec in all_specs}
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
    issue_examples_history: list[dict[str, Any]] = []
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
        current_features.update(flip_probe.rolling_features(issue_examples_history))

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
        state = row_flip.build_pre_fourth_state(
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
        state = row_flip.apply_issue_chain(state)
        issue_label_counts[state.match_label] += 1
        chain_side_by_row = {
            id(row): row_flip.other_side(side) if state.flip else side
            for _score, _actions, _neg, row, side, _source in scored
        }

        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            model_key = (spec.model_kind, spec.train_window)
            if model_key not in model_cache:
                scoped_examples = train_examples[-spec.train_window :] if spec.train_window else train_examples
                fitted = lowdim.fit_model(spec.model_kind, scoped_examples)
                model_cache[model_key] = None if fitted is None else lowdim.predict_probabilities(fitted, row_examples)
            spec_stats = stats[spec.name]
            count = dynamic.select_count(len(issue_rows), spec_stats, state.quota, TARGET_SHARE)
            spec_stats["sample_count"] += len(issue_rows)
            probabilities = model_cache[model_key]
            if probabilities is None:
                selected = [
                    (row, row_flip.other_side(side) if state.flip else side)
                    for _score, _actions, _neg, row, side, _source in scored[:count]
                ]
                source_counts[spec.name]["chain_fallback"] += len(selected)
            else:
                selected = select_with_model(row_examples, probabilities, chain_side_by_row, count, spec)
                source_counts[spec.name]["model"] += len(selected)
            for row, side in selected:
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += guard.hit_for(row, side)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples_history.append({"issue": issue, "features": current_features, "labels": labels})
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

    ranked = [{"name": spec.name, "spec": asdict(spec), "metrics": row_flip.summarize(stats[spec.name])} for spec in all_specs]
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
        "best_source_counts": dict(source_counts.get(best_name, {})),
        "leakage_guards": [
            "Issue-level chain predicates use only prior issue feature-history thresholds.",
            "Row rerank models train only on prior issue candidate examples.",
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
                "best_source_counts": report["best_source_counts"],
                "issue_label_counts": report["issue_label_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
