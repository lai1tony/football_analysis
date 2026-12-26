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
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_ensemble_audit as ensemble
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_ensemble_risk_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ComboSpec:
    name: str
    quota_share: float
    min_agree: int
    agree_bonus: float
    fill_mode: str


def specs() -> list[ComboSpec]:
    items: list[ComboSpec] = []
    for quota_share in (0.70, 0.71):
        for min_agree in (3, 4, 5):
            for agree_bonus in (0.05, 0.10, 0.20, 0.35):
                for fill_mode in ("risk", "agree_score"):
                    name = f"ensemble_risk_fill|q{quota_share:.2f}|a{min_agree}|b{agree_bonus:.2f}|{fill_mode}"
                    items.append(ComboSpec(name, quota_share, min_agree, agree_bonus, fill_mode))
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


def ensemble_votes(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    ensemble_residual_history: dict[str, dict[str, int]],
) -> tuple[dict[int, Counter[str]], list[tuple[Mapping[str, Any], str, float, str]]]:
    residual_selected, residual_pending_update = ensemble.select_residual_best_candidates(
        train_rows,
        issue_rows,
        ensemble_residual_history,
    )
    selected_by_strategy = {
        "market_ev_best": ensemble.select_static_provider(issue_rows, "ev_best"),
        "cover_best": ensemble.select_static_provider(issue_rows, "cover_best"),
        "numeric_quota": ensemble.select_numeric_quota(train_rows, issue_rows),
        "residual_best": residual_selected,
        "sklearn_side_logit": ensemble.select_sklearn_side_logit(train_rows, issue_rows),
    }
    votes: dict[int, Counter[str]] = {}
    for row in issue_rows:
        counter: Counter[str] = Counter()
        for selected in selected_by_strategy.values():
            side = selected.get(id(row), "")
            if side in SIDES:
                counter[side] += 1
        votes[id(row)] = counter
    return votes, residual_pending_update


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    source_stats = {spec.name: Counter() for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    ensemble_residual_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        votes, ensemble_residual_pending_update = ensemble_votes(train_rows, issue_rows, ensemble_residual_history)
        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_features,
            strategy_names,
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        risk_scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)

        risk_by_row: dict[int, tuple[float, Mapping[str, Any], str]] = {}
        for score, _actions, _neg, row, side, source in risk_scored:
            risk_by_row[id(row)] = (float(score), row, side)

        for spec in all_specs:
            scored: list[tuple[float, int, int, Mapping[str, Any], str, str]] = []
            for row_index, row in enumerate(issue_rows):
                counter = votes[id(row)]
                vote_side = ""
                vote_count = 0
                if counter:
                    vote_side, vote_count = counter.most_common(1)[0]
                risk_score, _risk_row, risk_side = risk_by_row[id(row)]
                if vote_side in SIDES and vote_count >= spec.min_agree:
                    side = vote_side
                    base_score = risk_score if spec.fill_mode == "risk" else vote_count / 5.0
                    scored.append((base_score + spec.agree_bonus * vote_count, vote_count, -row_index, row, side, "agree"))
                else:
                    scored.append((risk_score, 0, -row_index, row, risk_side, "risk_fill"))
            scored.sort(reverse=True)
            selected = scored[: math.ceil(len(issue_rows) * spec.quota_share)]
            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            for _score, _votes, _neg_index, row, side, source in selected:
                hit = guard.hit_for(row, side)
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                source_stats[spec.name][source] += 1
                source_stats[spec.name][f"{source}_hits"] += hit
                side_stats[spec.name][side] += 1
                side_stats[spec.name][f"{side}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        residual.update_history(ensemble_residual_history, ensemble_residual_pending_update)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_source_stats": dict(source_stats.get(best_name, {})),
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "leakage_guards": [
            "All model-backed ensemble members train only on issues before the scored issue.",
            "Risk-fill scores and histories use the existing strict walk-forward pipeline.",
            "Current issue labels are used only for metrics and post-issue history updates.",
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
                "best_source_stats": report["best_source_stats"],
                "best_side_stats": report["best_side_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
