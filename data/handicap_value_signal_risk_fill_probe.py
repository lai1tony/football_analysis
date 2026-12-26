from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_value_signal_risk_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ValueSpec:
    name: str
    target_share: float
    token_mode: str
    prior: float
    prior_weight: float
    min_actions: int
    side_weight: float
    guard_weight: float
    base_bonus: float
    flip_penalty: float
    fill_penalty: float


def specs() -> list[ValueSpec]:
    items: list[ValueSpec] = []
    for token_mode in ("value", "value_score", "all"):
        for min_actions in (3, 5, 8):
            for side_weight, guard_weight in ((0.8, 0.6), (1.0, 0.4), (1.2, 0.2)):
                for fill_penalty in (0.04, 0.06, 0.08):
                    name = (
                        f"value_risk_fill|{token_mode}|a{min_actions}"
                        f"|sw{side_weight:.1f}|gw{guard_weight:.1f}|fp{fill_penalty:.2f}"
                    )
                    items.append(
                        ValueSpec(
                            name,
                            0.70,
                            token_mode,
                            0.56,
                            12.0,
                            min_actions,
                            side_weight,
                            guard_weight,
                            0.03,
                            0.06,
                            fill_penalty,
                        )
                    )
    return items


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def num(row: Mapping[str, Any], key: str) -> float:
    return base.safe_float(base.row_value(row, key, 0.0))


def bucket(value: float, width: float, offset: float = 0.0) -> str:
    if not math.isfinite(value):
        value = 0.0
    return f"{(math.floor((value + offset) / width) * width - offset):.2f}"


def parse_score(text: Any) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\D+(\d+)", str(text or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def score_margin(row: Mapping[str, Any], side: str) -> float:
    score = parse_score(base.row_value(row, "predicted_score", ""))
    if not score:
        return 0.0
    margin = score[0] - score[1]
    return float(margin if side == "home" else -margin)


def quant_margin(row: Mapping[str, Any], side: str) -> float:
    text = str(base.row_value(row, "quant_score_candidates", "") or "")
    try:
        values = json.loads(text)
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(values, list):
        return 0.0
    total = 0.0
    margin = 0.0
    for item in values:
        if not isinstance(item, Mapping):
            continue
        score = parse_score(item.get("score", ""))
        probability = base.safe_float(item.get("probability", 0.0))
        if score and probability > 0.0:
            margin += (score[0] - score[1]) * probability
            total += probability
    value = margin / total if total > 0.0 else 0.0
    return value if side == "home" else -value


def side_prob_gap(row: Mapping[str, Any], prefix: str, side: str) -> float:
    other = other_side(side)
    return num(row, f"{prefix}_{side}_prob") - num(row, f"{prefix}_{other}_prob")


def value_tokens(row: Mapping[str, Any], side: str, token_mode: str) -> list[str]:
    other = other_side(side)
    line = num(row, "handicap_line")
    side_line = line if side == "home" else -line
    heat_gap = (num(row, "list_heat_win") - num(row, "list_heat_loss")) * (1.0 if side == "home" else -1.0)
    odds_gap = (num(row, "list_odds_win") - num(row, "list_odds_loss")) * (1.0 if side == "home" else -1.0)
    ev_gap = (num(row, "ev_home") - num(row, "ev_away")) * (1.0 if side == "home" else -1.0)
    cal_gap = side_prob_gap(row, "calibrated", side)
    legacy_gap = side_prob_gap(row, "legacy", side)
    final_gap = side_prob_gap(row, "final", side)
    market_gap = side_prob_gap(row, "market", side)
    tokens: list[str] = []
    if token_mode in {"value", "all"}:
        tokens.extend(
            [
                f"cal_gap={bucket(cal_gap, 0.05, 2.0)}|side={side}",
                f"legacy_gap={bucket(legacy_gap, 0.05, 2.0)}|side={side}",
                f"wdl_ev_gap={bucket(ev_gap, 0.05, 5.0)}|side={side}",
                f"list_heat_gap={bucket(heat_gap, 5.0, 100.0)}|side={side}",
                f"list_odds_gap={bucket(odds_gap, 0.25, 10.0)}|side={side}",
                f"model_agree={bucket(num(row, 'model_agreement'), 0.05)}|side={side}",
                f"confidence_score={bucket(num(row, 'confidence_score'), 0.05)}|side={side}",
                f"cal_line={bucket(cal_gap, 0.10, 2.0)}|line={bucket(side_line, 0.25, 5.0)}|side={side}",
                f"legacy_line={bucket(legacy_gap, 0.10, 2.0)}|line={bucket(side_line, 0.25, 5.0)}|side={side}",
                f"market_vs_cal={bucket(market_gap - cal_gap, 0.10, 2.0)}|side={side}",
                f"final_vs_legacy={bucket(final_gap - legacy_gap, 0.10, 2.0)}|side={side}",
            ]
        )
    if token_mode in {"value_score", "all"}:
        pred_margin = score_margin(row, side)
        q_margin = quant_margin(row, side)
        tokens.extend(
            [
                f"score_margin={bucket(pred_margin, 0.50, 8.0)}|side={side}",
                f"q_margin={bucket(q_margin, 0.25, 8.0)}|side={side}",
                f"score_cover={bucket(pred_margin + side_line, 0.25, 8.0)}|side={side}",
                f"q_cover={bucket(q_margin + side_line, 0.25, 8.0)}|side={side}",
                f"score_conf={bucket(num(row, 'predicted_score_confidence'), 0.05)}|side={side}",
                f"score_model={str(base.row_value(row, 'predicted_score_model_name', '') or '')[:18]}|side={side}",
                f"score_status={str(base.row_value(row, 'predicted_score_status', '') or '')[:18]}|side={side}",
                f"score_cal={bucket(pred_margin + side_line, 0.50, 8.0)}|cal={bucket(cal_gap, 0.10, 2.0)}|side={side}",
            ]
        )
    return tokens


def side_tokens(row: Mapping[str, Any], side: str, base_side: str, strategy_name: str, token_mode: str) -> list[str]:
    tokens = risk_fill.side_tokens(row, side, base_side, strategy_name)
    tokens.extend(value_tokens(row, side, token_mode))
    return tokens


def build_candidates(
    issue_rows: list[Mapping[str, Any]],
    guard_selected: Mapping[int, str],
    base_selected: Mapping[int, str],
    strategy_name: str,
    token_mode: str,
) -> list[dict[str, Any]]:
    candidates: dict[tuple[int, str], dict[str, Any]] = {}
    for row_index, row in enumerate(issue_rows):
        row_id = id(row)
        guard_side = guard_selected.get(row_id, "")
        base_side = base_selected.get(row_id, "")
        for side in SIDES:
            source = "fill"
            if side == guard_side:
                source = "guard_base" if side == base_side else "guard_flip"
            elif guard_side in SIDES and side == other_side(guard_side):
                source = "opposite"
            candidates[(row_id, side)] = {
                "row": row,
                "row_index": row_index,
                "side": side,
                "base_side": base_side,
                "strategy": strategy_name,
                "source": source,
                "tokens": side_tokens(row, side, base_side, strategy_name, token_mode),
            }
    return list(candidates.values())


def as_risk_spec(spec: ValueSpec) -> risk_fill.RiskFillSpec:
    return risk_fill.RiskFillSpec(
        spec.name,
        spec.target_share,
        spec.prior,
        spec.prior_weight,
        spec.min_actions,
        0.0,
        "max_lcb",
        spec.side_weight,
        spec.guard_weight,
        spec.base_bonus,
        spec.flip_penalty,
        spec.fill_penalty,
        0.0,
    )


def update_side_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]], token_mode: str) -> None:
    seen: set[tuple[int, str, str]] = set()
    for row in issue_rows:
        for side in SIDES:
            hit = guard.hit_for(row, side)
            for token in side_tokens(row, side, "", "", token_mode):
                identity = (id(row), side, token)
                if identity in seen:
                    continue
                seen.add(identity)
                counts = history.setdefault(token, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


def update_guard_history(
    history: dict[str, dict[str, int]],
    issue_rows: list[Mapping[str, Any]],
    guard_selected: Mapping[int, str],
    base_selected: Mapping[int, str],
    strategy_name: str,
    token_mode: str,
) -> None:
    for row in issue_rows:
        side = guard_selected.get(id(row), "")
        if side not in SIDES:
            continue
        hit = guard.hit_for(row, side)
        for token in side_tokens(row, side, base_selected.get(id(row), ""), strategy_name, token_mode):
            counts = history.setdefault(token, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit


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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    source_stats = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_histories = {mode: {} for mode in ("value", "value_score", "all")}
    guard_histories = {mode: {} for mode in ("value", "value_score", "all")}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            for mode in side_histories:
                update_side_history(side_histories[mode], issue_rows, mode)
            train_rows.extend(issue_rows)
            continue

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

        candidates_by_mode = {
            mode: build_candidates(issue_rows, guard_selected, base_selected, strategy_name, mode)
            for mode in side_histories
        }
        source_by_mode = {
            mode: {(id(item["row"]), str(item["side"])): str(item["source"]) for item in candidates}
            for mode, candidates in candidates_by_mode.items()
        }

        for spec in all_specs:
            risk_spec = as_risk_spec(spec)
            selected = risk_fill.select_with_spec(
                issue_rows,
                candidates_by_mode[spec.token_mode],
                side_histories[spec.token_mode],
                guard_histories[spec.token_mode],
                risk_spec,
            )
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = guard.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit
                    source = source_by_mode[spec.token_mode].get((id(row), side), "unknown")
                    source_stats[spec.name][source] += 1
                    source_stats[spec.name][f"{source}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        for mode in side_histories:
            update_side_history(side_histories[mode], issue_rows, mode)
            update_guard_history(guard_histories[mode], issue_rows, guard_selected, base_selected, strategy_name, mode)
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
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_source_stats": dict(source_stats.get(best_name, {})),
        "leakage_guards": [
            "Meta strategy, guard selection, and histories are trained only on completed prior issues.",
            "Value token histories are updated only after the current issue is scored.",
            "Extra tokens use pre-match probability, odds, heat, confidence, and score prediction fields only.",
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
                "best_side_stats": report["best_side_stats"],
                "best_source_stats": report["best_source_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
