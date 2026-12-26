from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_global_threshold_probe as global_threshold
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_roi_target_probe as roi_target
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_risk_fill_flip_gate_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")

RISK_SPEC = risk_fill.RiskFillSpec(
    "guard_risk_fill|p0.56|a5|z0.0|max_lcb|sw0.8|gw0.6|bb0.03|flp0.06|fp0.06|mw0.00",
    0.70,
    0.56,
    12.0,
    5,
    0.0,
    "max_lcb",
    0.8,
    0.6,
    0.03,
    0.06,
    0.06,
    0.0,
)

GLOBAL_THRESHOLD_SPEC = global_threshold.ThresholdSpec(
    "global_threshold|w350|target0.75|lb480|mode=line_side|p0.58|pw3|hw0.35|alt0.04|shift+0.00",
    350,
    0.75,
    480,
    180,
    "line_side",
    0.58,
    3.0,
    0,
    0.35,
    0.04,
    "prob",
    0.0,
    0.70,
)

ROI_TARGET_SPEC = roi_target.RoiTargetSpec(
    "roi_target|w350|q0.66|mode=line_side|target=current_hit|p0.58|pw6|a0|hw0.35|alt0.04",
    350,
    0.66,
    "line_side",
    "current_hit",
    0.58,
    6.0,
    0,
    0.35,
    0.04,
    "prob",
)


@dataclass(frozen=True)
class FlipGateSpec:
    name: str
    prior: float
    prior_weight: float
    min_actions: int
    min_rate: float
    min_edge: float
    max_flips_per_issue: int
    source_bonus: float
    stream_bonus: float


def specs() -> list[FlipGateSpec]:
    items: list[FlipGateSpec] = []
    for prior in (0.38, 0.42):
        for min_actions in (4, 8, 12, 20):
            for min_rate in (0.50, 0.55, 0.60, 0.65):
                for min_edge in (0.00, 0.04, 0.08):
                    for max_flips in (1, 2, 3, 4, 0):
                        for source_bonus in (0.00, 0.03):
                            for stream_bonus in (0.00, 0.02):
                                label = max_flips if max_flips else "all"
                                name = (
                                    f"risk_fill_flip_gate|p{prior:.2f}|a{min_actions}|r{min_rate:.2f}"
                                    f"|e{min_edge:.2f}|max{label}|sb{source_bonus:.2f}|tb{stream_bonus:.2f}"
                                )
                                items.append(
                                    FlipGateSpec(
                                        name,
                                        prior,
                                        18.0,
                                        min_actions,
                                        min_rate,
                                        min_edge,
                                        max_flips,
                                        source_bonus,
                                        stream_bonus,
                                    )
                                )
    return items


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> str:
    number = base.safe_float(value)
    return f"{(math.floor((number + offset) / width) * width - offset):.2f}" if width else f"{number:.3f}"


def adjusted_rate(counts: Mapping[str, int], spec: FlipGateSpec) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight), actions


def history_score(
    history: Mapping[str, Mapping[str, int]],
    tokens: list[str],
    spec: FlipGateSpec,
) -> tuple[float, int, str]:
    best = (spec.prior, 0, "")
    for token in tokens:
        rate, actions = adjusted_rate(history.get(token, {}), spec)
        if actions < spec.min_actions:
            continue
        if (rate, actions) > (best[0], best[1]):
            best = (rate, actions, token)
    return best


def global_threshold_select(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
    score_history: list[float],
) -> dict[int, str]:
    scored = global_threshold.issue_best_scores(train_rows, issue_rows, history, GLOBAL_THRESHOLD_SPEC)
    selected = global_threshold.select_with_threshold(issue_rows, scored, score_history, GLOBAL_THRESHOLD_SPEC)
    score_history.extend(score for score, _neg_index, _row, _side in scored)
    return selected


def roi_target_select(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, float]],
) -> dict[int, str]:
    base_for_window = repair.base_candidates(train_rows, issue_rows, {ROI_TARGET_SPEC.window}).get(ROI_TARGET_SPEC.window, [])
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for row_index, row, base_side, side_prob in base_for_window:
        if base_side not in SIDES:
            continue
        for side in (base_side, other_side(base_side)):
            score, actions = roi_target.candidate_score(row, side, side_prob, base_side, history, ROI_TARGET_SPEC)
            scored.append((score, actions, -row_index, row, side))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * ROI_TARGET_SPEC.quota_share)
    for _score, _actions, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def flip_tokens(
    row: Mapping[str, Any],
    risk_side: str,
    risk_source: str,
    opp_streams: list[str],
    same_streams: list[str],
) -> list[str]:
    opp_side = other_side(risk_side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    side_line = line if risk_side == "home" else -line
    opp_line = -side_line
    risk_fav = int((risk_side == "home" and line < 0.0) or (risk_side == "away" and line > 0.0))
    opp_fav = 1 - risk_fav
    cover_gap = base.cover_prob(row, opp_side) - base.cover_prob(row, risk_side)
    ev_gap = base.side_ev(row, opp_side) - base.side_ev(row, risk_side)
    market_gap = base.safe_float(base.row_value(row, f"market_{opp_side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{risk_side}_prob", 0.0)
    )
    opp_count = len(opp_streams)
    same_count = len(same_streams)
    tokens = [
        f"risk_side={risk_side}",
        f"risk_source={risk_source}",
        f"opp_count={opp_count}",
        f"same_count={same_count}",
        f"vote_gap={opp_count - same_count}",
        f"risk_fav={risk_fav}",
        f"opp_fav={opp_fav}",
        f"sideline={floor_bucket(side_line, 0.25, 5.0)}",
        f"oppline={floor_bucket(opp_line, 0.25, 5.0)}",
        f"cover_gap={floor_bucket(cover_gap, 0.05, 2.0)}",
        f"ev_gap={floor_bucket(ev_gap, 0.10, 5.0)}",
        f"market_gap={floor_bucket(market_gap, 0.10, 5.0)}",
        f"league={str(base.row_value(row, 'league', '') or '').strip()[:10]}",
        f"source_opp_count={risk_source}|{opp_count}",
        f"source_vote_gap={risk_source}|{opp_count - same_count}",
    ]
    tokens.extend(f"opp_stream={name}" for name in sorted(opp_streams))
    tokens.extend(f"same_stream={name}" for name in sorted(same_streams))
    if opp_streams:
        tokens.append("opp_set=" + "+".join(sorted(opp_streams)))
        tokens.extend(f"source_opp_stream={risk_source}|{name}" for name in sorted(opp_streams))
    return tokens


def update_flip_history(
    history: dict[str, dict[str, int]],
    flip_candidates: list[dict[str, Any]],
) -> None:
    seen: set[tuple[int, str]] = set()
    for candidate in flip_candidates:
        row = candidate["row"]
        risk_side = str(candidate["risk_side"])
        opp_side = other_side(risk_side)
        flip_hit = 1 if guard.actual_side(row) == opp_side else 0
        for token in candidate["tokens"]:
            identity = (id(row), token)
            if identity in seen:
                continue
            seen.add(identity)
            counts = history.setdefault(token, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += flip_hit


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    flip_count = int(stats.get("flip_count", 0) or 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
        "flip_count": flip_count,
    }


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0, "flip_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    flip_stats = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    meta_strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    global_threshold_history: dict[str, dict[str, int]] = {}
    global_threshold_score_history: list[float] = []
    roi_history: dict[str, dict[str, float]] = {}
    flip_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            global_threshold.repair.update_history(global_threshold_history, issue_rows)
            roi_target.update_history(roi_history, issue_rows, ROI_TARGET_SPEC)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_features = meta.issue_features(issue_rows, meta_strategy_histories, strategy_names)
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
        guard_selected, _flip_count = guard.select_with_spec(
            issue_rows,
            guard_candidates,
            segment_history,
            risk_fill.GUARD_SPEC,
        )
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        source_by_row_side = {(id(item["row"]), str(item["side"])): str(item["source"]) for item in pool_candidates}
        risk_selected = risk_fill.select_with_spec(issue_rows, pool_candidates, side_history, selected_guard_history, RISK_SPEC)
        stream_maps = {
            **predictions,
            "global_threshold": global_threshold_select(
                train_rows,
                issue_rows,
                global_threshold_history,
                global_threshold_score_history,
            ),
            "roi_target": roi_target_select(train_rows, issue_rows, roi_history),
        }

        flip_candidates: list[dict[str, Any]] = []
        for row in issue_rows:
            risk_side = risk_selected.get(id(row), "")
            if risk_side not in SIDES:
                continue
            opp_side = other_side(risk_side)
            opp_streams = [name for name, selected in stream_maps.items() if selected.get(id(row), "") == opp_side]
            if not opp_streams:
                continue
            same_streams = [name for name, selected in stream_maps.items() if selected.get(id(row), "") == risk_side]
            risk_source = source_by_row_side.get((id(row), risk_side), "unknown")
            flip_candidates.append(
                {
                    "row": row,
                    "risk_side": risk_side,
                    "risk_source": risk_source,
                    "opp_streams": opp_streams,
                    "same_streams": same_streams,
                    "tokens": flip_tokens(row, risk_side, risk_source, opp_streams, same_streams),
                }
            )

        for spec in all_specs:
            flip_scores: list[tuple[float, int, int, Mapping[str, Any]]] = []
            for index, candidate in enumerate(flip_candidates):
                rate, actions, token = history_score(flip_history, candidate["tokens"], spec)
                edge = rate - 0.50
                if str(candidate["risk_source"]) != "guard_base":
                    edge += spec.source_bonus
                if any(name in {"global_threshold", "roi_target", "rolling_repair_best"} for name in candidate["opp_streams"]):
                    edge += spec.stream_bonus
                if actions >= spec.min_actions and rate >= spec.min_rate and edge >= spec.min_edge:
                    flip_scores.append((edge, actions, -index, candidate))
            flip_scores.sort(reverse=True)
            allowed = len(flip_scores) if spec.max_flips_per_issue <= 0 else spec.max_flips_per_issue
            flips = {id(item["row"]): item for _edge, _actions, _neg, item in flip_scores[:allowed]}

            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            spec_stats["flip_count"] += len(flips)
            for row in issue_rows:
                side = risk_selected.get(id(row), "")
                if side not in SIDES:
                    continue
                flipped = id(row) in flips
                final_side = other_side(side) if flipped else side
                hit = guard.hit_for(row, final_side)
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                side_stats[spec.name][final_side] += 1
                side_stats[spec.name][f"{final_side}_hits"] += hit
                if flipped:
                    risk_hit = guard.hit_for(row, side)
                    flip_stats[spec.name]["flips"] += 1
                    flip_stats[spec.name]["flip_hits"] += hit
                    flip_stats[spec.name]["flip_net"] += hit - risk_hit

        update_flip_history(flip_history, flip_candidates)
        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    meta_strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        global_threshold.repair.update_history(global_threshold_history, issue_rows)
        roi_target.update_history(roi_history, issue_rows, ROI_TARGET_SPEC)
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
        "best_flip_stats": dict(flip_stats.get(best_name, {})),
        "leakage_guards": [
            "Baseline risk-fill, portfolio streams, global threshold, and ROI target train only on completed prior issues.",
            "Flip-gate history is updated only after the current issue is scored.",
            "Flip tokens use current pre-match dimensions plus current candidate stream disagreement only.",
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
                "best_flip_stats": report["best_flip_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
