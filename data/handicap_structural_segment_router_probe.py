from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_structural_segment_router_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
STRATEGIES = (
    "rolling_repair_best",
    "rolling_direct300_quality",
    "rolling_direct320_quality",
    "rolling_direct340_prob",
    "residual_best",
    "numeric_all",
)


@dataclass(frozen=True)
class StructuralSpec:
    name: str
    quota_share: float
    mode: str
    prior: float
    prior_weight: float
    min_actions: int
    history_weight: float
    consensus_weight: float
    merge: str


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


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


def adjusted_rate(counts: Mapping[str, int], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def feature_values(row: Mapping[str, Any]) -> dict[str, float]:
    return {
        "line": base.safe_float(base.row_value(row, "handicap_line", 0.0)),
        "form": base.safe_float(base.row_value(row, "recent_home_ppg", 0.0))
        - base.safe_float(base.row_value(row, "recent_away_ppg", 0.0)),
        "market": base.safe_float(base.row_value(row, "market_home_prob", 0.0))
        - base.safe_float(base.row_value(row, "market_away_prob", 0.0)),
        "final": base.safe_float(base.row_value(row, "final_home_prob", 0.0))
        - base.safe_float(base.row_value(row, "final_away_prob", 0.0)),
        "cover": base.cover_prob(row, "home") - base.cover_prob(row, "away"),
        "ev": base.side_ev(row, "home") - base.side_ev(row, "away"),
    }


def candidate_keys(row: Mapping[str, Any], side: str, strategy_name: str, vote_counts: Counter[str]) -> dict[str, str]:
    values = feature_values(row)
    line = floor_bucket(values["line"], 0.25, 5.0)
    abs_line = floor_bucket(abs(values["line"]), 0.25)
    form = floor_bucket(values["form"], 0.50, 5.0)
    market = floor_bucket(values["market"], 0.20, 2.0)
    final = floor_bucket(values["final"], 0.20, 2.0)
    cover = floor_bucket(values["cover"], 0.10, 2.0)
    ev = floor_bucket(values["ev"], 0.20, 5.0)
    vote_shape = f"{vote_counts[side]}-{vote_counts[other_side(side)]}"
    side_sign = 1.0 if side == "home" else -1.0
    line_align = "aligned" if side_sign * values["line"] <= 0 else "opposed"
    model_align = "aligned" if side_sign * values["final"] >= 0 else "opposed"
    return {
        "strategy": f"strategy={strategy_name}|side={side}",
        "line": f"strategy={strategy_name}|line={line:.2f}|side={side}",
        "abs_line": f"strategy={strategy_name}|abs={abs_line:.2f}|side={side}",
        "form": f"strategy={strategy_name}|form={form:.2f}|side={side}",
        "market": f"strategy={strategy_name}|market={market:.2f}|side={side}",
        "final": f"strategy={strategy_name}|final={final:.2f}|side={side}",
        "cover": f"strategy={strategy_name}|cover={cover:.2f}|side={side}",
        "ev": f"strategy={strategy_name}|ev={ev:.2f}|side={side}",
        "shape": f"line={line:.2f}|form={form:.2f}|final={final:.2f}|side={side}",
        "align": f"line={line_align}|model={model_align}|side={side}",
        "vote": f"vote={vote_shape}|side={side}",
    }


def mode_keys(mode: str) -> tuple[str, ...]:
    if mode == "form":
        return ("form", "strategy", "vote")
    if mode == "final":
        return ("final", "strategy", "vote")
    if mode == "market_final":
        return ("market", "final", "strategy", "vote")
    if mode == "shape":
        return ("shape", "line", "final", "form", "strategy")
    if mode == "align":
        return ("align", "line", "final", "strategy")
    return ("shape", "market", "final", "form", "cover", "ev", "align", "strategy", "vote")


def history_score(history: Mapping[str, Mapping[str, int]], keys: Mapping[str, str], spec: StructuralSpec) -> tuple[float, int]:
    values: list[tuple[float, int]] = []
    for key_name in mode_keys(spec.mode):
        rate, actions = adjusted_rate(history.get(keys[key_name], {}), spec.prior, spec.prior_weight)
        if actions >= spec.min_actions:
            values.append((rate, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max":
        return max(values, key=lambda item: (item[0], item[1]))
    top = sorted(values, key=lambda item: (item[0], item[1]), reverse=True)[:2]
    weight_sum = sum(max(actions, 1) for _rate, actions in top)
    return sum(rate * max(actions, 1) for rate, actions in top) / weight_sum, sum(actions for _rate, actions in top)


def specs() -> list[StructuralSpec]:
    items: list[StructuralSpec] = []
    for quota in (0.70, 0.71):
        for mode in ("form", "final", "market_final", "shape", "align", "hybrid"):
            for prior in (0.58, 0.60):
                for min_actions in (0, 6):
                    for history_weight in (1.0, 1.4):
                        for consensus_weight in (0.0, 0.04):
                            for merge in ("max", "top2"):
                                name = (
                                    f"struct_router|q{quota:.2f}|mode={mode}|p{prior:.2f}"
                                    f"|a{min_actions}|hw{history_weight:.1f}|cw{consensus_weight:.2f}|{merge}"
                                )
                                items.append(
                                    StructuralSpec(
                                        name,
                                        quota,
                                        mode,
                                        prior,
                                        12.0,
                                        min_actions,
                                        history_weight,
                                        consensus_weight,
                                        merge,
                                    )
                                )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    history: dict[str, dict[str, int]] = {}
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            repair.update_history(repair_history, issue_rows)
            continue
        predictions, residual_updates = portfolio.issue_strategy_predictions(train_rows, issue_rows, residual_history, repair_history)
        candidates: list[dict[str, Any]] = []
        for row_index, row in enumerate(issue_rows):
            row_id = id(row)
            vote_counts = Counter(predictions[name].get(row_id, "") for name in STRATEGIES)
            for strategy_name in STRATEGIES:
                side = predictions[strategy_name].get(row_id, "")
                if side not in SIDES:
                    continue
                candidates.append(
                    {
                        "row": row,
                        "neg_index": -row_index,
                        "side": side,
                        "keys": candidate_keys(row, side, strategy_name, vote_counts),
                        "consensus": (vote_counts[side] - vote_counts[other_side(side)])
                        / max(vote_counts["home"] + vote_counts["away"], 1),
                    }
                )
        for spec in all_specs:
            scored = []
            for candidate in candidates:
                rate, actions = history_score(history, candidate["keys"], spec)
                support = min(actions / 80.0, 1.0)
                score = spec.history_weight * (rate - spec.prior) * support + spec.consensus_weight * float(candidate["consensus"])
                scored.append((score, int(candidate["neg_index"]), candidate["row"], str(candidate["side"])))
            scored.sort(reverse=True)
            selected: dict[int, str] = {}
            target = math.ceil(len(issue_rows) * spec.quota_share)
            for _score, _neg_index, row, side in scored:
                if id(row) in selected:
                    continue
                selected[id(row)] = side
                if len(selected) >= target:
                    break
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        for candidate in candidates:
            row = candidate["row"]
            side = str(candidate["side"])
            for key in candidate["keys"].values():
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit_for(row, side)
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
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "leakage_guards": [
            "Base strategies train only on issues before the scored issue.",
            "Structural segment histories are updated only after each issue is scored.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "Segments use pre-match line, form, market, final probability, cover, EV, and strategy vote fields.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({"best_ge70": report["best_with_action_share_ge_70"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
