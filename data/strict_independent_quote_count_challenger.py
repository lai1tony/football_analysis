from __future__ import annotations

"""Freeze and evaluate a small transparent quote-count challenger grid."""

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import collection_repository as repository
import prediction_engine
import strict_independent_65pct_strategy_search as base
import strict_independent_quote_rule_grid as quote_grid
from feature_engine import infer_match_datetime


ROOT = Path(__file__).resolve().parent
HISTORY_REPORT = ROOT / "strict_independent_quote_count_challenger_latest.json"
HISTORY_DECISIONS = ROOT / "strict_independent_quote_count_challenger_decisions_latest.json"
FORWARD_DIR = ROOT / "forward_quote_challengers"
TARGET_BOOKMAKER = "立博"
PRIMARY_MIN_QUOTE_COUNT = 4
PRIMARY_MIN_AGREEMENT = 0.50
PRIMARY_STRATEGY_VERSION = (
    "transparent_market_challenger_v1|bid2_lower_water|agreement0.50|quotes4"
)
QUOTE_COUNTS = (3, 4, 5, 6)
AGREEMENTS = (0.50, 0.55, 0.60)
FORBIDDEN_SETTLEMENT_KEYS = {
    "actual_result",
    "actual_score",
    "settlement_state",
    "handicap_actual_result",
    "handicap_hit",
    "hit",
    "roi",
}


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _assert_no_settlement_fields(value: Any) -> None:
    if isinstance(value, Mapping):
        forbidden = FORBIDDEN_SETTLEMENT_KEYS.intersection(value)
        if forbidden:
            raise RuntimeError(f"决策工件包含结算字段：{sorted(forbidden)}")
        for child in value.values():
            _assert_no_settlement_fields(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_settlement_fields(child)


def _spec_name(min_quote_count: int, min_agreement: float) -> str:
    return f"bid2_lower_water|agreement{min_agreement:.2f}|quotes{min_quote_count}"


def _specs() -> list[dict[str, Any]]:
    return [
        {
            "name": _spec_name(min_quote_count, min_agreement),
            "min_quote_count": min_quote_count,
            "min_agreement": min_agreement,
        }
        for min_agreement in AGREEMENTS
        for min_quote_count in QUOTE_COUNTS
    ]


def select_transparent_challenger(
    quotes: list[Mapping[str, Any]],
    *,
    min_quote_count: int = PRIMARY_MIN_QUOTE_COUNT,
    min_agreement: float = PRIMARY_MIN_AGREEMENT,
) -> dict[str, Any]:
    by_bookmaker: dict[str, dict[str, Any]] = {}
    for quote in quotes:
        bookmaker = str(quote.get("bookmaker", "") or "").strip()
        home_odds = _safe_float(quote.get("handicap_home_odds"))
        away_odds = _safe_float(quote.get("handicap_away_odds"))
        if not bookmaker or home_odds <= 0.0 or away_odds <= 0.0:
            continue
        by_bookmaker[bookmaker] = {
            **dict(quote),
            "bookmaker": bookmaker,
            "handicap_home_odds": home_odds,
            "handicap_away_odds": away_odds,
            "side": "home" if home_odds <= away_odds else "away",
        }

    valid_quotes = list(by_bookmaker.values())
    quote_count = len(valid_quotes)
    home_votes = sum(quote["side"] == "home" for quote in valid_quotes)
    agreement = (
        max(home_votes, quote_count - home_votes) / quote_count
        if quote_count
        else 0.0
    )
    target_quote = by_bookmaker.get(TARGET_BOOKMAKER)
    if quote_count < min_quote_count:
        reason_code = "insufficient_quote_count"
    elif target_quote is None:
        reason_code = "missing_bid2_quote"
    elif agreement < min_agreement:
        reason_code = "insufficient_market_agreement"
    else:
        reason_code = "selected"
    side = str(target_quote.get("side", "") or "") if reason_code == "selected" else ""
    return {
        "action": bool(side),
        "side": side,
        "reason_code": reason_code,
        "quote_count": quote_count,
        "agreement": agreement,
        "target_quote": dict(target_quote or {}),
    }


def _forward_path(issue: str) -> Path:
    return FORWARD_DIR / f"{issue}_{PRIMARY_STRATEGY_VERSION.replace('|', '_')}.json"


def _load_frozen_forward(path: Path, issue: str) -> dict[str, Any]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("issue") != issue:
        raise RuntimeError(f"前向工件期号不匹配：{path}")
    if artifact.get("strategy_version") != PRIMARY_STRATEGY_VERSION:
        raise RuntimeError(f"前向工件策略版本不匹配：{path}")
    expected_hash = _canonical_hash(
        {key: value for key, value in artifact.items() if key != "artifact_hash"}
    )
    if artifact.get("artifact_hash") != expected_hash:
        raise RuntimeError(f"前向工件哈希校验失败：{path}")
    _assert_no_settlement_fields(artifact)
    return artifact


def freeze_forward_issue(issue: str) -> dict[str, Any]:
    issue_text = str(issue or "").strip()
    if not issue_text:
        raise ValueError("issue 不能为空")
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    path = _forward_path(issue_text)
    if path.exists():
        artifact = _load_frozen_forward(path, issue_text)
        return {**artifact, "artifact_path": str(path.resolve()), "created": False}

    repository.init_db()
    matches = [dict(row) for row in repository.list_matches_by_issue(issue_text)]
    matches.sort(key=lambda row: (str(row.get("match_time") or ""), int(row.get("match_no") or 0)))
    if not matches:
        raise RuntimeError(f"期号 {issue_text} 没有比赛")
    if any(str(row.get("actual_result") or "") or str(row.get("actual_score") or "") for row in matches):
        raise RuntimeError(f"期号 {issue_text} 已出现赛果，拒绝新建前向决策")

    latest_rows = {
        str(row.get("match_id") or ""): row
        for row in prediction_engine._latest_issue_prediction_rows(issue_text)
    }
    now = datetime.now()
    denominator = [
        {
            "match_id": str(match.get("match_id") or ""),
            "match_no": int(match.get("match_no") or 0),
            "match_time": str(match.get("match_time") or ""),
            "home_team": str(match.get("home_team") or ""),
            "away_team": str(match.get("away_team") or ""),
        }
        for match in matches
    ]
    decisions: list[dict[str, Any]] = []
    for match in matches:
        match_id = str(match.get("match_id") or "")
        run = latest_rows.get(match_id)
        if run is None:
            decisions.append(
                {
                    "match_id": match_id,
                    "decision_time": "",
                    "quote_capture": "",
                    "quote_count": 0,
                    "agreement": 0.0,
                    "handicap_line": 0.0,
                    "home_odds": 0.0,
                    "away_odds": 0.0,
                    "action": False,
                    "side": "",
                    "reason_code": "missing_prediction_run",
                }
            )
            continue
        decision_time = str(run.get("created_at") or "")
        try:
            decision_at = datetime.fromisoformat(decision_time)
        except ValueError as exc:
            raise RuntimeError(f"{match_id} 预测时间无效：{decision_time}") from exc
        kickoff = infer_match_datetime(str(match.get("match_time") or ""), now=now)
        if kickoff is None or decision_at >= kickoff:
            raise RuntimeError(f"{match_id} 不满足赛前冻结条件")
        quotes = [
            dict(quote)
            for quote in repository.get_latest_executable_handicap_market_quotes(
                match_id,
                decision_time,
            )
        ]
        decision = select_transparent_challenger(quotes)
        target_quote = decision["target_quote"]
        decisions.append(
            {
                "match_id": match_id,
                "decision_time": decision_time,
                "quote_capture": str(target_quote.get("captured_at") or ""),
                "quote_count": int(decision["quote_count"]),
                "agreement": round(float(decision["agreement"]), 6),
                "handicap_line": _safe_float(target_quote.get("handicap_line")),
                "home_odds": _safe_float(target_quote.get("handicap_home_odds")),
                "away_odds": _safe_float(target_quote.get("handicap_away_odds")),
                "action": bool(decision["action"]),
                "side": str(decision["side"]),
                "reason_code": str(decision["reason_code"]),
            }
        )

    artifact = {
        "artifact_version": "forward_quote_challenger_v1",
        "strategy_version": PRIMARY_STRATEGY_VERSION,
        "issue": issue_text,
        "created_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "contains_settlement_labels": False,
        "denominator_count": len(denominator),
        "denominator_hash": _canonical_hash(denominator),
        "decision_hash": _canonical_hash(decisions),
        "action_count": sum(int(row["action"]) for row in decisions),
        "coverage_pct": round(sum(int(row["action"]) for row in decisions) / len(denominator) * 100.0, 2),
        "denominator": denominator,
        "decisions": decisions,
    }
    _assert_no_settlement_fields(artifact)
    artifact["artifact_hash"] = _canonical_hash(artifact)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return {**artifact, "artifact_path": str(path.resolve()), "created": True}


def _metric(
    decisions: list[dict[str, Any]],
    actual: Mapping[str, str],
    selected_issues: set[str],
    spec_name: str,
) -> dict[str, Any]:
    rows = [row for row in decisions if row["issue"] in selected_issues]
    actions = [row for row in rows if row["actions"][spec_name]]
    hits = sum(actual[row["match_id"]] == row["bid2_side"] for row in actions)
    pushes = sum(actual[row["match_id"]] == "push" for row in actions)
    return {
        "sample_count": len(rows),
        "action_count": len(actions),
        "coverage_pct": round(len(actions) / len(rows) * 100.0, 2) if rows else 0.0,
        "hit_count": hits,
        "push_count": pushes,
        "hit_rate_pct": round(hits / len(actions) * 100.0, 2) if actions else 0.0,
        "hits_required_for_70_pct": math.ceil(len(actions) * 0.70),
        "additional_hits_needed": max(math.ceil(len(actions) * 0.70) - hits, 0),
    }


def run_history(required_frozen_issue: str) -> dict[str, Any]:
    frozen_path = _forward_path(required_frozen_issue)
    frozen = _load_frozen_forward(frozen_path, required_frozen_issue)
    rows = base.load_rows()
    issues = sorted({str(row["issue"]) for row in rows}, key=base.issue_key)
    specs = _specs()
    decisions: list[dict[str, Any]] = []
    for row in rows:
        bid2_side_code = quote_grid.quote_direction(row, "2")
        bid2_side = "home" if bid2_side_code == 1 else "away" if bid2_side_code == 0 else ""
        quote_count = int(round(base.finite(row["market_vector"][0])))
        agreement = base.finite(row["agreement"])
        executable = bool(row["executable"]) and bool(bid2_side)
        decisions.append(
            {
                "match_id": str(row["match_id"]),
                "issue": str(row["issue"]),
                "decision_cutoff": str(row["decision_cutoff"]),
                "handicap_line": base.finite(row["line"]),
                "bid2_side": bid2_side,
                "quote_count": quote_count,
                "agreement": round(agreement, 6),
                "executable": executable,
                "actions": {
                    spec["name"]: bool(
                        executable
                        and quote_count >= spec["min_quote_count"]
                        and agreement >= spec["min_agreement"]
                    )
                    for spec in specs
                },
            }
        )

    decision_payload = {
        "artifact_version": "quote_count_challenger_history_v1",
        "contains_settlement_labels": False,
        "sample_count": len(decisions),
        "issue_count": len(issues),
        "specs": specs,
        "decision_grid_hash": _canonical_hash(decisions),
        "decisions": decisions,
    }
    _assert_no_settlement_fields(decision_payload)
    HISTORY_DECISIONS.write_text(
        json.dumps(decision_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    settlements = base.fetch_settlements([row["match_id"] for row in rows])
    if len(settlements) != len(rows):
        raise RuntimeError("历史结算数量与赛前决策分母不一致")
    actual = {
        str(row["match_id"]): base.settled_side(row, settlements[str(row["match_id"])])
        for row in rows
    }
    issue_sets = {
        "all_history": set(issues),
        "development": set(issues[:-20]),
        "holdout_last20": set(issues[-20:]),
    }
    evaluated: list[dict[str, Any]] = []
    for spec in specs:
        item: dict[str, Any] = {"spec": spec}
        for name, selected_issues in issue_sets.items():
            item[name] = _metric(decisions, actual, selected_issues, spec["name"])
        evaluated.append(item)

    def ranked(metric_name: str) -> list[dict[str, Any]]:
        return sorted(
            [item for item in evaluated if item[metric_name]["coverage_pct"] >= 65.0],
            key=lambda item: (
                item[metric_name]["hit_rate_pct"],
                item[metric_name]["coverage_pct"],
            ),
            reverse=True,
        )

    development = ranked("development")
    all_history = ranked("all_history")
    holdout = ranked("holdout_last20")
    primary_name = _spec_name(PRIMARY_MIN_QUOTE_COUNT, PRIMARY_MIN_AGREEMENT)
    primary = next(item for item in evaluated if item["spec"]["name"] == primary_name)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "predeclared_bid2_lower_water_quote_count_extension",
        "sample_count": len(rows),
        "issue_count": len(issues),
        "spec_count": len(specs),
        "minimum_coverage_pct": 65.0,
        "minimum_hit_rate_pct": 70.0,
        "primary_spec_frozen_before_history": primary["spec"],
        "primary_forward_issue": required_frozen_issue,
        "primary_forward_artifact": str(frozen_path.resolve()),
        "primary_forward_decision_hash": frozen["decision_hash"],
        "primary_history": primary,
        "selected_by_development": development[0],
        "best_all_history_at_65": all_history[0],
        "best_holdout_at_65": holdout[0],
        "qualified_development_count": sum(
            item["development"]["coverage_pct"] >= 65.0
            and item["development"]["hit_rate_pct"] >= 70.0
            for item in evaluated
        ),
        "qualified_holdout_count": sum(
            item["holdout_last20"]["coverage_pct"] >= 65.0
            and item["holdout_last20"]["hit_rate_pct"] >= 70.0
            for item in evaluated
        ),
        "qualified_all_history_count": sum(
            item["all_history"]["coverage_pct"] >= 65.0
            and item["all_history"]["hit_rate_pct"] >= 70.0
            for item in evaluated
        ),
        "all_candidates": evaluated,
        "decision_artifact": str(HISTORY_DECISIONS.resolve()),
        "decision_artifact_sha256": hashlib.sha256(HISTORY_DECISIONS.read_bytes()).hexdigest(),
        "leakage_guards": [
            "The primary quotes4/agreement0.50 rule is a code constant and its 26097 decision artifact must exist before historical settlements can be read.",
            "All historical candidate actions are written to a label-free decision artifact before fetch_settlements() is called.",
            "Every action uses only that match's pre-match executable quote count, market agreement, and bookmaker-2 lower-water direction.",
            "No warmup skip, freeze block, issue quota/rank, Exact Block Walk, other model output, match-id direction table, or result-derived flip is used.",
            "Push counts as an action and not as a hit.",
        ],
    }
    HISTORY_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="透明报价数量挑战者：先前向冻结，再严格历史复核")
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument("--issue", required=True)
    history_parser = subparsers.add_parser("history")
    history_parser.add_argument("--require-frozen-issue", required=True)
    args = parser.parse_args()
    result = (
        freeze_forward_issue(args.issue)
        if args.command == "freeze"
        else run_history(args.require_frozen_issue)
    )
    summary_keys = (
        "issue",
        "strategy_version",
        "denominator_count",
        "action_count",
        "coverage_pct",
        "decision_hash",
        "artifact_path",
        "primary_history",
        "best_all_history_at_65",
        "best_holdout_at_65",
        "qualified_all_history_count",
    )
    print(json.dumps({key: result[key] for key in summary_keys if key in result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
