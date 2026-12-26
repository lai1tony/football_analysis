import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import collection_repository as repository
import collection_service
import prediction_engine
from feature_engine import infer_match_datetime


STRATEGY_VERSION = prediction_engine.HANDICAP_INDEPENDENT_SHADOW_STRATEGY_VERSION
DEFAULT_MANIFEST_DIR = Path(__file__).resolve().parent / "forward_shadow_manifests"
DECISION_FIELDS = (
    "model_type",
    "match_id",
    "issue",
    "strategy_version",
    "created_at",
    "selection",
    "recommendation",
    "action_tier",
    "coverage_fill",
    "stake_pct",
    "probability",
    "odds",
    "expected_value",
    "eligible",
    "eligibility_reason",
    "is_production",
)


def _value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError):
        value = default
    return default if value is None else value


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _match_manifest_row(row: Mapping[str, Any]) -> dict[str, str]:
    return {
        key: str(_value(row, key, "") or "")
        for key in (
            "match_id",
            "match_no",
            "match_time",
            "league",
            "home_team",
            "away_team",
        )
    }


def _manifest_hash_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "issue": str(manifest.get("issue", "") or ""),
        "strategy_version": str(manifest.get("strategy_version", "") or ""),
        "matches": list(manifest.get("matches", [])),
    }


def _load_manifest(path: Path, issue: str) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if str(manifest.get("issue", "") or "") != issue:
        raise RuntimeError(f"分母清单期号不匹配：{path}")
    if str(manifest.get("strategy_version", "") or "") != STRATEGY_VERSION:
        raise RuntimeError(f"分母清单策略版本不匹配：{path}")
    match_ids = [str(row.get("match_id", "") or "") for row in manifest.get("matches", [])]
    if not match_ids or "" in match_ids or len(match_ids) != len(set(match_ids)):
        raise RuntimeError(f"分母清单为空或包含重复 match_id：{path}")
    expected_hash = _canonical_hash(_manifest_hash_payload(manifest))
    if str(manifest.get("denominator_hash", "") or "") != expected_hash:
        raise RuntimeError(f"分母清单哈希校验失败：{path}")
    return manifest


def freeze_issue_manifest(
    issue: str,
    matches: list[Mapping[str, Any]],
    *,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    created_at: datetime | None = None,
) -> tuple[dict[str, Any], Path, bool]:
    issue_text = str(issue or "").strip()
    if not issue_text:
        raise ValueError("issue 不能为空")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / f"{issue_text}_{STRATEGY_VERSION}.json"
    if path.exists():
        return _load_manifest(path, issue_text), path, False

    rows = [_match_manifest_row(row) for row in matches]
    rows.sort(key=lambda row: (row["match_time"], row["match_no"], row["match_id"]))
    if not rows:
        raise RuntimeError(f"期号 {issue_text} 没有比赛，不能冻结空分母。")
    if any(not row["match_id"] for row in rows) or len({row["match_id"] for row in rows}) != len(rows):
        raise RuntimeError(f"期号 {issue_text} 的比赛包含空或重复 match_id。")
    manifest = {
        "issue": issue_text,
        "strategy_version": STRATEGY_VERSION,
        "created_at": (created_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"),
        "matches": rows,
    }
    manifest["denominator_hash"] = _canonical_hash(_manifest_hash_payload(manifest))
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except FileExistsError:
        return _load_manifest(path, issue_text), path, False
    return manifest, path, True


def _shadow_rows(issue: str) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in repository.list_strategy_shadow_runs(
            "handicap_independent",
            strategy_version=STRATEGY_VERSION,
        )
        if str(_value(row, "issue", "") or "") == issue
    ]


def _decision_projection(row: Mapping[str, Any]) -> dict[str, Any]:
    projected = {key: _value(row, key, "") for key in DECISION_FIELDS}
    metadata_text = str(_value(row, "metadata_json", "") or "")
    try:
        projected["metadata"] = json.loads(metadata_text or "{}")
    except json.JSONDecodeError:
        projected["metadata"] = metadata_text
    return projected


def decision_hash(rows: list[Mapping[str, Any]]) -> str:
    projected = [_decision_projection(row) for row in rows]
    projected.sort(key=lambda row: str(row.get("match_id", "") or ""))
    return _canonical_hash(projected)


def _summary_metrics(rows: list[Mapping[str, Any]], denominator_count: int) -> dict[str, Any]:
    eligible_count = sum(int(bool(_value(row, "eligible", 0))) for row in rows)
    action_rows = [row for row in rows if str(_value(row, "selection", "") or "") in {"home", "away"}]
    settled_actions = [row for row in action_rows if str(_value(row, "settlement_state", "") or "")]
    hits = sum(
        int(str(_value(row, "settlement_state", "") or "") in {"full_win", "half_win"})
        for row in settled_actions
    )
    return {
        "eligible_quote_count": eligible_count,
        "eligible_quote_share": eligible_count / denominator_count if denominator_count else 0.0,
        "action_count": len(action_rows),
        "watch_count": max(denominator_count - len(action_rows), 0),
        "action_share": len(action_rows) / denominator_count if denominator_count else 0.0,
        "settled_action_count": len(settled_actions),
        "hit_count": hits,
        "hit_rate": hits / len(settled_actions) if settled_actions else None,
    }


def run_forward_shadow_issue(
    issue: str,
    *,
    sync: bool = False,
    process_pending: bool = True,
    collect: bool = True,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    now_fn: Callable[[], datetime] = datetime.now,
) -> dict[str, Any]:
    issue_text = str(issue or "").strip()
    if not issue_text:
        raise ValueError("issue 不能为空")
    repository.init_db()
    if sync:
        collection_service.sync_issue_matches(issue_text)
    matches = [dict(row) for row in repository.list_matches_by_issue(issue_text)]
    manifest, manifest_path, manifest_created = freeze_issue_manifest(
        issue_text,
        matches,
        manifest_dir=manifest_dir,
        created_at=now_fn(),
    )
    manifest_matches = list(manifest["matches"])
    denominator_ids = {str(row["match_id"]) for row in manifest_matches}

    before_rows = [row for row in _shadow_rows(issue_text) if str(_value(row, "match_id", "")) in denominator_ids]
    before_by_match = {str(_value(row, "match_id", "")): row for row in before_rows}
    if len(before_by_match) != len(before_rows):
        raise RuntimeError("独立影子记录包含重复 match_id，停止执行以保护旧决策。")
    locked_before_hash = decision_hash(before_rows)
    failures: list[dict[str, str]] = []
    collected_count = 0
    predicted_count = 0

    if process_pending:
        for match in manifest_matches:
            match_id = str(match["match_id"])
            if match_id in before_by_match:
                continue
            kickoff = infer_match_datetime(str(match.get("match_time", "") or ""), now=now_fn())
            if kickoff is None:
                failures.append({"match_id": match_id, "reason": "missing_or_invalid_kickoff"})
                continue
            if kickoff <= now_fn():
                failures.append({"match_id": match_id, "reason": "post_kickoff_prediction_forbidden"})
                continue
            try:
                if collect:
                    collection_service.collect_match(match_id, fast_mode=True)
                    collected_count += 1
                if kickoff <= now_fn():
                    raise RuntimeError("collection_finished_after_kickoff")
                prediction_engine.predict_match(
                    match_id,
                    ensure_collected=False,
                    apply_issue_strategy=False,
                    use_llm=False,
                )
                predicted_count += 1
                prediction_engine.apply_handicap_independent_shadow_to_issue(
                    issue_text,
                    match_ids=[match_id],
                )
                if not any(
                    str(_value(row, "match_id", "")) == match_id
                    for row in _shadow_rows(issue_text)
                ):
                    raise RuntimeError("independent_shadow_not_created")
            except Exception as exc:  # noqa: BLE001
                failures.append({"match_id": match_id, "reason": str(exc)})

    after_rows = [row for row in _shadow_rows(issue_text) if str(_value(row, "match_id", "")) in denominator_ids]
    after_by_match = {str(_value(row, "match_id", "")): row for row in after_rows}
    locked_after_rows = [after_by_match[match_id] for match_id in before_by_match if match_id in after_by_match]
    locked_after_hash = decision_hash(locked_after_rows)
    if len(locked_after_rows) != len(before_rows) or locked_after_hash != locked_before_hash:
        raise RuntimeError("检测到既有独立影子决策被删除或改写，已停止。")

    metrics = _summary_metrics(after_rows, len(manifest_matches))
    return {
        "issue": issue_text,
        "strategy_version": STRATEGY_VERSION,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_created": manifest_created,
        "denominator_hash": manifest["denominator_hash"],
        "denominator_count": len(manifest_matches),
        "locked_before_count": len(before_rows),
        "new_shadow_count": max(len(after_rows) - len(before_rows), 0),
        "shadow_count": len(after_rows),
        "remaining_count": max(len(manifest_matches) - len(after_rows), 0),
        "collected_count": collected_count,
        "predicted_count": predicted_count,
        "decision_hash": decision_hash(after_rows),
        "locked_before_hash": locked_before_hash,
        "locked_after_hash": locked_after_hash,
        "locked_decisions_unchanged": True,
        "failures": failures,
        **metrics,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="逐场独立让球盘真实前向影子队列")
    parser.add_argument("--issue", required=True, help="要处理并冻结分母的期号")
    parser.add_argument("--sync", action="store_true", help="冻结分母前同步该期比赛")
    parser.add_argument("--audit-only", action="store_true", help="只建清单和审计，不采集或预测")
    parser.add_argument("--no-collect", action="store_true", help="预测前不执行快速采集")
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    args = parser.parse_args()
    result = run_forward_shadow_issue(
        args.issue,
        sync=args.sync,
        process_pending=not args.audit_only,
        collect=not args.no_collect,
        manifest_dir=args.manifest_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["remaining_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
