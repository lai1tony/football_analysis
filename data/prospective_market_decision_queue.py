from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import collection_repository as repository
from handicap_transparent_market_strategy import (
    STRATEGY_KEY,
    select_transparent_market_side,
)
from prospective_market_snapshot_queue import capture_stage, stage_snapshot_quality


ROOT = Path(__file__).resolve().parent
DEFAULT_CONTRACT = ROOT / "prospective_market_forward_contract.json"
DEFAULT_DECISIONS = ROOT / "prospective_market_forward_decisions.jsonl"
DEFAULT_MANIFEST_DIR = ROOT / "prospective_market_forward_manifests"
DEFAULT_REPORT = ROOT / "prospective_market_decision_queue_latest.json"
DEFAULT_LOG = ROOT / "prospective_market_decision_queue.log"
FORBIDDEN_DECISION_KEYS = {
    "actual_result",
    "actual_score",
    "settlement_state",
    "handicap_actual_result",
    "handicap_hit",
    "hit",
    "roi",
}


def _value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError):
        value = default
    return default if value is None else value


def _parse_datetime(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value or "").strip())
    except ValueError:
        return None


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _assert_label_free(value: Any) -> None:
    if isinstance(value, Mapping):
        forbidden = FORBIDDEN_DECISION_KEYS.intersection(value)
        if forbidden:
            raise RuntimeError(f"decision data contains forbidden fields: {sorted(forbidden)}")
        for child in value.values():
            _assert_label_free(child)
    elif isinstance(value, list):
        for child in value:
            _assert_label_free(child)


def _issue_number(issue: Any) -> int | None:
    text = str(issue or "").strip()
    if len(text) != 5 or not text.isdigit():
        return None
    return int(text)


def _load_contract(path: Path) -> dict[str, Any]:
    contract = json.loads(path.read_text(encoding="utf-8"))
    if _issue_number(contract.get("start_issue")) is None:
        raise RuntimeError("forward contract has an invalid start_issue")
    if tuple(contract.get("stages", [])) != ("opening", "t15"):
        raise RuntimeError("forward contract stages must be opening and t15")
    if contract.get("fixed_baseline_strategy") != STRATEGY_KEY:
        raise RuntimeError("forward contract strategy does not match the frozen code constant")
    return contract


def _manifest_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "contract_version": str(manifest.get("contract_version", "") or ""),
        "block_id": str(manifest.get("block_id", "") or ""),
        "issue": str(manifest.get("issue", "") or ""),
        "matches": list(manifest.get("matches", [])),
    }


def _manifest_path(manifest_dir: Path, issue: str, contract_version: str) -> Path:
    safe_version = contract_version.replace("|", "_")
    return manifest_dir / f"{issue}_{safe_version}.json"


def _load_manifest(path: Path, contract: Mapping[str, Any]) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("contract_version") != contract.get("contract_version"):
        raise RuntimeError(f"manifest contract mismatch: {path}")
    expected = _canonical_hash(_manifest_payload(manifest))
    if manifest.get("denominator_hash") != expected:
        raise RuntimeError(f"manifest hash mismatch: {path}")
    _assert_label_free(manifest)
    return manifest


def freeze_issue_manifest(
    issue: str,
    matches: list[Mapping[str, Any]],
    *,
    contract: Mapping[str, Any],
    manifest_dir: Path,
    now: datetime,
) -> tuple[dict[str, Any], Path, bool]:
    path = _manifest_path(
        manifest_dir,
        issue,
        str(contract["contract_version"]),
    )
    if path.exists():
        return _load_manifest(path, contract), path, False

    rows = []
    for match in matches:
        kickoff_at = str(_value(match, "kickoff_at", "") or "").strip()
        kickoff = _parse_datetime(kickoff_at)
        if kickoff is None:
            raise RuntimeError(f"issue {issue} has a match without authoritative kickoff_at")
        if kickoff <= now:
            raise RuntimeError(f"issue {issue} cannot be frozen after its first kickoff")
        rows.append(
            {
                "match_id": str(_value(match, "match_id", "") or ""),
                "match_no": str(_value(match, "match_no", "") or ""),
                "league": str(_value(match, "league", "") or ""),
                "home_team": str(_value(match, "home_team", "") or ""),
                "away_team": str(_value(match, "away_team", "") or ""),
                "kickoff_at": kickoff_at,
            }
        )
    rows.sort(key=lambda row: (row["kickoff_at"], row["match_no"], row["match_id"]))
    match_ids = [row["match_id"] for row in rows]
    if not rows or "" in match_ids or len(match_ids) != len(set(match_ids)):
        raise RuntimeError(f"issue {issue} has an empty or duplicate denominator")

    manifest = {
        "classification": "prospective_market_forward_issue_manifest",
        "contract_version": str(contract["contract_version"]),
        "block_id": str(contract["block_id"]),
        "issue": issue,
        "created_at": now.isoformat(timespec="seconds"),
        "contains_settlement_labels": False,
        "matches": rows,
    }
    manifest["denominator_hash"] = _canonical_hash(_manifest_payload(manifest))
    _assert_label_free(manifest)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except FileExistsError:
        return _load_manifest(path, contract), path, False
    return manifest, path, True


def _complete_batch(
    snapshots: list[Mapping[str, Any]],
    stage: str,
) -> list[Mapping[str, Any]]:
    quality = stage_snapshot_quality(snapshots, stage)
    captured_at = str(quality.get("captured_at", "") or "")
    if not quality.get("complete") or not captured_at:
        return []
    return [
        row
        for row in snapshots
        if int(_value(row, "is_executable", 0)) == 1
        and str(_value(row, "captured_at", "")) == captured_at
        and capture_stage(_value(row, "captured_at"), _value(row, "kickoff_at")) == stage
    ]


def _decision_row(
    match: Mapping[str, Any],
    snapshots: list[Mapping[str, Any]],
    *,
    stage: str,
    contract: Mapping[str, Any],
    now: datetime,
) -> dict[str, Any] | None:
    batch = _complete_batch(snapshots, stage)
    if not batch:
        return None
    handicap_quotes = [
        {
            "bookmaker": str(_value(row, "bookmaker", "") or ""),
            "captured_at": str(_value(row, "captured_at", "") or ""),
            "handicap_line": float(_value(row, "handicap_line", 0.0) or 0.0),
            "handicap_home_odds": float(_value(row, "handicap_home_odds", 0.0) or 0.0),
            "handicap_away_odds": float(_value(row, "handicap_away_odds", 0.0) or 0.0),
        }
        for row in batch
        if str(_value(row, "market_type", "")) == "handicap"
    ]
    handicap_quotes.sort(key=lambda row: row["bookmaker"])
    if not handicap_quotes:
        return None

    captured_at = handicap_quotes[0]["captured_at"]
    kickoff_at = str(_value(batch[0], "kickoff_at", "") or "")
    captured = _parse_datetime(captured_at)
    kickoff = _parse_datetime(kickoff_at)
    if captured is None or kickoff is None or captured >= kickoff or now >= kickoff:
        return None

    selected = select_transparent_market_side(handicap_quotes)
    target = selected.get("target_quote", {})
    row = {
        "contract_version": str(contract["contract_version"]),
        "block_id": str(contract["block_id"]),
        "issue": str(_value(match, "issue", "") or ""),
        "match_id": str(_value(match, "match_id", "") or ""),
        "match_no": str(_value(match, "match_no", "") or ""),
        "league": str(_value(match, "league", "") or ""),
        "home_team": str(_value(match, "home_team", "") or ""),
        "away_team": str(_value(match, "away_team", "") or ""),
        "phase": "opening" if stage == "opening" else "close",
        "stage": stage,
        "strategy_version": STRATEGY_KEY,
        "strategy_role": "fixed_production_baseline",
        "frozen_at": now.isoformat(timespec="seconds"),
        "captured_at": captured_at,
        "kickoff_at": kickoff_at,
        "lead_seconds": (kickoff - captured).total_seconds(),
        "quote_count": int(selected.get("quote_count", 0) or 0),
        "agreement": float(selected.get("agreement", 0.0) or 0.0),
        "reason_code": str(selected.get("reason_code", "") or ""),
        "action": bool(selected.get("side")),
        "side": str(selected.get("side", "") or ""),
        "selected_probability": float(selected.get("selected_probability", 0.0) or 0.0),
        "target_bookmaker": "立博",
        "target_handicap_line": float(target.get("handicap_line", 0.0) or 0.0),
        "target_home_odds": float(target.get("handicap_home_odds", 0.0) or 0.0),
        "target_away_odds": float(target.get("handicap_away_odds", 0.0) or 0.0),
        "quote_batch_hash": _canonical_hash(handicap_quotes),
    }
    _assert_label_free(row)
    row["decision_hash"] = _canonical_hash(row)
    return row


def _load_decisions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    keys = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        expected = _canonical_hash({key: value for key, value in row.items() if key != "decision_hash"})
        if row.get("decision_hash") != expected:
            raise RuntimeError(f"decision hash mismatch at line {line_number}")
        _assert_label_free(row)
        key = (row.get("match_id"), row.get("stage"), row.get("strategy_version"))
        if key in keys:
            raise RuntimeError(f"duplicate decision key at line {line_number}: {key}")
        keys.add(key)
        rows.append(row)
    return rows


def _append_decisions(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def run_decision_queue(
    *,
    contract_path: Path = DEFAULT_CONTRACT,
    decisions_path: Path = DEFAULT_DECISIONS,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    now: datetime | None = None,
) -> dict[str, Any]:
    repository.init_db()
    current_time = now or datetime.now()
    contract = _load_contract(contract_path)
    start_issue = int(contract["start_issue"])
    stages = tuple(str(stage) for stage in contract["stages"])
    matches_by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repository.list_matches():
        issue = str(_value(row, "issue", "") or "")
        issue_number = _issue_number(issue)
        if issue_number is not None and issue_number >= start_issue:
            matches_by_issue[issue].append(dict(row))

    existing = _load_decisions(decisions_path)
    existing_keys = {
        (row["match_id"], row["stage"], row["strategy_version"])
        for row in existing
    }
    snapshots_by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repository.list_all_odds_snapshots():
        snapshots_by_match[str(_value(row, "match_id", ""))].append(dict(row))

    new_rows = []
    manifest_rows = []
    skipped_issues = []
    incomplete = Counter()
    post_kickoff = Counter()
    interim_target = int(contract["interim_blind_block_matches"])
    frozen_denominator = 0
    for issue in sorted(matches_by_issue, key=int):
        path = _manifest_path(
            manifest_dir,
            issue,
            str(contract["contract_version"]),
        )
        if not path.exists() and frozen_denominator >= interim_target:
            skipped_issues.append({"issue": issue, "reason": "interim_blind_block_closed"})
            continue
        try:
            manifest, path, created = freeze_issue_manifest(
                issue,
                matches_by_issue[issue],
                contract=contract,
                manifest_dir=manifest_dir,
                now=current_time,
            )
        except RuntimeError as exc:
            skipped_issues.append({"issue": issue, "reason": str(exc)})
            continue
        frozen_denominator += len(manifest["matches"])
        manifest_rows.append(
            {
                "issue": issue,
                "path": str(path.resolve()),
                "created": created,
                "denominator_count": len(manifest["matches"]),
                "denominator_hash": manifest["denominator_hash"],
            }
        )
        match_lookup = {
            str(_value(row, "match_id", "")): row
            for row in matches_by_issue[issue]
        }
        for manifest_match in manifest["matches"]:
            match_id = str(manifest_match["match_id"])
            match = match_lookup[match_id]
            kickoff = _parse_datetime(manifest_match["kickoff_at"])
            for stage in stages:
                key = (match_id, stage, STRATEGY_KEY)
                if key in existing_keys:
                    continue
                if kickoff is None or current_time >= kickoff:
                    post_kickoff[stage] += 1
                    continue
                decision = _decision_row(
                    match,
                    snapshots_by_match.get(match_id, []),
                    stage=stage,
                    contract=contract,
                    now=current_time,
                )
                if decision is None:
                    incomplete[stage] += 1
                    continue
                new_rows.append(decision)
                existing_keys.add(key)

    new_rows.sort(key=lambda row: (row["kickoff_at"], row["match_id"], row["stage"]))
    _append_decisions(decisions_path, new_rows)
    all_rows = existing + new_rows
    by_stage = Counter(str(row["stage"]) for row in all_rows)
    actions_by_stage = Counter(
        str(row["stage"]) for row in all_rows if bool(row.get("action"))
    )
    denominator_count = sum(row["denominator_count"] for row in manifest_rows)
    report = {
        "classification": "prospective_market_label_free_decision_queue",
        "generated_at": current_time.isoformat(timespec="seconds"),
        "contract_path": str(contract_path.resolve()),
        "contract_version": contract["contract_version"],
        "block_id": contract["block_id"],
        "start_issue": contract["start_issue"],
        "contains_settlement_labels": False,
        "strategy_version": STRATEGY_KEY,
        "manifest_count": len(manifest_rows),
        "frozen_denominator_matches": denominator_count,
        "interim_blind_block_matches": interim_target,
        "interim_block_frozen": denominator_count >= interim_target,
        "existing_decisions": len(existing),
        "new_decisions": len(new_rows),
        "total_decisions": len(all_rows),
        "decisions_by_stage": dict(sorted(by_stage.items())),
        "actions_by_stage": dict(sorted(actions_by_stage.items())),
        "incomplete_stage_rows": dict(sorted(incomplete.items())),
        "post_kickoff_rows_refused": dict(sorted(post_kickoff.items())),
        "manifests": manifest_rows,
        "skipped_issues": skipped_issues,
        "decision_file": str(decisions_path.resolve()),
        "decision_file_sha256": (
            hashlib.sha256(decisions_path.read_bytes()).hexdigest()
            if decisions_path.exists()
            else ""
        ),
        "production_strategy_changed": False,
    }
    _assert_label_free({"decisions": all_rows})
    return report


def _append_log(path: Path, report: Mapping[str, Any]) -> None:
    summary = {
        key: report[key]
        for key in (
            "generated_at",
            "block_id",
            "manifest_count",
            "frozen_denominator_matches",
            "new_decisions",
            "total_decisions",
            "decisions_by_stage",
            "actions_by_stage",
            "skipped_issues",
        )
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze append-only, label-free opening and t15 market decisions."
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args()
    report = run_decision_queue(
        contract_path=args.contract,
        decisions_path=args.decisions,
        manifest_dir=args.manifest_dir,
    )
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _append_log(args.log, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
