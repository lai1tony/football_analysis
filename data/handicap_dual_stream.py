from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping


SIDES = {"home", "away"}


@dataclass
class StreamPerformance:
    actions: int = 0
    hits: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.actions if self.actions else 0.0


def normalize_side(value: Any) -> str:
    side = str(value or "").strip()
    return side if side in SIDES else ""


def is_late_prediction(predicted_at: Any, settled_at: Any) -> bool:
    predicted_text = str(predicted_at or "").strip()
    settled_text = str(settled_at or "").strip()
    if not predicted_text or not settled_text:
        return False
    try:
        predicted_dt = datetime.fromisoformat(predicted_text.replace("/", "-"))
        settled_dt = datetime.fromisoformat(settled_text.replace("/", "-"))
    except ValueError:
        return predicted_text > settled_text
    return predicted_dt > settled_dt


def choose_dual_stream_side(
    *,
    backup_side: Any,
    current_side: Any,
    backup_perf: StreamPerformance,
    current_perf: StreamPerformance,
    min_actions: int = 120,
    gap: float = 0.005,
    default: str = "agree",
    missing_stream_default: str = "watch",
) -> dict[str, Any]:
    backup_side = normalize_side(backup_side)
    current_side = normalize_side(current_side)
    min_actions = max(int(min_actions or 0), 0)
    gap = max(float(gap or 0.0), 0.0)
    default = str(default or "agree")
    missing_stream_default = str(missing_stream_default or "watch")

    if backup_side and current_side and backup_side == current_side:
        source = "streams_agree"
        if (
            backup_perf.actions >= min_actions
            and current_perf.actions >= min_actions
            and backup_perf.hit_rate >= current_perf.hit_rate + gap
        ):
            source = "backup_perf_lead"
        return {
            "selected_side": backup_side,
            "selection_source": source,
            "backup_hit_rate": backup_perf.hit_rate,
            "current_hit_rate": current_perf.hit_rate,
        }

    both_streams_ready = backup_perf.actions >= min_actions and current_perf.actions >= min_actions
    backup_ready = backup_side and both_streams_ready
    current_ready = current_side and both_streams_ready
    if backup_ready and backup_perf.hit_rate >= current_perf.hit_rate + gap:
        return {
            "selected_side": backup_side,
            "selection_source": "backup_perf_lead",
            "backup_hit_rate": backup_perf.hit_rate,
            "current_hit_rate": current_perf.hit_rate,
        }
    if current_ready and current_perf.hit_rate >= backup_perf.hit_rate + gap:
        return {
            "selected_side": current_side,
            "selection_source": "current_perf_lead",
            "backup_hit_rate": backup_perf.hit_rate,
            "current_hit_rate": current_perf.hit_rate,
        }
    if missing_stream_default == "backup" and backup_side and not current_side:
        selected_side = backup_side
        source = "backup_missing_stream_default"
    elif missing_stream_default == "current" and current_side and not backup_side:
        selected_side = current_side
        source = "current_missing_stream_default"
    elif default == "backup" and backup_side:
        selected_side = backup_side
        source = "backup_default"
    elif default == "current" and current_side:
        selected_side = current_side
        source = "current_default"
    else:
        selected_side = ""
        source = "disagree_missing_or_late_watch"
    return {
        "selected_side": selected_side,
        "selection_source": source,
        "backup_hit_rate": backup_perf.hit_rate,
        "current_hit_rate": current_perf.hit_rate,
    }


def update_stream_performance(perf: StreamPerformance, side: Any, actual: Any, *, late: bool = False) -> None:
    side = normalize_side(side)
    actual_side = normalize_side(actual)
    if late or not side or not actual_side:
        return
    perf.actions += 1
    if side == actual_side:
        perf.hits += 1


def replay_dual_stream_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    min_actions: int = 120,
    gap: float = 0.005,
    default: str = "agree",
    missing_stream_default: str = "watch",
) -> dict[str, Any]:
    backup_perf = StreamPerformance()
    current_perf = StreamPerformance()
    predictions: list[dict[str, Any]] = []
    action_count = 0
    hit_count = 0
    sample_count = 0

    pending_issue = object()
    issue_rows: list[Mapping[str, Any]] = []

    def flush_issue() -> None:
        nonlocal action_count, hit_count, sample_count, issue_rows
        if not issue_rows:
            return
        frozen_backup_perf = StreamPerformance(backup_perf.actions, backup_perf.hits)
        frozen_current_perf = StreamPerformance(current_perf.actions, current_perf.hits)
        updates: list[tuple[str, str, str, bool, bool]] = []
        for row in issue_rows:
            sample_count += 1
            backup_late = bool(row.get("backup_late")) or is_late_prediction(
                row.get("backup_pred_at"),
                row.get("backup_settled_at"),
            )
            current_late = bool(row.get("current_late")) or is_late_prediction(
                row.get("current_pred_at"),
                row.get("current_settled_at"),
            )
            backup_side = "" if backup_late else normalize_side(row.get("backup_side"))
            current_side = "" if current_late else normalize_side(row.get("current_side"))
            choice = choose_dual_stream_side(
                backup_side=backup_side,
                current_side=current_side,
                backup_perf=frozen_backup_perf,
                current_perf=frozen_current_perf,
                min_actions=min_actions,
                gap=gap,
                default=default,
                missing_stream_default=missing_stream_default,
            )
            selected_side = choice["selected_side"]
            actual = normalize_side(row.get("actual_handicap_result"))
            hit = int(bool(selected_side and actual and selected_side == actual))
            if selected_side:
                action_count += 1
                hit_count += hit
            predictions.append(
                {
                    **dict(row),
                    "selected_side": selected_side,
                    "selection_source": choice["selection_source"],
                    "hit": hit,
                }
            )
            updates.append((backup_side, current_side, actual, backup_late, current_late))
        for backup_side, current_side, actual, backup_late, current_late in updates:
            update_stream_performance(backup_perf, backup_side, actual, late=backup_late)
            update_stream_performance(current_perf, current_side, actual, late=current_late)
        issue_rows = []

    current_issue = pending_issue
    for row in rows:
        issue = row.get("issue", "")
        if current_issue is pending_issue:
            current_issue = issue
        elif issue != current_issue:
            flush_issue()
            current_issue = issue
        issue_rows.append(row)
    flush_issue()

    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "watch_count": sample_count - action_count,
        "hit_count": hit_count,
        "hit_rate": hit_count / action_count if action_count else 0.0,
        "action_share": action_count / sample_count if sample_count else 0.0,
        "stream_final_metrics": {
            "backup": {
                "actions": backup_perf.actions,
                "hits": backup_perf.hits,
                "hit_rate": backup_perf.hit_rate,
            },
            "current": {
                "actions": current_perf.actions,
                "hits": current_perf.hits,
                "hit_rate": current_perf.hit_rate,
            },
        },
        "match_predictions": predictions,
    }
