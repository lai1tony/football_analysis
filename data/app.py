import json
import os
from functools import partial
from threading import Thread

from flask import Flask, jsonify, redirect, render_template, request, url_for

from action_policy import stake_for_action
from collection_repository import (
    DatabaseWriteUnavailableError,
    get_database_status,
    list_odds_snapshots_for_match,
)
from collection_service import (
    _is_pre_match_capture,
    _normalized_kickoff_at,
    build_asian_handicap_summary_from_snapshots,
    get_summary_review_unavailable_reason,
    has_parseable_asian_handicap_summary,
)
from collector_store import (
    add_selectable_matches,
    build_sections,
    collect_all_matches,
    collect_match,
    get_canonical_prediction_run,
    get_collection_failure_reason,
    get_collection_warning_reason,
    get_collection_stats,
    get_feedback_log,
    get_feedback_summary,
    get_match_analysis,
    init_db,
    list_selectable_matches,
    list_issues,
    list_matches_by_issue,
    list_prediction_runs,
    predict_issue,
    predict_match,
    record_feedback,
    remove_matches,
    remove_selectable_match,
    settle_match_result,
    settle_issue_results,
    sync_finished_date_matches,
    sync_issue_matches,
    sync_matches,
)
from config_service import (
    LEGACY_MODEL_KEYS,
    get_review_reasoning_effort,
    load_env_config,
    reload_env_to_os,
    save_env_config,
    test_collection_api,
    test_openai_api,
)
from progress_service import complete_task, create_task, fail_task, get_task, update_task
from feature_engine import extract_asian_handicap, format_handicap_magnitude
from source_500_client import LIVE_SELECTABLE_URL
from handicap_transparent_market_strategy import METRICS as HANDICAP_TRANSPARENT_MARKET_METRICS
from handicap_transparent_market_strategy import STRATEGY_KEY as HANDICAP_TRANSPARENT_MARKET_STRATEGY_KEY
from prediction_engine import REVIEW_MODEL_POST_MATCH_STRATEGY_VERSION, predict_match_market
from asian_handicap_math import settlement_state


app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
APP_VERSION = "Ver20270103-01"
HANDICAP_PRODUCTION_STRATEGY_NAME = "透明市场逐场规则"


@app.after_request
def _disable_browser_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


_DB_INITIALIZED = False
CONFIG_FORM_KEYS = {
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL_RESEARCH",
    "COLLECTION_BASE_URL",
    "COLLECTION_APIKEY",
    "COLLECTION_MODEL",
    "COLLECTION_REVIEW_MAX_TOKENS",
    "COLLECTION_REVIEW_REASONING_EFFORT",
    "LLM_REVIEW_ENABLED",
    "TAVILY_API_KEY",
    "FOOTBALL_API_KEY",
    "NETWORK_SEARCH_URL",
    "MODEL_OPTIONS",
    "AGENT_MODEL_MAP",
}
# Checkbox-style fields submit nothing when unchecked. We need to know which
# CONFIG_FORM_KEYS are checkboxes so /config/save can write the explicit
# "false" instead of falling back to the previously stored value.
CONFIG_BOOLEAN_KEYS = {"LLM_REVIEW_ENABLED"}


def _ensure_db_initialized() -> None:
    global _DB_INITIALIZED
    if _DB_INITIALIZED:
        return
    try:
        init_db()
    except DatabaseWriteUnavailableError:
        pass
    _DB_INITIALIZED = True


def _index_redirect(
    *,
    match_id: str = "",
    issue: str = "",
    message: str = "",
    level: str = "info",
):
    params = {}
    if match_id:
        params["match_id"] = match_id
    if issue:
        params["issue"] = issue
    if message:
        params["message"] = message
        if level:
            params["level"] = level
    return redirect(url_for("index", **params))


def _run_action(action, *, match_id: str = "", issue: str = ""):
    try:
        result = action()
    except DatabaseWriteUnavailableError as exc:
        return _index_redirect(
            match_id=match_id,
            issue=issue,
            message=str(exc),
            level="error",
        )
    except Exception as exc:  # noqa: BLE001
        return _index_redirect(
            match_id=match_id,
            issue=issue,
            message=f"操作失败：{exc}",
            level="error",
        )
    if isinstance(result, dict) and result.get("status_message"):
        return _index_redirect(
            match_id=match_id,
            issue=issue,
            message=str(result["status_message"]),
            level=str(result.get("status_level", "info") or "info"),
        )
    return _index_redirect(match_id=match_id, issue=issue)


def _selected_match_ids_from_form() -> list[str]:
    selected_match_ids: list[str] = []
    seen: set[str] = set()
    for raw_match_id in request.form.getlist("selected_match_ids"):
        match_id = str(raw_match_id or "").strip()
        if match_id and match_id not in seen:
            selected_match_ids.append(match_id)
            seen.add(match_id)
    return selected_match_ids


def _decorate_collection_row(row):
    if row is None:
        return None
    data = dict(row)
    status = str(data.get("collection_status", "") or "").strip()
    failure_reason = get_collection_failure_reason(data)
    if status not in {"success", "failed", "unreviewed", "uncollected"}:
        status = "success" if str(data.get("collected_at", "") or "").strip() else "uncollected"
    if status == "success" and failure_reason:
        status = "unreviewed" if failure_reason.startswith("摘要模型未复核：") else "failed"
    data["collection_status"] = status
    if status == "failed":
        data["collection_failure_reason"] = failure_reason
    elif status == "unreviewed":
        data["collection_failure_reason"] = get_summary_review_unavailable_reason(data)
    else:
        data["collection_failure_reason"] = ""
    data["collection_warning_reason"] = (
        get_collection_warning_reason(data) if status == "success" else ""
    )
    data["is_selectable_match"] = (
        str(data.get("source_match_url", "") or "").strip() == LIVE_SELECTABLE_URL
    )
    return data


def _decorate_collection_rows(rows):
    return [_decorate_collection_row(row) for row in rows]


def _normalize_score_probability(value) -> float:
    try:
        probability = float(str(value or "0").replace("%", ""))
    except ValueError:
        return 0.0
    if probability > 1:
        probability /= 100.0
    return max(0.0, min(probability, 1.0))


def _score_entry(entry, label: str):
    if not isinstance(entry, dict):
        return None
    score = str(entry.get("score", "") or "").strip()
    if not score:
        return None
    return {
        "label": label,
        "score": score,
        "probability": _normalize_score_probability(
            entry.get("probability", entry.get("prob", 0))
        ),
    }


def _parse_json_object(value: str):
    text = str(value or "").strip()
    if not text.startswith("{") or not text.endswith("}"):
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _handicap_magnitude_label(value) -> str:
    return format_handicap_magnitude(value)


def _handicap_line_label(value) -> str:
    magnitude = _handicap_magnitude_label(value)
    if not magnitude:
        return "盘口待补充"
    line = _safe_float(value)
    if abs(line) < 0.001:
        return "平手"
    if line < 0:
        return f"主队让{magnitude}"
    return f"主队受让{magnitude}"


def _handicap_side_label(side: str, line_value) -> str:
    side = str(side or "").strip()
    line = _safe_float(line_value)
    if side not in {"home", "away"}:
        return "-"
    magnitude = _handicap_magnitude_label(line_value)
    if not magnitude:
        return "盘口待补充"
    if abs(line) < 0.001:
        return "主队平手" if side == "home" else "客队平手"
    if line < 0:
        return f"主队让{magnitude}" if side == "home" else f"客队受让{magnitude}"
    return f"主队受让{magnitude}" if side == "home" else f"客队让{magnitude}"


def _handicap_pick_label(action: str, side: str) -> str:
    action_text = str(action or "").strip() or "观望"
    side_text = {"home": "主队", "away": "客队"}.get(str(side or "").strip(), "")
    if action_text == "观望" or not side_text:
        return action_text
    return f"{action_text}{side_text}"


def _handicap_suggested_stake_pct(data) -> float:
    action = str(data.get("handicap_recommendation", "") or "").strip()
    side = str(data.get("handicap_recommended_side", "") or "").strip()
    if action == "观望" or side not in {"home", "away"}:
        return 0.0
    if str(data.get("handicap_strategy_version", "") or "") == HANDICAP_TRANSPARENT_MARKET_STRATEGY_KEY:
        return _safe_float(data.get("handicap_suggested_stake_pct"))

    raw_odds = _safe_float(data.get(f"handicap_{side}_odds"))
    decimal_odds = raw_odds + 1.0 if raw_odds > 0 and raw_odds < 1.5 else raw_odds
    cover_prob = _safe_float(data.get(f"handicap_{side}_cover_prob"))
    risk = {
        "recommended_outcome": side,
        "probabilities": {side: cover_prob},
        "market_odds": {side: decimal_odds},
        "expected_values": {side: _safe_float(data.get("handicap_expected_value"))},
        "confidence": _safe_float(data.get("handicap_confidence")),
        "quality_score": _safe_float(data.get("quality_score"), 0.70),
        "model_agreement": 0.70,
        "action_score": 0.82 if action == "主推" else 0.64,
    }
    return stake_for_action(action, risk)


def _decorate_prediction_run(row, analysis=None):
    if row is None:
        return None
    data = dict(row)
    data["historical_analysis"] = (
        data.get("strategy_version") == REVIEW_MODEL_POST_MATCH_STRATEGY_VERSION
        or data.get("handicap_strategy_version") == REVIEW_MODEL_POST_MATCH_STRATEGY_VERSION
    )
    items = []
    raw_payload = _parse_json_object(data.get("predicted_score_raw", ""))
    for key, label in (
        ("most_likely", "最可能"),
        ("second_1", "次选一"),
        ("second_2", "次选二"),
        ("upset", "冷门"),
    ):
        item = _score_entry(raw_payload.get(key), label)
        if item:
            items.append(item)

    if not items:
        primary_score = str(data.get("predicted_score", "") or "").strip()
        if primary_score:
            items.append(
                {
                    "label": "最可能",
                    "score": primary_score,
                    "probability": _normalize_score_probability(
                        data.get("predicted_score_confidence", 0)
                    ),
                }
            )
        try:
            candidates = json.loads(str(data.get("quant_score_candidates", "") or "[]"))
        except json.JSONDecodeError:
            candidates = []
        if isinstance(candidates, list):
            labels = ("次选一", "次选二", "冷门")
            seen_scores = {item["score"] for item in items}
            for candidate in candidates:
                item = _score_entry(candidate, labels[min(len(items) - 1, 2)])
                if not item or item["score"] in seen_scores:
                    continue
                items.append(item)
                seen_scores.add(item["score"])
                if len(items) >= 4:
                    break

    data["score_display_items"] = items[:4]
    data["handicap_line_label"] = _handicap_line_label(data.get("handicap_line"))
    data["handicap_initial_line_label"] = _handicap_line_label(data.get("handicap_initial_line"))
    data["handicap_recommended_side_label"] = _handicap_side_label(
        data.get("handicap_recommended_side"),
        data.get("handicap_line"),
    )
    data["handicap_pick_label"] = _handicap_pick_label(
        data.get("handicap_recommendation"),
        data.get("handicap_recommended_side"),
    )
    if (
        data.get("effective_action_source") != "review_model"
        and data.get("strategy_version") != "review_model_v1"
        and data.get("handicap_strategy_version") != "review_model_v1"
    ):
        data["handicap_strategy_name"] = HANDICAP_PRODUCTION_STRATEGY_NAME
        data["handicap_strategy_key"] = HANDICAP_TRANSPARENT_MARKET_STRATEGY_KEY
        data["handicap_strategy_metrics"] = HANDICAP_TRANSPARENT_MARKET_METRICS
    data["handicap_suggested_stake_pct"] = _handicap_suggested_stake_pct(data)
    handicap_reason = str(data.get("handicap_reason", "") or "")
    if handicap_reason:
        raw_current = f"当前盘口 {_safe_float(data.get('handicap_line')):+.3f}"
        raw_initial = f"初盘 {_safe_float(data.get('handicap_initial_line')):+.3f}"
        handicap_reason = handicap_reason.replace(raw_current, f"当前盘口 {data['handicap_line_label']}")
        handicap_reason = handicap_reason.replace(raw_initial, f"初盘 {data['handicap_initial_line_label']}")
    data["handicap_reason_display"] = handicap_reason
    current = dict(analysis) if analysis is not None else {}
    settled = bool(current.get("actual_result") or data.get("settled_at") or current.get("result_status") == "settled")
    current_quote = None
    unavailable_quote = False
    if current and not settled and not data["historical_analysis"]:
        kickoff_at = _normalized_kickoff_at(
            current.get("kickoff_at") or current.get("match_time"),
            issue=current.get("issue"),
            reference_time=current.get("collected_at") or data.get("created_at"),
        )
        summary = build_asian_handicap_summary_from_snapshots(
            list_odds_snapshots_for_match(str(data.get("match_id", "") or "")),
            kickoff_at=kickoff_at,
        )
        if not has_parseable_asian_handicap_summary(summary):
            summary = str(current.get("asian_handicap_summary", "") or "")
        if summary.startswith("500亚盘单公司 ") and has_parseable_asian_handicap_summary(summary):
            captured_at = summary.partition("快照时间=")[2].partition("；")[0].partition(";")[0] or current.get("collected_at", "")
            if _is_pre_match_capture(captured_at, kickoff_at):
                current_quote = extract_asian_handicap(summary)
            else:
                unavailable_quote = True
    valid_line = bool(_handicap_magnitude_label(data.get("handicap_line")))
    collected_at = str(current.get("collected_at", "") or "").replace("T", " ")
    created_at = str(data.get("handicap_predicted_at") or data.get("created_at") or "").replace("T", " ")
    changed_quote = bool(current_quote) and any(
        abs(_safe_float(data.get(saved)) - _safe_float(current_quote.get(collected))) > 1e-9
        for saved, collected in (
            ("handicap_line", "current_line"),
            ("handicap_home_odds", "current_home_odds"),
            ("handicap_away_odds", "current_away_odds"),
        )
    )
    stale = not settled and (not valid_line or unavailable_quote or bool(collected_at and created_at and created_at < collected_at and changed_quote))
    data["handicap_prediction_stale"] = stale
    data["handicap_display_line_title"] = "当前采集盘口" if stale else "预测使用盘口"
    data["handicap_display_line_label"] = data["handicap_line_label"]
    data["handicap_display_home_odds"] = data.get("handicap_home_odds")
    data["handicap_display_away_odds"] = data.get("handicap_away_odds")
    data["handicap_display_side_label"] = {"home": "主队", "away": "客队"}.get(data.get("handicap_recommended_side"), "暂无方向")
    data["handicap_display_bookmaker"] = ""
    if current_quote and (stale or not changed_quote):
        data["handicap_display_bookmaker"] = summary.partition("盘口公司=")[2].partition("；")[0].partition(";")[0]
    data["handicap_prediction_notice"] = ""
    if stale:
        data["handicap_display_side_label"] = "待重新预测"
        data["handicap_display_line_label"] = "盘口待补充"
        data["handicap_display_home_odds"] = None
        data["handicap_display_away_odds"] = None
        if current_quote:
            data["handicap_display_line_label"] = _handicap_line_label(current_quote["current_line"])
            data["handicap_display_home_odds"] = current_quote["current_home_odds"]
            data["handicap_display_away_odds"] = current_quote["current_away_odds"]
        data["handicap_prediction_notice"] = "旧预测盘口与当前采集报价不一致，请重新预测；当前展示采集报价，旧预测记录保留。" if current_quote else "旧预测盘口无效，当前缺少完整公司报价，请补充采集后重新预测。"
    if data["historical_analysis"]:
        data["handicap_display_line_title"] = "赛后采集盘口"
        data["handicap_prediction_notice"] = "赛后复盘分析，使用赛后采集资料；结算结果单独统计。"
    if data.get("effective_action_source") == "review_model" and not data.get("handicap_recommended_side"):
        data["handicap_prediction_stale"] = False
        data["handicap_line_label"] = ""
        data["handicap_display_side_label"] = "预测失败" if data.get("handicap_reason") else "未预测"
        data["handicap_prediction_notice"] = ""
    data["over_under_settlement_label"] = "未结算"
    score = str(current.get("actual_score", "") or "").replace(":", "-").replace("：", "-").split("-")
    if data.get("over_under_prediction_status") == "completed" and data.get("over_under_prediction") in {"over", "under"}:
        try:
            line = float(data["over_under_line"])
            if len(score) == 2 and all(part.strip().isdigit() for part in score) and line > 0 and (line * 4).is_integer():
                state = settlement_state(sum(map(int, score)), 0, -line, "home" if data["over_under_prediction"] == "over" else "away")
                data["over_under_settlement_label"] = {"full_win": "赢", "half_win": "赢半", "push": "走盘", "half_loss": "输半", "full_loss": "输"}[state]
        except (TypeError, ValueError):
            pass
    return data


def _summarize_top_picks(top_picks):
    settled = [pick for pick in top_picks if pick.get("is_settled")]
    hit_count = sum(1 for pick in settled if int(pick.get("handicap_hit") or pick.get("hit_recommendation") or 0))
    total = len(settled)
    return {
        "settled_count": total,
        "hit_count": hit_count,
        "miss_count": max(total - hit_count, 0),
        "hit_rate": (hit_count / total) if total else 0.0,
    }


def _historical_issues_before(issue: str = "") -> list[str]:
    issues = list_issues()
    if not issues:
        return []
    current_issue = str(issue or issues[0]).strip()
    if current_issue in issues:
        return issues[issues.index(current_issue) + 1 :]
    return issues[1:]


def _run_historical_settlement(issue: str = "", progress_callback=None) -> dict:
    issues = _historical_issues_before(issue)
    run_issues = list(reversed(issues))
    total_issues = len(issues)
    if not issues:
        message = "没有可结算的历史期号。"
        return {
            "issue_count": 0,
            "result_synced_count": 0,
            "settled_count": 0,
            "skipped_count": 0,
            "status_message": message,
            "task_message": message,
            "status_level": "info",
        }

    result_synced_count = 0
    settled_count = 0
    skipped_count = 0
    for index, historical_issue in enumerate(run_issues, start=1):
        if progress_callback is not None:
            progress_callback(
                total_items=total_issues,
                completed_items=index - 1,
                current_item_index=index,
                current_item_label=f"期号 {historical_issue}",
                current_step="历史赛果同步与重新预测结算",
                message=f"正在同步、预测并结算第 {index}/{total_issues} 个历史期号：{historical_issue}",
            )
        result = settle_issue_results(historical_issue, refresh_prediction=True)
        result_synced_count += int(result.get("result_synced_count", 0) or 0)
        settled_count += int(result.get("settled_count", 0) or 0)
        skipped_count += int(result.get("skipped_count", 0) or 0)

    message = (
        f"历史结算完成：共 {total_issues} 期，同步赛果 {result_synced_count} 场，"
        f"结算反馈 {settled_count} 场，跳过 {skipped_count} 场。"
    )
    status_level = "success" if skipped_count == 0 else "warning"
    if progress_callback is not None:
        progress_callback(
            total_items=total_issues,
            completed_items=total_issues,
            current_item_index=total_issues,
            current_item_label=f"期号 {run_issues[-1]}",
            current_step="历史结算完成",
            message=message,
            level=status_level,
        )
    return {
        "issue_count": total_issues,
        "result_synced_count": result_synced_count,
        "settled_count": settled_count,
        "skipped_count": skipped_count,
        "status_message": message,
        "task_message": message,
        "status_level": status_level,
    }


def _wants_async_json() -> bool:
    return request.headers.get("X-Requested-With") == "XMLHttpRequest"


def _task_progress_callback(
    task_id: str,
    *,
    total_items: int = 0,
    current_item_index: int = 0,
    current_item_label: str = "",
):
    def _callback(**payload):
        update_payload = {"status": "running", "level": "info"}
        if total_items > 0:
            update_payload["total_items"] = total_items
        if current_item_index > 0:
            update_payload["current_item_index"] = current_item_index
        if current_item_label:
            update_payload["current_item_label"] = current_item_label
        update_payload.update(payload)
        update_task(task_id, **update_payload)

    return _callback


def _start_background_task(
    *,
    kind: str,
    title: str,
    action,
    match_id: str = "",
    issue: str = "",
):
    task_id = create_task(kind, title, match_id=match_id, issue=issue)

    def _result_completion(result) -> tuple[str, str]:
        if not isinstance(result, dict):
            return "", "success"
        message = str(result.get("task_message") or result.get("status_message") or "")
        level = str(result.get("status_level", "success") or "success")
        return message, level

    def _runner():
        try:
            update_task(task_id, status="running", message="任务已开始", level="info")
            result = action(task_id)
            message, level = _result_completion(result)
            complete_task(task_id, message, level=level)
        except DatabaseWriteUnavailableError as exc:
            fail_task(task_id, str(exc))
        except Exception as exc:  # noqa: BLE001
            fail_task(task_id, f"操作失败：{exc}")

    Thread(target=_runner, daemon=True).start()
    return {
        "task_id": task_id,
        "status_url": url_for("task_status", task_id=task_id),
        "view_url": url_for("index", match_id=match_id, issue=issue, task_id=task_id),
        "complete_url": url_for("index", match_id=match_id, issue=issue),
    }


@app.route("/")
def index():
    _ensure_db_initialized()
    selected_match_id = request.args.get("match_id", "")
    selected_issue = request.args.get("issue", "")
    show_select_matches = request.args.get("select_matches", "").strip() == "1"
    active_task_id = request.args.get("task_id", "").strip()
    status_message = request.args.get("message", "").strip()
    status_level = request.args.get("level", "info").strip() or "info"
    db_status = get_database_status()

    matches = _decorate_collection_rows(list_matches_by_issue(selected_issue or None))
    if not matches:
        if db_status["read_only"]:
            if not status_message:
                status_message = db_status["message"]
                status_level = "warning"
        else:
            try:
                sync_matches()
                matches = _decorate_collection_rows(list_matches_by_issue(selected_issue or None))
            except DatabaseWriteUnavailableError as exc:
                db_status = get_database_status()
                status_message = status_message or str(exc)
                status_level = "error"
            except Exception as exc:  # noqa: BLE001
                status_message = status_message or f"同步当前对赛失败：{exc}"
                status_level = "error"

    issues = list_issues()

    if selected_issue and selected_issue not in issues:
        selected_issue = issues[0] if issues else ""
        matches = _decorate_collection_rows(list_matches_by_issue(selected_issue or None))

    if not selected_issue and issues:
        selected_issue = issues[0]
        matches = _decorate_collection_rows(list_matches_by_issue(selected_issue))

    available_match_ids = {match["match_id"] for match in matches}
    if matches and selected_match_id not in available_match_ids:
        selected_match_id = matches[0]["match_id"]

    current = (
        _decorate_collection_row(get_match_analysis(selected_match_id))
        if selected_match_id
        else None
    )
    prediction_runs = list_prediction_runs(selected_match_id, limit=1) if selected_match_id else []
    prediction_runs = [_decorate_prediction_run(row, current) for row in prediction_runs]
    latest_prediction = prediction_runs[0] if prediction_runs else None
    canonical_prediction = _decorate_prediction_run(
        get_canonical_prediction_run(selected_match_id)
    ) if selected_match_id else None
    canonical_feedback = (
        get_feedback_log(int(canonical_prediction["run_id"]))
        if canonical_prediction is not None
        else None
    )
    failed_predictions = []
    unsettled_matches = []
    for match in matches:
        actual_result = str(match.get("actual_result", "") or "").strip()
        match_id = str(match.get("match_id", "") or "").strip()
        prediction = (
            canonical_prediction
            if match_id == selected_match_id
            else get_canonical_prediction_run(match_id)
        )
        prediction_data = dict(prediction or {})
        aborted = match.get("aborted_prediction_market")
        failed_markets = []
        if aborted == "wdl" or (
            prediction_data.get("llm_review_status") == "failed" and not prediction_data.get("recommended_outcome")
        ):
            failed_markets.append("胜平负")
        if aborted == "handicap" or (
            prediction_data.get("effective_action_source") == "review_model"
            and not prediction_data.get("handicap_recommended_side")
            and prediction_data.get("handicap_reason")
        ):
            failed_markets.append("让球")
        if prediction_data.get("over_under_prediction_status") == "failed":
            failed_markets.append("大小球")
        if failed_markets:
            failed_predictions.append({"match": match, "markets": "、".join(failed_markets)})
        feedback = (
            canonical_feedback
            if match_id == selected_match_id
            else get_feedback_log(int(prediction["run_id"]))
        ) if prediction is not None else None
        feedback_data = dict(feedback) if feedback is not None else {}
        if (
            match["collection_status"] != "failed"
            and feedback_data.get("actual_result") not in {"home", "draw", "away"}
        ):
            reasons = []
            if actual_result not in {"home", "draw", "away"}:
                reasons.append("缺少赛果")
            if prediction is None:
                reasons.append("缺少可结算预测")
            unsettled_matches.append({
                "match_id": match_id,
                "label": f"{match.get('match_no', '')}. {match.get('home_team', '')} vs {match.get('away_team', '')}",
                "reason": "；".join(reasons) if reasons else "缺少结算反馈",
            })
        if actual_result not in {"home", "draw", "away"} or prediction is None:
            continue
        if (
            prediction_data.get("strategy_version") == REVIEW_MODEL_POST_MATCH_STRATEGY_VERSION
            or prediction_data.get("handicap_strategy_version") == REVIEW_MODEL_POST_MATCH_STRATEGY_VERSION
        ):
            match["prediction_miss_label"] = "赛后复盘"
            continue
        wdl_missed = (
            prediction_data.get("recommended_outcome") in {"home", "draw", "away"}
            and feedback_data.get("hit_recommendation") is not None
            and not int(feedback_data["hit_recommendation"] or 0)
        )
        side = "" if prediction_data.get("handicap_post_match") else prediction_data.get("handicap_recommended_side")
        state = str(feedback_data.get("handicap_settlement_state") or "")
        handicap_missed = side in {"home", "away"} and state in {"half_loss", "full_loss"}
        if side in {"home", "away"} and not state:
            handicap_actual_result = feedback_data.get("handicap_actual_result")
            handicap_missed = handicap_actual_result in {"home", "away"} and handicap_actual_result != side
        match["prediction_miss_label"] = (
            "全输" if wdl_missed and handicap_missed else
            "胜平负未命中" if wdl_missed else
            "让球盘未命中" if handicap_missed else ""
        )
    selectable_matches = []
    selectable_error = ""
    if show_select_matches and not db_status["read_only"]:
        try:
            selectable_matches = list_selectable_matches(selected_issue)
        except Exception as exc:  # noqa: BLE001
            selectable_error = f"读取可选对赛失败：{exc}"

    stats = get_collection_stats(selected_issue or None)
    stats = dict(stats)
    stats["collection_issue_analyses"] = sum(
        1
        for match in matches
        if match["collection_status"] == "failed"
    )
    collection_issue_matches = [
        {
            "label": f"{match.get('match_no', '')}. {match.get('home_team', '')} vs {match.get('away_team', '')}",
            "reason": match.get("collection_failure_reason", ""),
        }
        for match in matches
        if match["collection_status"] == "failed"
    ]
    review_model_unreviewed_matches = [
        {
            "label": f"{match.get('match_no', '')}. {match.get('home_team', '')} vs {match.get('away_team', '')}",
            "reason": match.get("collection_failure_reason", ""),
        }
        for match in matches
        if match["collection_status"] == "unreviewed"
    ]
    review_model_feedback_summary = get_feedback_summary(
        issues=_historical_issues_before(selected_issue),
        current_strategy_only=False,
        include_historical_review=True,
    )
    prediction_result_summary = get_feedback_summary(selected_issue or None)
    # Current predictions only measure hits; legacy Top 3 betting picks are hidden.
    top_picks = []
    top_picks_summary = _summarize_top_picks(top_picks)
    if db_status["message"] and not status_message:
        status_message = db_status["message"]
        status_level = db_status.get("level", "info")

    return render_template(
        "index.html",
        matches=matches,
        current=current,
        sections=build_sections(current),
        latest_prediction=latest_prediction,
        canonical_prediction=canonical_prediction,
        canonical_feedback=canonical_feedback,
        prediction_runs=prediction_runs,
        selected_match_id=selected_match_id,
        selected_issue=selected_issue,
        available_match_ids=available_match_ids,
        issues=issues,
        stats=stats,
        failed_predictions=failed_predictions,
        unsettled_matches=unsettled_matches,
        collection_issue_matches=collection_issue_matches,
        review_model_feedback_summary=review_model_feedback_summary,
        review_model_unreviewed_matches=review_model_unreviewed_matches,
        prediction_result_summary=prediction_result_summary,
        db_status=db_status,
        status_message=status_message,
        status_level=status_level,
        active_task_id=active_task_id,
        show_select_matches=show_select_matches,
        selectable_matches=selectable_matches,
        selectable_error=selectable_error,
        top_picks=top_picks,
        top_picks_summary=top_picks_summary,
        app_version=APP_VERSION,
    )


@app.route("/sync", methods=["GET", "POST"])
def sync_view():
    _ensure_db_initialized()
    if request.method == "GET":
        return _index_redirect(
            message="`/sync` 是表单动作路由，请从首页按钮触发同步。",
            level="info",
        )

    return _run_action(lambda: sync_matches(return_details=True))


@app.post("/sync-issue")
def sync_issue_view():
    _ensure_db_initialized()
    issue = request.form.get("manual_issue", "").strip()
    return _run_action(
        lambda: sync_issue_matches(issue, return_details=True),
        issue=issue,
    )


@app.post("/sync-finished-date")
def sync_finished_date_view():
    _ensure_db_initialized()
    match_date = request.form.get("finished_date", "").strip()
    try:
        result = sync_finished_date_matches(match_date, return_details=True)
    except DatabaseWriteUnavailableError as exc:
        return _index_redirect(message=str(exc), level="error")
    except Exception as exc:  # noqa: BLE001
        return _index_redirect(message=f"操作失败：{exc}", level="error")
    return _index_redirect(
        issue=str(result.get("issue", "") if isinstance(result, dict) else ""),
        message=str(result.get("status_message", "") if isinstance(result, dict) else ""),
        level=str(result.get("status_level", "info") if isinstance(result, dict) else "info"),
    )


@app.post("/select-matches")
def select_matches_view():
    _ensure_db_initialized()
    issue = request.form.get("issue", "").strip()
    selected_match_ids = request.form.getlist("selected_match_ids")
    result = add_selectable_matches(
        selected_match_ids,
        issue=issue,
        return_details=True,
    )
    matches = result.get("matches", []) if isinstance(result, dict) else []
    match_id = str(matches[0].get("match_id", "") if matches else request.form.get("match_id", "")).strip()
    return _index_redirect(
        match_id=match_id,
        issue=str(result.get("issue", issue) if isinstance(result, dict) else issue),
        message=str(result.get("status_message", "") if isinstance(result, dict) else ""),
        level=str(result.get("status_level", "info") if isinstance(result, dict) else "info"),
    )


@app.post("/select-matches/<match_id>/delete")
def delete_selectable_match_view(match_id: str):
    _ensure_db_initialized()
    issue = request.form.get("issue", "").strip()
    current_match_id = request.form.get("current_match_id", "").strip()
    result = remove_selectable_match(match_id, issue=issue, return_details=True)
    next_match_id = "" if current_match_id == match_id else current_match_id
    return _index_redirect(
        match_id=next_match_id,
        issue=str(result.get("issue", issue) if isinstance(result, dict) else issue),
        message=str(result.get("status_message", "") if isinstance(result, dict) else ""),
        level=str(result.get("status_level", "info") if isinstance(result, dict) else "info"),
    )


@app.post("/matches/delete")
def delete_matches_view():
    _ensure_db_initialized()
    issue = request.form.get("issue", "").strip()
    current_match_id = request.form.get("current_match_id", "").strip()
    selected_match_ids = _selected_match_ids_from_form()
    result = remove_matches(selected_match_ids, issue=issue, return_details=True)
    next_match_id = "" if current_match_id in selected_match_ids else current_match_id
    return _index_redirect(
        match_id=next_match_id,
        issue=str(result.get("issue", issue) if isinstance(result, dict) else issue),
        message=str(result.get("status_message", "") if isinstance(result, dict) else ""),
        level=str(result.get("status_level", "info") if isinstance(result, dict) else "info"),
    )


@app.post("/matches/delete-current-issue")
def delete_current_issue_view():
    _ensure_db_initialized()
    issue = request.form.get("issue", "").strip()
    current_match_id = request.form.get("current_match_id", "").strip()
    if not issue:
        return _index_redirect(
            match_id=current_match_id,
            message="请先选择要删除的期号。",
            level="warning",
        )

    match_ids = []
    seen = set()
    for match in list_matches_by_issue(issue):
        match_id = str(match["match_id"] or "").strip()
        if match_id and match_id not in seen:
            match_ids.append(match_id)
            seen.add(match_id)
    if not match_ids:
        return _index_redirect(
            issue=issue,
            message=f"未删除：当前期 {issue} 没有对赛。",
            level="warning",
        )

    result = remove_matches(match_ids, issue=issue, return_details=True)
    deleted_count = int(result.get("deleted_count", 0) if isinstance(result, dict) else result)
    status_message = (
        f"已删除当前期 {issue} 对赛 {deleted_count} 场及关联数据。"
        if deleted_count
        else str(result.get("status_message", "") if isinstance(result, dict) else "")
    )
    status_level = "success" if deleted_count else str(
        result.get("status_level", "warning") if isinstance(result, dict) else "warning"
    )
    return _index_redirect(
        match_id="" if current_match_id in match_ids else current_match_id,
        message=status_message,
        level=status_level,
    )


@app.get("/tasks/<task_id>")
def task_status(task_id: str):
    task = get_task(task_id)
    if task is None:
        return jsonify({"error": "任务不存在"}), 404
    return jsonify(task)


@app.post("/collect/<match_id>")
def collect_single(match_id: str):
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    if _wants_async_json():
        payload = _start_background_task(
            kind="collect-single",
            title="采集当前对赛",
            match_id=match_id,
            issue=issue,
            action=lambda task_id: collect_match(
                match_id,
                progress_callback=_task_progress_callback(
                    task_id,
                    total_items=1,
                    current_item_index=1,
                ),
            ),
        )
        return jsonify(payload)
    return _run_action(
        lambda: collect_match(match_id),
        match_id=match_id,
        issue=issue,
    )


@app.post("/collect-all")
def collect_all():
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    match_id = request.form.get("match_id", "")
    selected_match_ids = _selected_match_ids_from_form()
    if _wants_async_json():
        payload = _start_background_task(
            kind="collect-all",
            title="采集勾选对赛" if selected_match_ids else "采集全部对赛",
            match_id=match_id,
            issue=issue,
            action=lambda task_id: collect_all_matches(
                issue or None,
                progress_callback=_task_progress_callback(task_id),
                return_details=True,
                match_ids=selected_match_ids or None,
            ),
        )
        return jsonify(payload)
    return _run_action(
        lambda: collect_all_matches(
            issue or None,
            return_details=True,
            match_ids=selected_match_ids or None,
        ),
        match_id=match_id,
        issue=issue,
    )


@app.post("/predict/<match_id>")
@app.post("/predict/<match_id>/<any(handicap,over_under):market>")
def predict_single(match_id: str, market: str = ""):
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    predict = partial(predict_match_market, match_id, market) if market else partial(
        predict_match, match_id, ensure_collected=False,
    )
    if _wants_async_json():
        payload = _start_background_task(
            kind="predict-single",
            title="预测当前对赛" + {"handicap": "让球", "over_under": "大小球"}.get(market, ""),
            match_id=match_id,
            issue=issue,
            action=lambda task_id: predict(
                progress_callback=_task_progress_callback(
                    task_id,
                    total_items=1,
                    current_item_index=1,
                ),
            ),
        )
        return jsonify(payload)
    return _run_action(predict, match_id=match_id, issue=issue)


def _predict_issue_and_refresh_top_picks(
    issue: str | None,
    *,
    progress_callback=None,
    match_ids: list[str] | None = None,
):
    result = predict_issue(
        issue or None,
        ensure_collected=False,
        progress_callback=progress_callback,
        match_ids=match_ids,
        parallel_matches=True,
    )
    return result


@app.post("/predict-all")
def predict_all():
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    match_id = request.form.get("match_id", "")
    selected_match_ids = _selected_match_ids_from_form()
    if _wants_async_json():
        payload = _start_background_task(
            kind="predict-all",
            title="预测勾选对赛" if selected_match_ids else "预测当前期全部对赛",
            match_id=match_id,
            issue=issue,
            action=lambda task_id: _predict_issue_and_refresh_top_picks(
                issue,
                progress_callback=_task_progress_callback(task_id),
                match_ids=selected_match_ids or None,
            ),
        )
        return jsonify(payload)
    return _run_action(
        lambda: _predict_issue_and_refresh_top_picks(
            issue,
            match_ids=selected_match_ids or None,
        ),
        match_id=match_id,
        issue=issue,
    )


@app.post("/settle-all")
def settle_all():
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    match_id = request.form.get("match_id", "")
    selected_match_ids = _selected_match_ids_from_form()
    if _wants_async_json():
        payload = _start_background_task(
            kind="settle-all",
            title="同步并结算勾选对赛" if selected_match_ids else "同步赛果并结算当前期",
            match_id=match_id,
            issue=issue,
            action=lambda task_id: settle_issue_results(
                issue or None,
                progress_callback=_task_progress_callback(task_id),
                match_ids=selected_match_ids or None,
            ),
        )
        return jsonify(payload)
    return _run_action(
        lambda: settle_issue_results(
            issue or None,
            match_ids=selected_match_ids or None,
        ),
        match_id=match_id,
        issue=issue,
    )




@app.post("/history/settle")
def history_settle():
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    match_id = request.form.get("match_id", "")
    if _wants_async_json():
        payload = _start_background_task(
            kind="history-settle",
            title="结算历史赛果",
            match_id=match_id,
            issue=issue,
            action=lambda task_id: _run_historical_settlement(
                issue,
                progress_callback=_task_progress_callback(task_id),
            ),
        )
        return jsonify(payload)
    return _run_action(
        lambda: _run_historical_settlement(issue),
        match_id=match_id,
        issue=issue,
    )


@app.post("/settle/<match_id>")
def settle_single(match_id: str):
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    if _wants_async_json():
        payload = _start_background_task(
            kind="settle-single",
            title="同步赛果并结算当前场次",
            match_id=match_id,
            issue=issue,
            action=lambda task_id: settle_match_result(
                match_id,
                progress_callback=_task_progress_callback(
                    task_id,
                    total_items=1,
                    current_item_index=1,
                ),
            ),
        )
        return jsonify(payload)
    return _run_action(
        lambda: settle_match_result(match_id),
        match_id=match_id,
        issue=issue,
    )


@app.post("/feedback/<match_id>")
def save_feedback(match_id: str):
    _ensure_db_initialized()
    issue = request.form.get("issue", "")
    run_id = int(request.form.get("run_id", "0") or 0)
    roi_text = request.form.get("roi_delta", "").strip()
    roi_delta = float(roi_text) if roi_text else None
    return _run_action(
        lambda: record_feedback(
            prediction_run_id=run_id,
            match_id=match_id,
            actual_result=request.form.get("actual_result", "").strip(),
            actual_score=request.form.get("actual_score", "").strip(),
            roi_delta=roi_delta,
            notes=request.form.get("notes", "").strip(),
        ),
        match_id=match_id,
        issue=issue,
    )


@app.route("/config")
def config_page():
    _ensure_db_initialized()
    config = load_env_config()
    config["COLLECTION_REVIEW_REASONING_EFFORT"] = get_review_reasoning_effort(
        config.get("COLLECTION_REVIEW_REASONING_EFFORT", "")
    )
    return render_template("config.html", config=config)


@app.post("/config/save")
def config_save():
    config = load_env_config()
    for key in LEGACY_MODEL_KEYS:
        config.pop(key, None)
    for key in CONFIG_FORM_KEYS:
        if key in CONFIG_BOOLEAN_KEYS:
            config[key] = "true" if request.form.get(key, "").strip() else "false"
        elif key in request.form:
            config[key] = request.form[key].strip()
    config["COLLECTION_REVIEW_REASONING_EFFORT"] = get_review_reasoning_effort(
        config.get("COLLECTION_REVIEW_REASONING_EFFORT", "")
    )
    save_env_config(config)
    reload_env_to_os()
    return redirect(url_for("config_page"))


@app.post("/config/test-openai")
def config_test_openai():
    base_url = request.form.get("base_url", "").strip()
    api_key = request.form.get("api_key", "").strip()
    model = request.form.get("model", "").strip()
    result = test_openai_api(base_url, api_key, model)
    return jsonify(result)


@app.post("/config/test-collection")
def config_test_collection():
    base_url = request.form.get("base_url", "").strip()
    api_key = request.form.get("api_key", "").strip()
    model = request.form.get("model", "").strip()
    max_tokens = request.form.get("max_tokens", "").strip()
    reasoning_effort = request.form.get("reasoning_effort", "").strip()
    result = test_collection_api(
        base_url, api_key, model, max_tokens=max_tokens, reasoning_effort=reasoning_effort
    )
    return jsonify(result)


def main() -> None:
    try:
        init_db()
    except DatabaseWriteUnavailableError as exc:
        print(f"[warn] {exc}")
    reload_env_to_os()
    debug = os.getenv("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes"}
    try:
        port = int(os.getenv("FOOTBALL_APP_PORT", "5050"))
    except ValueError:
        port = 5050
    app.run(
        host="127.0.0.1",
        port=port,
        debug=debug,
        use_reloader=debug,
        threaded=True,
    )


if __name__ == "__main__":
    main()
