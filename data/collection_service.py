import json
import os
import re
import sqlite3
import statistics
from datetime import datetime, timedelta
from threading import Lock
from typing import Any, Mapping
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from collection_repository import (
    delete_custom_match,
    delete_matches,
    get_collection_stats,
    get_latest_issue,
    get_match,
    get_match_analysis,
    has_historical_head_to_head_summary,
    init_db,
    list_issues,
    list_matches,
    list_matches_by_issue,
    list_odds_snapshots_for_match,
    save_analysis,
    save_feature_snapshot,
    save_failed_analysis,
    save_odds_snapshots,
    serialized_match_operation,
    serialize_match,
    update_match_kickoff_at,
    upsert_matches,
)
from collection_strategy import DIMENSION_FIELDS, apply_unified_collection_strategy
from config_service import request_openai_compatible_chat
from feature_engine import _handicap_line_to_float, build_feature_snapshot, extract_asian_handicap, format_handicap_magnitude
from playwright_cli_client import collection_browser_session
from source_500_client import (
    _browser_state_file,
    LIVE_SELECTABLE_URL,
    fetch_current_matches,
    fetch_html,
    fetch_html_batch,
    fetch_issue_matches,
    fetch_live_selectable_matches,
    resolve_scraper_backend,
)
from source_lineup_client import build_failure_notes, supplement_injury_or_lineup_notes
from source_supplement_client import supplement_match_data
from team_name_aliases import resolve_team_aliases


LIANSAI_BASE_URL = "https://liansai.500.com"
_JIFEN_CANDIDATES_CACHE: dict[str, list[tuple[str, str]]] = {}
_JIFEN_TABLE_CACHE: dict[str, dict[str, dict[str, str]]] = {}
_TEAM_LEAGUE_CACHE: dict[str, dict[str, str]] = {}
_LIVE_BACKFILL_LOCK = Lock()


def _env_flag(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


FIELD_GROUPS = [
    (
        "基础信息",
        [
            "match_id",
            "issue",
            "league",
            "match_no",
            "match_time",
            "home_team",
            "away_team",
            "source_match_url",
            "shuju_url",
            "ouzhi_url",
            "touzhu_url",
            "yazhi_url",
            "sync_time",
            "collected_at",
        ],
    ),
    (
        "维度一：基础实力",
        [
            "elo_home",
            "elo_away",
            "market_value_summary",
            "recent_form_home",
            "recent_form_away",
            "home_away_form",
        ],
    ),
    (
        "维度二：近期动态",
        [
            "head_to_head_summary",
            "injury_or_lineup_notes",
            "motivation_or_schedule_notes",
        ],
    ),
    (
        "维度三：市场数据",
        [
            "european_odds_movement_summary",
            "asian_handicap_summary",
            "betting_ratio_summary",
            "over_under_summary",
        ],
    ),
    (
        "来源与备注",
        ["media_source_links", "collected_sources", "collection_quality_summary", "remarks"],
    ),
]

FIELD_LABELS = {
    "match_id": "match_id",
    "issue": "期号",
    "league": "赛事",
    "match_no": "序号",
    "match_time": "比赛时间",
    "home_team": "主队",
    "away_team": "客队",
    "source_match_url": "胜负彩页",
    "shuju_url": "数据分析页",
    "ouzhi_url": "欧指页",
    "touzhu_url": "投注页",
    "yazhi_url": "亚盘页",
    "sync_time": "列表同步时间",
    "collected_at": "采集时间",
    "elo_home": "主队 Elo/实力代理",
    "elo_away": "客队 Elo/实力代理",
    "market_value_summary": "球队球员身价",
    "recent_form_home": "主队近期状态",
    "recent_form_away": "客队近期状态",
    "home_away_form": "主客场表现",
    "head_to_head_summary": "交锋记录",
    "injury_or_lineup_notes": "伤停/阵容",
    "motivation_or_schedule_notes": "战意/赛程",
    "european_odds_movement_summary": "欧赔变化",
    "asian_handicap_summary": "让球亚盘变化",
    "over_under_summary": "大小球盘口",
    "betting_ratio_summary": "投注比",
    "media_source_links": "来源链接",
    "collected_sources": "采集来源",
    "collection_quality_summary": "采集策略与质量",
    "remarks": "备注",
}

REQUIRED_DIMENSION_TITLES = (
    "维度一：基础实力",
    "维度二：近期动态",
    "维度三：市场数据",
)
COLLECTION_FAILURE_PREFIX = "采集失败："
MISSING_DIMENSION_PREFIX = f"{COLLECTION_FAILURE_PREFIX}缺少采集维度："
SUMMARY_REVIEW_FAILURE_PREFIX = f"{COLLECTION_FAILURE_PREFIX}摘要模型复核"
COLLECTION_PLACEHOLDER_TEXTS = (
    "未在公开来源中命中预计首发",
    "外部公开来源补采未命中",
    "伤停/阵容补采失败",
    "collection note",
    "user_daily_quota_exhausted",
    "quota_exhausted",
    "quota_limit",
)
# 这些值表示"真实无数据"而非"采集失败"，不应被当作缺失维度
LEGITIMATE_EMPTY_TEXTS = (
    "双方暂无交战历史",
    "当前页面未列出明确伤停名单",
    "页面含预计阵容模块，可结合临场信息再人工复核伤停",
)
OPTIONAL_DIMENSION_FIELDS = {
    "elo_home",
    "elo_away",
    "market_value_summary",
    "betting_ratio_summary",
    "betting_heat_summary",
    "injury_or_lineup_notes",
    "head_to_head_summary",
    "over_under_summary",
}
BATCH_FAST_MODE_RETRY_FIELDS = ("elo_home", "elo_away", "market_value_summary")
ASIAN_HANDICAP_REQUIRED_FIELD = "asian_handicap_summary"
ASIAN_HANDICAP_SUMMARY_PATTERN = re.compile(
    r"初盘\s*([0-9.]+)\s*/\s*(.+?)\s*/\s*([0-9.]+)\s*->\s*即时\s*([0-9.]+)\s*/\s*(.+?)\s*/\s*([0-9.]+)(?=\s*(?:[;；]|$))"
)
HANDICAP_LINE_TOKENS = (
    "平",
    "半",
    "一",
    "两",
    "三",
    "球",
    "受",
)


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def unique_non_empty(values: list[str]) -> list[str]:
    seen = set()
    results = []
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        results.append(text)
    return results


def has_parseable_asian_handicap_summary(summary: str) -> bool:
    text = normalize_text(summary)
    match = ASIAN_HANDICAP_SUMMARY_PATTERN.search(text)
    if not match:
        return False
    _init_home, init_line, _init_away, _cur_home, cur_line, _cur_away = match.groups()
    chinese_part = r"(?:平手|平|半球|半|球半|[一二两三四五六七八九十](?:球)?半?)"
    line_pattern = (
        r"(?:(?:主队)?(?:受让?|让)?[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+(?:\.\d+)?)?|"
        rf"(?:主队)?(?:受让?|让)?{chinese_part}(?:/{chinese_part})?)"
    )
    if not all(re.fullmatch(line_pattern, line.replace(" ", "")) for line in (init_line, cur_line)):
        return False
    handicap = extract_asian_handicap(text)
    if not all(format_handicap_magnitude(handicap.get(key)) for key in ("initial_line", "current_line")):
        return False
    return (
        float(handicap.get("initial_home_odds") or 0) > 0
        and float(handicap.get("initial_away_odds") or 0) > 0
        and float(handicap.get("current_home_odds") or 0) > 0
        and float(handicap.get("current_away_odds") or 0) > 0
    )


def has_parseable_home_away_form(summary: str) -> bool:
    text = normalize_text(summary)
    home_text, separator, away_text = text.partition("客场")
    record_pattern = re.compile(
        r"\d+\s*胜\s*\d+\s*平\s*\d+\s*负.*?进\s*\d+\s*球?.*?失\s*\d+",
    )
    return (
        bool(separator)
        and "主场" in home_text
        and bool(record_pattern.search(home_text))
        and bool(record_pattern.search(away_text))
    )


def has_valid_prematch_head_to_head_summary(summary: str, kickoff_at: str) -> bool:
    text = normalize_text(summary)
    if not text or "交锋" not in text:
        return False
    match_dates = re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", text)
    has_summary = bool(
        re.search(
            r"(?:双方)?近\s*\d+\s*次交锋.*?\d+\s*胜\s*\d+\s*平\s*\d+\s*负.*?进\s*\d+\s*球.*?失\s*\d+\s*球",
            text,
        )
    )
    if not match_dates:
        return has_summary
    try:
        kickoff = datetime.fromisoformat(normalize_text(kickoff_at))
        parsed_dates = [datetime.fromisoformat(value) for value in match_dates]
    except ValueError:
        return has_summary
    if any(match_date.date() >= kickoff.date() for match_date in parsed_dates):
        return False
    without_dates = re.sub(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", "", text)
    return bool(re.search(r"(?<!\d)\d{1,2}\s*[-:：]\s*\d{1,2}(?!\d)", without_dates))


def _is_parseable_handicap_line(line: str) -> bool:
    text = normalize_text(line)
    if not text:
        return False
    if re.search(r"[+-]?\d+(?:\.\d+)?", text):
        return True
    return any(token in text for token in HANDICAP_LINE_TOKENS)


def unique_link_items(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen = set()
    results = []
    for label, url in items:
        clean_url = normalize_text(url)
        if not clean_url or clean_url in seen:
            continue
        seen.add(clean_url)
        results.append((normalize_text(label), clean_url))
    return results


def split_lines(value: str) -> list[str]:
    return [line for line in unique_non_empty((value or "").splitlines()) if line]


def _has_field(data: Mapping[str, Any], field: str) -> bool:
    try:
        keys = data.keys()
    except Exception:  # noqa: BLE001
        try:
            data[field]
            return True
        except Exception:  # noqa: BLE001
            return False
    return field in keys


def _field_value(data: Mapping[str, Any] | None, field: str, default: Any = "") -> Any:
    if data is None:
        return default
    try:
        value = data[field]
    except Exception:  # noqa: BLE001
        return default
    return default if value is None else value


def required_dimension_fields() -> list[tuple[str, str, str]]:
    fields: list[tuple[str, str, str]] = []
    for title, group_fields in FIELD_GROUPS:
        if title not in REQUIRED_DIMENSION_TITLES:
            continue
        for field in group_fields:
            fields.append((title, field, FIELD_LABELS.get(field, field)))
    return fields


def get_missing_required_dimensions(data: Mapping[str, Any] | None) -> list[str]:
    if data is None:
        return []

    missing: list[str] = []
    field_labels = {
        field: f"{title}/{label}"
        for title, field, label in required_dimension_fields()
    }
    for title, field, label in required_dimension_fields():
        if field in OPTIONAL_DIMENSION_FIELDS:
            continue
        value = normalize_text(str(_field_value(data, field, "") or ""))
        if not value:
            missing.append(f"{title}/{label}")
        elif any(token in value for token in COLLECTION_PLACEHOLDER_TEXTS):
            missing.append(f"{title}/{label}")
        elif any(value == token for token in LEGITIMATE_EMPTY_TEXTS):
            # 合法的空数据（如"双方暂无交战历史"），不算缺失
            pass
        elif field == "home_away_form" and not has_parseable_home_away_form(value):
            missing.append(f"{title}/{label}")
        elif field == ASIAN_HANDICAP_REQUIRED_FIELD and not has_parseable_asian_handicap_summary(value):
            missing.append(f"{title}/{label}")
        elif field == "head_to_head_summary":
            kickoff_at = normalize_text(str(_field_value(data, "kickoff_at", _field_value(data, "match_time", "")) or ""))
            if not has_valid_prematch_head_to_head_summary(value, kickoff_at):
                missing.append(f"{title}/{label}")

    for line in split_lines(str(_field_value(data, "collection_quality_summary", "") or "")):
        if "status=missing" not in line:
            continue
        field_part = line.split(":", 1)[0].rsplit(".", 1)[-1]
        if field_part in OPTIONAL_DIMENSION_FIELDS:
            continue
        label = field_labels.get(field_part)
        if label and label not in missing:
            missing.append(label)
    kickoff_at = _field_value(data, "kickoff_at", "") or _field_value(data, "match_time", "")
    if has_historical_head_to_head_summary(
        _field_value(data, "head_to_head_summary", ""), kickoff_at,
    ):
        missing = [label for label in missing if label != field_labels["home_away_form"]]
    return missing


def get_collection_quality_missing_dimensions(data: Mapping[str, Any] | None) -> list[str]:
    if data is None:
        return []
    field_labels = {
        field: f"{title}/{label}"
        for title, field, label in required_dimension_fields()
    }
    missing: list[str] = []
    for line in split_lines(str(_field_value(data, "collection_quality_summary", "") or "")):
        if "status=missing" not in line:
            continue
        field_part = line.split(":", 1)[0].rsplit(".", 1)[-1]
        if field_part in {"betting_ratio_summary", "betting_heat_summary"}:
            continue
        label = field_labels.get(field_part)
        if label and label not in missing:
            missing.append(label)
    return missing


def has_required_dimension_payload(data: Mapping[str, Any] | None) -> bool:
    if data is None:
        return False
    return any(_has_field(data, field) for _title, field, _label in required_dimension_fields())


def summarize_issue_entries(entries: list[dict[str, Any]], limit: int = 5) -> str:
    parts = []
    for entry in entries[:limit]:
        label = str(entry.get("match_label") or entry.get("match_id") or "").strip()
        reason = str(entry.get("reason") or "").strip()
        if label and reason:
            parts.append(f"{label}（{reason}）")
        elif label:
            parts.append(label)
        elif reason:
            parts.append(reason)
    if len(entries) > limit:
        parts.append(f"等 {len(entries)} 场")
    return "；".join(parts)


def format_missing_required_dimensions(missing: list[str], limit: int = 8) -> str:
    if not missing:
        return ""
    visible = missing[:limit]
    suffix = f" 等 {len(missing)} 项" if len(missing) > limit else ""
    return "、".join(visible) + suffix


def missing_dimension_fields(missing: list[str]) -> list[str]:
    labels_to_fields = {
        f"{title}/{label}": field
        for title, field, label in required_dimension_fields()
    }
    fields: list[str] = []
    for item in missing:
        field = labels_to_fields.get(item)
        if field:
            fields.append(field)
    return fields


def preserve_existing_valid_collection_fields(
    existing: Mapping[str, Any] | None,
    current: dict[str, Any],
    *,
    kickoff_at: str = "",
) -> list[str]:
    """Keep prior valid values when a refresh only returns an incomplete payload."""
    if existing is None:
        return []

    existing_data = dict(existing)
    if not normalize_text(str(existing_data.get("kickoff_at", "") or "")):
        existing_data["kickoff_at"] = (
            current.get("kickoff_at") or kickoff_at or existing_data.get("match_time", "")
        )

    existing_missing = set(
        missing_dimension_fields(get_missing_required_dimensions(existing_data))
    )
    current_missing = set(
        missing_dimension_fields(get_missing_required_dimensions(current))
    )
    restored: list[str] = []

    for field in sorted(current_missing - existing_missing):
        previous_value = _field_value(existing_data, field, "")
        if normalize_text(str(previous_value or "")):
            current[field] = previous_value
            restored.append(field)

    for field in sorted(OPTIONAL_DIMENSION_FIELDS):
        if field not in current or field in restored:
            continue
        current_value = normalize_text(str(current.get(field, "") or ""))
        current_is_usable = bool(current_value) and not any(
            token in current_value for token in COLLECTION_PLACEHOLDER_TEXTS
        )
        if current_is_usable:
            continue
        previous_value = _field_value(existing_data, field, "")
        previous_text = normalize_text(str(previous_value or ""))
        if not previous_text or any(
            token in previous_text for token in COLLECTION_PLACEHOLDER_TEXTS
        ):
            continue
        current[field] = previous_value
        restored.append(field)

    return restored


def collected_match_data(row: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return only match identity and collected dimension data."""
    base_fields = (
        "match_id",
        "issue",
        "league",
        "match_no",
        "match_time",
        "kickoff_at",
        "home_team",
        "away_team",
    )
    dimension_fields = [
        field
        for title, fields in FIELD_GROUPS
        if title in REQUIRED_DIMENSION_TITLES
        for field in fields
    ]
    allowed_fields = (*base_fields, *dimension_fields, "over_under_summary")
    return {
        field: _field_value(row, field, "")
        for field in allowed_fields
    }


def _summary_review_dimension_fields() -> list[dict[str, Any]]:
    return [
        {
            "name": field,
            "label": label,
            "dimension": title,
            "required": field not in OPTIONAL_DIMENSION_FIELDS,
        }
        for title, field, label in required_dimension_fields()
    ]


def review_collected_match_data(
    match: Mapping[str, Any] | None,
    analysis: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Ask the configured summary model to identify missing collected fields."""
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL_RESEARCH", "").strip()
    if not any((base_url, api_key, model)):
        return {"status": "skipped", "missing_fields": [], "reason": "摘要模型未配置"}
    if not all((base_url, api_key, model)):
        return {
            "status": "failed",
            "missing_fields": [],
            "reason": "摘要模型配置不完整（Base URL、API Key、Model）",
        }

    combined = dict(match or {})
    combined.update(dict(analysis or {}))
    data = collected_match_data(combined)
    fields = _summary_review_dimension_fields()
    field_data = [
        {
            **item,
            "value": data.get(item["name"], ""),
        }
        for item in fields
    ]
    prompt = (
        "只复核下列足球赛事采集数据的完整性和明显无效内容，不预测赛果，不给出补写值。\n"
        "只把必需字段中为空、含失败占位文本、明显不是对应字段内容，或亚盘摘要缺少可解析盘口/水位的字段列入 missing_fields。\n"
        "required=false 的字段不是必需项，不要列入 missing_fields。交锋记录可以明确写“双方暂无交战历史”；伤停可以明确写暂无名单，这些是有效结果。"
        "交锋日期必须与 kickoff_at 的完整年月日核对，不能从不含年份的 match_time 推断；交锋内容有比分且日期早于开球日期时，不要仅因跨年判为缺失。\n"
        "战意/赛程字段只要包含联赛、对阵和赛程上下文（如比赛日期、轮次或赛季末场次），即视为有效；不要因没有主观战意判断而列入 missing_fields。\n"
        "不得把缺失字段的建议值写入输出。missing_fields 必须使用输入中的精确字段名。\n"
        '只输出 JSON：{"missing_fields":["recent_form_home"],"reason":"简短中文说明"}\n'
        f"赛事和采集字段：{json.dumps(data, ensure_ascii=False, default=str)}\n"
        f"字段定义：{json.dumps(field_data, ensure_ascii=False)}"
    )
    try:
        response = request_openai_compatible_chat(
            base_url,
            api_key,
            model,
            messages=[
                {
                    "role": "system",
                    "content": "你是足球数据采集完整性检查器；只按给定字段和内容判断，不生成数据。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=300,
            timeout=25,
            max_retries=3,
            retry_backoff_seconds=1.0,
            serialize_requests=True,
            require_non_empty_content=True,
        )
        raw_text = str(response.get("content", "") or "").strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw_text, flags=re.IGNORECASE | re.DOTALL)
        payload = json.loads(fenced.group(1) if fenced else raw_text)
        if not isinstance(payload, dict) or not isinstance(payload.get("missing_fields"), list):
            raise ValueError("摘要模型返回非法 JSON 结构")
        if any(not isinstance(field, str) for field in payload["missing_fields"]):
            raise ValueError("摘要模型返回非法字段列表")

        required_names = {
            item["name"]
            for item in fields
            if item["required"]
        }
        missing_fields = list(
            dict.fromkeys(
                field.strip()
                for field in payload["missing_fields"]
                if field.strip() in required_names
            )
        )
        if "head_to_head_summary" in missing_fields and has_valid_prematch_head_to_head_summary(
            str(data.get("head_to_head_summary", "") or ""),
            str(data.get("kickoff_at", "") or ""),
        ):
            missing_fields.remove("head_to_head_summary")
        if "home_away_form" in missing_fields and has_historical_head_to_head_summary(
            data.get("head_to_head_summary", ""),
            data.get("kickoff_at", "") or data.get("match_time", ""),
        ):
            missing_fields.remove("home_away_form")
        reason = str(payload.get("reason", "") or "").strip()
        return {
            "status": "completed",
            "missing_fields": missing_fields,
            "reason": reason[:240],
            "model_name": model,
            "raw": raw_text[:500],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "missing_fields": [],
            "reason": str(exc)[:240],
            "model_name": model,
        }


def _summary_review_missing_dimensions(review: Mapping[str, Any]) -> list[str]:
    field_labels = {
        field: f"{title}/{label}"
        for title, field, label in required_dimension_fields()
    }
    return [
        field_labels[field]
        for field in review.get("missing_fields", [])
        if field in field_labels and field not in OPTIONAL_DIMENSION_FIELDS
    ]


def _write_summary_review_quality(analysis: dict[str, Any], review: Mapping[str, Any]) -> None:
    existing = [
        line
        for line in split_lines(str(analysis.get("collection_quality_summary", "") or ""))
        if not line.startswith("summary_review.")
    ]
    missing = ",".join(
        str(field)
        for field in review.get("missing_fields", [])
        if field not in OPTIONAL_DIMENSION_FIELDS
    ) or "none"
    reason = normalize_text(str(review.get("reason", "") or ""))[:160]
    line = f"summary_review.status={review.get('status', 'unknown')}; missing_fields={missing}"
    if reason:
        line += f"; reason={reason}"
    analysis["collection_quality_summary"] = "\n".join(unique_non_empty(existing + [line]))


def _is_summary_review_remark(line: str) -> bool:
    text = str(line or "").strip()
    return text.startswith("摘要模型未复核：") or (
        text.startswith(COLLECTION_FAILURE_PREFIX) and "摘要模型复核" in text
    )


def get_summary_review_unavailable_reason(data: Mapping[str, Any] | None) -> str:
    if data is None:
        return ""
    for line in split_lines(str(_field_value(data, "remarks", "") or "")):
        if line.startswith("摘要模型未复核："):
            return line
    for line in split_lines(str(_field_value(data, "collection_quality_summary", "") or "")):
        if line.startswith("summary_review.status=") and any(
            f"summary_review.status={status};" in line
            for status in ("skipped", "failed")
        ):
            reason = line.partition("; reason=")[2].strip()
            return "摘要模型未复核：" + (reason or "摘要模型未配置或调用失败")
    return ""


def rerun_summary_review(
    issue: str | None = None,
    *,
    match_ids: list[str] | None = None,
    progress_callback=None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """复核已保存的数据，并对缺失字段执行定向补采。"""
    selected_ids = {
        str(match_id).strip()
        for match_id in (match_ids or [])
        if str(match_id).strip()
    }
    rows = list_matches_by_issue(issue)
    if selected_ids:
        rows = [row for row in rows if str(row["match_id"]).strip() in selected_ids]

    results: list[dict[str, Any]] = []
    counts = {"total": len(rows), "success": 0, "failed": 0, "unreviewed": 0, "skipped": 0}
    for index, row in enumerate(rows, start=1):
        match = dict(row)
        match_id = str(match.get("match_id", "") or "").strip()
        label = f"{match.get('home_team', '')} vs {match.get('away_team', '')}"
        _emit_progress(
            progress_callback,
            total_items=len(rows),
            completed_items=index - 1,
            current_item_index=index,
            current_item_label=label,
            current_step="摘要完整性复核",
            message=f"正在复核第 {index}/{len(rows)} 场：{label}",
        )

        analysis_row = get_match_analysis(match_id)
        analysis = dict(analysis_row) if analysis_row is not None else dict(match)
        if not normalize_text(str(analysis.get("collected_at", "") or "")):
            counts["skipped"] += 1
            results.append(
                {
                    "match_id": match_id,
                    "match_label": label,
                    "collection_status": "uncollected",
                    "status_message": "当前场次未采集，已跳过摘要复核",
                }
            )
            continue

        review = review_collected_match_data(match, analysis)
        _write_summary_review_quality(analysis, review)
        repaired = False
        review_missing = list(dict.fromkeys(
            get_missing_required_dimensions(analysis) + _summary_review_missing_dimensions(review)
        ))
        if not dry_run and review.get("status") == "completed":
            dimension_repaired = _repair_prematch_500_dimension_fields(
                match, analysis, missing_dimension_fields(review_missing),
            )
            market_repaired = _repair_market_dimension_fields(
                match, analysis, missing_dimension_fields(review_missing),
            )
            repaired = market_repaired or dimension_repaired
            if repaired:
                review = review_collected_match_data(match, analysis)
                _write_summary_review_quality(analysis, review)
        missing_required_dimensions = list(
            dict.fromkeys(
                get_missing_required_dimensions(analysis)
                + _summary_review_missing_dimensions(review)
            )
        )
        existing_remarks = [
            line
            for line in split_lines(str(analysis.get("remarks", "") or ""))
            if not _is_summary_review_remark(line)
        ]

        if review.get("status") != "completed":
            counts["unreviewed"] += 1
            reason = str(review.get("reason", "") or "摘要模型未配置").strip()
            failure_remark = f"摘要模型未复核：摘要模型复核未完成：{reason[:240]}"
            analysis["remarks"] = "\n".join(
                unique_non_empty([failure_remark] + existing_remarks)
            )
            collection_status = "unreviewed"
            status_message = f"摘要模型未复核：{label}"
        elif missing_required_dimensions:
            counts["failed"] += 1
            missing_text = format_missing_required_dimensions(missing_required_dimensions)
            failure_remark = (
                f"{COLLECTION_FAILURE_PREFIX}摘要模型复核未通过：仍缺少采集维度：{missing_text}"
            )
            analysis["remarks"] = "\n".join(
                unique_non_empty([failure_remark] + existing_remarks)
            )
            collection_status = "failed"
            status_message = f"摘要复核未通过：{label}，缺少采集维度：{missing_text}"
        else:
            analysis["remarks"] = "\n".join(existing_remarks)
            failure_reason = get_collection_failure_reason({**match, **analysis})
            collection_status = "success" if not failure_reason else "failed"
            if collection_status == "success":
                counts["success"] += 1
                status_message = f"摘要复核通过：{label}"
            else:
                counts["failed"] += 1
                status_message = f"摘要复核完成，但仍有采集异常：{label}；{failure_reason}"

        if not dry_run:
            save_analysis(analysis)
            if repaired:
                try:
                    snapshot = build_feature_snapshot({**match, **analysis})
                    save_feature_snapshot(snapshot)
                except Exception as exc:  # noqa: BLE001
                    analysis["remarks"] = "\n".join(unique_non_empty(
                        split_lines(str(analysis.get("remarks", "") or ""))
                        + [f"定向补采后特征快照更新失败：{exc}"]
                    ))
                    save_analysis(analysis)
        result = {
            "match_id": match_id,
            "match_label": label,
            "collection_status": collection_status,
            "missing_required_dimensions": missing_required_dimensions,
            "status_message": status_message,
            "review": review,
        }
        results.append(result)
        _emit_progress(
            progress_callback,
            total_items=len(rows),
            completed_items=index,
            current_item_index=index,
            current_item_label=label,
            current_step="摘要复核完成",
            message=status_message,
            level="success" if collection_status == "success" else "warning",
        )

    return {
        "issue": str(issue or "").strip(),
        "dry_run": bool(dry_run),
        "results": results,
        "counts": counts,
        "status_message": (
            f"摘要复核完成：共 {counts['total']} 场，成功 {counts['success']} 场，"
            f"未复核 {counts['unreviewed']} 场，异常 {counts['failed']} 场，跳过 {counts['skipped']} 场。"
        ),
    }


def get_collection_failure_reason(data: Mapping[str, Any] | None, *, require_handicap: bool = True) -> str:
    if data is None:
        return "未找到对赛采集记录"
    if not normalize_text(str(_field_value(data, "collected_at", "") or "")):
        return "当前场次未采集，请先采集"

    # Summary-model availability is review metadata; only missing collected dimensions block prediction.
    has_payload = has_required_dimension_payload(data)
    missing = get_missing_required_dimensions(data) if has_payload else []
    if not require_handicap and missing_dimension_fields(missing) == [ASIAN_HANDICAP_REQUIRED_FIELD]:
        missing = []
    remarks = str(_field_value(data, "remarks", "") or "")
    for line in split_lines(remarks):
        if line.startswith(
            (MISSING_DIMENSION_PREFIX, SUMMARY_REVIEW_FAILURE_PREFIX)
        ):
            if missing:
                return f"缺少采集维度：{format_missing_required_dimensions(missing)}"
            if not has_payload:
                return line
            continue
        if line.startswith(COLLECTION_FAILURE_PREFIX):
            return line

    status = normalize_text(str(_field_value(data, "collection_status", "") or ""))
    if has_payload:
        if missing:
            return f"缺少采集维度：{format_missing_required_dimensions(missing)}"
        return ""

    if status in {"success", "unreviewed"}:
        if status == "unreviewed":
            return "摘要模型未复核，当前场次禁止预测"
        return ""

    if status == "failed":
        return "采集维度不完整，请重新采集"
    return ""


def get_collection_warning_reason(data: Mapping[str, Any] | None) -> str:
    if data is None or not normalize_text(str(_field_value(data, "collected_at", "") or "")):
        return ""
    if get_collection_failure_reason(data):
        return ""
    missing = get_collection_quality_missing_dimensions(data)
    if not missing:
        return ""
    return f"补充项未命中：{format_missing_required_dimensions(missing)}"


def make_absolute_liansai_url(url: str) -> str:
    if not url:
        return ""
    return urljoin(f"{LIANSAI_BASE_URL}/", url)


def classify_source_link(url: str) -> tuple[str, str, str]:
    parsed = urlparse(url or "")
    host = parsed.netloc.lower().lstrip("www.")
    path = parsed.path.lower()

    if "trade.500.com" in host and "/sfc/" in path:
        return ("match-list", "对赛列表", "500胜负彩页")
    if "odds.500.com" in host and "shuju-" in path:
        return ("dim12-data", "维度一/二 · 基础数据 / 交锋 / 赛程", "500数据分析页")
    if "odds.500.com" in host and "ouzhi-" in path:
        return ("dim3-odds", "维度三 · 欧赔变化", "500百家欧赔页")
    if "odds.500.com" in host and "touzhu-" in path:
        return ("dim3-ratio", "维度三 · 投注比", "500投注分析页")
    if "liansai.500.com" in host and "jifen-" in path:
        return ("dim1-strength", "维度一 · 实力代理 / 联赛积分", "500联赛积分页")
    if "flashscore" in host:
        return ("dim2-lineup", "维度二 · 伤停 / 阵容", "Flashscore")
    if "soccerway.com" in host:
        return ("dim2-lineup", "维度二 · 伤停 / 阵容", "Soccerway")
    if "livescore.com" in host:
        return ("dim2-lineup", "维度二 · 伤停 / 阵容", "LiveScore")
    domain_label = host or "外部来源"
    return ("other", "补充来源", domain_label)


def build_source_notes_summary(data: dict) -> dict[str, list[dict] | list[str]]:
    source_urls = unique_non_empty(
        [data.get("source_match_url", "")]
        + split_lines(data.get("media_source_links", ""))
    )
    grouped: dict[str, dict[str, object]] = {}
    group_order = [
        "match-list",
        "dim1-strength",
        "dim12-data",
        "dim2-lineup",
        "dim3-odds",
        "dim3-heat",
        "other",
    ]

    for url in source_urls:
        key, title, label = classify_source_link(url)
        if key not in grouped:
            grouped[key] = {"title": title, "links": []}
        links = grouped[key]["links"]
        if isinstance(links, list) and not any(item["url"] == url for item in links):
            links.append({"label": label, "url": url})

    ordered_groups = [grouped[key] for key in group_order if key in grouped]
    remarks = [
        line
        for line in split_lines(data.get("remarks", ""))
        if not line.startswith("精简展示模式：")
    ]
    return {
        "groups": ordered_groups,
        "remarks": remarks,
    }


def find_jifen_links(html: str, fallback_label: str = "") -> list[tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "")
        if "jifen-" not in href:
            continue
        url = make_absolute_liansai_url(href)
        if "liansai.500.com" not in url:
            continue
        label = normalize_text(anchor.get_text(" ", strip=True)) or fallback_label
        links.append((label or "赛程积分榜", url))
    return unique_link_items(links)


def extract_team_ids_and_competition_id(shuju_html: str) -> tuple[list[str], str]:
    team_ids = unique_non_empty(
        re.findall(r"liansai\.500\.com/team/(\d+)/?", shuju_html)
    )
    competition_ids = unique_non_empty(
        re.findall(r"liansai\.500\.com/zuqiu-(\d+)/", shuju_html)
    )
    return team_ids[:2], (competition_ids[0] if competition_ids else "")


def get_competition_jifen_candidates(competition_id: str) -> list[tuple[str, str]]:
    if competition_id in _JIFEN_CANDIDATES_CACHE:
        return _JIFEN_CANDIDATES_CACHE[competition_id]

    competition_url = f"{LIANSAI_BASE_URL}/zuqiu-{competition_id}/"
    competition_html = fetch_html(competition_url)
    homepage_links = find_jifen_links(competition_html, fallback_label="赛程积分榜")
    default_candidate = homepage_links[0] if homepage_links else ("赛程积分榜", "")

    stage_links: list[tuple[str, str]] = []
    if default_candidate[1]:
        default_html = fetch_html(default_candidate[1])
        stage_links = find_jifen_links(default_html)

    preferred = []
    preferred.extend(
        [item for item in stage_links if "联赛" in item[0] or "总积分" in item[0]]
    )
    if default_candidate[1]:
        preferred.append(default_candidate)
    preferred.extend(
        [
            item
            for item in stage_links
            if item[1] != default_candidate[1]
            and "联赛" not in item[0]
            and "总积分" not in item[0]
        ]
    )
    preferred.extend(homepage_links[1:])

    candidates = unique_link_items(preferred or homepage_links)
    _JIFEN_CANDIDATES_CACHE[competition_id] = candidates
    return candidates


def is_cup_competition(label: str) -> bool:
    text = normalize_text(label)
    if not text:
        return False
    keywords = (
        "杯",
        "欧冠",
        "欧联",
        "欧协",
        "亚冠",
        "世俱杯",
        "友谊",
        "超级杯",
        "资格赛",
        "附加赛",
    )
    return any(keyword in text for keyword in keywords)


def get_team_league_context(team_id: str) -> dict[str, str]:
    if team_id in _TEAM_LEAGUE_CACHE:
        return _TEAM_LEAGUE_CACHE[team_id]

    team_url = f"{LIANSAI_BASE_URL}/team/{team_id}/"
    html = fetch_html(team_url)
    soup = BeautifulSoup(html, "html.parser")

    competition_labels: dict[str, str] = {}
    direct_jifen_links: list[tuple[str, str, str]] = []
    league_competitions: list[tuple[str, str]] = []

    for anchor in soup.find_all("a", href=True):
        href = make_absolute_liansai_url(anchor.get("href", ""))
        label = normalize_text(anchor.get_text(" ", strip=True))

        competition_match = re.search(r"/zuqiu-(\d+)/?$", href)
        if competition_match and label:
            competition_id = competition_match.group(1)
            competition_labels.setdefault(competition_id, label)
            if not is_cup_competition(label):
                league_competitions.append((competition_id, label))

        jifen_match = re.search(r"/zuqiu-(\d+)/jifen-\d+/", href)
        if jifen_match:
            competition_id = jifen_match.group(1)
            direct_jifen_links.append(
                (
                    competition_id,
                    competition_labels.get(competition_id, ""),
                    href,
                )
            )

    direct_jifen_links = [
        item
        for item in direct_jifen_links
        if item[1] and not is_cup_competition(item[1])
    ] or direct_jifen_links

    result = {
        "team_url": team_url,
        "competition_id": "",
        "competition_label": "",
        "jifen_url": "",
    }
    if direct_jifen_links:
        competition_id, competition_label, jifen_url = direct_jifen_links[0]
        result.update(
            {
                "competition_id": competition_id,
                "competition_label": competition_label,
                "jifen_url": jifen_url,
            }
        )
    elif league_competitions:
        competition_id, competition_label = league_competitions[0]
        result.update(
            {
                "competition_id": competition_id,
                "competition_label": competition_label,
            }
        )

    _TEAM_LEAGUE_CACHE[team_id] = result
    return result


def normalize_header(text: str) -> str:
    return re.sub(r"[\s:：()（）]+", "", text or "")


def parse_integer(text: str) -> str:
    match = re.search(r"[+-]?\d+", text or "")
    if not match:
        return ""
    return str(int(match.group(0)))


def parse_goals_pair(text: str) -> tuple[str, str]:
    match = re.search(r"(\d+)\s*/\s*(\d+)", text or "")
    if not match:
        return "", ""
    return match.group(1), match.group(2)


def map_header_key(header: str) -> str:
    cleaned = normalize_header(header)
    if not cleaned:
        return ""
    if "积分" in cleaned or cleaned in {"分"}:
        return "points"
    if "净" in cleaned:
        return "goal_diff"
    if "进" in cleaned and "失" in cleaned:
        return "goals_pair"
    if "排名" in cleaned or "名次" in cleaned or cleaned in {"名", "排"}:
        return "rank"
    if cleaned in {"赛", "场", "场次", "比赛"} or "场次" in cleaned:
        return "played"
    if cleaned == "胜":
        return "wins"
    if cleaned == "平":
        return "draws"
    if cleaned == "负":
        return "losses"
    if cleaned in {"进", "进球"}:
        return "goals_for"
    if cleaned in {"失", "失球"}:
        return "goals_against"
    return ""


def parse_jifen_row(headers: list[str], values: list[str]) -> dict[str, str]:
    row: dict[str, str] = {}
    for header, value in zip(headers, values):
        key = map_header_key(header)
        if not key:
            continue
        if key == "goals_pair":
            goals_for, goals_against = parse_goals_pair(value)
            if goals_for:
                row["goals_for"] = goals_for
            if goals_against:
                row["goals_against"] = goals_against
            continue
        parsed = parse_integer(value)
        if parsed:
            row[key] = parsed
    return row


def parse_jifen_table(html: str) -> dict[str, dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    rows_by_team: dict[str, dict[str, str]] = {}

    for table in soup.find_all("table"):
        classes = table.get("class") or []
        if isinstance(classes, str):
            classes = [classes]
        if not any("jifen" in cls for cls in classes):
            continue

        headers: list[str] = []
        for tr in table.find_all("tr"):
            header_cells = tr.find_all("th")
            if not header_cells:
                continue
            candidate_headers = [
                normalize_text(cell.get_text(" ", strip=True)) for cell in header_cells
            ]
            if any(map_header_key(text) for text in candidate_headers):
                headers = candidate_headers
                break

        table_rows: list[tuple[str, dict[str, str]]] = []
        for tr in table.find_all("tr"):
            anchor = tr.find("a", href=re.compile(r"/team/\d+"))
            if anchor is None:
                continue
            href = anchor.get("href", "")
            match = re.search(r"/team/(\d+)/?", href)
            if not match:
                continue
            cells = tr.find_all("td")
            if not cells:
                continue

            team_id = match.group(1)
            values = [normalize_text(cell.get_text(" ", strip=True)) for cell in cells]
            parsed_row = parse_jifen_row(headers, values)
            parsed_row["team_name"] = normalize_text(anchor.get_text(" ", strip=True))
            table_rows.append((team_id, parsed_row))

        team_count = str(len(table_rows)) if table_rows else ""
        for team_id, parsed_row in table_rows:
            parsed_row["team_count"] = team_count
            rows_by_team[team_id] = parsed_row

    return rows_by_team


def load_jifen_table(url: str) -> dict[str, dict[str, str]]:
    if url not in _JIFEN_TABLE_CACHE:
        _JIFEN_TABLE_CACHE[url] = parse_jifen_table(fetch_html(url))
    return _JIFEN_TABLE_CACHE[url]


def find_team_row_from_context(team_id: str, context: dict[str, str]) -> dict[str, str]:
    jifen_url = context.get("jifen_url", "")
    if jifen_url:
        row = load_jifen_table(jifen_url).get(team_id)
        if row is not None:
            return {
                "competition_label": context.get("competition_label", ""),
                "stage_label": "联赛积分榜",
                "source_url": jifen_url,
                "row": row,
            }

    competition_id = context.get("competition_id", "")
    if not competition_id:
        return {}

    for stage_label, url in get_competition_jifen_candidates(competition_id):
        row = load_jifen_table(url).get(team_id)
        if row is not None:
            return {
                "competition_label": context.get("competition_label", ""),
                "stage_label": stage_label or "联赛积分榜",
                "source_url": url,
                "row": row,
            }
    return {}


def format_strength_proxy(
    match: sqlite3.Row,
    stage_label: str,
    row: dict[str, str] | None,
    competition_label: str = "",
) -> str:
    if not row:
        return ""

    title = normalize_text(competition_label) or normalize_text(match["league"])
    label = normalize_text(stage_label)
    if label and label not in title:
        title = f"{title} {label}".strip()

    segments = []
    rank = row.get("rank", "")
    team_count = row.get("team_count", "")
    if rank:
        segments.append(f"第{rank}/{team_count}" if team_count else f"第{rank}")
    if row.get("points"):
        segments.append(f"{row['points']}分")

    record = []
    if row.get("wins"):
        record.append(f"{row['wins']}胜")
    if row.get("draws"):
        record.append(f"{row['draws']}平")
    if row.get("losses"):
        record.append(f"{row['losses']}负")
    if record:
        segments.append("".join(record))

    goal_parts = []
    if row.get("goals_for"):
        goal_parts.append(f"进{row['goals_for']}")
    if row.get("goals_against"):
        goal_parts.append(f"失{row['goals_against']}")
    if row.get("goal_diff"):
        goal_parts.append(f"净胜{row['goal_diff']}")
    if goal_parts:
        segments.append("，".join(goal_parts))

    if not segments:
        return title
    return f"{title} {'，'.join(segments)}"


def extract_strength_snapshots(match: sqlite3.Row, shuju_html: str) -> dict[str, str]:
    team_ids, competition_id = extract_team_ids_and_competition_id(shuju_html)
    if len(team_ids) < 2:
        return {
            "elo_home": "",
            "elo_away": "",
            "source_url": "",
            "source_label": "",
            "note": "数据页未解析出两队的联赛 team id，无法定位积分榜行。",
        }
    if not competition_id:
        return {
            "elo_home": "",
            "elo_away": "",
            "source_url": "",
            "source_label": "",
            "note": "数据页未解析出赛事 id，无法定位联赛积分页。",
        }

    home_team_id, away_team_id = team_ids[0], team_ids[1]
    candidates = get_competition_jifen_candidates(competition_id)
    if not candidates:
        return {
            "elo_home": "",
            "elo_away": "",
            "source_url": "",
            "source_label": "",
            "note": f"未找到赛事 {competition_id} 的积分页入口。",
        }

    best_partial: dict[str, str] | None = None
    for stage_label, url in candidates:
        rows = load_jifen_table(url)
        home_row = rows.get(home_team_id)
        away_row = rows.get(away_team_id)
        found_count = int(home_row is not None) + int(away_row is not None)
        if not found_count:
            continue

        snapshot = {
            "elo_home": format_strength_proxy(match, stage_label, home_row),
            "elo_away": format_strength_proxy(match, stage_label, away_row),
            "source_url": url,
            "source_label": stage_label or "赛程积分榜",
            "note": "",
            "found_count": str(found_count),
        }
        if found_count == 2:
            return snapshot
        if best_partial is None or int(snapshot["found_count"]) > int(
            best_partial["found_count"]
        ):
            best_partial = snapshot

    # 尝试回退到球队所属联赛积分页（处理跨联赛/附加赛等情况）
    home_context = get_team_league_context(home_team_id)
    away_context = get_team_league_context(away_team_id)
    home_snapshot = find_team_row_from_context(home_team_id, home_context)
    away_snapshot = find_team_row_from_context(away_team_id, away_context)

    # 合并 best_partial 和 fallback 结果，优先使用有数据的部分
    merged_home = ""
    merged_away = ""
    merged_sources: list[str] = []
    merged_labels: list[str] = []

    # 从 best_partial 取已有的
    if best_partial is not None:
        merged_home = best_partial.get("elo_home", "")
        merged_away = best_partial.get("elo_away", "")
        if best_partial.get("source_url"):
            merged_sources.append(best_partial["source_url"])
        if best_partial.get("source_label"):
            merged_labels.append(best_partial["source_label"])

    # 从 fallback 补充缺失的
    if home_snapshot:
        fb_home = format_strength_proxy(
            match,
            home_snapshot.get("stage_label", ""),
            home_snapshot.get("row"),
            home_snapshot.get("competition_label", ""),
        )
        if fb_home and not merged_home:
            merged_home = fb_home
        if home_snapshot.get("source_url"):
            merged_sources.append(home_snapshot["source_url"])
        if home_snapshot.get("competition_label"):
            merged_labels.append(home_snapshot["competition_label"])

    if away_snapshot:
        fb_away = format_strength_proxy(
            match,
            away_snapshot.get("stage_label", ""),
            away_snapshot.get("row"),
            away_snapshot.get("competition_label", ""),
        )
        if fb_away and not merged_away:
            merged_away = fb_away
        if away_snapshot.get("source_url"):
            merged_sources.append(away_snapshot["source_url"])
        if away_snapshot.get("competition_label"):
            merged_labels.append(away_snapshot["competition_label"])

    if merged_home or merged_away:
        parts: list[str] = []
        if best_partial is not None:
            parts.append("积分页已匹配到部分球队，另一侧未在同页积分表中出现。")
        if (home_snapshot or away_snapshot) and best_partial is not None:
            parts.append("已通过球队所属联赛积分页回退补全。")
        elif home_snapshot or away_snapshot:
            parts.append("赛事积分页未命中，已回退到球队所属联赛积分页。")
        return {
            "elo_home": merged_home,
            "elo_away": merged_away,
            "source_url": "\n".join(unique_non_empty(merged_sources)),
            "source_label": "球队联赛积分回退" if (home_snapshot or away_snapshot) and best_partial is None else (
                "混合来源（赛事积分页 + 球队联赛回退）" if (home_snapshot or away_snapshot) and best_partial is not None
                else "; ".join(unique_non_empty(merged_labels)) or "赛程积分榜"
            ),
            "note": " ".join(parts),
        }

    if best_partial is not None:
        best_partial["note"] = "积分页已匹配到部分球队，另一侧未在同页积分表中出现。"
        return best_partial

    return {
        "elo_home": "",
        "elo_away": "",
        "source_url": "",
        "source_label": "",
        "note": "已访问联赛积分页，但未匹配到两队在积分表中的行。",
    }


def _history_preservation_result() -> dict[str, object]:
    return {
        "kept_issues": [],
        "retained_issue_count": 0,
        "deleted_issue_count": 0,
        "deleted_matches": 0,
        "deleted_analyses": 0,
        "deleted_feature_snapshots": 0,
        "deleted_prediction_runs": 0,
        "deleted_feedback_logs": 0,
        "deleted_total": 0,
        "trimmed": False,
    }


def _build_sync_preservation_message(match_count: int) -> str:
    return f"已同步当前对赛 {match_count} 场，历史期号已全部保留。"


def _build_issue_sync_preservation_message(
    issue: str,
    match_count: int,
) -> tuple[str, str]:
    issue_text = str(issue or "").strip()
    return (
        f"已补入期号 {issue_text} 对赛 {match_count} 场，历史期号已全部保留。",
        "success",
    )


def sync_matches(return_details: bool = False) -> list[dict] | dict[str, object]:
    matches = fetch_current_matches()
    upsert_matches(matches)
    if return_details:
        return {
            "matches": matches,
            "retention": _history_preservation_result(),
            "status_message": _build_sync_preservation_message(len(matches)),
            "status_level": "success",
        }
    return matches


def sync_issue_matches(issue: str, return_details: bool = False) -> list[dict] | dict[str, object]:
    issue_text = str(issue or "").strip()
    matches = fetch_issue_matches(issue_text)
    upsert_matches(matches)
    if return_details:
        status_message, status_level = _build_issue_sync_preservation_message(
            issue_text,
            len(matches),
        )
        return {
            "matches": matches,
            "issue": issue_text,
            "retention": _history_preservation_result(),
            "status_message": status_message,
            "status_level": status_level,
        }
    return matches


def sync_finished_date_matches(match_date: str, return_details: bool = False) -> list[dict] | dict[str, object]:
    date_text = str(match_date or "").strip()
    now = datetime.now()
    issue_date = now.strftime("%Y%m%d")
    cutoff = now + timedelta(minutes=30)
    candidates = []
    for match in fetch_live_selectable_matches(issue_date):
        match_time_text = str(match.get("match_time", "")).strip()
        try:
            match_time = datetime.fromisoformat(match_time_text)
        except ValueError:
            continue
        if match_time > cutoff:
            match_id = str(match.get("match_id") or "").strip()
            candidates.append((match_time, match_id, match))

    issue_text = ""
    matches = []
    with _LIVE_BACKFILL_LOCK:
        seen = set()
        for _, match_id, match in sorted(candidates, key=lambda item: (item[0], item[1])):
            if not match_id or match_id in seen or get_match(match_id) is not None:
                continue
            seen.add(match_id)
            payload = dict(match)
            payload["match_id"] = match_id
            matches.append(payload)
            if len(matches) == 14:
                break

        if matches:
            batch = max(
                (
                    int(issue[8:])
                    for issue in list_issues()
                    if issue.startswith(issue_date) and issue[8:].isdigit()
                ),
                default=0,
            ) + 1
            issue_text = f"{issue_date}{batch:02d}"
            for index, payload in enumerate(matches, start=1):
                payload["issue"] = issue_text
                payload["match_no"] = str(index)
            upsert_matches(matches)

    if return_details:
        return {
            "matches": matches,
            "issue": issue_text,
            "match_date": date_text,
            "retention": _history_preservation_result(),
            "status_message": (
                f"已从 500 即时赛事补入当前半小时后未完场对赛 {len(matches)} 场到新期号 {issue_text}，"
                "历史期号已全部保留。"
            ) if matches else "当前半小时后未完场赛事中没有尚未补入的新赛事，历史期号已全部保留。",
            "status_level": "success" if matches else "info",
        }
    return matches


def list_selectable_matches(issue: str = "") -> list[dict]:
    issue_text = str(issue or "").strip() or get_latest_issue()
    cutoff = datetime.now() + timedelta(minutes=15)
    rows = []
    for match in fetch_live_selectable_matches(issue_text):
        match_time_text = str(match.get("match_time", "")).strip()
        try:
            match_time = datetime.fromisoformat(match_time_text)
        except ValueError:
            continue
        if match_time > cutoff:
            rows.append(match)
    return sorted(
        rows,
        key=lambda match: (
            not str(match.get("match_time", "")).strip(),
            str(match.get("match_time", "")).strip(),
        ),
    )


def add_selectable_matches(
    selected_match_ids: list[str],
    *,
    issue: str = "",
    return_details: bool = False,
) -> list[dict] | dict[str, object]:
    selected_ids = {str(match_id or "").strip() for match_id in selected_match_ids}
    selected_ids.discard("")
    issue_text = str(issue or "").strip() or get_latest_issue()
    if not issue_text:
        result = {
            "matches": [],
            "issue": "",
            "selected_count": len(selected_ids),
            "status_message": "请先同步当前对赛或选择期号，再添加自选对赛。",
            "status_level": "warning",
        }
        return result if return_details else []
    if not selected_ids:
        result = {
            "matches": [],
            "issue": issue_text,
            "selected_count": 0,
            "status_message": "请至少勾选一场对赛。",
            "status_level": "warning",
        }
        return result if return_details else []

    candidates = fetch_live_selectable_matches(issue_text)
    matches = [match for match in candidates if str(match.get("match_id", "")).strip() in selected_ids]
    if matches:
        upsert_matches(matches)

    missing_count = max(len(selected_ids) - len(matches), 0)
    if matches and missing_count == 0:
        status_level = "success"
        status_message = f"已添加自选对赛 {len(matches)} 场到期号 {issue_text}。"
    elif matches:
        status_level = "warning"
        status_message = (
            f"已添加自选对赛 {len(matches)} 场到期号 {issue_text}，"
            f"{missing_count} 场未在最新候选页中命中。"
        )
    else:
        status_level = "warning"
        status_message = "未能添加自选对赛：所选比赛已不在最新候选页中。"

    result = {
        "matches": matches,
        "issue": issue_text,
        "selected_count": len(selected_ids),
        "status_message": status_message,
        "status_level": status_level,
    }
    return result if return_details else matches


def remove_selectable_match(
    match_id: str,
    *,
    issue: str = "",
    return_details: bool = False,
) -> bool | dict[str, object]:
    match_id_text = str(match_id or "").strip()
    deleted = delete_custom_match(match_id_text, source_match_url=LIVE_SELECTABLE_URL)
    if deleted:
        result = {
            "deleted": True,
            "match_id": match_id_text,
            "issue": str(issue or "").strip(),
            "status_message": f"已删除自选对赛 match_id {match_id_text}。",
            "status_level": "success",
        }
    else:
        result = {
            "deleted": False,
            "match_id": match_id_text,
            "issue": str(issue or "").strip(),
            "status_message": "未删除：只能删除从“选择对赛”添加的自选对赛。",
            "status_level": "warning",
        }
    return result if return_details else deleted


def remove_matches(
    match_ids: list[str],
    *,
    issue: str = "",
    return_details: bool = False,
) -> int | dict[str, object]:
    selected_ids = []
    seen = set()
    for raw_match_id in match_ids:
        match_id = str(raw_match_id or "").strip()
        if match_id and match_id not in seen:
            selected_ids.append(match_id)
            seen.add(match_id)
    issue_text = str(issue or "").strip()
    if not selected_ids:
        result = {
            "deleted_count": 0,
            "selected_count": 0,
            "issue": issue_text,
            "status_message": "请先勾选要删除的对赛。",
            "status_level": "warning",
        }
        return result if return_details else 0

    deleted_count = delete_matches(selected_ids)
    missing_count = max(len(selected_ids) - deleted_count, 0)
    if deleted_count and missing_count:
        status_level = "warning"
        status_message = f"已删除勾选对赛 {deleted_count} 场，{missing_count} 场已不存在。"
    elif deleted_count:
        status_level = "success"
        status_message = f"已删除勾选对赛 {deleted_count} 场。"
    else:
        status_level = "warning"
        status_message = "未删除：所选对赛已不存在。"

    result = {
        "deleted_count": deleted_count,
        "selected_count": len(selected_ids),
        "issue": issue_text,
        "status_message": status_message,
        "status_level": status_level,
    }
    return result if return_details else deleted_count


def _section_text(node) -> str:
    if node is None:
        return ""
    return normalize_text(node.get_text(" ", strip=True).replace("\xa0", " "))


def _extract_record_summary(section) -> str:
    if section is None:
        return ""

    record = section.find("p", class_="record_msg")
    if record is None:
        return ""

    text = _section_text(record)
    match = re.search(
        (
            r"近\s*(\d+)场.*?"
            r"(\d+)胜\s*(\d+)平\s*(\d+)负.*?"
            r"进\s*(\d+)球\s*失\s*(\d+)球.*?"
            r"胜率\s*(\d+%).*?"
            r"赢盘率\s*(\d+%).*?"
            r"大球率\s*(\d+%)"
        ),
        text,
    )
    if not match:
        return ""

    match_count, wins, draws, losses, goals_for, goals_against, win_rate, cover_rate, over_rate = match.groups()
    return (
        f"近{match_count}场 {wins}胜{draws}平{losses}负，"
        f"进{goals_for}球失{goals_against}球，"
        f"胜率{win_rate}，赢盘率{cover_rate}，大球率{over_rate}"
    )


def extract_recent_forms(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    return (
        _extract_record_summary(soup.find(id="team_zhanji1_1")),
        _extract_record_summary(soup.find(id="team_zhanji1_0")),
    )


def _extract_recent_form_group(
    section, team: str, venue: str, cutoff: str, match_id: str, page_team: str = "",
) -> dict:
    group = {"team": team, "venue": venue, "records": [], "summary": {}}
    if section is None or not cutoff:
        return group
    source_team = _section_text(section.select_one(".team_name")) or team
    page_team_matches = bool(page_team and source_team == page_team)
    if not team or not (
        page_team_matches
        or set(resolve_team_aliases(team)).intersection(resolve_team_aliases(source_team))
    ):
        group["note"] = "页面球队与本场球队不匹配，未使用逐场数据"
        return group
    team = source_team
    group["team"] = team
    table = section.find("table")
    if table is None:
        return group
    headers = [_section_text(cell) for cell in table.find_all("th")]
    records = []
    seen = set()
    for row in table.find_all("tr"):
        cells = row.find_all("td", recursive=False)
        if len(cells) < 3 or (match_id and str(row.get("fid", "")) == match_id):
            continue
        date_match = re.fullmatch(r"(\d{2}|\d{4})[-/](\d{1,2})[-/](\d{1,2})", _section_text(cells[1]))
        if not date_match:
            continue
        year, month, day = map(int, date_match.groups())
        try:
            date = datetime(year + 2000 if year < 100 else year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            continue
        if date >= cutoff:
            continue
        home_node, away_node = cells[2].select_one(".dz-l"), cells[2].select_one(".dz-r")
        home = re.sub(r"\[[^\]]*\]", "", _section_text(home_node)).strip()
        away = re.sub(r"\[[^\]]*\]", "", _section_text(away_node)).strip()
        score_node = cells[2].find("em")
        score = re.fullmatch(r"(\d+)\s*[-:]\s*(\d+)", _section_text(score_node))
        if not home or not away or not score or team not in (home, away):
            continue
        if (venue == "home" and home != team) or (venue == "away" and away != team):
            continue
        identity = (date, home, away)
        if identity in seen:
            continue
        seen.add(identity)
        values = {header: _section_text(cells[index]) for index, header in enumerate(headers) if index < len(cells)}
        handicap = values.get("盘口", "")
        if not handicap:
            line_node = row.select_one(".table_pl_center")
            line_text = _section_text(line_node)
            if line_text:
                line = _handicap_line_to_float(line_text)
                handicap = f"{-line:g}" if line or line_text == "平手" else line_text
        half = re.fullmatch(r"(\d+)\s*[-:]\s*(\d+)", values.get("半场", ""))
        home_goals, away_goals = map(int, score.groups())
        goals_for, goals_against = (home_goals, away_goals) if home == team else (away_goals, home_goals)
        records.append({
            "competition": _section_text(cells[0]), "date": date,
            "home_team": home, "away_team": away, "score": f"{home_goals}-{away_goals}",
            "handicap": "" if handicap in {"-", "--"} else handicap,
            "half_time": "-".join(half.groups()) if half else "",
            "result": "胜" if goals_for > goals_against else "负" if goals_for < goals_against else "平",
            "handicap_result": values.get("盘路", "") if values.get("盘路", "") in {"赢", "输", "走", "走水", "赢半", "输半"} else "",
            "over_under": values.get("大小", "") if values.get("大小", "") in {"大", "小", "走", "走水", "大半", "小半"} else "",
        })
    records.sort(key=lambda record: record["date"], reverse=True)
    group["records"] = records[:10]
    if group["records"]:
        wins = sum(record["result"] == "胜" for record in group["records"])
        draws = sum(record["result"] == "平" for record in group["records"])
        goals_for = goals_against = 0
        for record in group["records"]:
            home_goals, away_goals = map(int, record["score"].split("-"))
            scored, conceded = (home_goals, away_goals) if record["home_team"] == team else (away_goals, home_goals)
            goals_for += scored
            goals_against += conceded
        count = len(group["records"])
        group["summary"] = {
            "count": count, "wins": wins, "draws": draws, "losses": count - wins - draws,
            "goals_for": goals_for, "goals_against": goals_against,
            "goal_difference": goals_for - goals_against, "win_rate": round(wins / count * 100, 1),
        }
    return group


def extract_recent_form_details(html: str, match: Mapping[str, Any]) -> dict[str, Any]:
    """Collect completed pre-kickoff records; keep unavailable fields empty."""
    soup = BeautifulSoup(html or "", "html.parser")
    match_id = str(_field_value(match, "match_id", "") or "")
    page_teams = ("", "")
    if match_id:
        for section_id in ("team_zhanji1_1", "team_zhanji1_0"):
            section = soup.find(id=section_id)
            table = section.find("table") if section is not None else None
            first_row = (
                next((row for row in table.find_all("tr") if row.find_all("td", recursive=False)), None)
                if table is not None else None
            )
            if first_row is None or str(first_row.get("fid", "")) != match_id:
                continue
            home_node, away_node = first_row.select_one(".dz-l"), first_row.select_one(".dz-r")
            home = re.sub(r"\[[^\]]*\]", "", _section_text(home_node)).strip()
            away = re.sub(r"\[[^\]]*\]", "", _section_text(away_node)).strip()
            if home and away:
                page_teams = (home, away)
                break
    kickoff_at = str(_field_value(match, "kickoff_at", "") or "")
    try:
        cutoff = datetime.fromisoformat(kickoff_at).strftime("%Y-%m-%d")
    except ValueError:
        cutoff = ""
    groups = (
        ("home_recent", "team_zhanji1_1", "home_team", "all"),
        ("away_recent", "team_zhanji1_0", "away_team", "all"),
        ("home_home", "team_zhanji2_1", "home_team", "home"),
        ("away_away", "team_zhanji2_0", "away_team", "away"),
    )
    details = {}
    for key, section_id, team_field, venue in groups:
        page_team = page_teams[0 if team_field == "home_team" else 1]
        group = _extract_recent_form_group(
            soup.find(id=section_id), str(_field_value(match, team_field, "") or ""),
            venue, cutoff, match_id, page_team,
        )
        group["source"] = str(_field_value(match, "shuju_url", "") or "500.com/shuju") + "#" + section_id
        details[key] = group
    return details


def extract_home_away_form(html: str) -> str:
    soup = BeautifulSoup(html or "", "html.parser")
    standings = soup.find(id="shuju-standings")
    if standings is not None:
        def _split_record(team_class: str, label: str) -> list[str]:
            team = standings.select_one(f".{team_class} table.pub_table")
            if team is None:
                return []
            for row in team.find_all("tr"):
                cells = [
                    normalize_text(cell.get_text(" ", strip=True))
                    for cell in row.find_all(["th", "td"])
                ]
                if len(cells) < 7 or cells[0] != label:
                    continue
                values = cells[1:7]
                if all(re.fullmatch(r"-?\d+", value) for value in values):
                    return values + ([cells[10]] if len(cells) > 10 else [])
            return []

        home = _split_record("team_a", "主场")
        away = _split_record("team_b", "客场")
        if home and away:
            home_rate = f"，胜率{home[6]}" if len(home) > 6 else ""
            away_rate = f"，胜率{away[6]}" if len(away) > 6 else ""
            return (
                f"主场 {home[0]}场 {home[1]}胜{home[2]}平{home[3]}负，"
                f"进{home[4]}球失{home[5]}球{home_rate}"
                f" | 客场 {away[0]}场 {away[1]}胜{away[2]}平{away[3]}负，"
                f"进{away[4]}球失{away[5]}球{away_rate}"
            )

    blocks = re.findall(
        r'<p><strong>(.*?)</strong>近10场战绩.*?<span class="ying">(\d+)胜</span><span class="ping">(\d+)平</span><span class="shu">(\d+)负</span>.*?近?<span class="ying">(\d+)球</span>失<span class="shu">(\d+)球</span>',
        html,
        re.S,
    )
    if not blocks:
        return ""

    home = None
    away = None
    for block in blocks:
        label = normalize_text(block[0])
        if "主场" in label and home is None:
            home = block
        if "客场" in label and away is None:
            away = block

    if home is None and len(blocks) >= 2:
        home = blocks[-2]
    if away is None and len(blocks) >= 1:
        away = blocks[-1]
    if home is None or away is None:
        return ""

    return (
        f"主场 {home[1]}胜{home[2]}平{home[3]}负，进{home[4]}失{home[5]}"
        f" | 客场 {away[1]}胜{away[2]}平{away[3]}负，进{away[4]}失{away[5]}"
    )


def extract_h2h(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    section = soup.find(id="team_jiaozhan")
    if section is None:
        return ""

    # 检查页面是否明确显示"双方暂无交战历史"
    section_text = _section_text(section)
    if "暂无交战" in section_text or "暂无交锋" in section_text:
        return "双方暂无交战历史"

    summary = ""
    summary_text = _section_text(section.find("span", class_="his_info"))
    summary_match = re.search(
        (
            r"双方近\s*(\d+)\s*次交战.*?"
            r"(\d+)胜\s*(\d+)平\s*(\d+)负.*?"
            r"进\s*(\d+)球.*?失\s*(\d+)球"
        ),
        summary_text,
    )
    if summary_match:
        count, wins, draws, losses, goals_for, goals_against = summary_match.groups()
        summary = f"近{count}次交锋 {wins}胜{draws}平{losses}负，进{goals_for}球失{goals_against}球"

    rows = []
    table = section.find("table", class_="pub_table")
    if table is not None:
        for tr in table.find_all("tr"):
            classes = tr.get("class") or []
            if "bmatch" in classes:
                continue

            cells = tr.find_all("td")
            if len(cells) < 5:
                continue

            match_date = normalize_text(cells[1].get_text(" ", strip=True))
            matchup = cells[2]
            left_node = matchup.find("span", class_=re.compile(r"\bdz-l\b"))
            right_node = matchup.find("span", class_=re.compile(r"\bdz-r\b"))
            score_node = matchup.find("em")
            if left_node is None or right_node is None or score_node is None:
                continue

            left = normalize_text(left_node.get_text(" ", strip=True))
            right = normalize_text(right_node.get_text(" ", strip=True))
            score = normalize_text(score_node.get_text(" ", strip=True)).replace(" ", "")
            result_text = normalize_text(cells[4].get_text(" ", strip=True))

            left = re.sub(r"\[\d+\]", "", left).strip()
            right = re.sub(r"\[\d+\]", "", right).strip()
            if not match_date or not left or not right or score.upper() == "VS" or result_text == "-":
                continue

            rows.append(f"{match_date} {left} {score} {right}")
            if len(rows) == 3:
                break

    detail = "；".join(rows)
    if summary and detail:
        return f"{summary}；{detail}"
    return summary or detail


def extract_lineup_notes(html: str) -> str:
    if "预计阵容" in html:
        return "页面含预计阵容模块，可结合临场信息再人工复核伤停。"
    return "当前页面未列出明确伤停名单。"


def extract_motivation(match: sqlite3.Row, h2h_summary: str) -> str:
    base = (
        f"{match['league']} {match['home_team']} vs {match['away_team']}"
        f"；赛程时间：{match['match_time']}"
    )
    if h2h_summary:
        latest = h2h_summary.split("；")[-1]
        return f"{base}；可参考最近交锋：{latest}"
    return base


def _format_odds_value(value: float) -> str:
    return f"{value:.2f}"


def _parse_float_values(text: str) -> list[float]:
    values: list[float] = []
    for raw in re.findall(r"(?<![\d.])(\d+\.\d+)(?![\d.])", text):
        try:
            value = float(raw)
        except ValueError:
            continue
        if 1.01 <= value <= 30:
            values.append(value)
    return values


def extract_company_odds_medians(html: str) -> tuple[str, str, str, str, str, str]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="datatb")
    if table is None:
        return "", "", "", "", "", ""

    initial_rows: list[tuple[float, float, float]] = []
    current_rows: list[tuple[float, float, float]] = []
    for row in table.find_all("tr", recursive=False):
        row_classes = set(row.get("class") or [])
        if not ({"tr1", "tr2"} & row_classes):
            continue
        cells = [
            " ".join(cell.get_text(" ", strip=True).split())
            for cell in row.find_all(["td", "th"], recursive=False)
        ]
        if len(cells) < 3:
            continue
        values = _parse_float_values(cells[2])
        if len(values) < 6:
            continue
        initial_rows.append((values[0], values[1], values[2]))
        current_rows.append((values[3], values[4], values[5]))

    if not initial_rows or not current_rows:
        return "", "", "", "", "", ""

    initial_columns = list(zip(*initial_rows))
    current_columns = list(zip(*current_rows))
    initial = [_format_odds_value(statistics.median(column)) for column in initial_columns]
    current = [_format_odds_value(statistics.median(column)) for column in current_columns]
    return (*initial, *current)


EXECUTABLE_BOOKMAKER_ALLOWLIST_VERSION = "500_mainstream_v1"
EXECUTABLE_BOOKMAKER_ALLOWLIST = (
    "澳门",
    "皇冠",
    "Bet365",
    "威廉希尔",
    "立博",
    "Interwetten",
    "易胜博",
    "伟德",
)
EXECUTABLE_BOOKMAKER_IDS = {
    "2": "立博",
    "3": "Bet365",
    "4": "Interwetten",
    "5": "澳门",
    "6": "威廉希尔",
    "9": "易胜博",
    "14": "伟德",
    "280": "皇冠",
}


def _is_executable_bookmaker(bookmaker: str) -> bool:
    return bookmaker in EXECUTABLE_BOOKMAKER_ALLOWLIST


def extract_company_odds_quotes(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html or "", "html.parser")
    table = soup.find("table", id="datatb")
    if table is None:
        return []
    quotes: list[dict[str, Any]] = []
    for row in table.find_all("tr", recursive=False):
        if not ({"tr1", "tr2"} & set(row.get("class") or [])):
            continue
        cells = [normalize_text(cell.get_text(" ", strip=True)) for cell in row.find_all(["td", "th"], recursive=False)]
        if len(cells) < 3:
            continue
        values = _parse_float_values(cells[2])
        if len(values) < 6:
            continue
        bookmaker_id = normalize_text(str(row.get("id") or ""))
        bookmaker_label = cells[1] if len(cells) > 1 else cells[0]
        bookmaker = EXECUTABLE_BOOKMAKER_IDS.get(bookmaker_id, bookmaker_label)
        if not bookmaker or "平均" in bookmaker:
            continue
        quotes.append(
            {
                "bookmaker": bookmaker,
                "bookmaker_id": bookmaker_id,
                "initial_home_odds": values[0],
                "initial_draw_odds": values[1],
                "initial_away_odds": values[2],
                "home_odds": values[3],
                "draw_odds": values[4],
                "away_odds": values[5],
            }
        )
    return quotes


def select_bookmaker_allowlist(
    match_quote_sets: list[set[str]],
    *,
    coverage_target: float = 0.95,
) -> tuple[str, ...]:
    remaining = list(match_quote_sets)
    selected: list[str] = []
    candidates = sorted({bookmaker for quote_set in remaining for bookmaker in quote_set})
    while candidates and remaining:
        complete = sum(1 for quote_set in remaining if any(name in quote_set for name in selected))
        if complete / len(remaining) >= coverage_target:
            break
        best = max(candidates, key=lambda name: sum(1 for quote_set in remaining if name in quote_set))
        selected.append(best)
        candidates.remove(best)
    return tuple(selected)


def _normalized_kickoff_at(
    value: Any,
    *,
    issue: Any = "",
    reference_time: Any = "",
) -> str:
    text = normalize_text(str(value or ""))
    match = re.search(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})(?:日)?\s+(\d{1,2}):(\d{2})", text)
    if match:
        year, month, day, hour, minute = (int(item) for item in match.groups())
        try:
            return datetime(year, month, day, hour, minute).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return ""

    match = re.search(r"(?<!\d)(\d{1,2})[-/月](\d{1,2})(?:日)?\s+(\d{1,2}):(\d{2})", text)
    if not match:
        return ""
    month, day, hour, minute = (int(item) for item in match.groups())
    issue_text = normalize_text(str(issue or ""))
    if re.fullmatch(r"20\d{6}", issue_text):
        base_year = int(issue_text[:4])
    elif re.fullmatch(r"\d{5}", issue_text):
        base_year = 2000 + int(issue_text[:2])
    else:
        base_year = 0
    try:
        reference = datetime.fromisoformat(normalize_text(str(reference_time or "")))
    except ValueError:
        reference = None
    if not base_year:
        base_year = reference.year if reference is not None else datetime.now().year

    candidates: list[datetime] = []
    for year in (base_year - 1, base_year, base_year + 1):
        try:
            candidates.append(datetime(year, month, day, hour, minute))
        except ValueError:
            continue
    if not candidates:
        return ""
    kickoff = min(candidates, key=lambda item: abs(item - reference)) if reference else candidates[1]
    return kickoff.strftime("%Y-%m-%d %H:%M:%S")


def _is_pre_match_capture(captured_at: Any, kickoff_at: Any) -> bool:
    try:
        captured = datetime.fromisoformat(normalize_text(str(captured_at or "")))
        kickoff = datetime.fromisoformat(normalize_text(str(kickoff_at or "")))
    except ValueError:
        return False
    return captured < kickoff


def extract_average_odds(html: str) -> tuple[str, str, str, str, str, str]:
    soup = BeautifulSoup(html or "", "html.parser")
    for label in ("平均值", "平均欧赔"):
        label_node = soup.find(string=re.compile(label))
        if label_node is None:
            continue
        row = label_node.find_parent("tr")
        if row is None:
            continue
        for cell in row.find_all("td", recursive=False):
            values = re.findall(r"\d+\.\d+", normalize_text(cell.get_text(" ", strip=True)))
            if len(values) >= 6:
                return tuple(values[:6])

    average_row = re.search(
        r"(?:平均欧赔|平均值).*?(\d+\.\d+).*?(\d+\.\d+).*?(\d+\.\d+).*?(\d+\.\d+).*?(\d+\.\d+).*?(\d+\.\d+)",
        html,
        re.S,
    )
    if average_row:
        return average_row.groups()
    return extract_company_odds_medians(html)


def build_odds_summary(match: sqlite3.Row, ouzhi_html: str) -> str:
    init_win, init_draw, init_loss, now_win, now_draw, now_loss = extract_average_odds(
        ouzhi_html
    )
    if all([init_win, init_draw, init_loss, now_win, now_draw, now_loss]):
        deltas = (
            float(now_win) - float(init_win),
            float(now_draw) - float(init_draw),
            float(now_loss) - float(init_loss),
        )
        return (
            f"初赔 {init_win}/{init_draw}/{init_loss} -> "
            f"即时 {now_win}/{now_draw}/{now_loss}；"
            f"变化 {deltas[0]:+.2f}/{deltas[1]:+.2f}/{deltas[2]:+.2f}"
        )
    if match["list_odds_win"]:
        return (
            "列表均赔 "
            f"{match['list_odds_win']}/{match['list_odds_draw']}/{match['list_odds_loss']}"
        )
    return ""


def _default_ouzhi_url(match_id: str) -> str:
    return f"https://odds.500.com/fenxi/ouzhi-{match_id}.shtml"


def _fallback_ouzhi_url(match_id: str, current_url: str) -> str:
    default_url = _default_ouzhi_url(match_id)
    current = normalize_text(str(current_url or ""))
    return default_url if current and current != default_url else ""


def build_asian_handicap_summary(yazhi_html: str) -> str:
    return _format_asian_handicap_summary(extract_company_handicap_quotes(yazhi_html))


def _format_asian_handicap_summary(
    quotes: list[dict[str, Any]],
    *,
    captured_at: str = "",
) -> str:
    valid_quotes = []
    page_quotes = []
    for quote in quotes:
        bookmaker = str(quote.get("bookmaker") or "").strip()
        if not bookmaker:
            continue
        try:
            values = {
                key: float(quote[key])
                for key in (
                    "initial_home_odds",
                    "initial_line",
                    "initial_away_odds",
                    "current_home_odds",
                    "current_line",
                    "current_away_odds",
                )
            }
        except (KeyError, TypeError, ValueError):
            continue
        if not all(
            0 < values[key] < float("inf")
            for key in ("initial_home_odds", "initial_away_odds", "current_home_odds", "current_away_odds")
        ):
            continue
        if not all(format_handicap_magnitude(values[key]) for key in ("initial_line", "current_line")):
            continue
        bookmaker_id = str(quote.get("bookmaker_id") or "")
        if _is_executable_bookmaker(bookmaker):
            valid_quotes.append({**quote, **values, "bookmaker": bookmaker})
        elif bookmaker_id.isdigit():
            page_quotes.append({**quote, **values, "bookmaker": f"{bookmaker}（500编号{bookmaker_id}）"})

    if valid_quotes:
        selected = min(
            valid_quotes,
            key=lambda quote: (
                quote["bookmaker"] != "立博",
                EXECUTABLE_BOOKMAKER_ALLOWLIST.index(quote["bookmaker"]),
            ),
        )
    elif page_quotes:
        valid_quotes = page_quotes
        selected = page_quotes[0]
    else:
        return ""
    preferred_quotes = [
        quote for bookmaker in ("Bet365", "立博")
        for quote in valid_quotes
        if quote["bookmaker"] == bookmaker
    ]
    analysis_quotes = preferred_quotes or [selected]

    def _format_quote(quote: Mapping[str, Any], prefix: str) -> str:
        line = quote[f"{prefix}_line"]
        magnitude = format_handicap_magnitude(line)
        direction = "主队让" if line < 0 else "主队受让" if line > 0 else ""
        return (
            f"{quote[f'{prefix}_home_odds']:g}/{direction}{magnitude}/"
            f"{quote[f'{prefix}_away_odds']:g}"
        )

    selected_capture = str(selected.get("captured_at") or captured_at)
    timestamp = f"；快照时间={selected_capture}" if selected_capture else ""
    company_details = "；".join(
        f"{quote['bookmaker']} 初盘 {_format_quote(quote, 'initial')} -> "
        f"即时 {_format_quote(quote, 'current')}"
        for quote in analysis_quotes
    )
    submitted_companies = "、".join(quote["bookmaker"] for quote in analysis_quotes)
    return (
        f"500亚盘单公司 初盘 {_format_quote(selected, 'initial')} -> 即时 {_format_quote(selected, 'current')}"
        f"；盘口公司={selected['bookmaker']}；有效公司={len(valid_quotes)}"
        f"；提交公司={submitted_companies}；公司明细={company_details}"
        f"{timestamp}；来源=500.com/yazhi"
    )


def build_asian_handicap_summary_from_quotes(
    quotes: list[dict[str, Any]],
    *,
    captured_at: str,
    kickoff_at: str,
) -> str:
    if not captured_at or not kickoff_at or captured_at >= kickoff_at:
        return ""
    return _format_asian_handicap_summary(quotes, captured_at=captured_at)


def build_asian_handicap_summary_from_snapshots(
    snapshots: list[Mapping[str, Any]],
    *,
    kickoff_at: str,
    allow_historical: bool = False,
) -> str:
    paired: dict[tuple[str, str], dict[str, Any]] = {}
    for row in snapshots:
        market_type = str(_field_value(row, "market_type", "") or "")
        bookmaker = str(_field_value(row, "bookmaker", "") or "")
        captured_at = str(_field_value(row, "captured_at", "") or "")
        source_url = str(_field_value(row, "source_url", "") or "")
        executable = bool(_field_value(row, "is_executable", 0))
        if (
            market_type not in {"handicap", "handicap_opening"}
            or not bookmaker
            or not captured_at
            or urlparse(source_url).hostname != "odds.500.com"
            or (allow_historical and executable)
            or (not allow_historical and (captured_at >= kickoff_at or not executable))
        ):
            continue
        quote = paired.setdefault((bookmaker, captured_at), {"bookmaker": bookmaker})
        prefix = "current" if market_type == "handicap" else "initial"
        quote[f"{prefix}_line"] = _field_value(row, "handicap_line", 0.0)
        quote[f"{prefix}_home_odds"] = _field_value(row, "handicap_home_odds", 0.0)
        quote[f"{prefix}_away_odds"] = _field_value(row, "handicap_away_odds", 0.0)

    latest_by_bookmaker: dict[str, dict[str, Any]] = {}
    for (bookmaker, captured_at), quote in paired.items():
        required = (
            "initial_line",
            "initial_home_odds",
            "initial_away_odds",
            "current_line",
            "current_home_odds",
            "current_away_odds",
        )
        if not all(key in quote for key in required):
            continue
        candidate = {**quote, "captured_at": captured_at}
        previous = latest_by_bookmaker.get(bookmaker)
        if previous is None or captured_at > previous["captured_at"]:
            latest_by_bookmaker[bookmaker] = candidate

    quotes = list(latest_by_bookmaker.values())
    latest_capture = max(
        (str(quote["captured_at"]) for quote in quotes),
        default="",
    )
    return _format_asian_handicap_summary(quotes, captured_at=latest_capture)


def extract_company_handicap_quotes(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html or "", "html.parser")
    quotes: list[dict[str, Any]] = []
    for row in soup.find_all("tr"):
        if not ({"tr1", "tr2"} & set(row.get("class") or [])) or row.get("xls") != "row":
            continue
        nested_rows = row.select("table.pl_table_data tr")
        if len(nested_rows) < 2:
            continue
        direct_cells = row.find_all("td", recursive=False)
        bookmaker_id = normalize_text(str(row.get("id") or ""))
        bookmaker_label = normalize_text(direct_cells[1].get_text(" ", strip=True)) if len(direct_cells) > 1 else ""
        bookmaker = EXECUTABLE_BOOKMAKER_IDS.get(bookmaker_id, bookmaker_label)
        if not bookmaker:
            continue
        current_cells = nested_rows[0].find_all("td")
        initial_cells = nested_rows[1].find_all("td")
        current = [normalize_text(cell.get_text(" ", strip=True)) for cell in current_cells]
        initial = [normalize_text(cell.get_text(" ", strip=True)) for cell in initial_cells]
        if len(current) < 3 or len(initial) < 3:
            continue
        current_home = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", current[0])
        current_away = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", current[2])
        initial_home = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", initial[0])
        initial_away = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", initial[2])
        if not all((current_home, current_away, initial_home, initial_away)):
            continue
        current_ref = normalize_text(str(current_cells[1].get("ref") or ""))
        initial_ref = normalize_text(str(initial_cells[1].get("ref") or ""))
        current_ref_valid = bool(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", current_ref)) and bool(format_handicap_magnitude(current_ref))
        initial_ref_valid = bool(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", initial_ref)) and bool(format_handicap_magnitude(initial_ref))
        if not current_ref_valid and not has_parseable_asian_handicap_summary(
            f"初盘 1/{current[1]}/1 -> 即时 1/{current[1]}/1"
        ):
            continue
        if not initial_ref_valid and not has_parseable_asian_handicap_summary(
            f"初盘 1/{initial[1]}/1 -> 即时 1/{initial[1]}/1"
        ):
            continue
        current_line = _handicap_line_to_float(current[1])
        initial_line = _handicap_line_to_float(initial[1])
        if re.search(r"[\u4e00-\u9fff]", current[1]):
            current_line = -current_line
        if re.search(r"[\u4e00-\u9fff]", initial[1]):
            initial_line = -initial_line
        if current_ref_valid:
            current_line = float(current_ref)
        if initial_ref_valid:
            initial_line = float(initial_ref)
        parsed = {
            "initial_home_odds": float(initial_home.group(1)),
            "initial_line": initial_line,
            "initial_away_odds": float(initial_away.group(1)),
            "current_home_odds": float(current_home.group(1)),
            "current_line": current_line,
            "current_away_odds": float(current_away.group(1)),
        }
        if parsed["current_home_odds"] <= 0 or parsed["current_away_odds"] <= 0:
            continue
        quotes.append({"bookmaker": bookmaker, "bookmaker_id": bookmaker_id, **parsed})
    return quotes


def parse_over_under_summary(summary: str, *, allow_historical: bool = False) -> dict[str, Any]:
    """Read a real, complete pre-match 500 single-bookmaker total quote."""
    try:
        quote = json.loads(summary)
        if not isinstance(quote, dict) or quote.get("source") != "500":
            return {}
        bookmaker_id = str(quote.get("bookmaker_id", ""))
        bookmaker = EXECUTABLE_BOOKMAKER_IDS.get(bookmaker_id, "")
        if not _is_executable_bookmaker(bookmaker) or quote.get("bookmaker") != bookmaker:
            return {}
        source_url = str(quote.get("source_url", ""))
        parsed_url = urlparse(source_url)
        if parsed_url.scheme != "https" or parsed_url.hostname != "odds.500.com" or not re.fullmatch(
            r"/fenxi/daxiao-\d+\.shtml", parsed_url.path,
        ):
            return {}
        captured_at = str(quote.get("captured_at", ""))
        kickoff_at = str(quote.get("kickoff_at", ""))
        if allow_historical:
            datetime.fromisoformat(captured_at)
            datetime.fromisoformat(kickoff_at)
        elif not _is_pre_match_capture(captured_at, kickoff_at):
            return {}
        parsed = {}
        for prefix in ("initial", "current"):
            for suffix in ("line", "over_odds", "under_odds"):
                key = f"{prefix}_{suffix}"
                value = quote[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return {}
                value = float(value)
                if not 0 < value < float("inf"):
                    return {}
                if suffix == "line" and abs(value * 4 - round(value * 4)) > 1e-9:
                    return {}
                parsed[key] = value
        raw_quotes = quote.get("quotes")
        parsed_quotes: list[dict[str, Any]] = []
        if raw_quotes is not None:
            if not isinstance(raw_quotes, list) or not raw_quotes:
                return {}
            for raw_quote in raw_quotes:
                if not isinstance(raw_quote, dict):
                    return {}
                bookmaker_name = str(raw_quote.get("bookmaker", "") or "")
                if not _is_executable_bookmaker(bookmaker_name):
                    return {}
                parsed_quote = {"bookmaker": bookmaker_name}
                for key in (
                    "initial_line",
                    "initial_over_odds",
                    "initial_under_odds",
                    "current_line",
                    "current_over_odds",
                    "current_under_odds",
                ):
                    value = raw_quote.get(key)
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        return {}
                    value = float(value)
                    if not 0 < value < float("inf"):
                        return {}
                    if key.endswith("_line") and abs(value * 4 - round(value * 4)) > 1e-9:
                        return {}
                    parsed_quote[key] = value
                parsed_quotes.append(parsed_quote)
        if not parsed_quotes:
            parsed_quotes = [{"bookmaker": bookmaker, **parsed}]
        return {
            "source": "500", "bookmaker_id": bookmaker_id, "bookmaker": bookmaker,
            "source_url": source_url, "captured_at": captured_at, "kickoff_at": kickoff_at,
            **parsed, "quotes": parsed_quotes,
        }
    except (KeyError, TypeError, ValueError, OverflowError):
        return {}


def extract_company_over_under_quotes(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html or "", "html.parser")
    table = soup.find("table", id="datatb")
    if table is None:
        return []
    quotes = []
    for row in table.find_all("tr"):
        if row.get("xls") != "row" or not ({"tr1", "tr2"} & set(row.get("class") or [])):
            continue
        bookmaker_id = str(row.get("id", ""))
        bookmaker = EXECUTABLE_BOOKMAKER_IDS.get(bookmaker_id, "")
        if not _is_executable_bookmaker(bookmaker):
            continue
        nested_rows = row.select("table.pl_table_data tr")
        if len(nested_rows) != 2:
            continue
        quote = {"bookmaker_id": bookmaker_id, "bookmaker": bookmaker}
        for prefix, nested_row in zip(("current", "initial"), nested_rows):
            cells = nested_row.find_all("td", recursive=False)
            if len(cells) < 3:
                break
            texts = [normalize_text(cell.get_text(" ", strip=True)).strip("↑↓ ") for cell in cells[:3]]
            if not all(re.fullmatch(r"\d+(?:\.\d+)?", texts[index]) for index in (0, 2)):
                break
            if not re.fullmatch(r"\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", texts[1]):
                break
            parts = [float(part) for part in texts[1].split("/")]
            if len(parts) == 2 and (parts[1] - parts[0] != 0.5 or any(part * 2 != round(part * 2) for part in parts)):
                break
            line = sum(parts) / len(parts)
            reference = str(cells[1].get("ref", "")).strip()
            if reference and (not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", reference) or abs(abs(float(reference)) - line) > 1e-9):
                break
            if not 0 < line < float("inf") or abs(line * 4 - round(line * 4)) > 1e-9:
                break
            over_odds, under_odds = float(texts[0]), float(texts[2])
            if not all(0 < value < float("inf") for value in (over_odds, under_odds)):
                break
            quote.update({f"{prefix}_line": line, f"{prefix}_over_odds": over_odds, f"{prefix}_under_odds": under_odds})
        else:
            quotes.append(quote)
    return quotes


def build_over_under_summary(
    html: str, *, captured_at: str, kickoff_at: str, source_url: str,
    allow_historical: bool = False,
) -> str:
    quotes = extract_company_over_under_quotes(html)
    quotes.sort(key=lambda quote: (
        quote["bookmaker"] != "Bet365",
        quote["bookmaker"] != "立博",
        EXECUTABLE_BOOKMAKER_ALLOWLIST.index(quote["bookmaker"]),
    ))
    preferred_quotes = [
        quote for bookmaker in ("Bet365", "立博")
        for quote in quotes
        if quote["bookmaker"] == bookmaker
    ]
    selected_quotes = preferred_quotes or quotes[:1]
    for quote in selected_quotes[:1]:
        summary = json.dumps({
            **quote,
            "quotes": selected_quotes[:2],
            "source": "500",
            "source_url": source_url,
            "captured_at": captured_at,
            "kickoff_at": kickoff_at,
        }, ensure_ascii=False)
        if parse_over_under_summary(summary, allow_historical=allow_historical):
            return summary
    return ""


def build_heat_summary(match: sqlite3.Row, touzhu_html: str) -> str:
    return build_betting_ratio_summary(match, touzhu_html)


def _format_ratio_percent(value: Any) -> str:
    text = normalize_text(str(value or "")).rstrip("%")
    if not text:
        return ""
    return f"{text}%"


def _extract_betfair_trade_ratio(touzhu_html: str) -> dict[str, list[str]]:
    soup = BeautifulSoup(touzhu_html or "", "html.parser")
    rows: list[dict[str, str]] = []
    for table_row in soup.find_all("tr"):
        cells = [
            normalize_text(cell.get_text(" ", strip=True))
            for cell in table_row.find_all(["th", "td"])
        ]
        if len(cells) < 7:
            continue
        if not re.fullmatch(r"\d+(?:\.\d+)?%", cells[2] or ""):
            continue
        if not re.fullmatch(r"\d+(?:\.\d+)?%", cells[4] or ""):
            continue
        if not re.fullmatch(r"\d[\d,]*(?:\.\d+)?", cells[6] or ""):
            continue
        rows.append(
            {
                "ratio": _format_ratio_percent(cells[4]),
                "price": cells[5],
                "volume": cells[6].replace(",", ""),
            }
        )
        if len(rows) == 3:
            break
    if len(rows) < 3:
        return {}
    return {
        "ratios": [row["ratio"] for row in rows],
        "prices": [row["price"] for row in rows],
        "volumes": [row["volume"] for row in rows],
    }


def _extract_500_probability_ratio(touzhu_html: str) -> list[str]:
    soup = BeautifulSoup(touzhu_html or "", "html.parser")
    rows: list[tuple[str, str, str]] = []
    for table_row in soup.find_all("tr"):
        cells = [
            normalize_text(cell.get_text(" ", strip=True))
            for cell in table_row.find_all(["th", "td"])
        ]
        if len(cells) < 3:
            continue
        percent_index = next(
            (
                idx
                for idx, cell in enumerate(cells[1:], start=1)
                if re.fullmatch(r"\d+(?:\.\d+)?%", cell or "")
            ),
            None,
        )
        if percent_index is None:
            continue
        if any(re.fullmatch(r"\d+(?:\.\d+)?%", cell or "") for cell in cells[percent_index + 1 :]):
            continue
        odds_index = percent_index - 1
        if odds_index <= 0 or not re.fullmatch(r"\d+(?:\.\d+)?", cells[odds_index] or ""):
            continue
        label = cells[0]
        if not label or label in {"-", "--"}:
            continue
        rows.append((label, cells[odds_index], _format_ratio_percent(cells[percent_index])))
        if len(rows) == 3:
            break
    if len(rows) != 3:
        return []
    if "平" not in rows[1][0]:
        return []
    values = [float(ratio.rstrip("%")) for _label, _odds, ratio in rows]
    if not 99.0 <= sum(values) <= 101.0:
        return []
    return [ratio for _label, _odds, ratio in rows]


def build_betting_ratio_summary(match: sqlite3.Row, touzhu_html: str) -> str:
    if match["list_heat_win"]:
        return (
            f"投注比 胜{_format_ratio_percent(match['list_heat_win'])} "
            f"平{_format_ratio_percent(match['list_heat_draw'])} "
            f"负{_format_ratio_percent(match['list_heat_loss'])}"
        )
    probability_ratios = _extract_500_probability_ratio(touzhu_html)
    if probability_ratios:
        win, draw, loss = probability_ratios
        return f"投注比 胜{win} 平{draw} 负{loss}"
    trade = _extract_betfair_trade_ratio(touzhu_html)
    if not trade:
        return ""
    win, draw, loss = trade["ratios"]
    summary = f"必发交易比 胜{win} 平{draw} 负{loss}"
    volumes = "/".join(trade["volumes"])
    prices = "/".join(trade["prices"])
    if volumes:
        summary = f"{summary}；成交量 {volumes}"
    if prices:
        summary = f"{summary}；成交价 {prices}"
    return summary


def _emit_progress(progress_callback, **payload) -> None:
    if progress_callback is None:
        return
    progress_callback(**payload)


def _supplement_missing_dimensions(
    match: sqlite3.Row,
    analysis: dict,
    missing_dimensions: list[str],
) -> None:
    """通过免费公开资源补采缺失维度，直接修改 analysis 字典。"""
    if _env_flag("FOOTBALL_SKIP_EXTERNAL_SUPPLEMENT"):
        existing_remarks = split_lines(str(_field_value(analysis, "remarks", "") or ""))
        existing_remarks.append(
            "外部公开源补采跳过：FOOTBALL_SKIP_EXTERNAL_SUPPLEMENT=1"
        )
        analysis["remarks"] = "\n".join(unique_non_empty(existing_remarks))
        return

    home_team = match["home_team"]
    away_team = match["away_team"]
    league = match["league"]
    match_time = match["match_time"] if "match_time" in match.keys() else ""

    supplement = supplement_match_data(
        home_team=home_team,
        away_team=away_team,
        league=league,
        match_time=match_time,
        missing_dimensions=missing_dimensions,
        missing_fields=missing_dimension_fields(missing_dimensions),
    )
    requested_fields = set(missing_dimension_fields(missing_dimensions))

    # 合并补采结果到 analysis
    if "elo_home" in requested_fields and supplement.get("elo_home") and not _field_value(analysis, "elo_home"):
        analysis["elo_home"] = supplement["elo_home"]
    if "elo_away" in requested_fields and supplement.get("elo_away") and not _field_value(analysis, "elo_away"):
        analysis["elo_away"] = supplement["elo_away"]
    existing_market_value = normalize_text(str(_field_value(analysis, "market_value_summary") or ""))
    if "market_value_summary" in requested_fields and supplement.get("market_value_summary") and (
        not existing_market_value
        or any(token in existing_market_value for token in COLLECTION_PLACEHOLDER_TEXTS)
    ):
        analysis["market_value_summary"] = supplement["market_value_summary"]
    if (
        "head_to_head_summary" in requested_fields
        and supplement.get("head_to_head_summary")
        and not _field_value(analysis, "head_to_head_summary")
    ):
        analysis["head_to_head_summary"] = supplement["head_to_head_summary"]
        if "motivation_or_schedule_notes" in requested_fields:
            analysis["motivation_or_schedule_notes"] = extract_motivation(
                match, supplement["head_to_head_summary"]
            )
    if "recent_form_home" in requested_fields and supplement.get("recent_form_home") and not _field_value(analysis, "recent_form_home"):
        analysis["recent_form_home"] = supplement["recent_form_home"]
    if "recent_form_away" in requested_fields and supplement.get("recent_form_away") and not _field_value(analysis, "recent_form_away"):
        analysis["recent_form_away"] = supplement["recent_form_away"]
    if "injury_or_lineup_notes" in requested_fields and supplement.get("injury_or_lineup_notes"):
        existing = normalize_text(str(_field_value(analysis, "injury_or_lineup_notes", "") or ""))
        placeholder_tokens = COLLECTION_PLACEHOLDER_TEXTS
        if not existing or any(tok in existing for tok in placeholder_tokens):
            analysis["injury_or_lineup_notes"] = supplement["injury_or_lineup_notes"]

    # 更新来源链接
    if supplement.get("sources"):
        existing_links = unique_non_empty(
            split_lines(str(_field_value(analysis, "media_source_links", "") or ""))
        )
        existing_sources = unique_non_empty(
            split_lines(str(_field_value(analysis, "collected_sources", "") or ""))
        )
        for src in supplement["sources"]:
            if ":" in src:
                label, url = src.split(":", 1)
                url = normalize_text(url)
                label = normalize_text(label)
                if url and url not in existing_links:
                    existing_links.append(url)
                    existing_sources.append(label)
        analysis["media_source_links"] = "\n".join(existing_links)
        analysis["collected_sources"] = "\n".join(existing_sources)

    # 记录补采备注
    if supplement.get("errors"):
        existing_remarks = split_lines(str(_field_value(analysis, "remarks", "") or ""))
        for err in supplement["errors"]:
            existing_remarks.append(f"补充采集备注：{err}")
        analysis["remarks"] = "\n".join(unique_non_empty(existing_remarks))


def _fetch_collection_html(url: str, backend: str, page_cache: dict | None) -> str:
    if page_cache is None:
        return fetch_html(url, backend=backend)
    key = (url, backend)
    if key not in page_cache:
        try:
            html = fetch_html(url, backend=backend)
            page_cache[key] = (html, datetime.now().isoformat(sep=" ", timespec="seconds"))
        except Exception as exc:  # noqa: BLE001
            page_cache[key] = exc
    value = page_cache[key]
    if isinstance(value, Exception):
        raise RuntimeError(str(value)) from value
    return value[0] if isinstance(value, tuple) else value


def _repair_market_dimension_fields(
    match: Mapping[str, Any],
    analysis: dict[str, Any],
    missing_fields: list[str],
    *, page_cache: dict | None = None,
) -> bool:
    """用赛前快照或亚盘页面修复摘要缺口；赛后只恢复摘要，不制造可执行快照。"""
    field = ASIAN_HANDICAP_REQUIRED_FIELD
    if field not in missing_fields:
        return False

    match_id = str(_field_value(match, "match_id", "") or "").strip()
    url = str(_field_value(match, "yazhi_url", "") or "").strip()
    if not url and match_id:
        url = f"https://odds.500.com/fenxi/yazhi-{match_id}.shtml"
    kickoff_at = str(
        _field_value(analysis, "kickoff_at", "")
        or _field_value(match, "kickoff_at", "")
        or ""
    ).strip()
    if not kickoff_at:
        kickoff_at = _normalized_kickoff_at(
            str(_field_value(match, "match_time", "") or ""),
            issue=str(_field_value(match, "issue", "") or ""),
            reference_time=str(_field_value(analysis, "collected_at", "") or ""),
        )

    attempts: list[str] = []
    summary = ""
    source = "500.com/prematch_snapshots"
    stage = "existing"
    try:
        snapshots = list_odds_snapshots_for_match(match_id)
        summary = build_asian_handicap_summary_from_snapshots(
            snapshots,
            kickoff_at=kickoff_at,
        )
        if has_parseable_asian_handicap_summary(summary):
            attempts.append("赛前快照=有效")
        else:
            summary = build_asian_handicap_summary_from_snapshots(
                snapshots,
                kickoff_at=kickoff_at,
                allow_historical=True,
            )
            if has_parseable_asian_handicap_summary(summary):
                source = "500.com/non_executable_historical_snapshots"
                stage = "historical"
                attempts.append("赛后非执行快照=有效")
            else:
                attempts.append("赛前快照=不足；赛后非执行快照=不足")
    except Exception as exc:  # noqa: BLE001
        attempts.append(f"赛前/历史快照={exc}")

    if not has_parseable_asian_handicap_summary(summary):
        for backend in ("requests", "playwright-cli"):
            if backend == "playwright-cli" and (
                _env_flag("FOOTBALL_SKIP_EXTERNAL_SUPPLEMENT")
                or _env_flag("FOOTBALL_SKIP_PLAYWRIGHT_FIELD_FALLBACK")
            ):
                attempts.append("playwright-cli=配置跳过")
                continue
            try:
                html = _fetch_collection_html(url, backend, page_cache)
                observed_at = datetime.now().isoformat(sep=" ", timespec="seconds")
                cached = page_cache.get((url, backend)) if page_cache is not None else None
                captured_at = cached[1] if isinstance(cached, tuple) else observed_at if page_cache is None else ""
                is_prematch = bool(kickoff_at) and _is_pre_match_capture(captured_at, kickoff_at) and _is_pre_match_capture(observed_at, kickoff_at)
                summary = build_asian_handicap_summary(html)
                quotes = extract_company_handicap_quotes(html)
                if not has_parseable_asian_handicap_summary(summary) and is_prematch:
                    summary = build_asian_handicap_summary_from_quotes(
                        quotes,
                        captured_at=captured_at,
                        kickoff_at=kickoff_at,
                    )
                if not has_parseable_asian_handicap_summary(summary):
                    attempts.append(f"{backend}=缺少可解析初盘/即时盘口及双方水位")
                    continue

                if is_prematch:
                    snapshots = []
                    for quote in quotes:
                        odds_keys = (
                            "initial_home_odds",
                            "initial_away_odds",
                            "current_home_odds",
                            "current_away_odds",
                        )
                        if min(float(quote.get(key) or 0) for key in odds_keys) <= 0:
                            continue
                        for prefix, market_type in (
                            ("initial", "handicap_opening"),
                            ("current", "handicap"),
                        ):
                            snapshots.append(
                                {
                                    "match_id": match_id,
                                    "market_type": market_type,
                                    "bookmaker": quote["bookmaker"],
                                    "captured_at": captured_at,
                                    "home_odds": 0.0,
                                    "draw_odds": 0.0,
                                    "away_odds": 0.0,
                                    "kickoff_at": kickoff_at,
                                    "source_url": url,
                                    "handicap_line": quote[f"{prefix}_line"],
                                    "handicap_home_odds": quote[f"{prefix}_home_odds"],
                                    "handicap_away_odds": quote[f"{prefix}_away_odds"],
                                    "is_executable": int(
                                        _is_executable_bookmaker(quote["bookmaker"])
                                    ),
                                }
                            )
                    if snapshots:
                        save_odds_snapshots(snapshots)
                    source = f"500.com/yazhi; captured_at={captured_at}"
                    stage = "primary" if backend == "requests" else "playwright-cli"
                else:
                    source = f"500.com/yazhi historical page; captured_at={captured_at}"
                    stage = "historical"
                attempts.append(
                    f"{backend}=有效"
                    if is_prematch
                    else f"{backend}=历史页面有效（不作赛前执行数据）"
                )
                break
            except Exception as exc:  # noqa: BLE001
                summary = ""
                attempts.append(f"{backend}={exc}")

    repaired = has_parseable_asian_handicap_summary(summary)
    detail = "；".join(attempts)
    analysis["remarks"] = "\n".join(
        unique_non_empty(
            split_lines(str(analysis.get("remarks", "") or ""))
            + [f"摘要复核亚盘自动修复{'成功' if repaired else '失败'}：{detail}"]
        )
    )
    if not repaired:
        return False

    analysis[field] = summary
    analysis["media_source_links"] = "\n".join(
        unique_non_empty(split_lines(str(analysis.get("media_source_links", "") or "")) + [url])
    )
    analysis["collected_sources"] = "\n".join(
        unique_non_empty(
            split_lines(str(analysis.get("collected_sources", "") or ""))
            + ["500亚盘定向修复"]
        )
    )
    quality = [
        line
        for line in split_lines(str(analysis.get("collection_quality_summary", "") or ""))
        if not line.startswith(f"dim3_market.{field}:")
    ]
    quality.append(
        f"dim3_market.{field}: status=success; stage={stage}; source={source}; quality=0.86"
    )
    analysis["collection_quality_summary"] = "\n".join(quality)
    return True



def _repair_prematch_500_dimension_fields(
    match: Mapping[str, Any],
    analysis: dict[str, Any],
    missing_fields: list[str],
    *, page_cache: dict | None = None,
) -> bool:
    """从 500 浏览器数据页补采四项缺口，只接受开球前完成的抓取。"""
    fields = [field for field in dict.fromkeys(missing_fields) if field in {
        "recent_form_home", "recent_form_away", "home_away_form", "head_to_head_summary",
    }]
    if not fields:
        return False
    kickoff_at = str(_field_value(analysis, "kickoff_at") or _field_value(match, "kickoff_at") or "")
    if not kickoff_at:
        kickoff_at = _normalized_kickoff_at(
            _field_value(match, "match_time"), issue=_field_value(match, "issue"),
            reference_time=_field_value(analysis, "collected_at"),
        )
    current_h2h = normalize_text(str(_field_value(analysis, "head_to_head_summary", "") or ""))
    h2h_already_usable = current_h2h in LEGITIMATE_EMPTY_TEXTS or has_valid_prematch_head_to_head_summary(
        current_h2h,
        kickoff_at,
    )
    if "head_to_head_summary" not in fields and not h2h_already_usable:
        fields.append("head_to_head_summary")
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    repaired = []
    if not kickoff_at or not _is_pre_match_capture(now, kickoff_at):
        detail = "已开球或开球时间不明确，不使用当前页面补写赛前字段"
    elif _env_flag("FOOTBALL_SKIP_EXTERNAL_SUPPLEMENT") or _env_flag("FOOTBALL_SKIP_PLAYWRIGHT_FIELD_FALLBACK"):
        detail = "配置已禁用浏览器补采"
    else:
        url = str(_field_value(match, "shuju_url") or "").strip()
        if not url:
            url = f"https://odds.500.com/fenxi/shuju-{_field_value(match, 'match_id')}.shtml"
        try:
            html = _fetch_collection_html(url, "playwright-cli", page_cache)
            observed_at = datetime.now().isoformat(sep=" ", timespec="seconds")
            cached = page_cache.get((url, "playwright-cli")) if page_cache is not None else None
            captured_at = cached[1] if isinstance(cached, tuple) else observed_at if page_cache is None else ""
            if not _is_pre_match_capture(captured_at, kickoff_at) or not _is_pre_match_capture(observed_at, kickoff_at):
                raise ValueError("抓取完成时已开球，不使用本次结果")
            recent_home, recent_away = extract_recent_forms(html)
            values = {
                "recent_form_home": recent_home, "recent_form_away": recent_away,
                "home_away_form": extract_home_away_form(html),
                "head_to_head_summary": extract_h2h(html),
            }
            analysis["recent_form_details"] = json.dumps(
                extract_recent_form_details(html, {**dict(match), "kickoff_at": kickoff_at}), ensure_ascii=False,
            )
            for field in fields:
                value = values[field]
                valid = bool(value) and not any(token in value for token in COLLECTION_PLACEHOLDER_TEXTS)
                if field == "home_away_form":
                    valid = valid and has_parseable_home_away_form(value)
                elif field == "head_to_head_summary":
                    valid = valid and (value in LEGITIMATE_EMPTY_TEXTS or has_valid_prematch_head_to_head_summary(value, kickoff_at))
                if not valid:
                    continue
                analysis[field] = value
                repaired.append(field)
                dimension = "dim2_dynamics" if field == "head_to_head_summary" else "dim1_strength"
                prefix = f"{dimension}.{field}:"
                quality = [line for line in split_lines(str(analysis.get("collection_quality_summary", "") or "")) if not line.startswith(prefix)]
                quality.append(f"{prefix} status=success; stage=playwright-cli; source=500.com/shuju; quality=0.86; captured_at={captured_at}; url={url}")
                analysis["collection_quality_summary"] = "\n".join(quality)
            if repaired:
                analysis["kickoff_at"] = kickoff_at
                analysis["media_source_links"] = "\n".join(unique_non_empty(split_lines(str(analysis.get("media_source_links", "") or "")) + [url]))
                analysis["collected_sources"] = "\n".join(unique_non_empty(split_lines(str(analysis.get("collected_sources", "") or "")) + ["500数据页浏览器定向补采"]))
            remaining = [FIELD_LABELS[field] for field in fields if field not in repaired]
            detail = "已补齐 " + "、".join(FIELD_LABELS[field] for field in repaired) if repaired else "未解析出有效字段"
            if remaining:
                detail += "；仍缺少 " + "、".join(remaining)
        except Exception as exc:  # noqa: BLE001
            detail = f"抓取或解析失败：{str(exc)[:240]}"
    analysis["remarks"] = "\n".join(unique_non_empty(
        split_lines(str(analysis.get("remarks", "") or "")) + [f"500四项定向补采：{detail}"],
    ))
    return bool(repaired)


@serialized_match_operation
@collection_browser_session(_browser_state_file)
def collect_match(
    match_id: str, progress_callback=None, *, fast_mode: bool = False,
    defer_feature_snapshot: bool = False, page_cache: dict | None = None,
) -> dict:
    page_cache = page_cache if page_cache is not None else {}
    attempted_fields: set[str] = set()
    match = get_match(match_id)
    if match is None:
        raise RuntimeError(f"未找到 match_id={match_id} 的对赛。")

    save_failed_analysis(
        match_id,
        f"{COLLECTION_FAILURE_PREFIX}本次采集尚未完成",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    match_label = f"{match['home_team']} vs {match['away_team']}"
    _emit_progress(
        progress_callback,
        current_item_label=match_label,
        current_step="准备采集",
        message=f"准备采集：{match_label}",
    )

    _emit_progress(
        progress_callback,
        current_step="抓取 500 页面",
        message=f"正在并发抓取 500 基础页面和大小球盘口：{match_label}",
    )
    ouzhi_url = match["ouzhi_url"] if "ouzhi_url" in match.keys() and match["ouzhi_url"] else _default_ouzhi_url(match_id)
    yazhi_url = match["yazhi_url"] if "yazhi_url" in match.keys() and match["yazhi_url"] else f"https://odds.500.com/fenxi/yazhi-{match_id}.shtml"
    source_id = re.search(r"(?:shuju|yazhi)-(\d+)\.shtml", str(match["shuju_url"] or yazhi_url))
    over_under_url = f"https://odds.500.com/fenxi/daxiao-{source_id.group(1)}.shtml" if source_id else ""
    page_urls = {
        "shuju": match["shuju_url"],
        "ouzhi": ouzhi_url,
        "touzhu": match["touzhu_url"],
        "yazhi": yazhi_url,
    }
    if over_under_url:
        page_urls["over_under"] = over_under_url
    over_under_errors: dict[str, str] = {}
    try:
        base_pages = fetch_html_batch(
            page_urls,
            max_workers=5,
            optional_keys={"over_under"},
            optional_errors=over_under_errors,
        )
    except Exception as exc:  # noqa: BLE001
        save_failed_analysis(
            match_id, f"{COLLECTION_FAILURE_PREFIX}{exc}",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        raise
    shuju_html = base_pages["shuju"]
    ouzhi_html = base_pages["ouzhi"]
    touzhu_html = base_pages["touzhu"]
    yazhi_html = base_pages["yazhi"]
    over_under_html = base_pages.get("over_under", "")
    base_captured_at = datetime.now().isoformat(sep=" ", timespec="seconds")
    over_under_captured_at = base_captured_at if over_under_html else ""
    over_under_note = (
        f"大小球盘口采集未完成：{over_under_errors['over_under'][:240]}"
        if over_under_errors.get("over_under")
        else ""
    )
    backend = resolve_scraper_backend()
    page_cache.update({
        (url, backend): (base_pages[key], base_captured_at)
        for key, url in {
            "shuju": match["shuju_url"], "ouzhi": ouzhi_url,
            "touzhu": match["touzhu_url"], "yazhi": yazhi_url,
        }.items()
    })
    if not over_under_url and not over_under_note:
        over_under_note = "大小球盘口采集未完成：缺少有效的 500 数据页赛事编号"

    _emit_progress(
        progress_callback,
        current_step="解析基础数据",
        message=f"正在解析维度一/三基础数据：{match_label}",
    )
    recent_home, recent_away = extract_recent_forms(shuju_html)
    h2h_summary = extract_h2h(shuju_html)
    lineup_notes = extract_lineup_notes(shuju_html)

    lineup_structured = {}
    try:
        strength_snapshot = extract_strength_snapshots(match, shuju_html)
    except Exception as exc:  # noqa: BLE001
        strength_snapshot = {
            "elo_home": "",
            "elo_away": "",
            "source_url": "",
            "source_label": "",
            "note": f"Elo 替代指标采集失败：{exc}",
        }

    remarks = ["精简展示模式：优先保留关键数据值和对比，弱化长文本描述。"]
    if strength_snapshot["note"]:
        remarks.append(strength_snapshot["note"])

    selected_ouzhi_url = ouzhi_url
    european_odds_summary = build_odds_summary(match, ouzhi_html)
    if not european_odds_summary:
        fallback_url = _fallback_ouzhi_url(match_id, ouzhi_url)
        if fallback_url:
            try:
                fallback_ouzhi_html = fetch_html(fallback_url)
                fallback_summary = build_odds_summary(match, fallback_ouzhi_html)
                if fallback_summary:
                    ouzhi_html = fallback_ouzhi_html
                    selected_ouzhi_url = fallback_url
                    european_odds_summary = fallback_summary
            except Exception as exc:  # noqa: BLE001
                remarks.append(f"欧赔页备用地址抓取失败：{exc}")

    media_links = [match["shuju_url"], selected_ouzhi_url, match["touzhu_url"], yazhi_url]
    if strength_snapshot["source_url"]:
        media_links.extend(strength_snapshot["source_url"].splitlines())

    collected_sources = ["500胜负彩页", "500数据分析页", "500百家欧赔页", "500投注分析页", "500亚盘页"]
    if strength_snapshot["source_url"]:
        collected_sources.append("500联赛积分页")

    existing_analysis = get_match_analysis(match_id)
    market_value_summary = (
        str(existing_analysis["market_value_summary"] or "")
        if existing_analysis is not None and "market_value_summary" in existing_analysis.keys()
        else ""
    )

    skip_lineup_supplement = fast_mode or _env_flag("FOOTBALL_SKIP_LINEUP_SUPPLEMENT")
    if fast_mode:
        remarks.append("批量快速采集：跳过伤停/阵容外部慢补采，若维度缺失将自动补采。")
    else:
        try:
            _emit_progress(
                progress_callback,
                current_step="补采伤停/阵容",
                message=f"正在补采维度二伤停/阵容：{match_label}",
            )
            if skip_lineup_supplement:
                raise RuntimeError("FOOTBALL_SKIP_LINEUP_SUPPLEMENT=1")
            lineup_supplement = supplement_injury_or_lineup_notes(match, shuju_html)
            # Only use supplement notes if they contain actual lineup/injury data (not placeholders)
            _supplement_notes = lineup_supplement.notes or ""
            _placeholder_tokens = COLLECTION_PLACEHOLDER_TEXTS
            _has_placeholder = any(tok in _supplement_notes for tok in _placeholder_tokens)
            if _supplement_notes and not _has_placeholder:
                lineup_notes = _supplement_notes
            lineup_structured = dict(lineup_supplement.structured_data or {})
            media_links.extend(lineup_supplement.source_links)
            collected_sources.extend(lineup_supplement.source_labels)
            remarks.extend(lineup_supplement.remarks)
        except Exception as exc:  # noqa: BLE001
            # Keep primary source lineup_notes, just log the supplement failure
            remarks.append(f"伤停/阵容补采失败：{exc}")

    _emit_progress(
        progress_callback,
        current_step="写入结果",
        message=f"正在保存采集结果：{match_label}",
    )
    collected_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    kickoff_at = _normalized_kickoff_at(
        match["match_time"],
        issue=match["issue"],
        reference_time=collected_at,
    )
    handicap_quotes = extract_company_handicap_quotes(yazhi_html)
    asian_handicap_summary = build_asian_handicap_summary_from_quotes(
        handicap_quotes,
        captured_at=base_captured_at,
        kickoff_at=kickoff_at,
    )
    if not asian_handicap_summary:
        asian_handicap_summary = build_asian_handicap_summary_from_snapshots(
            list_odds_snapshots_for_match(match_id),
            kickoff_at=kickoff_at,
        )

    over_under_summary = build_over_under_summary(
        over_under_html, captured_at=over_under_captured_at,
        kickoff_at=kickoff_at, source_url=over_under_url,
        allow_historical=_is_pre_match_capture(kickoff_at, over_under_captured_at),
    )
    if not over_under_summary and existing_analysis is not None:
        previous_summary = str(_field_value(existing_analysis, "over_under_summary", "") or "")
        previous_quote = parse_over_under_summary(previous_summary)
        if previous_quote and previous_quote["source_url"] == over_under_url and _is_pre_match_capture(previous_quote["captured_at"], kickoff_at):
            over_under_summary = previous_summary
            over_under_note = "大小球盘口本次未更新，已保留上次有效赛前单公司报价。"
    if not over_under_summary and not over_under_note:
        over_under_note = "大小球盘口缺失：未取得有效赛前单公司初盘、即时盘及两边水位。"
    if over_under_note:
        remarks.append(over_under_note)
    if over_under_summary:
        media_links.append(over_under_url)
        collected_sources.append("500大小球盘口页")

    betting_ratio_summary = build_betting_ratio_summary(match, touzhu_html)
    analysis = {
        "match_id": match["match_id"],
        "collected_at": collected_at,
        "kickoff_at": kickoff_at,
        "elo_home": strength_snapshot["elo_home"],
        "elo_away": strength_snapshot["elo_away"],
        "market_value_summary": market_value_summary,
        "recent_form_home": recent_home,
        "recent_form_away": recent_away,
        "home_away_form": extract_home_away_form(shuju_html),
        "recent_form_details": json.dumps(
            extract_recent_form_details(shuju_html, {**dict(match), "kickoff_at": kickoff_at}), ensure_ascii=False,
        ),
        "head_to_head_summary": h2h_summary,
        "injury_or_lineup_notes": lineup_notes,
        "motivation_or_schedule_notes": extract_motivation(match, h2h_summary),
        "european_odds_movement_summary": european_odds_summary,
        "asian_handicap_summary": asian_handicap_summary,
        "over_under_summary": over_under_summary,
        "betting_ratio_summary": betting_ratio_summary,
        "betting_heat_summary": betting_ratio_summary,
        "media_source_links": "\n".join(unique_non_empty(media_links)),
        "collected_sources": "\n".join(unique_non_empty(collected_sources)),
        "collection_quality_summary": "",
        "remarks": "",
    }
    restored_fields = preserve_existing_valid_collection_fields(
        existing_analysis,
        analysis,
        kickoff_at=kickoff_at,
    )
    if restored_fields:
        remarks.append(
            "本次采集未取到以下字段，已保留上次有效值："
            + "、".join(FIELD_LABELS.get(field, field) for field in restored_fields)
        )
    analysis["remarks"] = "\n".join(unique_non_empty(remarks))
    update_match_kickoff_at(match_id, kickoff_at)
    company_quotes = extract_company_odds_quotes(ouzhi_html)
    snapshots: list[dict[str, Any]] = []
    for quote in company_quotes:
        bookmaker = str(quote["bookmaker"] or "")
        whitelisted = _is_executable_bookmaker(bookmaker)
        complete_quote = all(float(quote[key] or 0.0) > 1.0 for key in ("home_odds", "draw_odds", "away_odds"))
        opening_complete_quote = all(
            float(quote[key] or 0.0) > 1.0
            for key in ("initial_home_odds", "initial_draw_odds", "initial_away_odds")
        )
        time_valid = _is_pre_match_capture(base_captured_at, kickoff_at) and _is_pre_match_capture(analysis["collected_at"], kickoff_at)
        snapshots.append(
            {
                "match_id": match_id,
                "market_type": "wdl",
                "bookmaker": bookmaker,
                "captured_at": base_captured_at,
                "kickoff_at": kickoff_at,
                "home_odds": quote["home_odds"],
                "draw_odds": quote["draw_odds"],
                "away_odds": quote["away_odds"],
                "handicap_line": 0.0,
                "handicap_home_odds": 0.0,
                "handicap_away_odds": 0.0,
                "source_url": selected_ouzhi_url,
                "is_executable": int(whitelisted and complete_quote and time_valid),
            }
        )
        snapshots.append(
            {
                "match_id": match_id,
                "market_type": "wdl_opening",
                "bookmaker": bookmaker,
                "captured_at": base_captured_at,
                "kickoff_at": kickoff_at,
                "home_odds": quote["initial_home_odds"],
                "draw_odds": quote["initial_draw_odds"],
                "away_odds": quote["initial_away_odds"],
                "handicap_line": 0.0,
                "handicap_home_odds": 0.0,
                "handicap_away_odds": 0.0,
                "source_url": selected_ouzhi_url,
                "is_executable": int(whitelisted and opening_complete_quote and time_valid),
            }
        )
    for quote in handicap_quotes:
        bookmaker = str(quote["bookmaker"] or "")
        whitelisted = _is_executable_bookmaker(bookmaker)
        complete_quote = (
            float(quote["current_home_odds"] or 0.0) > 0
            and float(quote["current_away_odds"] or 0.0) > 0
        )
        opening_complete_quote = (
            float(quote["initial_home_odds"] or 0.0) > 0
            and float(quote["initial_away_odds"] or 0.0) > 0
        )
        time_valid = _is_pre_match_capture(base_captured_at, kickoff_at) and _is_pre_match_capture(analysis["collected_at"], kickoff_at)
        snapshots.append(
            {
                "match_id": match_id,
                "market_type": "handicap",
                "bookmaker": bookmaker,
                "captured_at": base_captured_at,
                "kickoff_at": kickoff_at,
                "home_odds": 0.0,
                "draw_odds": 0.0,
                "away_odds": 0.0,
                "handicap_line": quote["current_line"],
                "handicap_home_odds": quote["current_home_odds"],
                "handicap_away_odds": quote["current_away_odds"],
                "source_url": yazhi_url,
                "is_executable": int(whitelisted and complete_quote and time_valid),
            }
        )
        snapshots.append(
            {
                "match_id": match_id,
                "market_type": "handicap_opening",
                "bookmaker": bookmaker,
                "captured_at": base_captured_at,
                "kickoff_at": kickoff_at,
                "home_odds": 0.0,
                "draw_odds": 0.0,
                "away_odds": 0.0,
                "handicap_line": quote["initial_line"],
                "handicap_home_odds": quote["initial_home_odds"],
                "handicap_away_odds": quote["initial_away_odds"],
                "source_url": yazhi_url,
                "is_executable": int(whitelisted and opening_complete_quote and time_valid),
            }
        )
    save_odds_snapshots(snapshots)
    _emit_progress(
        progress_callback,
        current_step="统一采集策略",
        message=(
            f"正在按 500 主源执行快速采集完整性检查：{match_label}"
            if fast_mode
            else f"正在按有效来源补齐缺失采集维度：{match_label}"
        ),
    )
    required_strategy_fields = [
        field
        for fields in DIMENSION_FIELDS.values()
        for field in fields
    ]
    apply_unified_collection_strategy(
        serialize_match(match),
        analysis,
        required_fields=required_strategy_fields,
        allow_fallback=not fast_mode,
        attempted_fields=attempted_fields,
    )
    analysis["betting_heat_summary"] = analysis.get("betting_ratio_summary", "") or ""
    _emit_progress(
        progress_callback,
        current_step="摘要完整性复核",
        message=f"正在复核维度一、维度二、维度三采集完整性：{match_label}",
    )
    summary_review = review_collected_match_data(match, analysis)
    _write_summary_review_quality(analysis, summary_review)
    initial_missing = list(dict.fromkeys(
        get_missing_required_dimensions(analysis) + _summary_review_missing_dimensions(summary_review)
    ))
    if not fast_mode and summary_review.get("status") == "completed":
        dimension_repaired = _repair_prematch_500_dimension_fields(
            match, analysis, missing_dimension_fields(initial_missing),
            page_cache=page_cache,
        )
        repaired = _repair_market_dimension_fields(
            match, analysis, missing_dimension_fields(initial_missing),
            page_cache=page_cache,
        )
        if repaired or dimension_repaired:
            summary_review = review_collected_match_data(match, analysis)
            _write_summary_review_quality(analysis, summary_review)
    summary_review_failure = (
        (
            f"摘要模型复核失败：{summary_review.get('reason', '未知错误')}"
            if summary_review.get("status") == "failed"
            else f"摘要模型未复核：{summary_review.get('reason', '摘要模型未配置')}"
        )
        if summary_review.get("status") != "completed"
        else ""
    )
    missing_required_dimensions = list(
        dict.fromkeys(
            get_missing_required_dimensions(analysis)
            + _summary_review_missing_dimensions(summary_review)
        )
    )

    collection_status = "success"
    status_level = "success"
    status_message = f"已完成采集：{match_label}"

    # ── 补充采集：当主源缺失维度时，通过免费公开资源补采 ──
    if missing_required_dimensions and fast_mode:
        collection_status = "failed"
        status_level = "warning"
        missing_text = format_missing_required_dimensions(missing_required_dimensions)
        failure_remark = f"{COLLECTION_FAILURE_PREFIX}摘要模型复核待补采：{missing_text}"
        analysis["remarks"] = "\n".join(
            unique_non_empty(
                [
                    failure_remark,
                    "批量快速采集：暂未调用外部公开源补采，进入自动补采流程。",
                ]
                + [
                    line
                    for line in split_lines(analysis["remarks"])
                    if not line.startswith(COLLECTION_FAILURE_PREFIX)
                    and not line.startswith(MISSING_DIMENSION_PREFIX)
                ]
            )
        )
        status_message = f"快速采集仍缺少维度：{match_label}，缺少采集维度：{missing_text}"
    elif missing_required_dimensions:
        _emit_progress(
            progress_callback,
            current_step="补充采集",
            message=f"正在通过外部公开来源补采缺失维度：{match_label}",
        )
        for field in missing_dimension_fields(missing_required_dimensions):
            analysis[field] = ""
        apply_unified_collection_strategy(
            serialize_match(match),
            analysis,
            required_fields=required_strategy_fields,
            missing_fields=missing_dimension_fields(missing_required_dimensions),
            attempted_fields=attempted_fields,
        )
        _emit_progress(
            progress_callback,
            current_step="摘要复核补采验证",
            message=f"正在验证维度补采结果：{match_label}",
        )
        summary_review = review_collected_match_data(match, analysis)
        _write_summary_review_quality(analysis, summary_review)
        summary_review_failure = (
            (
                f"摘要模型复核失败：{summary_review.get('reason', '未知错误')}"
                if summary_review.get("status") == "failed"
                else f"摘要模型未复核：{summary_review.get('reason', '摘要模型未配置')}"
            )
            if summary_review.get("status") != "completed"
            else ""
        )
        missing_after_supplement = list(
            dict.fromkeys(
                get_missing_required_dimensions(analysis)
                + _summary_review_missing_dimensions(summary_review)
            )
        )
        if not missing_after_supplement:
            # 补采成功，全部填满
            missing_text = format_missing_required_dimensions(missing_required_dimensions)
            analysis["remarks"] = "\n".join(
                unique_non_empty(
                    [f"外部公开来源补采完成，已补全维度：{missing_text}"]
                    + [
                        line
                        for line in split_lines(analysis['remarks'])
                        if not line.startswith(COLLECTION_FAILURE_PREFIX)
                        and not line.startswith(MISSING_DIMENSION_PREFIX)
                    ]
                )
            )
            status_message = f"已完成采集（含外部补采）：{match_label}"
        else:
            collection_status = "failed"
            status_level = "warning"
            missing_text = format_missing_required_dimensions(missing_after_supplement)
            failure_remark = f"{COLLECTION_FAILURE_PREFIX}摘要模型复核未通过：仍缺少采集维度：{missing_text}"
            analysis["remarks"] = "\n".join(
                unique_non_empty(
                    [failure_remark]
                    + [
                        line
                        for line in split_lines(analysis['remarks'])
                        if not line.startswith(COLLECTION_FAILURE_PREFIX)
                        and not line.startswith(MISSING_DIMENSION_PREFIX)
                    ]
                )
            )
            status_message = f"采集异常：{match_label}，缺少采集维度：{missing_text}"
        missing_required_dimensions = missing_after_supplement
    if summary_review_failure:
        collection_status = "unreviewed"
        status_level = "warning"
        failure_details = [summary_review_failure]
        if missing_required_dimensions:
            failure_details.append(
                "仍缺少采集维度：" + format_missing_required_dimensions(missing_required_dimensions)
            )
        failure_remark = (
            "摘要模型未复核：摘要模型复核未完成："
            f"{'；'.join(failure_details)}"
        )
        analysis["remarks"] = "\n".join(
            unique_non_empty(
                [failure_remark]
                + [
                    line
                    for line in split_lines(analysis["remarks"])
                    if not line.startswith(COLLECTION_FAILURE_PREFIX)
                    and not line.startswith("摘要模型未复核：")
                ]
            )
        )
        if fast_mode and missing_required_dimensions:
            status_message = (
                f"快速采集仍缺少维度：{match_label}，"
                f"{format_missing_required_dimensions(missing_required_dimensions)}；"
                f"{summary_review_failure}"
            )
        else:
            status_message = f"采集完成，但摘要模型未复核：{match_label}；{'; '.join(failure_details)}"
    analysis["betting_heat_summary"] = analysis.get("betting_ratio_summary", "") or ""
    over_under_quote = parse_over_under_summary(over_under_summary, allow_historical=True)
    over_under_quality = (
        "dim3_market.over_under_summary: "
        f"status={'success' if over_under_quote else 'missing'}; stage=primary; source=500.com/daxiao; "
        f"quality={'0.86' if over_under_quote else '0.0'}; captured_at={over_under_quote.get('captured_at', '')}; url={over_under_url}"
    )
    analysis["collection_quality_summary"] = "\n".join(unique_non_empty(
        split_lines(str(analysis.get("collection_quality_summary", "") or "")) + [over_under_quality],
    ))
    save_analysis(analysis)
    if not defer_feature_snapshot:
        _save_collection_feature_snapshot(match, analysis, page_cache, lineup_structured or None)
    _emit_progress(
        progress_callback,
        current_step="当前对赛完成" if status_level == "success" else "当前对赛异常",
        message=status_message,
        level=status_level,
    )
    result = dict(analysis)
    result.update(
        {
            "match_label": match_label,
            "collection_status": collection_status,
            "missing_required_dimensions": missing_required_dimensions,
            "status_message": status_message,
            "status_level": status_level,
            "task_message": status_message,
        }
    )
    return result


@serialized_match_operation
@collection_browser_session(_browser_state_file)
def collect_match_with_auto_retry(
    match_id: str,
    *,
    max_retries: int = 2,
    progress_callback=None,
    collector=None,
    first_attempt_collector=None,
    context_label: str = "自动补采",
) -> dict:
    attempts = max(int(max_retries or 0), 0) + 1
    last_result: dict | None = None
    last_reason = ""
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            _emit_progress(
                progress_callback,
                current_step=f"{context_label}第 {attempt - 1} 次",
                message=f"采集仍缺失，正在执行{context_label}第 {attempt - 1}/{attempts - 1} 次：{match_id}",
                level="warning",
            )
        try:
            active_collector = (
                first_attempt_collector
                if attempt == 1 and first_attempt_collector is not None
                else collector
            )
            if active_collector is None:
                result = collect_match(match_id, progress_callback=progress_callback)
            else:
                result = active_collector(match_id)
        except Exception as exc:  # noqa: BLE001
            last_reason = f"{COLLECTION_FAILURE_PREFIX}{exc}"
            result = {
                "match_id": match_id,
                "collection_status": "failed",
                "remarks": last_reason,
                "reason": last_reason,
                "status_level": "warning",
                "status_message": last_reason,
            }
        last_result = dict(result or {})
        last_reason = get_collection_failure_reason(last_result)
        if not last_reason:
            retry_count = attempt - 1
            last_result["auto_retry_count"] = retry_count
            if retry_count:
                last_result["status_message"] = f"自动补采成功（已重试 {retry_count} 次）：{last_result.get('match_label') or match_id}"
                last_result["task_message"] = last_result["status_message"]
            return last_result
        if (
            str(last_result.get("collection_status", "") or "") == "unreviewed"
        ):
            last_result["auto_retry_count"] = attempt - 1
            last_result["final_failure_reason"] = last_reason
            if attempt > 1 and not last_result.get("status_message"):
                last_result["status_message"] = f"已补采必需维度，但摘要模型未复核：{last_reason}"
                last_result["task_message"] = last_result["status_message"]
            return last_result
        if last_result.get("missing_required_dimensions"):
            last_result["auto_retry_count"] = attempt - 1
            last_result["final_failure_reason"] = last_reason
            return last_result

    final_result = last_result or {"match_id": match_id}
    was_unreviewed = str(final_result.get("collection_status", "") or "") == "unreviewed"
    final_result["collection_status"] = "unreviewed" if was_unreviewed else "failed"
    final_result["status_level"] = "warning"
    final_result["auto_retry_count"] = max(attempts - 1, 0)
    final_result["final_failure_reason"] = last_reason
    final_result["status_message"] = (
        f"自动补采 {max(attempts - 1, 0)} 次后仍未复核：{last_reason}"
        if was_unreviewed
        else f"自动补采 {max(attempts - 1, 0)} 次仍失败：{last_reason}"
    )
    final_result["task_message"] = final_result["status_message"]
    return final_result


def _save_collection_feature_snapshot(match, analysis, page_cache, lineup_data=None) -> None:
    url = str(_field_value(match, "shuju_url", "") or "")
    shuju_html = next((
        cached[0] if isinstance(cached, tuple) else cached
        for backend in ("playwright-cli", "requests")
        for cached in [page_cache.get((url, backend))]
        if isinstance(cached, (str, tuple))
    ), "")
    try:
        snapshot = build_feature_snapshot(
            {**serialize_match(match), **analysis}, shuju_html=shuju_html, lineup_data=lineup_data,
        )
        if snapshot is not None:
            save_feature_snapshot(snapshot)
    except Exception as exc:  # noqa: BLE001
        analysis["remarks"] = "\n".join(unique_non_empty(
            split_lines(str(_field_value(analysis, "remarks", "") or "")) + [f"特征快照构建失败：{exc}"],
        ))
        save_analysis(analysis)


@serialized_match_operation
@collection_browser_session(_browser_state_file)
def _collect_match_fast_then_retry_if_incomplete(
    match_id: str,
    progress_callback=None,
) -> dict:
    page_cache: dict = {}
    result = collect_match(
        match_id, progress_callback=progress_callback, fast_mode=True,
        defer_feature_snapshot=True, page_cache=page_cache,
    )
    match = get_match(match_id)

    def finish(analysis):
        if match is not None:
            _save_collection_feature_snapshot(match, analysis, page_cache)
        return analysis
    batch_missing_fields = [
        field
        for field in BATCH_FAST_MODE_RETRY_FIELDS
        if not normalize_text(str(_field_value(result, field, "") or ""))
    ]
    local_missing_dimensions = get_missing_required_dimensions(result)
    local_missing_fields = missing_dimension_fields(local_missing_dimensions)
    reviewed_missing_fields: list[str] = []
    for line in split_lines(str(result.get("collection_quality_summary", "") or "")):
        if not line.startswith("summary_review.status=completed;"):
            continue
        missing_text = next(
            (
                part.strip().removeprefix("missing_fields=").strip()
                for part in line.split(";")
                if part.strip().startswith("missing_fields=")
            ),
            "",
        )
        reviewed_missing_fields = [
            field
            for field in missing_text.split(",")
            if field in FIELD_LABELS and field not in OPTIONAL_DIMENSION_FIELDS
        ]
        break
    missing_field_names = list(
        dict.fromkeys(
            batch_missing_fields + local_missing_fields + reviewed_missing_fields
        )
    )
    failure_reason = get_collection_failure_reason(result)
    is_repairable_gap = bool(local_missing_fields or reviewed_missing_fields) or (
        str(result.get("collection_status", "") or "") == "unreviewed"
        and bool(batch_missing_fields)
    )
    if not missing_field_names or (failure_reason and not is_repairable_gap):
        return finish(result)

    missing_fields = [FIELD_LABELS.get(field, field) for field in missing_field_names]

    missing_text = "、".join(missing_fields)
    if match is None:
        return result

    _emit_progress(
        progress_callback,
        current_step="补采缺失维度",
        message=f"快速采集缺少 {missing_text}，正在定向补采：{match['home_team']} vs {match['away_team']}",
        level="warning",
    )
    analysis = dict(result)
    for field in missing_field_names:
        analysis[field] = ""
    required_strategy_fields = [
        field
        for fields in DIMENSION_FIELDS.values()
        for field in fields
    ]
    try:
        apply_unified_collection_strategy(
            serialize_match(match),
            analysis,
            required_fields=required_strategy_fields,
            missing_fields=missing_field_names,
        )
    except Exception as exc:  # noqa: BLE001
        analysis["remarks"] = "\n".join(
            unique_non_empty(
                split_lines(str(_field_value(analysis, "remarks", "") or ""))
                + [f"批量快速采集定向补采失败：{exc}"]
            )
        )

    _repair_prematch_500_dimension_fields(
        match, analysis, missing_dimension_fields(get_missing_required_dimensions(analysis)),
        page_cache=page_cache,
    )
    _repair_market_dimension_fields(match, analysis, missing_field_names, page_cache=page_cache)
    _emit_progress(
        progress_callback,
        current_step="摘要复核补采验证",
        message=f"正在验证定向补采结果：{match['home_team']} vs {match['away_team']}",
    )
    summary_review = review_collected_match_data(match, analysis)
    _write_summary_review_quality(analysis, summary_review)
    missing_required_dimensions = list(
        dict.fromkeys(
            get_missing_required_dimensions(analysis)
            + _summary_review_missing_dimensions(summary_review)
        )
    )
    analysis["missing_required_dimensions"] = missing_required_dimensions
    if summary_review.get("status") != "completed":
        analysis["collection_status"] = "unreviewed"
        analysis["status_level"] = "warning"
        review_failure = (
            f"摘要模型复核失败：{summary_review.get('reason', '未知错误')}"
            if summary_review.get("status") == "failed"
            else f"摘要模型未复核：{summary_review.get('reason', '摘要模型未配置')}"
        )
        missing_text = format_missing_required_dimensions(missing_required_dimensions)
        details = [review_failure]
        if missing_text:
            details.append(f"仍缺少采集维度：{missing_text}")
        failure_remark = "摘要模型未复核：摘要模型复核未完成：" + "；".join(details)
        analysis["remarks"] = "\n".join(
            unique_non_empty(
                [failure_remark]
                + [
                    line
                    for line in split_lines(str(_field_value(analysis, "remarks", "") or ""))
                    if not line.startswith(COLLECTION_FAILURE_PREFIX)
                    and not line.startswith("摘要模型未复核：")
                ]
            )
        )
        status_message = f"已执行快速定向补采，但摘要模型未复核：{match['home_team']} vs {match['away_team']}"
    elif missing_required_dimensions:
        analysis["collection_status"] = "failed"
        analysis["status_level"] = "warning"
        missing_text = format_missing_required_dimensions(missing_required_dimensions)
        failure_remark = f"{COLLECTION_FAILURE_PREFIX}摘要模型复核未通过：仍缺少采集维度：{missing_text}"
        analysis["remarks"] = "\n".join(
            unique_non_empty(
                [failure_remark]
                + [
                    line
                    for line in split_lines(str(_field_value(analysis, "remarks", "") or ""))
                    if not line.startswith(COLLECTION_FAILURE_PREFIX)
                    and not line.startswith("摘要模型未复核：")
                ]
            )
        )
        status_message = f"快速定向补采仍缺少采集维度：{missing_text}"
    else:
        analysis["collection_status"] = "success"
        analysis["status_level"] = "success"
        analysis["remarks"] = "\n".join(
            unique_non_empty(
                [
                    f"快速采集已补齐缺失维度：{missing_text}",
                    *[
                        line
                        for line in split_lines(str(_field_value(analysis, "remarks", "") or ""))
                        if not line.startswith(COLLECTION_FAILURE_PREFIX)
                        and not line.startswith("摘要模型未复核：")
                    ],
                ]
            )
        )
        status_message = f"快速采集已补齐缺失维度：{missing_text}"
    analysis["status_message"] = status_message
    analysis["task_message"] = status_message
    analysis["match_label"] = result.get("match_label") or f"{match['home_team']} vs {match['away_team']}"

    save_analysis(analysis)
    return finish(analysis)


def collect_all_matches(
    issue: str | None = None,
    progress_callback=None,
    return_details: bool = False,
    match_ids: list[str] | None = None,
) -> list[dict] | dict[str, Any]:
    match_rows = list_matches_by_issue(issue)
    selected_match_ids = {str(match_id).strip() for match_id in (match_ids or []) if str(match_id).strip()}
    if selected_match_ids:
        match_rows = [row for row in match_rows if str(row["match_id"]).strip() in selected_match_ids]
    results = []
    failed_matches: list[dict[str, Any]] = []
    unreviewed_matches: list[dict[str, Any]] = []
    total_matches = len(match_rows)

    _emit_progress(
        progress_callback,
        current_step="准备批量采集",
        total_items=total_matches,
        completed_items=0,
        current_item_index=0,
        message=f"准备采集 {total_matches} 场对赛",
    )

    for index, row in enumerate(match_rows, start=1):
        match_id = row["match_id"]
        match_label = f"{row['home_team']} vs {row['away_team']}"

        _emit_progress(
            progress_callback,
            total_items=total_matches,
            completed_items=index - 1,
            current_item_index=index,
            current_item_label=match_label,
            current_step="进入当前场次",
            message=f"正在采集第 {index}/{total_matches} 场：{match_label}",
        )

        def _match_progress(**payload):
            merged_payload = {
                "total_items": total_matches,
                "completed_items": index - 1,
                "current_item_index": index,
                "current_item_label": match_label,
            }
            merged_payload.update(payload)
            _emit_progress(progress_callback, **merged_payload)

        try:
            match_result = collect_match_with_auto_retry(
                match_id,
                max_retries=1,
                progress_callback=_match_progress,
                first_attempt_collector=lambda item: _collect_match_fast_then_retry_if_incomplete(
                    item,
                    progress_callback=_match_progress,
                ),
                context_label="自动补采",
            )
            results.append(match_result)
            failure_reason = get_collection_failure_reason(match_result)
            if failure_reason:
                failed_entry = {
                    "match_id": match_id,
                    "match_label": match_label,
                    "issue": _field_value(row, "issue", ""),
                    "status": str(match_result.get("collection_status", "") or "failed"),
                    "reason": failure_reason,
                    "auto_retry_count": int(match_result.get("auto_retry_count", 0) or 0),
                    "missing_required_dimensions": match_result.get(
                        "missing_required_dimensions",
                        [],
                    ),
                }
                if failed_entry["status"] == "unreviewed":
                    unreviewed_matches.append(failed_entry)
                else:
                    failed_matches.append(failed_entry)
                _emit_progress(
                    progress_callback,
                    total_items=total_matches,
                    completed_items=index,
                    current_item_index=index,
                    current_item_label=match_label,
                    current_step="当前场次未复核" if failed_entry["status"] == "unreviewed" else "当前场次异常",
                    message=(
                        f"第 {index}/{total_matches} 场已采集但未复核：{match_label}，{failure_reason}"
                        if failed_entry["status"] == "unreviewed"
                        else f"第 {index}/{total_matches} 场采集异常：{match_label}，{failure_reason}"
                    ),
                    level="warning",
                )
                continue
            _emit_progress(
                progress_callback,
                total_items=total_matches,
                completed_items=index,
                current_item_index=index,
                current_item_label=match_label,
                current_step="当前场次完成",
                message=f"已完成第 {index}/{total_matches} 场：{match_label}",
            )
        except Exception as exc:  # noqa: BLE001
            failed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            remarks = f"{COLLECTION_FAILURE_PREFIX}{exc}"
            save_failed_analysis(match_id, remarks, failed_at)
            failed_entry = {
                "match_id": match_id,
                "match_label": match_label,
                "issue": _field_value(row, "issue", ""),
                "status": "failed",
                "reason": remarks,
                "missing_required_dimensions": [],
            }
            failed_matches.append(failed_entry)
            results.append(
                {
                    "match_id": match_id,
                    "match_label": match_label,
                    "collection_status": "failed",
                    "remarks": remarks,
                    "status_level": "warning",
                    "status_message": remarks,
                    "task_message": remarks,
                }
            )

            _emit_progress(
                progress_callback,
                total_items=total_matches,
                completed_items=index,
                current_item_index=index,
                current_item_label=match_label,
                current_step="当前场次失败",
                message=f"第 {index}/{total_matches} 场采集失败：{match_label}",
                level="warning",
            )

    failed_count = len(failed_matches)
    unreviewed_count = len(unreviewed_matches)
    collected_count = max(total_matches - failed_count - unreviewed_count, 0)
    if total_matches == 0:
        task_message = "当前没有可采集的对赛。"
        status_level = "warning"
    else:
        task_message = (
            f"批量采集完成：共 {total_matches} 场，成功 {collected_count} 场，"
            f"未复核 {unreviewed_count} 场，异常 {failed_count} 场。"
        )
        if failed_matches:
            task_message += f"异常场次：{summarize_issue_entries(failed_matches)}。"
        if unreviewed_matches:
            task_message += f"未复核场次：{summarize_issue_entries(unreviewed_matches)}。"
        status_level = "success" if failed_count == 0 and unreviewed_count == 0 else "warning"

    _emit_progress(
        progress_callback,
        total_items=total_matches,
        completed_items=total_matches,
        current_item_index=total_matches,
        current_item_label=match_rows[-1]["home_team"] + " vs " + match_rows[-1]["away_team"]
        if match_rows
        else "",
        current_step="批量采集完成",
        message=task_message,
        level=status_level,
    )
    if return_details:
        return {
            "results": results,
            "total_matches": total_matches,
            "collected_count": collected_count,
            "failed_count": failed_count,
            "failed_matches": failed_matches,
            "unreviewed_count": unreviewed_count,
            "unreviewed_matches": unreviewed_matches,
            "task_message": task_message,
            "status_message": task_message,
            "status_level": status_level,
        }
    return results


def build_sections(row: sqlite3.Row | None) -> list[dict]:
    if row is None:
        return []

    data = dict(row)
    try:
        recent_form_details = json.loads(data.get("recent_form_details", "") or "{}")
    except (TypeError, ValueError):
        recent_form_details = {}
    if not isinstance(recent_form_details, dict):
        recent_form_details = {}
    sections = []
    section_variants = {
        "维度一：基础实力": "comparison",
        "维度二：近期动态": "insight-cards",
        "维度三：市场数据": "market-cards",
        "来源与备注": "source-notes",
    }

    for title, fields in FIELD_GROUPS:
        if title == "基础信息":
            continue
        items = []
        for field in fields:
            if field == "asian_handicap_summary":
                value = format_asian_handicap_quote_summary(data.get(field, ""))
                items.append({"field": field, "label": "让球盘口变化", "value": value})
                continue
            if field == "over_under_summary":
                value = format_over_under_quote_summary(data.get(field, ""))
                items.append({"field": field, "label": "大小球盘口变化", "value": value})
                continue
            items.append(
                {
                    "field": field,
                    "label": FIELD_LABELS.get(field, field),
                    "value": data.get(field, "") or "",
                }
            )
        sections.append(
            {
                "title": title,
                "variant": section_variants.get(title, "kv-table"),
                "items": items,
                "recent_form_details": recent_form_details if title == "维度一：基础实力" else {},
                "source_notes_summary": build_source_notes_summary(data)
                if title == "来源与备注"
                else None,
            }
        )
    return sections


def format_asian_handicap_quote_summary(summary: str) -> str:
    text = str(summary or "").strip()
    if not text:
        return ""

    details = text.partition("公司明细=")[2]
    if details:
        details = re.split(r"[；;](?:快照时间|来源|有效公司|提交公司|盘口公司)=", details, maxsplit=1)[0]
        quotes = []
        for entry in details.split("；"):
            bookmaker, separator, quote_text = entry.partition(" 初盘 ")
            initial, arrow, current = quote_text.partition(" -> 即时 ")
            if not separator or not arrow:
                continue
            quotes.append(
                f"{bookmaker.strip()}：初盘 {_format_handicap_display_quote(initial)}"
                f" → 即时 {_format_handicap_display_quote(current)}"
            )
        if quotes:
            return "；".join(quotes)

    match = re.search(r"初盘\s*(.+?)\s*->\s*即时\s*(.+?)(?=[；;]|$)", text)
    if not match:
        return re.split(r"[；;](?:快照时间|来源|有效公司|提交公司|盘口公司)=", text, maxsplit=1)[0].strip()
    bookmaker_match = re.search(r"盘口公司=([^；;]+)", text)
    bookmaker = bookmaker_match.group(1).strip() if bookmaker_match else ""
    prefix = f"{bookmaker}：" if bookmaker else ""
    return (
        f"{prefix}初盘 {_format_handicap_display_quote(match.group(1))}"
        f" → 即时 {_format_handicap_display_quote(match.group(2))}"
    )


def _format_handicap_display_quote(value: str) -> str:
    match = re.fullmatch(
        r"\s*([0-9.]+)\s*/\s*(.+)\s*/\s*([0-9.]+)\s*",
        str(value or ""),
    )
    if not match:
        return str(value or "").strip()
    return (
        f"{match.group(2).strip()}（主队水位 {float(match.group(1)):g}，"
        f"客队水位 {float(match.group(3)):g}）"
    )


def format_over_under_quote_summary(summary: str) -> str:
    parsed = parse_over_under_summary(summary, allow_historical=True)
    if not parsed:
        text = str(summary or "").strip()
        return "大小球盘口报价暂不可解析" if text.startswith("{") else text

    quotes = parsed.get("quotes") or [parsed]
    return "；".join(
        (
            f"{quote.get('bookmaker')}：" if quote.get("bookmaker") else ""
        )
        + (
            f"初盘 {float(quote['initial_line']):g} 球"
            f"（大球水位 {float(quote['initial_over_odds']):g}，"
            f"小球水位 {float(quote['initial_under_odds']):g}）"
            f" → 即时 {float(quote['current_line']):g} 球"
            f"（大球水位 {float(quote['current_over_odds']):g}，"
            f"小球水位 {float(quote['current_under_odds']):g}）"
        )
        for quote in quotes
    )


__all__ = [
    "FIELD_GROUPS",
    "FIELD_LABELS",
    "build_sections",
    "collected_match_data",
    "collect_all_matches",
    "collect_match",
    "collect_match_with_auto_retry",
    "format_missing_required_dimensions",
    "get_collection_stats",
    "get_collection_failure_reason",
    "get_summary_review_unavailable_reason",
    "get_collection_warning_reason",
    "format_asian_handicap_quote_summary",
    "format_over_under_quote_summary",
    "get_match_analysis",
    "get_collection_quality_missing_dimensions",
    "get_missing_required_dimensions",
    "init_db",
    "list_issues",
    "list_matches",
    "list_matches_by_issue",
    "normalize_text",
    "remove_matches",
    "rerun_summary_review",
    "review_collected_match_data",
    "summarize_issue_entries",
    "serialize_match",
    "sync_finished_date_matches",
    "sync_issue_matches",
    "sync_matches",
]
