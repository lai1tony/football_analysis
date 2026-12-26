from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Mapping

import collection_repository as repo


ANALYSIS_FIELDS = (
    "elo_home",
    "elo_away",
    "market_value_summary",
    "recent_form_home",
    "recent_form_away",
    "home_away_form",
    "head_to_head_summary",
    "injury_or_lineup_notes",
    "motivation_or_schedule_notes",
    "european_odds_movement_summary",
    "asian_handicap_summary",
    "betting_ratio_summary",
    "betting_heat_summary",
)

FIELD_POLICY = {
    "elo_home": {
        "tier": "caution",
        "reason": "积分/实力代理通常可赛前使用，但历史完赛后抓取联赛积分页可能包含赛后或后续轮次变化。",
    },
    "elo_away": {
        "tier": "caution",
        "reason": "积分/实力代理通常可赛前使用，但历史完赛后抓取联赛积分页可能包含赛后或后续轮次变化。",
    },
    "market_value_summary": {
        "tier": "caution",
        "reason": "球队身价是慢变量，可辅助未来预测；历史回放需确认使用的是当时身价而不是当前身价。",
    },
    "recent_form_home": {
        "tier": "caution",
        "reason": "近期战绩若来自赛前数据页可用；历史页面若滚动到赛后或后续比赛会污染训练。",
    },
    "recent_form_away": {
        "tier": "caution",
        "reason": "近期战绩若来自赛前数据页可用；历史页面若滚动到赛后或后续比赛会污染训练。",
    },
    "home_away_form": {
        "tier": "caution",
        "reason": "主客场表现需确认截止点；完赛后抓取可能包含当前比赛之后的信息。",
    },
    "head_to_head_summary": {
        "tier": "train_allowed",
        "reason": "历史交锋通常是赛前可见历史信息，但仍需确认不包含当前比赛赛果。",
    },
    "injury_or_lineup_notes": {
        "tier": "restricted",
        "reason": "历史完赛后补采伤停/阵容最容易变成赛后确认阵容或赛后伤停摘要，应从历史训练中禁用或强降权，除非来源有赛前时间戳。",
    },
    "motivation_or_schedule_notes": {
        "tier": "restricted",
        "reason": "动机/赛程文本多为摘要推断，历史补采时可能混入赛后语境；训练前需人工确认。",
    },
    "european_odds_movement_summary": {
        "tier": "train_allowed",
        "reason": "欧赔初赔/即时赔率属于赛前可见市场数据；历史训练应优先使用带初盘/临盘时间语义的结构化值。",
    },
    "asian_handicap_summary": {
        "tier": "train_allowed",
        "reason": "亚盘初盘/即时盘口属于让球模型核心赛前市场数据；需避免赛后封盘后变化被当成赛前临盘。",
    },
    "betting_ratio_summary": {
        "tier": "train_allowed",
        "reason": "投注比来自投注分析页，是赛前市场热度类信息；历史训练可用，但应记录采集源和页面时点。",
    },
    "betting_heat_summary": {
        "tier": "derived_ignore",
        "reason": "当前已由投注比镜像，仅用于兼容展示，不应作为独立训练维度。",
    },
}

SOURCE_RISK_RULES = (
    ("500亚盘页", "train_allowed", "500 亚盘页可提供初盘/即时盘口，是让球盘核心来源。"),
    ("500投注分析页", "train_allowed", "500 投注分析页可提供投注比。"),
    ("500百家欧赔页", "train_allowed", "500 欧赔页可提供欧赔变化。"),
    ("500数据分析页", "caution", "500 数据页含近期、交锋、阵容等混合信息，需要字段级判断。"),
    ("500联赛积分页", "caution", "历史回放抓取积分页可能是当前积分，而非赛前积分。"),
    ("Flashscore", "restricted", "历史赛后访问可能显示确认阵容、赛后伤停或赛况信息。"),
    ("RotoWire", "restricted", "历史赛后访问可能显示赛后确认阵容/新闻。"),
    ("Transfermarkt", "caution", "身价/伤停是慢变量但历史页可能是当前状态。"),
    ("Understat", "restricted", "xG 类赛后统计如果按比赛结果更新，不能作为该场赛前训练特征。"),
    ("AnySearch", "restricted", "搜索摘要缺少稳定时点，历史训练需人工确认。"),
)


def non_empty(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    return text not in {"-", "暂无", "无", "N/A", "None"}


def split_lines(value: Any) -> list[str]:
    return [line.strip() for line in str(value or "").splitlines() if line.strip()]


def source_risk(source: str) -> tuple[str, str]:
    for token, tier, reason in SOURCE_RISK_RULES:
        if token.lower() in source.lower():
            return tier, reason
    return "unknown", "未识别来源，需要人工确认是否为赛前快照。"


def parse_quality_summary(summary: str) -> dict[str, dict[str, str]]:
    parsed: dict[str, dict[str, str]] = {}
    for line in split_lines(summary):
        match = re.match(r"(?P<dimension>[^.]+)\.(?P<field>[^:]+):\s*(?P<body>.*)", line)
        if not match:
            continue
        body = match.group("body")
        fields: dict[str, str] = {}
        for part in body.split(";"):
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            fields[key.strip()] = value.strip()
        parsed[match.group("field").strip()] = fields
    return parsed


def stage_tier(stage: str, source: str) -> str:
    folded = f"{stage} {source}".lower()
    if "primary" in folded and ("500.com" in folded or "existing" in folded):
        return "primary_500_or_existing"
    if "playwright" in folded:
        return "fallback_playwright"
    if "anysearch" in folded:
        return "fallback_anysearch"
    if "missing" in folded:
        return "missing"
    return "other"


def audit_rows() -> list[dict[str, Any]]:
    with repo.get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                m.match_id, m.issue, m.match_time, m.home_team, m.away_team,
                m.actual_score, m.result_status, m.result_synced_at,
                a.collected_at, a.elo_home, a.elo_away, a.market_value_summary,
                a.recent_form_home, a.recent_form_away, a.home_away_form,
                a.head_to_head_summary, a.injury_or_lineup_notes,
                a.motivation_or_schedule_notes, a.european_odds_movement_summary,
                a.asian_handicap_summary, a.betting_ratio_summary, a.betting_heat_summary,
                a.media_source_links, a.collected_sources, a.collection_quality_summary,
                a.remarks,
                p.run_id, p.created_at AS predicted_at, p.learning_profile_id,
                p.handicap_line, p.handicap_home_odds, p.handicap_away_odds,
                p.handicap_home_cover_prob, p.handicap_away_cover_prob,
                f.feedback_id, f.handicap_actual_result, f.handicap_hit, f.handicap_roi_delta
            FROM feedback_logs f
            JOIN prediction_runs p ON p.run_id = f.prediction_run_id
            JOIN matches m ON m.match_id = f.match_id
            LEFT JOIN analyses a ON a.match_id = f.match_id
            WHERE f.handicap_actual_result IN ('home', 'away', 'push')
              AND TRIM(IFNULL(m.issue, '')) <> ''
            ORDER BY CAST(m.issue AS INTEGER), m.match_id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def audit_report() -> dict[str, Any]:
    rows = audit_rows()
    field_counts: dict[str, Counter[str]] = {field: Counter() for field in ANALYSIS_FIELDS}
    source_counts: Counter[str] = Counter()
    source_risks: dict[str, dict[str, Any]] = {}
    quality_sources: dict[str, Counter[str]] = {field: Counter() for field in ANALYSIS_FIELDS}
    field_stage_tiers: dict[str, Counter[str]] = {field: Counter() for field in ANALYSIS_FIELDS}
    fallback_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    samples_by_risk: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        sources = split_lines(row.get("collected_sources", ""))
        if not sources:
            source_counts["<missing>"] += 1
        for source in sources:
            source_counts[source] += 1
            tier, reason = source_risk(source)
            item = source_risks.setdefault(source, {"count": 0, "tier": tier, "reason": reason})
            item["count"] += 1

        quality = parse_quality_summary(str(row.get("collection_quality_summary") or ""))
        for field in ANALYSIS_FIELDS:
            has_value = non_empty(row.get(field))
            field_counts[field]["present" if has_value else "missing"] += 1
            q = quality.get(field, {})
            stage = q.get("stage") or q.get("source") or q.get("quality") or ""
            if stage:
                quality_sources[field][stage] += 1
            tier = stage_tier(str(q.get("stage", "")), str(q.get("source", "")))
            field_stage_tiers[field][tier] += 1
            if tier.startswith("fallback") and len(fallback_samples[field]) < 10:
                fallback_samples[field].append(
                    {
                        "issue": row.get("issue"),
                        "match_id": row.get("match_id"),
                        "match": f"{row.get('home_team')} vs {row.get('away_team')}",
                        "field": field,
                        "stage": q.get("stage", ""),
                        "source": q.get("source", ""),
                        "quality": q.get("quality", ""),
                        "detail": q.get("detail", ""),
                        "value_preview": str(row.get(field) or "")[:220],
                    }
                )
            policy = FIELD_POLICY[field]
            if has_value and policy["tier"] in {"restricted", "caution"} and len(samples_by_risk[field]) < 5:
                samples_by_risk[field].append(
                    {
                        "issue": row.get("issue"),
                        "match_id": row.get("match_id"),
                        "match": f"{row.get('home_team')} vs {row.get('away_team')}",
                        "collected_at": row.get("collected_at"),
                        "match_time": row.get("match_time"),
                        "sources": sources[:8],
                        "value_preview": str(row.get(field) or "")[:220],
                    }
                )

    field_report = {}
    total = len(rows)
    for field in ANALYSIS_FIELDS:
        counts = field_counts[field]
        present = int(counts["present"])
        policy = FIELD_POLICY[field]
        field_report[field] = {
            "tier": policy["tier"],
            "reason": policy["reason"],
            "present_count": present,
            "missing_count": int(counts["missing"]),
            "coverage_pct": round((present / total) * 100.0, 2) if total else 0.0,
            "quality_stage_counts": dict(quality_sources[field].most_common(10)),
            "stage_tier_counts": dict(field_stage_tiers[field].most_common()),
            "fallback_count": int(
                field_stage_tiers[field]["fallback_playwright"]
                + field_stage_tiers[field]["fallback_anysearch"]
            ),
            "primary_count": int(field_stage_tiers[field]["primary_500_or_existing"]),
            "fallback_samples": fallback_samples.get(field, []),
            "risk_samples": samples_by_risk.get(field, []),
        }

    tier_counts = Counter(item["tier"] for item in FIELD_POLICY.values())
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scope": {
            "settled_handicap_samples": total,
            "issues": len({str(row.get("issue") or "") for row in rows}),
            "min_issue": min((str(row.get("issue") or "") for row in rows), default=""),
            "max_issue": max((str(row.get("issue") or "") for row in rows), default=""),
            "note": "This audit checks whether stored historical dimensions are suitable as pre-match training features; it does not modify predictions or learning profiles.",
        },
        "field_tier_counts": dict(tier_counts),
        "field_policy": field_report,
        "source_risk_summary": sorted(
            source_risks.values(),
            key=lambda item: (-int(item["count"]), str(item["tier"]), str(item["reason"])),
        ),
        "source_counts": dict(source_counts.most_common()),
        "primary_vs_fallback_summary": {
            field: {
                "tier": field_report[field]["tier"],
                "primary_count": field_report[field]["primary_count"],
                "fallback_count": field_report[field]["fallback_count"],
                "missing_count": field_report[field]["missing_count"],
                "coverage_pct": field_report[field]["coverage_pct"],
            }
            for field in ANALYSIS_FIELDS
        },
        "recommendation": {
            "keep_profile_45_active": True,
            "historical_training_default": "Use train_allowed fields first; exclude restricted fields from strict historical training until source timestamps prove pre-match availability.",
            "train_allowed_fields": [
                field for field, policy in FIELD_POLICY.items() if policy["tier"] == "train_allowed"
            ],
            "caution_fields": [
                field for field, policy in FIELD_POLICY.items() if policy["tier"] == "caution"
            ],
            "restricted_fields": [
                field for field, policy in FIELD_POLICY.items() if policy["tier"] == "restricted"
            ],
            "derived_ignore_fields": [
                field for field, policy in FIELD_POLICY.items() if policy["tier"] == "derived_ignore"
            ],
        },
    }


def default_output_path() -> Path:
    return Path(__file__).resolve().parent / "historical_snapshot_audit_latest.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit historical football feature snapshots for pre-match training suitability.")
    parser.add_argument("--output", default="", help="JSON output path. Defaults to data/historical_snapshot_audit_latest.json")
    args = parser.parse_args(argv)
    output = Path(args.output) if args.output else default_output_path()
    report = audit_report()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "scope": report["scope"],
                "recommendation": report["recommendation"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
