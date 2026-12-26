"""Build strict pre-cutoff ClubElo and national-team Elo target snapshots."""
from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import csv
import hashlib
import io
import json
import re
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests

from source_supplement_client import _TEAM_CN_EN_MAP
from strict_independent_65pct_strategy_search import load_rows
from team_name_aliases import resolve_team_aliases


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "historical_elo_ratings_v1.json"
FOOTBALL_DATA_PATH = ROOT / "historical_football_data_matches_v1.json"
CLUBELO_URL = "http://api.clubelo.com/{date}"
NATIONAL_RESULTS_URL = "https://www.eloratings.net/{year}_results.tsv"
NATIONAL_BASELINE_URL = "https://www.eloratings.net/{year}.tsv"
NATIONAL_LEAGUES = {"世界杯", "世外欧洲", "世外亚洲", "非洲杯", "友谊赛"}


NATIONAL_CODES = {
    "丹麦": "DK", "乌兹别克斯坦": "UZ", "乌干达": "UG", "乌拉圭": "UY",
    "伊拉克": "IQ", "亚美尼亚": "AM", "保加利亚": "BG", "佛得角": "CV",
    "克罗地亚": "HR", "冰岛": "IS", "刚果(金)": "CD", "加拿大": "CA",
    "加纳": "GH", "加蓬": "GA", "匈牙利": "HU", "北爱尔兰": "NI",
    "北马其顿": "MK", "卢森堡": "LU", "南非": "ZA", "博茨瓦纳": "BW",
    "卡塔尔": "QA", "厄瓜多": "EC", "厄瓜多尔": "EC", "哥伦比亚": "CO",
    "哥斯达黎加": "CR", "喀麦隆": "CM", "哈萨克斯坦": "KZ", "土耳其": "TR",
    "坦桑尼亚": "TZ", "埃及": "EG", "塞内加尔": "SN", "塞尔维亚": "RS",
    "墨西哥": "MX", "奥地利": "AT", "威尔士": "WA", "安哥拉": "AO",
    "尼日利亚": "NG", "巴拿马": "PA", "巴拉圭": "PY", "巴西": "BR",
    "布基纳法索": "BF", "希腊": "GR", "德国": "DE", "意大利": "IT",
    "拉脱维亚": "LV", "挪威": "NO", "捷克": "CZ", "摩尔多瓦": "MD",
    "摩洛哥": "MA", "斯洛伐克": "SK", "斯洛文尼亚": "SI", "新西兰": "NZ",
    "日本": "JP", "智利": "CL", "格鲁吉亚": "GE", "比利时": "BE",
    "法国": "FR", "法罗群岛": "FO", "波兰": "PL", "波黑": "BA",
    "津巴布韦": "ZW", "海地": "HT", "澳大利": "AU", "澳大利亚": "AU",
    "爱尔兰": "IE", "瑞典": "SE", "瑞士": "CH", "科摩罗": "KM",
    "科特迪": "CI", "科特迪瓦": "CI", "科索沃": "KO", "突尼斯": "TN",
    "约旦": "JO", "罗马尼亚": "RO", "美国": "US", "芬兰": "FI",
    "苏丹": "SD", "苏格兰": "SQ", "英格兰": "EN", "荷兰": "NL",
    "莫桑比克": "MZ", "葡萄牙": "PT", "西班牙": "ES", "贝宁": "BJ",
    "赞比亚": "ZM", "赤道几内亚": "GQ", "阿塞拜疆": "AZ", "阿尔及利亚": "DZ",
    "阿尔巴尼亚": "AL", "阿根廷": "AR", "阿联酋": "AE", "韩国": "KR",
    "沙特": "SA", "沙特阿拉伯": "SA", "黑山": "ME", "马里": "ML",
}


CLUBELO_TITLE_OVERRIDES = {
    "拜仁": "Bayern", "拜仁慕尼黑": "Bayern", "诺丁汉": "Forest",
    "诺丁汉森林": "Forest", "毕尔巴": "Bilbao", "毕尔巴鄂": "Bilbao",
    "毕尔巴鄂竞技": "Bilbao", "马竞": "Atletico", "马竞技": "Atletico",
    "马德里竞技": "Atletico", "法兰克福": "Frankfurt", "云达不莱梅": "Bremen",
    "不莱梅": "Bremen", "不来梅": "Bremen", "门兴": "Gladbach",
    "门兴格拉德巴赫": "Gladbach", "博德": "Bodoe Glimt", "博德闪耀": "Bodoe Glimt",
    "葡萄牙体育": "Sporting", "里斯本": "Sporting", "埃因霍温": "PSV",
    "哥本哈根": "FC Kobenhavn", "布拉格斯拉维亚": "Slavia Praha",
    "布鲁日": "Brugge", "塞那乔其": "Seinajoki", "马尔默": "Malmoe",
    "赫根": "Haecken", "特罗姆": "Tromso", "特罗姆瑟": "Tromso",
    "图尔库国际": "Inter Turku", "国际图": "Inter Turku", "国际图尔库": "Inter Turku",
    "巴黎": "Paris SG", "巴黎圣日耳曼": "Paris SG", "巴黎圣日尔曼": "Paris SG",
    "日耳曼": "Paris SG", "日尔曼": "Paris SG", "PSG": "Paris SG",
    "奥林匹亚科斯": "Olympiakos", "奥林匹亚": "Olympiakos",
    "布加勒斯特星": "FCSB", "布拉加": "Braga", "国际米兰": "Inter", "国米": "Inter",
}


def rating_date_for_cutoff(cutoff: str) -> str:
    cutoff_china = datetime.strptime(cutoff, "%Y-%m-%d %H:%M:%S")
    cutoff_utc = cutoff_china - timedelta(hours=8)
    return (cutoff_utc.date() - timedelta(days=1)).isoformat()


def normalized_title(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().casefold()
    replacements = (
        ("manchester", "man"), ("nottingham forest", "forest"),
        ("paris saint germain", "paris sg"), ("fc bayern munich", "bayern"),
        ("bayern munich", "bayern"), ("athletic club", "bilbao"),
        ("atletico de madrid", "atletico"), ("atletico madrid", "atletico"),
        ("eintracht frankfurt", "frankfurt"), ("werder bremen", "bremen"),
        ("borussia monchengladbach", "gladbach"), ("borussia m gladbach", "gladbach"),
        ("borussia dortmund", "dortmund"), ("bayer 04 leverkusen", "leverkusen"),
        ("rasenballsport leipzig", "rb leipzig"), ("wolverhampton wanderers", "wolves"),
        ("real sociedad", "sociedad"), ("real betis", "betis"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    return re.sub(r"[^a-z0-9]", "", text)


def candidate_aliases(name: str, football_data_mappings: Mapping[str, Any]) -> list[str]:
    values = [name, *resolve_team_aliases(name)]
    values.extend([_TEAM_CN_EN_MAP.get(name), football_data_mappings.get(name)])
    return [str(value) for value in values if value]


def resolve_club_title(
    name: str,
    titles: Iterable[str],
    football_data_mappings: Mapping[str, Any],
) -> tuple[str, str]:
    title_set = set(titles)
    override = CLUBELO_TITLE_OVERRIDES.get(name)
    if override in title_set:
        return str(override), "manual_identity_review"
    index: dict[str, set[str]] = collections.defaultdict(set)
    for title in title_set:
        index[normalized_title(title)].add(title)
    hits = {
        title
        for alias in candidate_aliases(name, football_data_mappings)
        for title in index.get(normalized_title(alias), set())
    }
    if len(hits) == 1:
        return next(iter(hits)), "exact_normalized_alias"
    return "", "unmapped"


def request_text(session: requests.Session, url: str) -> str:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            return response.text
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(attempt + 1)
    raise RuntimeError(f"failed to fetch {url}: {last_error}")


def parse_clubelo_snapshot(text: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for ordinal, row in enumerate(csv.DictReader(io.StringIO(text)), start=1):
        title = str(row.get("Club") or "").strip()
        try:
            rating = float(row.get("Elo") or "")
        except ValueError:
            continue
        raw_rank = str(row.get("Rank") or "").strip()
        rank = int(raw_rank) if raw_rank.isdigit() else ordinal
        output[title] = {
            "rating": rating,
            "rank": rank,
            "country": str(row.get("Country") or ""),
            "level": int(row["Level"]) if str(row.get("Level") or "").isdigit() else 0,
            "valid_from": str(row.get("From") or ""),
            "valid_to": str(row.get("To") or ""),
        }
    return output


def parse_national_baseline(text: str, available_from: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        try:
            rating = float(parts[3])
        except ValueError:
            continue
        output.append({"code": parts[2], "date": available_from, "rating": rating, "rank": int(parts[1])})
    return output


def parse_national_results(text: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for source_order, line in enumerate(text.splitlines()):
        parts = line.split("\t")
        if len(parts) < 16:
            continue
        try:
            match_date = datetime(int(parts[0]), int(parts[1]), int(parts[2])).date().isoformat()
            home_rating, away_rating = float(parts[10]), float(parts[11])
            home_rank, away_rank = int(parts[14]), int(parts[15])
        except (TypeError, ValueError):
            continue
        output.extend(
            [
                {"code": parts[3], "date": match_date, "rating": home_rating, "rank": home_rank, "source_order": source_order},
                {"code": parts[4], "date": match_date, "rating": away_rating, "rank": away_rank, "source_order": source_order},
            ]
        )
    return output


def build_national_histories(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    histories: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        histories[str(row["code"])].append(dict(row))
    for values in histories.values():
        values.sort(key=lambda row: (str(row["date"]), int(row.get("source_order") or -1)))
    return dict(histories)


def national_rating_before(
    histories: Mapping[str, list[Mapping[str, Any]]], code: str, rating_date: str
) -> dict[str, Any] | None:
    rows = histories.get(code, [])
    dates = [str(row["date"]) for row in rows]
    index = bisect.bisect_left(dates, rating_date) - 1
    return dict(rows[index]) if index >= 0 else None


def safe_side_payload(
    target_team: str,
    source_team: str,
    source_kind: str,
    rating: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "target_team": target_team,
        "source_team": source_team,
        "source_kind": source_kind,
        "rating": rating.get("rating") if rating else None,
        "rank": rating.get("rank") if rating else None,
        "country": rating.get("country") if rating else None,
        "level": rating.get("level") if rating else None,
        "source_available_from": (rating.get("date") or rating.get("valid_from")) if rating else None,
        "source_available_to": rating.get("valid_to") if rating else None,
    }


def build_artifact() -> dict[str, Any]:
    target_rows = load_rows()
    issue_cutoffs: dict[str, str] = {}
    for row in target_rows:
        issue, cutoff = str(row["issue"]), str(row.get("decision_cutoff") or "")
        if cutoff and (issue not in issue_cutoffs or cutoff < issue_cutoffs[issue]):
            issue_cutoffs[issue] = cutoff
    rating_dates = {issue: rating_date_for_cutoff(cutoff) for issue, cutoff in issue_cutoffs.items()}

    snapshots: dict[str, dict[str, dict[str, Any]]] = {}
    source_errors: list[dict[str, str]] = []
    unique_rating_dates = sorted(set(rating_dates.values()))

    def fetch_snapshot(rating_date: str) -> dict[str, dict[str, Any]]:
        local_session = requests.Session()
        local_session.trust_env = False
        local_session.headers.update({"User-Agent": "football-analysis-strict-elo-audit/1.0"})
        return parse_clubelo_snapshot(
            request_text(local_session, CLUBELO_URL.format(date=rating_date))
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {rating_date: executor.submit(fetch_snapshot, rating_date) for rating_date in unique_rating_dates}
        for index, rating_date in enumerate(unique_rating_dates, start=1):
            try:
                snapshots[rating_date] = futures[rating_date].result()
            except Exception as exc:  # noqa: BLE001
                source_errors.append({"source": "clubelo", "date": rating_date, "error": str(exc)})
                snapshots[rating_date] = {}
            print(f"ClubElo {index}/{len(unique_rating_dates)} errors={len(source_errors)}", flush=True)

    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": "football-analysis-strict-elo-audit/1.0"})

    baseline_year = min(int(value[:4]) for value in rating_dates.values()) - 1
    national_rows: list[dict[str, Any]] = []
    try:
        national_rows.extend(
            parse_national_baseline(
                request_text(session, NATIONAL_BASELINE_URL.format(year=baseline_year)),
                f"{baseline_year}-12-31",
            )
        )
    except Exception as exc:  # noqa: BLE001
        source_errors.append({"source": "national_baseline", "date": str(baseline_year), "error": str(exc)})
    for year in range(baseline_year + 1, max(int(value[:4]) for value in rating_dates.values()) + 1):
        try:
            national_rows.extend(parse_national_results(request_text(session, NATIONAL_RESULTS_URL.format(year=year))))
        except Exception as exc:  # noqa: BLE001
            source_errors.append({"source": "national_results", "date": str(year), "error": str(exc)})
    national_histories = build_national_histories(national_rows)

    football_data_mappings: Mapping[str, Any] = {}
    if FOOTBALL_DATA_PATH.exists():
        football_data_mappings = json.loads(FOOTBALL_DATA_PATH.read_text(encoding="utf-8")).get("team_mappings") or {}
    all_titles = {title for snapshot in snapshots.values() for title in snapshot}
    target_names = {str(row[field]) for row in target_rows for field in ("home_team", "away_team")}
    club_mappings: dict[str, str] = {}
    mapping_sources: dict[str, str] = {}
    for name in sorted(target_names):
        title, source = resolve_club_title(name, all_titles, football_data_mappings)
        if title:
            club_mappings[name] = title
            mapping_sources[name] = source

    entries: list[dict[str, Any]] = []
    for row in target_rows:
        issue = str(row["issue"])
        cutoff = issue_cutoffs[issue]
        rating_date = rating_dates[issue]
        is_national = str(row["league"]) in NATIONAL_LEAGUES
        sides: dict[str, dict[str, Any]] = {}
        for side, field in (("home", "home_team"), ("away", "away_team")):
            name = str(row[field])
            if is_national:
                code = NATIONAL_CODES.get(name, "")
                rating = national_rating_before(national_histories, code, rating_date) if code else None
                sides[side] = safe_side_payload(name, code, "national_elo", rating)
            else:
                title = club_mappings.get(name, "")
                rating = snapshots.get(rating_date, {}).get(title)
                sides[side] = safe_side_payload(name, title, "clubelo", rating)
        entries.append(
            {
                "match_id": str(row["match_id"]),
                "issue": issue,
                "league": str(row["league"]),
                "decision_cutoff": cutoff,
                "rating_date": rating_date,
                "home": sides["home"],
                "away": sides["away"],
            }
        )

    both = sum(entry["home"]["rating"] is not None and entry["away"]["rating"] is not None for entry in entries)
    artifact = {
        "artifact_version": "historical_elo_ratings_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "decision_safety": {
            "rating_date_rule": "convert the earliest issue cutoff from China time to UTC, subtract one calendar day, then use a ClubElo date snapshot or national rating strictly before that date",
            "target_settlement_fields_used": [],
            "same_issue_results_used": False,
            "mapping_inputs": ["target team identity", "target competition class", "reviewed aliases"],
        },
        "source_urls": {
            "clubelo": CLUBELO_URL,
            "national_baseline": NATIONAL_BASELINE_URL,
            "national_results": NATIONAL_RESULTS_URL,
        },
        "source_errors": source_errors,
        "source_audit": {
            "clubelo_snapshot_dates": len(snapshots),
            "clubelo_unique_titles": len(all_titles),
            "national_history_rows": len(national_rows),
            "national_codes": len(national_histories),
        },
        "target_audit": {
            "target_matches": len(entries),
            "target_issues": len(issue_cutoffs),
            "home_rating_available": sum(entry["home"]["rating"] is not None for entry in entries),
            "away_rating_available": sum(entry["away"]["rating"] is not None for entry in entries),
            "both_ratings_available": both,
            "pair_coverage": round(both / len(entries), 6),
            "national_matches": sum(str(row["league"]) in NATIONAL_LEAGUES for row in target_rows),
            "club_mapping_source_counts": dict(collections.Counter(mapping_sources.values())),
            "unmapped_club_target_teams": sorted(
                name for name in target_names if name not in club_mappings and name not in NATIONAL_CODES
            ),
            "unmapped_national_target_teams": sorted(
                {str(row[field]) for row in target_rows if str(row["league"]) in NATIONAL_LEAGUES for field in ("home_team", "away_team")}
                - NATIONAL_CODES.keys()
            ),
        },
        "club_team_mappings": club_mappings,
        "club_team_mapping_sources": mapping_sources,
        "national_team_codes": NATIONAL_CODES,
        "entries": entries,
    }
    serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
    artifact["sha256_without_sha_field"] = hashlib.sha256(serialized.encode()).hexdigest()
    OUTPUT_PATH.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    artifact = build_artifact()
    if args.output != OUTPUT_PATH:
        args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(artifact["target_audit"], ensure_ascii=False, indent=2))
    return 0 if not artifact["source_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
