from __future__ import annotations

"""Ex-post group oracle used only to bound simple rule-table potential."""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping

from asian_handicap_math import settlement_state
from strict_independent_65pct_strategy_search import ROOT, fetch_settlements, finite, load_rows


OUTPUT = ROOT / "strict_independent_group_oracle_audit_latest.json"
MIN_ACTIONS = math.ceil(1344 * 0.65)


def hour(row: Mapping[str, Any]) -> int:
    text = str(row.get("kickoff") or row.get("match_time") or "")
    try:
        return int(text.split()[1].split(":")[0])
    except (IndexError, ValueError):
        return 0


def audit(
    rows: list[Mapping[str, Any]],
    scores: Mapping[str, tuple[int, int]],
    key_function: Callable[[Mapping[str, Any]], Any],
) -> dict[str, Any]:
    groups: dict[Any, list[tuple[Mapping[str, Any], bool, bool]]] = defaultdict(list)
    for row in rows:
        score = scores[str(row["match_id"])]
        home = settlement_state(score[0], score[1], finite(row["line"]), "home")
        away = settlement_state(score[0], score[1], finite(row["line"]), "away")
        groups[key_function(row)].append(
            (
                row,
                home in {"full_win", "half_win"},
                away in {"full_win", "half_win"},
            )
        )
    ranked = []
    for key, items in groups.items():
        home_hits = sum(item[1] for item in items)
        away_hits = sum(item[2] for item in items)
        hits = max(home_hits, away_hits)
        ranked.append(
            {
                "key": str(key),
                "count": len(items),
                "side": "home" if home_hits >= away_hits else "away",
                "hits": hits,
                "hit_rate_pct": round(100.0 * hits / len(items), 2),
            }
        )
    ranked.sort(key=lambda item: (item["hit_rate_pct"], item["count"]), reverse=True)
    actions = 0
    hits = 0
    selected = []
    for item in ranked:
        if actions >= MIN_ACTIONS:
            break
        actions += item["count"]
        hits += item["hits"]
        selected.append(item)
    return {
        "group_count": len(ranked),
        "action_count": actions,
        "coverage_pct": round(100.0 * actions / len(rows), 2),
        "hit_count": hits,
        "hit_rate_pct": round(100.0 * hits / actions, 2),
        "top_groups": selected[:20],
    }


def main() -> int:
    rows = load_rows()
    scores = fetch_settlements([str(row["match_id"]) for row in rows])
    line = lambda row: round(finite(row["line"]) * 4.0) / 4.0
    mappings = {
        "league": lambda row: row["league"],
        "league_line": lambda row: (row["league"], line(row)),
        "position": lambda row: min(int(finite(row["match_no"])), 20),
        "position_line": lambda row: (min(int(finite(row["match_no"])), 20), line(row)),
        "bookmaker_line": lambda row: (row["bookmaker_id"], line(row)),
        "league_position": lambda row: (row["league"], min(int(finite(row["match_no"])), 20)),
        "hour_line": lambda row: (hour(row) // 3, line(row)),
        "league_position_line": lambda row: (
            row["league"],
            min(int(finite(row["match_no"])), 20),
            line(row),
        ),
    }
    report = {
        "sample_count": len(rows),
        "minimum_action_count": MIN_ACTIONS,
        "diagnostic_only": True,
        "uses_settlement_labels_to_choose_group_side_and_gate": True,
        "audits": {
            name: audit(rows, scores, key_function)
            for name, key_function in mappings.items()
        },
        "note": "These are unattainable in-sample upper bounds, not prediction strategies.",
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({name: values["hit_rate_pct"] for name, values in report["audits"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
