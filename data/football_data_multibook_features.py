from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


AGGREGATIONS = ("mean", "std", "min", "max", "median")


def _devig(frame: pd.DataFrame, columns: list[str], names: list[str]) -> pd.DataFrame:
    valid = frame[columns].notna().all(axis=1) & frame[columns].gt(1.0).all(axis=1)
    result = frame.loc[valid, ["match_id", "phase", "bookmaker"]].copy()
    inverse = 1.0 / frame.loc[valid, columns].astype(float)
    total = inverse.sum(axis=1)
    result["overround"] = total
    for column, name in zip(columns, names, strict=True):
        result[f"{name}_probability"] = inverse[column] / total
    return result


def aggregate_market_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    outputs = []
    market_specs = {
        "asian_handicap": (
            ["home_odds", "away_odds"],
            ["home", "away"],
            ["line"],
            "handicap",
        ),
        "wdl": (
            ["home_odds", "draw_odds", "away_odds"],
            ["home", "draw", "away"],
            [],
            "wdl",
        ),
        "totals": (
            ["over_odds", "under_odds"],
            ["over", "under"],
            ["line"],
            "totals",
        ),
    }
    for market_type, (odds_columns, names, line_columns, prefix) in market_specs.items():
        market = quotes.loc[quotes["market_type"].eq(market_type)].copy()
        if market.empty:
            continue
        devigged = _devig(market, odds_columns, names)
        for column in line_columns:
            devigged[column] = pd.to_numeric(market.loc[devigged.index, column], errors="coerce")
        metrics = ["overround", *[f"{name}_probability" for name in names], *line_columns]
        grouped = devigged.groupby(["match_id", "phase"], sort=False)
        aggregate = grouped[metrics].agg(AGGREGATIONS)
        aggregate.columns = [f"mb_{prefix}_{column}_{stat}" for column, stat in aggregate.columns]
        aggregate[f"mb_{prefix}_bookmaker_count"] = grouped["bookmaker"].nunique()
        outputs.append(aggregate.reset_index())
    if not outputs:
        return pd.DataFrame(columns=["match_id", "phase"])
    result = outputs[0]
    for output in outputs[1:]:
        result = result.merge(output, on=["match_id", "phase"], how="outer", validate="one_to_one")
    return result


def add_early_multibook_features(features: pd.DataFrame, aggregates: pd.DataFrame) -> pd.DataFrame:
    current = features.merge(aggregates, on=["match_id", "phase"], how="left", validate="one_to_one")
    aggregate_columns = [column for column in aggregates.columns if column not in {"match_id", "phase"}]
    early = aggregates.loc[aggregates["phase"].eq("early"), ["match_id", *aggregate_columns]].copy()
    early.rename(columns={column: f"mb_early_{column.removeprefix('mb_')}" for column in aggregate_columns}, inplace=True)
    result = current.merge(early, on="match_id", how="left", validate="many_to_one")
    for column in aggregate_columns:
        early_column = f"mb_early_{column.removeprefix('mb_')}"
        if column.endswith("_bookmaker_count"):
            continue
        movement = f"{column}_movement"
        result[movement] = result[column] - result[early_column]
        result.loc[result["phase"].eq("early"), movement] = 0.0
    return result


def build_multibook_features(paths: TrainingPaths) -> dict[str, Any]:
    feature_path = paths.parquet / "handicap_features.parquet"
    quote_path = paths.parquet / "market_quotes.parquet"
    if not feature_path.exists() or not quote_path.exists():
        raise FileNotFoundError("Build the training store and base features first")
    features = pd.read_parquet(feature_path)
    quotes = pd.read_parquet(quote_path)
    quotes = quotes.loc[quotes["match_id"].isin(features["match_id"].unique())].copy()
    aggregates = aggregate_market_quotes(quotes)
    output = add_early_multibook_features(features, aggregates)
    output_path = paths.parquet / "handicap_features_multibook.parquet"
    output.to_parquet(output_path, index=False, compression="zstd")
    multibook_columns = [column for column in output.columns if column.startswith("mb_")]
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "rows": int(len(output)),
        "multibook_feature_count": len(multibook_columns),
        "quote_rows_used": int(len(quotes)),
        "coverage": {
            column: float(output[column].notna().mean())
            for column in multibook_columns
            if column.endswith("_bookmaker_count")
        },
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    report_path = paths.reports / "handicap_multibook_feature_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build multi-book consensus and disagreement features.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = build_multibook_features(paths)
    print(json.dumps({"rows": report["rows"], "features": report["multibook_feature_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
