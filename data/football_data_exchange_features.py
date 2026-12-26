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


EXCHANGE_BOOKMAKER = "BFE"
REFERENCE_BOOKMAKER = "PS"
SYNTHETIC_BOOKMAKERS = frozenset({"Avg", "Max", "BbAv", "BbMx"})
BASE_FEATURE_FILENAME = "handicap_features_multibook.parquet"
OUTPUT_FILENAME = "handicap_features_exchange.parquet"
REPORT_FILENAME = "handicap_exchange_feature_report.json"
PROBABILITY_NAMES = ("home", "draw", "away")


def devig_wdl_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    required = {
        "match_id",
        "market_type",
        "phase",
        "bookmaker",
        "home_odds",
        "draw_odds",
        "away_odds",
    }
    missing = sorted(required - set(quotes.columns))
    if missing:
        raise ValueError(f"Market quotes are missing required columns: {missing}")

    market = quotes.loc[quotes["market_type"].eq("wdl")].copy()
    odds_columns = ["home_odds", "draw_odds", "away_odds"]
    for column in odds_columns:
        market[column] = pd.to_numeric(market[column], errors="coerce")
    valid = market[odds_columns].notna().all(axis=1) & market[odds_columns].gt(1.0).all(axis=1)
    market = market.loc[valid, ["match_id", "phase", "bookmaker", *odds_columns]].copy()
    inverse = 1.0 / market[odds_columns]
    market["overround"] = inverse.sum(axis=1)
    for column, name in zip(odds_columns, PROBABILITY_NAMES, strict=True):
        market[f"{name}_probability"] = inverse[column] / market["overround"]
    return market.drop_duplicates(["match_id", "phase", "bookmaker"], keep="last")


def build_exchange_snapshot_features(quotes: pd.DataFrame) -> pd.DataFrame:
    market = devig_wdl_quotes(quotes)
    probability_columns = [f"{name}_probability" for name in PROBABILITY_NAMES]
    metric_columns = [*probability_columns, "overround"]

    real_market = market.loc[
        ~market["bookmaker"].isin(SYNTHETIC_BOOKMAKERS | {EXCHANGE_BOOKMAKER})
    ].copy()
    grouped = real_market.groupby(["match_id", "phase"], sort=False)
    consensus = grouped[metric_columns].mean().reset_index()
    consensus.rename(
        columns={column: f"consensus_{column}" for column in metric_columns},
        inplace=True,
    )
    consensus["bfe_consensus_bookmaker_count"] = grouped["bookmaker"].nunique().to_numpy()

    exchange = market.loc[
        market["bookmaker"].eq(EXCHANGE_BOOKMAKER),
        ["match_id", "phase", *metric_columns],
    ].copy()
    exchange.rename(columns={column: f"bfe_{column}" for column in metric_columns}, inplace=True)
    exchange["bfe_available"] = 1.0

    reference = market.loc[
        market["bookmaker"].eq(REFERENCE_BOOKMAKER),
        ["match_id", "phase", *metric_columns],
    ].copy()
    reference.rename(columns={column: f"ps_{column}" for column in metric_columns}, inplace=True)
    reference["bfe_ps_available"] = 1.0

    result = consensus.merge(exchange, on=["match_id", "phase"], how="outer", validate="one_to_one")
    result = result.merge(reference, on=["match_id", "phase"], how="outer", validate="one_to_one")
    result["bfe_available"] = result["bfe_available"].fillna(0.0)
    result["bfe_ps_available"] = result["bfe_ps_available"].fillna(0.0)
    result["bfe_consensus_bookmaker_count"] = result["bfe_consensus_bookmaker_count"].fillna(0.0)

    for name in PROBABILITY_NAMES:
        probability = f"{name}_probability"
        result[f"bfe_minus_consensus_{probability}"] = (
            result[f"bfe_{probability}"] - result[f"consensus_{probability}"]
        )
        result[f"bfe_minus_ps_{probability}"] = (
            result[f"bfe_{probability}"] - result[f"ps_{probability}"]
        )
    result["bfe_minus_consensus_overround"] = (
        result["bfe_overround"] - result["consensus_overround"]
    )
    result["bfe_minus_ps_overround"] = result["bfe_overround"] - result["ps_overround"]
    result["bfe_minus_consensus_side_residual"] = (
        result["bfe_minus_consensus_home_probability"]
        - result["bfe_minus_consensus_away_probability"]
    )
    result["bfe_minus_ps_side_residual"] = (
        result["bfe_minus_ps_home_probability"] - result["bfe_minus_ps_away_probability"]
    )

    temporary_columns = [
        *[f"consensus_{column}" for column in metric_columns],
        *[f"ps_{column}" for column in metric_columns],
    ]
    return result.drop(columns=temporary_columns).sort_values(["match_id", "phase"]).reset_index(drop=True)


def add_early_exchange_features(features: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    if snapshots.duplicated(["match_id", "phase"]).any():
        raise ValueError("Exchange snapshots must be unique by match and phase")
    result = features.merge(snapshots, on=["match_id", "phase"], how="left", validate="one_to_one")
    snapshot_columns = [column for column in snapshots.columns if column not in {"match_id", "phase"}]
    result["bfe_available"] = result["bfe_available"].fillna(0.0)
    result["bfe_ps_available"] = result["bfe_ps_available"].fillna(0.0)
    result["bfe_consensus_bookmaker_count"] = result["bfe_consensus_bookmaker_count"].fillna(0.0)

    early = snapshots.loc[snapshots["phase"].eq("early"), ["match_id", *snapshot_columns]].copy()
    early.rename(
        columns={column: f"bfe_early_{column.removeprefix('bfe_')}" for column in snapshot_columns},
        inplace=True,
    )
    result = result.merge(early, on="match_id", how="left", validate="many_to_one")
    for column in snapshot_columns:
        if column.endswith("available") or column.endswith("bookmaker_count"):
            continue
        early_column = f"bfe_early_{column.removeprefix('bfe_')}"
        result[f"{column}_movement"] = result[column] - result[early_column]
        result.loc[result["phase"].eq("early"), f"{column}_movement"] = 0.0
    return result


def build_exchange_features(paths: TrainingPaths) -> dict[str, Any]:
    base_path = paths.parquet / BASE_FEATURE_FILENAME
    quote_path = paths.parquet / "market_quotes.parquet"
    if not base_path.exists() or not quote_path.exists():
        raise FileNotFoundError("Build the multi-book feature store and market quote store first")

    base = pd.read_parquet(base_path)
    quotes = pd.read_parquet(quote_path)
    quotes = quotes.loc[quotes["match_id"].isin(base["match_id"].unique())].copy()
    snapshots = build_exchange_snapshot_features(quotes)
    output = add_early_exchange_features(base, snapshots)
    exchange_columns = [column for column in output.columns if column.startswith("bfe_")]

    output_path = paths.parquet / OUTPUT_FILENAME
    output.to_parquet(output_path, index=False, compression="zstd")
    coverage = (
        output.groupby(["season", "phase"], sort=True)
        .agg(rows=("match_id", "size"), bfe_rows=("bfe_available", "sum"))
        .reset_index()
    )
    coverage["coverage"] = coverage["bfe_rows"] / coverage["rows"]
    recent_coverage = coverage.loc[coverage["season"].isin(["2425", "2526"])].copy()

    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "classification": "development_only_explicit_betfair_exchange_wdl_features",
        "rows": int(len(output)),
        "added_feature_count": len(exchange_columns),
        "exchange_bookmaker": EXCHANGE_BOOKMAKER,
        "reference_bookmaker": REFERENCE_BOOKMAKER,
        "synthetic_bookmakers_excluded_from_consensus": sorted(SYNTHETIC_BOOKMAKERS),
        "feature_families": [
            "exchange_devig_probabilities_and_overround",
            "exchange_minus_real_bookmaker_consensus",
            "exchange_minus_pinnacle",
            "opening_to_current_exchange_movements",
        ],
        "coverage_by_phase_season": recent_coverage.to_dict(orient="records"),
        "source_quote_rows": int(len(quotes)),
        "exchange_snapshot_rows": int(snapshots["bfe_available"].sum()),
        "multibook_overlap": (
            "BFE was already included anonymously in all-bookmaker aggregate features; "
            "these columns add explicit exchange identity and relative-value movements."
        ),
        "consumed_development_seasons": ["2425", "2526"],
        "untouched_future_holdout": "2627",
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    report_path = paths.reports / REPORT_FILENAME
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build explicit Betfair Exchange WDL features.")
    parser.add_argument("--artifact-root", type=Path)
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = build_exchange_features(paths)
    print(
        json.dumps(
            {
                "rows": report["rows"],
                "features": report["added_feature_count"],
                "coverage": report["coverage_by_phase_season"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
