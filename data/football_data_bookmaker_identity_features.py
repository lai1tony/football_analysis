from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


BOOKMAKERS = {
    "asian_handicap": ("B365", "P", "Avg", "Max"),
    "wdl": ("B365", "PS", "V", "Avg", "Max"),
    "totals": ("B365", "P", "Avg", "Max"),
}


def _derived_market_quotes(quotes: pd.DataFrame, market_type: str) -> pd.DataFrame:
    market = quotes.loc[
        quotes["market_type"].eq(market_type)
        & quotes["bookmaker"].isin(BOOKMAKERS[market_type])
    ].copy()
    if market.empty:
        return pd.DataFrame(columns=["match_id", "phase", "bookmaker"])
    if market_type == "wdl":
        odds_columns = ["home_odds", "draw_odds", "away_odds"]
        names = ["home_probability", "draw_probability", "away_probability"]
    elif market_type == "asian_handicap":
        odds_columns = ["home_odds", "away_odds"]
        names = ["home_probability", "away_probability"]
    else:
        odds_columns = ["over_odds", "under_odds"]
        names = ["over_probability", "under_probability"]
    valid = market[odds_columns].notna().all(axis=1) & market[odds_columns].gt(1.0).all(axis=1)
    market = market.loc[valid].copy()
    inverse = 1.0 / market[odds_columns].astype(float)
    total = inverse.sum(axis=1)
    result = market[["match_id", "phase", "bookmaker"]].copy()
    result["overround"] = total
    for column, name in zip(odds_columns, names, strict=True):
        result[name] = inverse[column] / total
    if market_type != "wdl":
        result["line"] = pd.to_numeric(market["line"], errors="coerce")
    return result


def build_identity_matrix(quotes: pd.DataFrame) -> pd.DataFrame:
    outputs = []
    for market_type in BOOKMAKERS:
        derived = _derived_market_quotes(quotes, market_type)
        if derived.empty:
            continue
        metrics = [column for column in derived.columns if column not in {"match_id", "phase", "bookmaker"}]
        pivot = derived.pivot_table(
            index=["match_id", "phase"],
            columns="bookmaker",
            values=metrics,
            aggfunc="first",
        )
        prefix = "handicap" if market_type == "asian_handicap" else market_type
        pivot.columns = [
            f"bk_{prefix}_{str(bookmaker).lower()}_{metric}"
            for metric, bookmaker in pivot.columns
        ]
        outputs.append(pivot.reset_index())
    if not outputs:
        return pd.DataFrame(columns=["match_id", "phase"])
    result = outputs[0]
    for output in outputs[1:]:
        result = result.merge(output, on=["match_id", "phase"], how="outer", validate="one_to_one")
    for market, sharp in (("handicap", "p"), ("wdl", "ps"), ("totals", "p")):
        probability_names = {
            "handicap": ("home_probability", "away_probability"),
            "wdl": ("home_probability", "draw_probability", "away_probability"),
            "totals": ("over_probability", "under_probability"),
        }[market]
        for metric in (*probability_names, "overround"):
            sharp_column = f"bk_{market}_{sharp}_{metric}"
            average_column = f"bk_{market}_avg_{metric}"
            if sharp_column in result and average_column in result:
                result[f"bk_{market}_{sharp}_minus_avg_{metric}"] = result[sharp_column] - result[average_column]
        if market != "wdl":
            sharp_line = f"bk_{market}_{sharp}_line"
            average_line = f"bk_{market}_avg_line"
            if sharp_line in result and average_line in result:
                result[f"bk_{market}_{sharp}_minus_avg_line"] = result[sharp_line] - result[average_line]
    return result


def add_early_identity_features(features: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    current = features.merge(identity, on=["match_id", "phase"], how="left", validate="one_to_one")
    columns = [column for column in identity if column not in {"match_id", "phase"}]
    early = identity.loc[identity["phase"].eq("early"), ["match_id", *columns]].copy()
    early.rename(columns={column: f"bk_early_{column.removeprefix('bk_')}" for column in columns}, inplace=True)
    result = current.merge(early, on="match_id", how="left", validate="many_to_one")
    for column in columns:
        early_column = f"bk_early_{column.removeprefix('bk_')}"
        result[f"{column}_movement"] = result[column] - result[early_column]
        result.loc[result["phase"].eq("early"), f"{column}_movement"] = 0.0
    return result


def build_bookmaker_identity_features(paths: TrainingPaths) -> dict[str, Any]:
    feature_path = paths.parquet / "handicap_features_multibook.parquet"
    quote_path = paths.parquet / "market_quotes.parquet"
    if not feature_path.exists() or not quote_path.exists():
        raise FileNotFoundError("Build multi-book features and the training store first")
    features = pd.read_parquet(feature_path)
    quotes = pd.read_parquet(quote_path)
    quotes = quotes.loc[quotes["match_id"].isin(features["match_id"].unique())].copy()
    identity = build_identity_matrix(quotes)
    output = add_early_identity_features(features, identity)
    output_path = paths.parquet / "handicap_features_bookmaker_identity.parquet"
    output.to_parquet(output_path, index=False, compression="zstd")
    identity_columns = [column for column in output if column.startswith("bk_")]
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "rows": int(len(output)),
        "bookmaker_identity_feature_count": len(identity_columns),
        "coverage": {
            column: float(output[column].notna().mean())
            for column in identity_columns
            if not column.endswith("_movement")
        },
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    (paths.reports / "handicap_bookmaker_identity_feature_report.json").write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build bookmaker-identity and sharp-versus-average features.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    report = build_bookmaker_identity_features(paths)
    print(json.dumps({"rows": report["rows"], "features": report["bookmaker_identity_feature_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
