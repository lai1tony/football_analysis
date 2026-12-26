from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from football_data_training_config import TrainingPaths
from football_data_training_store import utc_now


def parquet_metadata(path: Path) -> dict[str, Any]:
    metadata = pq.ParquetFile(path)
    return {
        "rows": int(metadata.metadata.num_rows),
        "columns": metadata.schema.names,
    }


def build_inventory(paths: TrainingPaths) -> dict[str, Any]:
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    statuses = Counter(item["status"] for item in manifest["results"])
    raw_files = sorted(paths.raw.glob("*.csv"))
    uri = f"file:{paths.store.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        counts = {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("matches", "market_quotes", "handicap_training_examples", "project_match_links")
        }
        first_date, last_date, divisions, seasons = conn.execute(
            """
            SELECT MIN(match_date), MAX(match_date),
                   COUNT(DISTINCT division), COUNT(DISTINCT season)
            FROM matches
            """
        ).fetchone()
        core_matches = int(conn.execute("SELECT COUNT(*) FROM matches WHERE is_core = 1").fetchone()[0])
        core_phases = {
            phase: int(count)
            for phase, count in conn.execute(
                """
                SELECT phase, COUNT(*)
                FROM handicap_training_examples
                WHERE is_core = 1
                GROUP BY phase
                """
            )
        }
        linked = int(
            conn.execute("SELECT COUNT(*) FROM project_match_links WHERE status = 'linked'").fetchone()[0]
        )
    finally:
        conn.close()

    base = parquet_metadata(paths.parquet / "handicap_features.parquet")
    multibook = parquet_metadata(paths.parquet / "handicap_features_multibook.parquet")
    identity = parquet_metadata(paths.parquet / "handicap_features_bookmaker_identity.parquet")
    feature_report = json.loads((paths.reports / "handicap_feature_report.json").read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "coverage": {
            "requested_league_seasons": len(manifest["results"]),
            "manifest_status": dict(sorted(statuses.items())),
            "raw_csv_files": len(raw_files),
            "divisions": int(divisions),
            "seasons": int(seasons),
            "first_match_date": first_date,
            "last_match_date": last_date,
        },
        "storage": {
            "raw_csv_bytes": int(sum(path.stat().st_size for path in raw_files)),
            "sqlite_bytes": int(paths.store.stat().st_size),
        },
        "rows": {
            **counts,
            "core_matches": core_matches,
            "core_examples_by_phase": core_phases,
            "linked_project_matches": linked,
        },
        "features": {
            "base_rows": base["rows"],
            "base_total_columns": len(base["columns"]),
            "base_model_features": len(feature_report["feature_columns"]),
            "multibook_rows": multibook["rows"],
            "multibook_added_features": sum(column.startswith("mb_") for column in multibook["columns"]),
            "identity_rows": identity["rows"],
            "identity_added_features": sum(column.startswith("bk_") for column in identity["columns"]),
            "identity_total_columns": len(identity["columns"]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Report the current Football-Data training inventory.")
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    inventory = build_inventory(paths)
    output = paths.reports / "training_inventory.json"
    output.write_text(json.dumps(inventory, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(inventory, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
