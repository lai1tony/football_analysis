import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collection_repository as repository


class RecentFormPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.db_path = Path(temporary.name) / "football_data.db"
        for name, value in {
            "PRIMARY_DB_PATH": self.db_path,
            "RECOVERY_DB_PATH": self.db_path.with_name("recovery.db"),
            "DB_PATH": self.db_path,
            "READONLY_PRIMARY_URI": f"file:{self.db_path.as_posix()}?mode=ro&immutable=1",
            "_ACTIVE_RW_PATH": None,
        }.items():
            item = patch.object(repository, name, value)
            item.start()
            self.addCleanup(item.stop)
        repository.init_db()
        self.connection = sqlite3.connect(self.db_path)
        self.addCleanup(self.connection.close)
        with self.connection:
            self.connection.execute(
                "INSERT INTO matches (match_id, issue, home_team, away_team) VALUES (?, ?, ?, ?)",
                ("M1", "20270101", "主队", "客队"),
            )
        self.analysis = {field: "" for field in repository.REQUIRED_ANALYSIS_FIELDS}
        self.analysis.update(
            match_id="M1", collected_at="2027-01-01 10:00:00",
            media_source_links="", collected_sources="", remarks="",
        )
        self.details = json.dumps({
            "home_recent": {
                "team": "主队",
                "records": [{"date": "2026-12-30", "score": "2-1"}],
                "summary": {"count": 1, "goals_for": 2, "goals_against": 1},
            },
        }, ensure_ascii=False)

    def test_saves_and_reads_detailed_records_without_changing_summaries(self):
        self.analysis.update(recent_form_home="近1场 1胜0平0负", recent_form_details=self.details)
        repository.save_analysis(self.analysis)

        row = repository.get_match_analysis("M1")
        self.assertEqual(json.loads(row["recent_form_details"]), json.loads(self.details))
        self.assertEqual(row["recent_form_home"], "近1场 1胜0平0负")

    def test_legacy_schema_migration_keeps_existing_analysis_and_defaults_to_empty(self):
        repository.save_analysis(self.analysis)
        with self.connection:
            self.connection.execute("ALTER TABLE analyses DROP COLUMN recent_form_details")

        repository.init_db()

        row = repository.get_match_analysis("M1")
        self.assertEqual(row["collected_at"], "2027-01-01 10:00:00")
        self.assertEqual(row["recent_form_details"], "")

    def test_new_save_without_details_clears_old_records(self):
        repository.save_analysis({**self.analysis, "recent_form_details": self.details})
        repository.save_analysis(self.analysis)

        self.assertEqual(repository.get_match_analysis("M1")["recent_form_details"], "")
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM analyses").fetchone()[0], 1)

    def test_failed_collection_clears_old_records(self):
        repository.save_analysis({**self.analysis, "recent_form_details": self.details})

        repository.save_failed_analysis("M1", "采集失败：抓取失败", "2027-01-01 11:00:00")

        row = repository.get_match_analysis("M1")
        self.assertEqual(row["recent_form_details"], "")
        self.assertEqual(row["collected_at"], "2027-01-01 11:00:00")
        self.assertEqual(row["collection_status"], "failed")


if __name__ == "__main__":
    unittest.main()
