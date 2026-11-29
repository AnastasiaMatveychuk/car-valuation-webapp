from __future__ import annotations

import sqlite3
from datetime import datetime

from scripts.backup_database import create_backup, validate_sqlite_database


def test_backup_copies_data_and_checks_integrity(tmp_path) -> None:
    source = tmp_path / "assessments.db"
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE assessments (id INTEGER PRIMARY KEY, brand TEXT NOT NULL)")
        connection.execute("INSERT INTO assessments (brand) VALUES ('Toyota')")

    backup = create_backup(source, tmp_path / "backups", created_at=datetime(2026, 9, 28, 12, 0, 0))

    assert backup.name == "assessments_20260928_120000.db"
    validate_sqlite_database(backup)
    with sqlite3.connect(backup) as connection:
        assert connection.execute("SELECT brand FROM assessments").fetchone()[0] == "Toyota"


def test_backup_never_overwrites_existing_file(tmp_path) -> None:
    source = tmp_path / "assessments.db"
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE assessments (id INTEGER PRIMARY KEY)")

    timestamp = datetime(2026, 9, 28, 12, 0, 0)
    first_backup = create_backup(source, tmp_path / "backups", created_at=timestamp)
    second_backup = create_backup(source, tmp_path / "backups", created_at=timestamp)

    assert first_backup != second_backup
    assert second_backup.name == "assessments_20260928_120000_01.db"
