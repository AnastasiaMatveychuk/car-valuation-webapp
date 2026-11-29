from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class BackupError(RuntimeError):
    """Ошибка создания или проверки резервной копии SQLite."""


def validate_sqlite_database(database_path: Path) -> None:
    """Проверяет, что SQLite-файл открывается и проходит integrity_check."""
    if not database_path.is_file():
        raise BackupError(f"Файл базы данных не найден: {database_path}")

    try:
        with sqlite3.connect(database_path) as connection:
            result = connection.execute("PRAGMA integrity_check").fetchone()
    except sqlite3.Error as exc:
        raise BackupError(f"Не удалось открыть SQLite-базу {database_path}: {exc}") from exc

    if not result or result[0].lower() != "ok":
        details = result[0] if result else "нет результата проверки"
        raise BackupError(f"Проверка целостности SQLite не пройдена: {details}")


def _build_destination(output_dir: Path, created_at: datetime) -> Path:
    timestamp = created_at.strftime("%Y%m%d_%H%M%S")
    candidate = output_dir / f"assessments_{timestamp}.db"
    sequence = 1
    while candidate.exists():
        candidate = output_dir / f"assessments_{timestamp}_{sequence:02d}.db"
        sequence += 1
    return candidate


def create_backup(
    source_path: Path,
    output_dir: Path,
    *,
    created_at: datetime | None = None,
) -> Path:
    """Создаёт консистентную резервную копию SQLite и проверяет её целостность."""
    source_path = source_path.resolve()
    output_dir = output_dir.resolve()
    validate_sqlite_database(source_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    destination = _build_destination(output_dir, created_at or datetime.now().astimezone())
    try:
        with sqlite3.connect(source_path) as source, sqlite3.connect(destination) as target:
            source.backup(target)
    except sqlite3.Error as exc:
        destination.unlink(missing_ok=True)
        raise BackupError(f"Не удалось создать резервную копию: {exc}") from exc

    try:
        validate_sqlite_database(destination)
    except BackupError:
        destination.unlink(missing_ok=True)
        raise
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Создание проверяемой резервной копии SQLite-базы оценок.")
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "data" / "runtime" / "assessments.db",
        help="Исходная SQLite-база (по умолчанию data/runtime/assessments.db).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "runtime" / "backups",
        help="Каталог для резервных копий (по умолчанию data/runtime/backups).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        backup_path = create_backup(args.source, args.output_dir)
    except BackupError as exc:
        raise SystemExit(f"Резервная копия не создана: {exc}") from exc
    print(f"Резервная копия создана и проверена: {backup_path}")


if __name__ == "__main__":
    main()
