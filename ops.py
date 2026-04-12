from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import make_url

import app
from production_utils import load_schema_migrations, validate_runtime_settings


def timestamp_label() -> str:
    return datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")


def ensure_output_dir(output_dir: str) -> Path:
    path = Path(output_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def sqlite_database_path() -> Path:
    db_path = make_url(app.SETTINGS.database_url).database
    if not db_path:
        raise RuntimeError("The configured SQLite database path is invalid.")
    return Path(db_path).expanduser().resolve()


def backup_sqlite(target_file: Path) -> None:
    source_path = sqlite_database_path()
    source_conn = sqlite3.connect(source_path)
    target_conn = sqlite3.connect(target_file)
    with target_conn:
        source_conn.backup(target_conn)
    source_conn.close()
    target_conn.close()


def restore_sqlite(backup_file: Path) -> None:
    target_path = sqlite_database_path()
    backup_conn = sqlite3.connect(backup_file)
    target_conn = sqlite3.connect(target_path)
    with target_conn:
        backup_conn.backup(target_conn)
    backup_conn.close()
    target_conn.close()


def require_command(command_name: str) -> None:
    if shutil.which(command_name) is None:
        raise RuntimeError(f"The command '{command_name}' is required but not installed.")


def backup_postgres(target_file: Path) -> None:
    require_command("pg_dump")
    subprocess.run(
        ["pg_dump", "--format=custom", f"--file={target_file}", app.SETTINGS.database_url],
        check=True,
    )


def restore_postgres(backup_file: Path) -> None:
    require_command("pg_restore")
    subprocess.run(
        [
            "pg_restore",
            "--clean",
            "--if-exists",
            "--no-owner",
            f"--dbname={app.SETTINGS.database_url}",
            str(backup_file),
        ],
        check=True,
    )


def backup_artifacts(output_dir: Path, stamp: str) -> Path | None:
    upload_dir = getattr(app, "UPLOAD_DIR", None)
    if not upload_dir:
        return None
    source_dir = Path(upload_dir)
    if not source_dir.exists():
        return None
    archive_path = output_dir / f"{app.SETTINGS.app_slug}_artifacts_{stamp}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(source_dir, arcname=source_dir.name)
    return archive_path


def restore_artifacts(archive_file: Path) -> None:
    upload_dir = getattr(app, "UPLOAD_DIR", None)
    if not upload_dir:
        raise RuntimeError("This project does not define a restorable artifact directory.")
    target_dir = Path(upload_dir).parent
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_file, "r:gz") as archive:
        for member in archive.getmembers():
            destination = (target_dir / member.name).resolve()
            if target_dir.resolve() not in destination.parents and destination != target_dir.resolve():
                raise RuntimeError("Artifact archive contains an unsafe path.")
        archive.extractall(target_dir)


def backup_command(output_dir: str) -> None:
    validate_runtime_settings(app.SETTINGS)
    stamp = timestamp_label()
    destination = ensure_output_dir(output_dir)
    backend = make_url(app.SETTINGS.database_url).get_backend_name()
    if backend == "sqlite":
        db_backup = destination / f"{app.SETTINGS.app_slug}_{stamp}.sqlite3"
        backup_sqlite(db_backup)
    else:
        db_backup = destination / f"{app.SETTINGS.app_slug}_{stamp}.dump"
        backup_postgres(db_backup)
    artifact_backup = backup_artifacts(destination, stamp)
    manifest = {
        "app_slug": app.SETTINGS.app_slug,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "database_backend": backend,
        "database_backup": str(db_backup),
        "artifact_backup": str(artifact_backup) if artifact_backup else None,
    }
    manifest_path = destination / f"{app.SETTINGS.app_slug}_{stamp}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def restore_command(input_path: str, artifact_path: str | None) -> None:
    backup_file = Path(input_path).expanduser().resolve()
    if not backup_file.exists():
        raise RuntimeError(f"Backup file not found: {backup_file}")
    backend = make_url(app.SETTINGS.database_url).get_backend_name()
    if backend == "sqlite":
        restore_sqlite(backup_file)
    else:
        restore_postgres(backup_file)
    if artifact_path:
        restore_artifacts(Path(artifact_path).expanduser().resolve())
    print("Restore completed successfully.")


def migrate_command() -> None:
    validate_runtime_settings(app.SETTINGS)
    applied = app.run_migrations()
    if applied:
        print("Applied pending database migrations.")
    else:
        print("No pending database migrations.")


def healthcheck_command() -> None:
    validate_runtime_settings(app.SETTINGS)
    with app.ENGINE.begin() as conn:
        conn.execute(text("SELECT 1"))
    migrations = load_schema_migrations(app.ENGINE)
    payload = {
        "status": "ok",
        "app_slug": app.SETTINGS.app_slug,
        "database_backend": make_url(app.SETTINGS.database_url).get_backend_name(),
        "migration_count": int(len(migrations.index)),
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Operational commands for {app.SETTINGS.app_name}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("migrate", help="Apply pending database migrations.")
    subparsers.add_parser("healthcheck", help="Validate database connectivity and migration state.")

    backup_parser = subparsers.add_parser("backup", help="Create a database backup and artifact archive.")
    backup_parser.add_argument("--output-dir", default="backups", help="Directory to store backup artifacts.")

    restore_parser = subparsers.add_parser("restore", help="Restore a database backup.")
    restore_parser.add_argument("--input", required=True, help="Database backup file to restore.")
    restore_parser.add_argument("--artifacts", help="Optional artifact archive to restore.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "migrate":
        migrate_command()
    elif args.command == "healthcheck":
        healthcheck_command()
    elif args.command == "backup":
        backup_command(args.output_dir)
    elif args.command == "restore":
        restore_command(args.input, args.artifacts)
    else:  # pragma: no cover
        parser.error("Unsupported command")


if __name__ == "__main__":
    main()
