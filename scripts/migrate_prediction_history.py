"""Migrate existing TITAN SQLite prediction history to PostgreSQL safely.

Guarantees:
- Never modifies or deletes the source SQLite database.
- Creates a consistent SQLite backup before any write migration.
- Supports ``--dry-run`` mode without writing to PostgreSQL or creating backups.
- Idempotent: already-migrated identical records are skipped cleanly.
- Strict conflict detection: aborts and rolls back if an existing PostgreSQL
  record shares ``prediction_id`` with differing data.
- Synchronizes PostgreSQL identity sequence for ``predictions.seq``.
- Verifies source vs destination counts and record-level field integrity.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from configs.database_config import load_database_config
from src.database.engine import create_db_engine, dispose_engine
from src.database.exceptions import DatabaseMigrationError
from src.database.models.prediction import PredictionRecord

DEFAULT_SQLITE_PATH = PROJECT_ROOT / "outputs/inference/history/predictions.sqlite3"
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "backups/sqlite_migration"

REQUIRED_COLUMNS = ("seq", "prediction_id", "created_at", "model_name", "experiment_id", "payload")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _records_equal(source_dict: dict[str, Any], target_dict: dict[str, Any]) -> tuple[bool, list[str]]:
    """Compare migrated prediction records field-by-field with float tolerance."""
    mismatches: list[str] = []
    keys = sorted(set(source_dict.keys()) | set(target_dict.keys()))
    for key in keys:
        if key not in source_dict or key not in target_dict:
            mismatches.append(f"missing_key:{key}")
            continue
        sv, tv = source_dict[key], target_dict[key]
        if key == "created_at":
            sd = datetime.fromisoformat(str(sv).replace("Z", "+00:00"))
            td = datetime.fromisoformat(str(tv).replace("Z", "+00:00"))
            if sd.tzinfo is None:
                sd = sd.replace(tzinfo=timezone.utc)
            if td.tzinfo is None:
                td = td.replace(tzinfo=timezone.utc)
            if sd.astimezone(timezone.utc) != td.astimezone(timezone.utc):
                mismatches.append(key)
        elif isinstance(sv, float) or isinstance(tv, float):
            if abs(float(sv) - float(tv)) > 1e-12:
                mismatches.append(key)
        elif isinstance(sv, (dict, list)) or isinstance(tv, (dict, list)):
            if _canonical_json(sv) != _canonical_json(tv):
                mismatches.append(key)
        elif sv != tv:
            mismatches.append(key)
    return (len(mismatches) == 0, mismatches)


def _validate_and_read_sqlite(sqlite_path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Validate SQLite schema and load all prediction rows in ``seq`` order."""
    if not sqlite_path.is_file():
        raise DatabaseMigrationError(f"Source SQLite database not found: {sqlite_path}")

    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "predictions" not in tables:
            raise DatabaseMigrationError("Source SQLite database is missing 'predictions' table.")

        cols = {row[1] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()}
        missing = [c for c in REQUIRED_COLUMNS if c not in cols]
        if missing:
            raise DatabaseMigrationError(f"Source SQLite table missing columns: {missing}")

        rows = conn.execute(
            "SELECT seq, prediction_id, created_at, model_name, experiment_id, payload "
            "FROM predictions ORDER BY seq ASC"
        ).fetchall()

    parsed: list[tuple[int, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for seq, pred_id, created_at, model_name, experiment_id, payload_raw in rows:
        try:
            payload = json.loads(payload_raw)
        except Exception as exc:
            raise DatabaseMigrationError(f"Invalid JSON payload at seq={seq}") from exc
        if not isinstance(payload, dict):
            raise DatabaseMigrationError(f"Payload at seq={seq} is not a JSON object.")
        if payload.get("prediction_id") != pred_id:
            raise DatabaseMigrationError(f"prediction_id mismatch at seq={seq}")
        if payload.get("model_name") != model_name:
            raise DatabaseMigrationError(f"model_name mismatch at seq={seq}")
        if payload.get("experiment_id") != experiment_id:
            raise DatabaseMigrationError(f"experiment_id mismatch at seq={seq}")
        if pred_id in seen_ids:
            raise DatabaseMigrationError(f"Duplicate prediction_id in SQLite source: {pred_id}")
        seen_ids.add(pred_id)
        payload.setdefault("created_at", created_at)
        parsed.append((int(seq), payload))

    return parsed


def backup_sqlite(sqlite_path: Path, backup_dir: Path) -> Path:
    """Create a timestamped, consistent backup copy of the source SQLite database."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup_path = backup_dir / f"{sqlite_path.stem}_{ts}.sqlite3"
    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as src:
        with closing(sqlite3.connect(backup_path, timeout=10)) as dst:
            src.backup(dst)
    return backup_path


def migrate_prediction_history(
    sqlite_path: Path,
    engine: Engine,
    *,
    schema: str = "titan",
    dry_run: bool = False,
    backup_dir: Path | None = DEFAULT_BACKUP_DIR,
    preserve_seq: bool = True,
) -> dict[str, Any]:
    """Migrate records from SQLite into PostgreSQL with full integrity verification."""
    source_rows = _validate_and_read_sqlite(sqlite_path)
    source_count = len(source_rows)
    factory = sessionmaker(bind=engine, class_=Session, autoflush=False, expire_on_commit=False)

    backup_path: Path | None = None
    if not dry_run and backup_dir is not None:
        backup_path = backup_sqlite(sqlite_path, backup_dir)

    inserted = 0
    skipped = 0
    conflicts: list[dict[str, Any]] = []

    with factory() as session:
        try:
            existing_rows = session.execute(select(PredictionRecord)).scalars().all()
            existing_by_id = {str(r.prediction_id): r for r in existing_rows}
            dest_before = len(existing_rows)

            to_insert: list[PredictionRecord] = []
            for seq, payload in source_rows:
                pred_id = str(payload["prediction_id"])
                normalized_src = PredictionRecord.from_record(
                    payload, seq=seq if preserve_seq else None
                ).to_dict()
                if pred_id in existing_by_id:
                    existing_dict = existing_by_id[pred_id].to_dict()
                    ok, diffs = _records_equal(normalized_src, existing_dict)
                    if not ok:
                        conflicts.append({"prediction_id": pred_id, "seq": seq, "diff_fields": diffs})
                    else:
                        skipped += 1
                else:
                    to_insert.append(
                        PredictionRecord.from_record(
                            payload, seq=seq if preserve_seq else None
                        )
                    )

            if conflicts:
                session.rollback()
                raise DatabaseMigrationError(
                    f"Migration aborted due to {len(conflicts)} conflicting record(s): "
                    + json.dumps(conflicts)
                )

            if dry_run:
                session.rollback()
                return {
                    "mode": "dry_run",
                    "status": "ok",
                    "source_sqlite": str(sqlite_path),
                    "backup_path": None,
                    "source_count": source_count,
                    "destination_count_before": dest_before,
                    "would_insert": len(to_insert),
                    "would_skip_existing": skipped,
                    "conflicts": 0,
                    "sequence_synced_to": None,
                    "integrity_verified": True,
                }

            if to_insert:
                session.add_all(to_insert)
                session.flush()
                inserted = len(to_insert)

            # Synchronize identity sequence to MAX(seq).
            seq_synced_to: int | None = None
            seq_name = session.execute(
                text("SELECT pg_get_serial_sequence(:tbl, 'seq')"),
                {"tbl": f"{schema}.predictions"},
            ).scalar_one_or_none()
            if seq_name:
                max_seq = session.execute(select(func.max(PredictionRecord.seq))).scalar_one_or_none()
                if max_seq is None:
                    session.execute(
                        text("SELECT setval(CAST(:seq_name AS regclass), 1, false)"),
                        {"seq_name": seq_name},
                    )
                    seq_synced_to = 0
                else:
                    session.execute(
                        text("SELECT setval(CAST(:seq_name AS regclass), :val, true)"),
                        {"seq_name": seq_name, "val": int(max_seq)},
                    )
                    seq_synced_to = int(max_seq)

            # Verify every source record in PostgreSQL inside the same transaction.
            dest_after = int(session.execute(select(func.count(PredictionRecord.seq))).scalar_one())
            if dest_after < source_count:
                raise DatabaseMigrationError(
                    f"Post-migration count mismatch: source={source_count}, destination={dest_after}"
                )
            for seq, payload in source_rows:
                pred_id = str(payload["prediction_id"])
                dest_row = session.execute(
                    select(PredictionRecord).where(PredictionRecord.prediction_id == pred_id)
                ).scalar_one_or_none()
                if dest_row is None:
                    raise DatabaseMigrationError(f"Record missing after insert: {pred_id}")
                expected = PredictionRecord.from_record(payload).to_dict()
                ok, diffs = _records_equal(expected, dest_row.to_dict())
                if not ok:
                    raise DatabaseMigrationError(
                        f"Integrity mismatch for {pred_id}: fields={diffs}"
                    )

            session.commit()
            return {
                "mode": "execute",
                "status": "ok",
                "source_sqlite": str(sqlite_path),
                "backup_path": str(backup_path) if backup_path else None,
                "source_count": source_count,
                "destination_count_before": dest_before,
                "destination_count_after": dest_after,
                "inserted": inserted,
                "skipped_existing": skipped,
                "conflicts": 0,
                "sequence_synced_to": seq_synced_to,
                "integrity_verified": True,
            }
        except DatabaseMigrationError:
            session.rollback()
            raise
        except Exception as exc:
            session.rollback()
            raise DatabaseMigrationError(f"Migration failed and rolled back: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safely migrate SQLite prediction history to PostgreSQL."
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=DEFAULT_SQLITE_PATH,
        help="Path to source SQLite predictions database.",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=DEFAULT_BACKUP_DIR,
        help="Directory for pre-migration SQLite backup.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and preview migration without writing to PostgreSQL.",
    )
    parser.add_argument(
        "--database",
        type=str,
        default=None,
        help="Optional target PostgreSQL database override.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to .env file (defaults to project root .env).",
    )
    args = parser.parse_args()

    engine = None
    try:
        config = load_database_config(env_path=args.env_file, role="admin")
        engine = create_db_engine(
            config,
            role="admin",
            database_override=args.database,
            pool_size=1,
            max_overflow=0,
        )
        summary = migrate_prediction_history(
            args.sqlite_path,
            engine,
            schema=config.schema,
            dry_run=args.dry_run,
            backup_dir=None if args.dry_run else args.backup_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1
    finally:
        if engine is not None:
            dispose_engine(engine)


if __name__ == "__main__":
    raise SystemExit(main())
