"""CLI health check for TITAN PostgreSQL connectivity and schema readiness."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.database_config import load_database_config
from src.database.engine import create_db_engine, dispose_engine
from src.database.health import check_database_health


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check TITAN PostgreSQL connectivity and pool health."
    )
    parser.add_argument(
        "--role",
        choices=("app", "admin"),
        default="app",
        help="Credential role to verify (default: app).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to .env file (defaults to project root .env).",
    )
    parser.add_argument(
        "--database",
        type=str,
        default=None,
        help="Optional database name override.",
    )
    args = parser.parse_args()

    engine = None
    try:
        config = load_database_config(env_path=args.env_file, role=args.role)
        engine = create_db_engine(
            config,
            role=args.role,
            database_override=args.database,
            pool_size=1,
            max_overflow=0,
        )
        result = check_database_health(engine=engine, config=config, role=args.role)
        result["config"] = config.safe_summary(role=args.role)
        print(json.dumps(result, indent=2))
        return 0 if result["healthy"] else 1
    except Exception as exc:
        print(
            json.dumps(
                {
                    "healthy": False,
                    "role": args.role,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                indent=2,
            )
        )
        return 1
    finally:
        if engine is not None:
            dispose_engine(engine)


if __name__ == "__main__":
    raise SystemExit(main())
