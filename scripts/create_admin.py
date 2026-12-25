"""Secure CLI bootstrap for creating TITAN application users (never prints passwords)."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.security.passwords import hash_password
from src.database.repositories.auth_repository import AuthRepository
from src.database.session import create_session_factory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a TITAN application user securely.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--email", default=None)
    parser.add_argument("--role", choices=("admin", "operator", "viewer"), default="admin")
    parser.add_argument(
        "--password-env",
        default=None,
        help="Optional env var name containing the password (avoids shell history).",
    )
    args = parser.parse_args(argv)

    if args.password_env:
        password = os.environ.get(args.password_env, "")
        if not password:
            print(f"Environment variable {args.password_env} is empty.", file=sys.stderr)
            return 2
    else:
        password = getpass.getpass("Password (min 8 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Passwords do not match.", file=sys.stderr)
            return 2

    repo = AuthRepository(create_session_factory(role="app"))
    existing = repo.get_user_by_username(args.username)
    if existing is not None:
        print(f"User '{args.username}' already exists.", file=sys.stderr)
        return 1

    created = repo.create_user(
        username=args.username,
        email=args.email,
        role=args.role,
        password_hash=hash_password(password),
    )
    print(json.dumps(created, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
