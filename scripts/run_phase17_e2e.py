"""Reusable Playwright E2E runner with ephemeral QA accounts and guaranteed cleanup.

Usage:
    .\.venv\Scripts\python.exe .\scripts\run_phase17_e2e.py --headed
    .\.venv\Scripts\python.exe .\scripts\run_phase17_e2e.py --ui
    .\.venv\Scripts\python.exe .\scripts\run_phase17_e2e.py --list
"""
from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import update

from src.api.security.passwords import hash_password
from src.database.models.auth import RefreshSessionRecord, UserRecord
from src.database.repositories.auth_repository import AuthRepository
from src.database.session import create_session_factory, transaction_scope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run TITAN Phase 17 Playwright E2E tests securely.")
    parser.add_argument("--headed", action="store_true", help="Run Chromium in headed mode.")
    parser.add_argument("--ui", action="store_true", help="Open interactive Playwright UI mode.")
    parser.add_argument("--list", action="store_true", help="List discovered tests without executing.")
    args = parser.parse_args(argv)

    frontend_dir = PROJECT_ROOT / "frontend"
    cmd = ["npx", "playwright", "test"]
    if args.list:
        cmd.append("--list")
        return subprocess.run(cmd, cwd=str(frontend_dir), shell=(os.name == "nt")).returncode
    if args.ui:
        cmd.append("--ui")
    elif args.headed:
        cmd.append("--headed")

    sf = create_session_factory(role="app")
    repo = AuthRepository(sf)
    adm_user = f"e2e_adm_{secrets.token_hex(4)}"
    adm_pass = f"E2E!{secrets.token_urlsafe(12)}"
    vw_user = f"e2e_vw_{secrets.token_hex(4)}"
    vw_pass = f"E2E!{secrets.token_urlsafe(12)}"

    repo.create_user(username=adm_user, role="admin", password_hash=hash_password(adm_pass))
    repo.create_user(username=vw_user, role="viewer", password_hash=hash_password(vw_pass))

    env = dict(os.environ)
    env["TITAN_E2E_USER"] = adm_user
    env["TITAN_E2E_PASS"] = adm_pass
    env["TITAN_E2E_VIEWER_USER"] = vw_user
    env["TITAN_E2E_VIEWER_PASS"] = vw_pass

    try:
        res = subprocess.run(cmd, cwd=str(frontend_dir), env=env, shell=(os.name == "nt"))
        return int(res.returncode)
    finally:
        now = datetime.now(timezone.utc)
        with transaction_scope(sf) as session:
            rows = session.execute(
                update(UserRecord)
                .where(UserRecord.username.in_([adm_user, vw_user]))
                .values(is_active=False)
                .returning(UserRecord.user_id)
            ).fetchall()
            uids = [r[0] for r in rows]
            if uids:
                session.execute(
                    update(RefreshSessionRecord)
                    .where(
                        RefreshSessionRecord.user_id.in_(uids),
                        RefreshSessionRecord.revoked_at.is_(None),
                    )
                    .values(revoked_at=now)
                )
        print(f"[CLEANUP] Deactivated {len(uids)} temporary QA account(s) and revoked active sessions.")


if __name__ == "__main__":
    raise SystemExit(main())
