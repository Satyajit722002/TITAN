"""Unit tests for configs.database_config (no live PostgreSQL required)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from configs.database_config import (
    DEFAULT_ENV_PATH,
    DEFAULT_MAX_OVERFLOW,
    DEFAULT_POOL_RECYCLE,
    DEFAULT_POOL_SIZE,
    DEFAULT_POOL_TIMEOUT,
    DatabaseConfig,
    load_database_config,
    redact_secrets,
)


def _sample_env(**overrides: str) -> dict[str, str]:
    base = {
        "POSTGRES_DB": "titan_db",
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "5432",
        "POSTGRES_USER": "titan_admin",
        "POSTGRES_PASSWORD": "Admin#Secret!Value",
        "POSTGRES_APP_USER": "titan_app",
        "POSTGRES_APP_PASSWORD": "App@Secret%Value",
    }
    base.update(overrides)
    return base


class DatabaseConfigTests(unittest.TestCase):
    def test_valid_app_and_admin_config(self):
        cfg = load_database_config(environ=_sample_env(), role="app")
        self.assertEqual(cfg.database, "titan_db")
        self.assertEqual(cfg.port, 5432)
        self.assertEqual(cfg.pool_size, DEFAULT_POOL_SIZE)
        self.assertEqual(cfg.max_overflow, DEFAULT_MAX_OVERFLOW)
        self.assertEqual(cfg.pool_timeout, DEFAULT_POOL_TIMEOUT)
        self.assertEqual(cfg.pool_recycle, DEFAULT_POOL_RECYCLE)
        self.assertTrue(cfg.pool_pre_ping)
        self.assertFalse(cfg.echo)
        self.assertTrue(cfg.hide_parameters)

        app_url = cfg.build_url(role="app")
        admin_url = cfg.build_url(role="admin")
        self.assertEqual(app_url.drivername, "postgresql+psycopg")
        self.assertEqual(app_url.username, "titan_app")
        self.assertEqual(app_url.password, "App@Secret%Value")
        self.assertEqual(admin_url.username, "titan_admin")
        self.assertEqual(admin_url.password, "Admin#Secret!Value")
        # Rendered URL hides password by default
        self.assertNotIn("App@Secret%Value", str(app_url))
        self.assertNotIn("Admin#Secret!Value", str(admin_url))

    def test_missing_required_vars_rejected(self):
        for key in ("POSTGRES_DB", "POSTGRES_HOST", "POSTGRES_PORT"):
            env = _sample_env()
            del env[key]
            with self.assertRaises(ValueError):
                load_database_config(environ=env, role="app")

    def test_no_silent_fallback_from_app_to_admin(self):
        env = _sample_env()
        del env["POSTGRES_APP_USER"]
        del env["POSTGRES_APP_PASSWORD"]
        with self.assertRaises(ValueError):
            load_database_config(environ=env, role="app")

        # Admin role still loads explicitly when requested
        cfg = load_database_config(environ=env, role="admin")
        self.assertEqual(cfg.admin_user, "titan_admin")
        with self.assertRaises(ValueError):
            cfg.build_url(role="app")

    def test_invalid_port_values_rejected(self):
        for bad_port in ("0", "-1", "65536", "abc", "5432.5", ""):
            with self.assertRaises(ValueError):
                load_database_config(environ=_sample_env(POSTGRES_PORT=bad_port), role="app")

    def test_invalid_schema_rejected(self):
        with self.assertRaises(ValueError):
            DatabaseConfig(
                host="127.0.0.1",
                port=5432,
                database="titan_db",
                schema="titan; DROP TABLE x",
            )

    def test_passwords_not_in_repr_or_safe_summary(self):
        cfg = load_database_config(environ=_sample_env(), role="app")
        self.assertNotIn("App@Secret%Value", repr(cfg))
        self.assertNotIn("Admin#Secret!Value", repr(cfg))
        summary_str = repr(cfg.safe_summary("app"))
        self.assertNotIn("App@Secret%Value", summary_str)
        self.assertNotIn("Admin#Secret!Value", summary_str)

    def test_redact_secrets(self):
        text = "Failed connecting with App@Secret%Value to db"
        redacted = redact_secrets(text, ["App@Secret%Value", None, ""])
        self.assertNotIn("App@Secret%Value", redacted)
        self.assertIn("***REDACTED***", redacted)

    def test_env_loaded_independently_of_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                self.assertTrue(DEFAULT_ENV_PATH.is_file())
                cfg = load_database_config(role="app")
                self.assertEqual(cfg.database, "titan_db")
                self.assertEqual(cfg.app_user, "titan_app")
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
