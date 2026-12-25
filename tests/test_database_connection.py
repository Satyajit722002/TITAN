"""Integration tests for PostgreSQL connectivity, pooling, health checks, and RBAC security."""
from __future__ import annotations

import unittest

from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from configs.database_config import load_database_config
from src.database.engine import create_db_engine, dispose_engine
from src.database.health import check_database_health


class DatabaseConnectionAndSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_cfg = load_database_config(role="app")
        cls.admin_cfg = load_database_config(role="admin")
        cls.app_engine = create_db_engine(cls.app_cfg, role="app")
        cls.admin_engine = create_db_engine(cls.admin_cfg, role="admin")

    @classmethod
    def tearDownClass(cls):
        dispose_engine(cls.app_engine)
        dispose_engine(cls.admin_engine)

    def test_app_health_check_and_role(self):
        health = check_database_health(engine=self.app_engine, config=self.app_cfg, role="app")
        self.assertTrue(health["healthy"], msg=health.get("error"))
        self.assertEqual(health["database"], "titan_db")
        self.assertEqual(health["user"], "titan_app")
        self.assertEqual(health["schema"], "titan")
        self.assertIsNotNone(health["latency_ms"])
        self.assertEqual(health["pool"]["checkedout"], 0)

    def test_admin_health_check(self):
        health = check_database_health(engine=self.admin_engine, config=self.admin_cfg, role="admin")
        self.assertTrue(health["healthy"], msg=health.get("error"))
        self.assertEqual(health["user"], "titan_admin")

    def test_pool_configuration_respects_role_limit(self):
        self.assertEqual(self.app_engine.pool.size(), 5)
        self.assertLessEqual(self.app_cfg.pool_size + self.app_cfg.max_overflow, 10)
        self.assertTrue(self.app_engine.hide_parameters)

    def test_unavailable_database_health_check_redacts_secrets(self):
        bad_cfg = load_database_config(role="app", pool_size=1, max_overflow=0)
        # Use unreachable closed local port
        from dataclasses import replace
        bad_cfg = replace(bad_cfg, port=5439)
        bad_engine = create_db_engine(bad_cfg, role="app", pool_size=1, max_overflow=0)
        try:
            health = check_database_health(engine=bad_engine, config=bad_cfg, role="app")
            self.assertFalse(health["healthy"])
            self.assertIsNotNone(health["error"])
            if bad_cfg.app_password:
                self.assertNotIn(bad_cfg.app_password, health["error"])
        finally:
            dispose_engine(bad_engine)

    def test_app_role_cannot_create_table_or_modify_schema(self):
        with self.app_engine.connect() as conn:
            with self.assertRaises(ProgrammingError):
                conn.execute(text("CREATE TABLE titan.unauthorized_probe (id int)"))
                conn.commit()
            conn.rollback()

            with self.assertRaises(ProgrammingError):
                conn.execute(text("CREATE SCHEMA unauthorized_schema"))
                conn.commit()
            conn.rollback()

            with self.assertRaises(ProgrammingError):
                conn.execute(text("ALTER TABLE titan.predictions ADD COLUMN bad_col int"))
                conn.commit()
            conn.rollback()

            with self.assertRaises(ProgrammingError):
                conn.execute(text("DROP TABLE titan.predictions"))
                conn.commit()
            conn.rollback()

            with self.assertRaises(ProgrammingError):
                conn.execute(text("DELETE FROM titan.predictions"))
                conn.commit()
            conn.rollback()

            with self.assertRaises(ProgrammingError):
                conn.execute(text("SELECT * FROM titan.alembic_version"))
                conn.commit()
            conn.rollback()

    def test_no_credentials_in_health_report(self):
        health = check_database_health(engine=self.app_engine, config=self.app_cfg, role="app")
        rendered = str(health)
        for secret in self.app_cfg.secrets():
            self.assertNotIn(secret, rendered)
        for secret in self.admin_cfg.secrets():
            self.assertNotIn(secret, rendered)


if __name__ == "__main__":
    unittest.main()
