"""Targeted corrective audit tests for Phase 15 & Phase 16."""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from configs.api_config import APIConfig
from src.api.main import create_app
from src.api.security.passwords import hash_password
from src.orchestration.gpu_lease import CrossProcessGPULock
from tests._pg_test_helper import IsolatedTestDatabase


def _cfg() -> APIConfig:
    return APIConfig(
        env="testing",
        jwt_secret="CorrectiveAuditSecret_0123456789ABCDEF012345",
        cors_origins=("http://localhost:5173",),
    )


class TestCorrectiveAudit15And16(unittest.TestCase):
    def test_object_auth_metrics_checkpoints_ws_replay_and_origin(self) -> None:
        pg = IsolatedTestDatabase("titan_audit_1516").setup()
        try:
            app = create_app(_cfg(), engine_override=pg.app_engine, verify_db_on_startup=True)
            with TestClient(app) as client:
                state = app.state.titan
                state.training_service._gpu_lock.database_override = pg.db_name
                state.auth_repo.create_user(username="op_a", role="operator", password_hash=hash_password("OpAPass!123"))
                state.auth_repo.create_user(username="op_b", role="operator", password_hash=hash_password("OpBPass!123"))
                state.auth_repo.create_user(username="adm_x", role="admin", password_hash=hash_password("AdmPass!123"))

                tok_a = client.post("/api/v1/auth/login", json={"username": "op_a", "password": "OpAPass!123"}).json()["access_token"]
                tok_b = client.post("/api/v1/auth/login", json={"username": "op_b", "password": "OpBPass!123"}).json()["access_token"]
                tok_adm = client.post("/api/v1/auth/login", json={"username": "adm_x", "password": "AdmPass!123"}).json()["access_token"]
                hdr_a = {"Authorization": f"Bearer {tok_a}"}
                hdr_b = {"Authorization": f"Bearer {tok_b}"}
                hdr_adm = {"Authorization": f"Bearer {tok_adm}"}

                # Operator A submits job
                sub = client.post(
                    "/api/v1/training/jobs",
                    headers=hdr_a,
                    json={"model_name": "convnext_tiny", "device": "cpu", "epochs": 1, "is_smoke_test": True, "auto_start": False},
                )
                self.assertEqual(sub.status_code, 202)
                jid = sub.json()["job"]["job_id"]

                # Operator B cannot cancel/stop/resume A's job (403 object-level auth)
                self.assertEqual(client.post(f"/api/v1/training/jobs/{jid}/cancel", headers=hdr_b).status_code, 403)
                self.assertEqual(client.post(f"/api/v1/training/jobs/{jid}/stop", headers=hdr_b, json={}).status_code, 403)

                # Metrics & checkpoints endpoints work even before experiment dir exists
                m = client.get(f"/api/v1/training/jobs/{jid}/metrics", headers=hdr_a)
                self.assertEqual(m.status_code, 200)
                self.assertEqual(m.json()["total_epochs"], 0)
                c = client.get(f"/api/v1/training/jobs/{jid}/checkpoints", headers=hdr_a)
                self.assertEqual(c.status_code, 200)
                self.assertEqual(c.json()["checkpoints"], [])

                # Admin can cancel A's job
                self.assertEqual(client.post(f"/api/v1/training/jobs/{jid}/cancel", headers=hdr_adm).status_code, 200)

                # WebSocket ticket: valid works once, replay rejected, bad origin rejected
                ticket = client.post("/api/v1/auth/ws-ticket", headers=hdr_a).json()["ticket"]
                with client.websocket_connect(f"/ws/v1/training/{jid}?ticket={ticket}") as ws:
                    self.assertEqual(ws.receive_json()["event_type"], "snapshot")

                # Replay of same ticket must close with 4401
                with self.assertRaises(Exception):
                    with client.websocket_connect(f"/ws/v1/training/{jid}?ticket={ticket}") as ws:
                        ws.receive_json()

                # Bad Origin rejected
                ticket2 = client.post("/api/v1/auth/ws-ticket", headers=hdr_a).json()["ticket"]
                with self.assertRaises(Exception):
                    with client.websocket_connect(
                        f"/ws/v1/gpu?ticket={ticket2}",
                        headers={"origin": "https://evil.example"},
                    ) as ws:
                        ws.receive_json()

                # Fail-closed GPU blocker when external advisory lock is held
                ext_lock = CrossProcessGPULock(config=pg.app_cfg, database_override=pg.db_name)
                self.assertTrue(ext_lock.try_acquire(owner_kind="training", owner_id="ext", worker_id="ext-w"))
                try:
                    self.assertIsNotNone(state.training_service._external_gpu_blocker())
                finally:
                    ext_lock.release()
                self.assertIsNone(state.training_service._external_gpu_blocker())
        finally:
            pg.teardown()


if __name__ == "__main__":
    unittest.main()
