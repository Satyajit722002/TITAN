"""Phase 16 training orchestration, queue, advisory lock, RBAC, recovery, and WS tests."""
from __future__ import annotations

import threading
import unittest

from fastapi.testclient import TestClient

from configs.api_config import APIConfig
from src.api.main import create_app
from src.api.security.passwords import hash_password
from src.database.repositories.training_repository import TrainingRepository
from src.database.session import create_session_factory
from src.orchestration.gpu_lease import CrossProcessGPULock
from src.orchestration.state_machine import can_transition, validate_transition
from src.orchestration.ws_manager import WebSocketManager
from tests._pg_test_helper import IsolatedTestDatabase


def _cfg() -> APIConfig:
    return APIConfig(env="testing", jwt_secret="P16TestSecretKey_0123456789ABCDEF012345")


class TestPhase16StateMachineAndWS(unittest.TestCase):
    def test_state_transitions(self) -> None:
        self.assertTrue(can_transition("QUEUED", "STARTING"))
        self.assertTrue(can_transition("RUNNING", "STOPPING"))
        self.assertTrue(can_transition("STOPPING", "STOPPED"))
        self.assertTrue(can_transition("STOPPED", "QUEUED"))
        self.assertFalse(can_transition("COMPLETED", "RUNNING"))
        self.assertFalse(can_transition("CANCELLED", "QUEUED"))
        with self.assertRaises(ValueError):
            validate_transition("COMPLETED", "STARTING")

    def test_ws_manager_bounded_queue_drops_oldest(self) -> None:
        mgr = WebSocketManager(max_queue_size=2)
        q = mgr.subscribe("training:j1")
        mgr.publish("training:j1", "e1", {"i": 1})
        mgr.publish("training:j1", "e2", {"i": 2})
        mgr.publish("training:j1", "e3", {"i": 3})
        items = [q.get_nowait()["event_type"], q.get_nowait()["event_type"]]
        self.assertEqual(items, ["e2", "e3"])
        mgr.unsubscribe("training:j1", q)


class TestPhase16IntegrationPG(unittest.TestCase):
    def test_queue_claims_recovery_advisory_lock_rbac_and_ws(self) -> None:
        pg = IsolatedTestDatabase("titan_p16").setup()
        try:
            # 1. Cross-process advisory lock mutual exclusion
            lock_a = CrossProcessGPULock(config=pg.app_cfg, database_override=pg.db_name)
            lock_b = CrossProcessGPULock(config=pg.app_cfg, database_override=pg.db_name)
            self.assertTrue(lock_a.try_acquire(owner_kind="training", owner_id="j1", worker_id="w1"))
            self.assertFalse(lock_b.try_acquire(owner_kind="training", owner_id="j2", worker_id="w2"))
            lock_a.release()
            self.assertTrue(lock_b.try_acquire(owner_kind="training", owner_id="j2", worker_id="w2"))
            lock_b.release()

            # 2. Persistent queue, idempotency, concurrent claims & startup recovery
            sf = create_session_factory(engine=pg.app_engine)
            repo = TrainingRepository(sf)
            job1, created1 = repo.create_job(
                model_name="convnext_tiny",
                profile="optimized",
                config_snapshot={"device": "cpu", "epochs": 1},
                idempotency_key="idem-1",
                is_smoke_test=True,
            )
            job1_dup, created_dup = repo.create_job(
                model_name="convnext_tiny",
                profile="optimized",
                config_snapshot={"device": "cpu", "epochs": 1},
                idempotency_key="idem-1",
                is_smoke_test=True,
            )
            self.assertTrue(created1)
            self.assertFalse(created_dup)
            self.assertEqual(job1["job_id"], job1_dup["job_id"])

            claimed_ids: list[str] = []
            c_lock = threading.Lock()

            def claimer(wid: str) -> None:
                res = repo.claim_next_job(worker_id=wid)
                if res is not None:
                    with c_lock:
                        claimed_ids.append(res[0]["job_id"])

            t1 = threading.Thread(target=claimer, args=("w1",))
            t2 = threading.Thread(target=claimer, args=("w2",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(claimed_ids, [job1["job_id"]])

            # Recovery marks stale STARTING job as INTERRUPTED
            recovered = repo.mark_stale_active_jobs_interrupted(reason="test_restart")
            self.assertEqual(recovered, [job1["job_id"]])
            self.assertEqual(repo.get_job(job1["job_id"])["status"], "INTERRUPTED")

            # 3. API RBAC & WebSocket ticket authentication
            app = create_app(_cfg(), engine_override=pg.app_engine, verify_db_on_startup=True)
            with TestClient(app) as client:
                state = app.state.titan
                state.auth_repo.create_user(username="adm", role="admin", password_hash=hash_password("AdmPass!123"))
                state.auth_repo.create_user(username="vw", role="viewer", password_hash=hash_password("VwPass!123"))

                adm_tok = client.post("/api/v1/auth/login", json={"username": "adm", "password": "AdmPass!123"}).json()["access_token"]
                vw_tok = client.post("/api/v1/auth/login", json={"username": "vw", "password": "VwPass!123"}).json()["access_token"]
                adm_hdr = {"Authorization": f"Bearer {adm_tok}"}
                vw_hdr = {"Authorization": f"Bearer {vw_tok}"}

                # Viewer cannot submit or cancel training jobs
                self.assertEqual(
                    client.post(
                        "/api/v1/training/jobs",
                        headers=vw_hdr,
                        json={"model_name": "convnext_tiny", "device": "cpu", "epochs": 1, "auto_start": False},
                    ).status_code,
                    403,
                )

                # Admin can submit queued job (auto_start=False) and cancel it
                sub = client.post(
                    "/api/v1/training/jobs",
                    headers=adm_hdr,
                    json={"model_name": "convnext_tiny", "device": "cpu", "epochs": 1, "is_smoke_test": True, "auto_start": False},
                )
                self.assertEqual(sub.status_code, 202)
                jid = sub.json()["job"]["job_id"]
                self.assertEqual(client.get("/api/v1/training/queue", headers=adm_hdr).json()["total"], 1)
                self.assertEqual(client.post(f"/api/v1/training/jobs/{jid}/cancel", headers=adm_hdr).status_code, 200)
                self.assertEqual(client.get(f"/api/v1/training/jobs/{jid}", headers=adm_hdr).json()["job"]["status"], "CANCELLED")

                # WebSocket ticket auth
                ticket = client.post("/api/v1/auth/ws-ticket", headers=adm_hdr).json()["ticket"]
                with client.websocket_connect(f"/ws/v1/training/{jid}?ticket={ticket}") as ws:
                    snap = ws.receive_json()
                    self.assertEqual(snap["event_type"], "snapshot")
                    self.assertEqual(snap["job"]["job_id"], jid)

                ticket_gpu = client.post("/api/v1/auth/ws-ticket", headers=adm_hdr).json()["ticket"]
                with client.websocket_connect("/ws/v1/gpu?ticket=" + ticket_gpu) as ws:
                    snap = ws.receive_json()
                    self.assertEqual(snap["event_type"], "snapshot")
        finally:
            pg.teardown()


if __name__ == "__main__":
    unittest.main()
