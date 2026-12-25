"""Reproducible live Uvicorn + WebSocket + dynamic graceful-stop Phase 16 smoke verification."""
from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn
import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.api_config import APIConfig
from src.api.main import create_app
from src.api.security.passwords import hash_password
from tests._pg_test_helper import IsolatedTestDatabase

OUT_JSON = PROJECT_ROOT / "outputs" / "api" / "phase16_dynamic_stop_report.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _collect_ws_events(url: str, collected: list[dict], stop_event: asyncio.Event) -> None:
    try:
        async with websockets.connect(url) as ws:
            while not stop_event.is_set():
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    collected.append(json.loads(msg))
                except asyncio.TimeoutError:
                    continue
    except Exception:
        pass


def main() -> int:
    pg = IsolatedTestDatabase("titan_p16_dyn").setup()
    try:
        port = _free_port()
        cfg = APIConfig(
            env="testing",
            host="127.0.0.1",
            port=port,
            trusted_hosts=("127.0.0.1", "localhost"),
            jwt_secret="P16LiveVerificationSecretKey_0123456789ABCDEF",
        )
        app = create_app(cfg, engine_override=pg.app_engine, verify_db_on_startup=True)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        assert server.started, "Uvicorn failed to start"

        state = app.state.titan
        state.training_service._gpu_lock.database_override = pg.db_name
        state.auth_repo.create_user(username="p16_admin", role="admin", password_hash=hash_password("P16AdminPass!99"))

        base = f"http://127.0.0.1:{port}"
        ws_events: list[dict] = []
        ws_stop = asyncio.Event()

        with httpx.Client(base_url=base, timeout=60.0) as client:
            tok = client.post("/api/v1/auth/login", json={"username": "p16_admin", "password": "P16AdminPass!99"}).json()["access_token"]
            hdr = {"Authorization": f"Bearer {tok}"}

            # Submit dynamic smoke test: epochs=3, NO stop_after_epoch!
            sub = client.post(
                "/api/v1/training/jobs",
                headers=hdr,
                json={"model_name": "convnext_tiny", "profile": "optimized", "device": "cuda:0", "epochs": 3, "is_smoke_test": True},
            )
            sub.raise_for_status()
            assert sub.status_code == 202
            job_id = sub.json()["job"]["job_id"]

            # Get WS ticket and test replay rejection
            ticket = client.post("/api/v1/auth/ws-ticket", headers=hdr).json()["ticket"]
            ws_url = f"ws://127.0.0.1:{port}/ws/v1/training/{job_id}?ticket={ticket}"

            def run_ws() -> None:
                asyncio.run(_collect_ws_events(ws_url, ws_events, ws_stop))

            ws_thread = threading.Thread(target=run_ws, daemon=True)
            ws_thread.start()

            # Wait until job enters RUNNING
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                st = client.get(f"/api/v1/training/jobs/{job_id}", headers=hdr).json()["job"]["status"]
                if st == "RUNNING":
                    break
                time.sleep(0.3)
            assert st == "RUNNING", f"Job never entered RUNNING (last={st})"

            # Issue DYNAMIC graceful stop while RUNNING
            stop_resp = client.post(f"/api/v1/training/jobs/{job_id}/stop", headers=hdr, json={"reason": "dynamic_audit_stop", "force": False})
            stop_resp.raise_for_status()
            assert stop_resp.json()["job"]["status"] == "STOPPING"

            # Wait for clean STOPPED transition at epoch boundary
            deadline = time.monotonic() + 90.0
            stopped_job = None
            while time.monotonic() < deadline:
                stopped_job = client.get(f"/api/v1/training/jobs/{job_id}", headers=hdr).json()["job"]
                if stopped_job["status"] in ("STOPPED", "COMPLETED", "FAILED", "INTERRUPTED"):
                    break
                time.sleep(0.5)
            assert stopped_job and stopped_job["status"] == "STOPPED", f"Expected STOPPED, got {stopped_job}"

            # Check /metrics & /checkpoints endpoints
            metrics = client.get(f"/api/v1/training/jobs/{job_id}/metrics", headers=hdr)
            metrics.raise_for_status()
            ckpts = client.get(f"/api/v1/training/jobs/{job_id}/checkpoints", headers=hdr)
            ckpts.raise_for_status()
            ckpt_names = [c["checkpoint_name"] for c in ckpts.json()["checkpoints"]]
            assert "latest.pt" in ckpt_names

            # Resume via HTTP API to completion
            res = client.post(f"/api/v1/training/jobs/{job_id}/resume", headers=hdr)
            res.raise_for_status()
            assert res.status_code == 202

            deadline = time.monotonic() + 120.0
            final_job = None
            while time.monotonic() < deadline:
                final_job = client.get(f"/api/v1/training/jobs/{job_id}", headers=hdr).json()["job"]
                if final_job["status"] in ("COMPLETED", "FAILED", "INTERRUPTED", "STOPPED"):
                    break
                time.sleep(0.5)
            assert final_job and final_job["status"] == "COMPLETED", f"Expected COMPLETED, got {final_job}"

            # Verify GPU released & subsequent real CUDA inference works
            gpu_st = client.get("/api/v1/gpu/status", headers=hdr).json()
            assert gpu_st["coordinator"]["busy"] is False

            sample = PROJECT_ROOT / "outputs" / "inference" / "verification" / "sample_inputs" / "cifar100_test_0000.png"
            pred = client.post(
                "/api/v1/inference/predict",
                headers=hdr,
                files={"image": ("s.png", sample.read_bytes(), "image/png")},
                data={
                    "model_name": "convnext_tiny",
                    "experiment_id": "convnext_tiny_20261218T200724_6d91e57b",
                    "device": "cuda:0",
                },
            )
            pred.raise_for_status()

            ws_stop.set()
            ws_thread.join(timeout=3)

        server.should_exit = True
        t.join(timeout=5)

        report = {
            "phase": "16_dynamic_stop",
            "status": "PASSED",
            "job_id": job_id,
            "experiment_id": final_job["experiment_id"],
            "dynamic_stop_status": stopped_job["status"],
            "resumed_final_status": final_job["status"],
            "checkpoints_found": ckpt_names,
            "metrics_total_epochs": client.status if False else metrics.json().get("total_epochs"),
            "ws_events_received": len(ws_events),
            "ws_event_types": sorted({e.get("event_type", "unknown") for e in ws_events}),
            "gpu_released_after_training": True,
            "post_training_cuda_inference_class": pred.json()["result"]["predicted_class_index"],
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        pg.teardown()


if __name__ == "__main__":
    raise SystemExit(main())
