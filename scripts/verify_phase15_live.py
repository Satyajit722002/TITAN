"""Reproducible live Uvicorn + real-GPU Phase 15 API verification (all 5 XAI methods + batch)."""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.api_config import APIConfig
from src.api.main import create_app
from src.api.security.passwords import hash_password
from tests._pg_test_helper import IsolatedTestDatabase

OUT_DIR = PROJECT_ROOT / "outputs" / "api"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    pg = IsolatedTestDatabase("titan_p15_live").setup()
    try:
        port = _free_port()
        cfg = APIConfig(
            env="testing",
            host="127.0.0.1",
            port=port,
            trusted_hosts=("127.0.0.1", "localhost"),
            jwt_secret="P15LiveVerificationSecretKey_0123456789ABCDEF",
        )
        app = create_app(cfg, engine_override=pg.app_engine, verify_db_on_startup=True)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        assert server.started, "Uvicorn failed to start"

        state = app.state.titan
        state.auth_repo.create_user(username="p15_admin", role="admin", password_hash=hash_password("P15AdminPass!99"))
        sample = PROJECT_ROOT / "outputs" / "inference" / "verification" / "sample_inputs" / "cifar100_test_0000.png"
        sample_bytes = sample.read_bytes()

        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=90.0) as client:
            openapi = client.get("/openapi.json")
            openapi.raise_for_status()
            (OUT_DIR / "openapi.json").write_text(json.dumps(openapi.json(), indent=2), encoding="utf-8")

            h = client.get("/api/v1/health")
            h.raise_for_status()
            assert h.json()["status"] == "ok"

            login = client.post("/api/v1/auth/login", json={"username": "p15_admin", "password": "P15AdminPass!99"})
            login.raise_for_status()
            hdr = {"Authorization": f"Bearer {login.json()['access_token']}"}

            # Single inference
            pred = client.post(
                "/api/v1/inference/predict",
                headers=hdr,
                files={"image": ("sample.png", sample_bytes, "image/png")},
                data={
                    "model_name": "convnext_tiny",
                    "experiment_id": "convnext_tiny_20261218T200724_6d91e57b",
                    "device": "cuda:0",
                    "persist": "true",
                },
            )
            pred.raise_for_status()
            pred_json = pred.json()
            assert pred_json["persisted"] is True
            pred_id = pred_json["result"]["prediction_id"]

            # Batch inference (2 images)
            batch = client.post(
                "/api/v1/inference/batch",
                headers=hdr,
                files=[
                    ("images", ("s1.png", sample_bytes, "image/png")),
                    ("images", ("s2.png", sample_bytes, "image/png")),
                ],
                data={
                    "model_name": "convnext_tiny",
                    "experiment_id": "convnext_tiny_20261218T200724_6d91e57b",
                    "device": "cuda:0",
                    "batch_size": "2",
                    "persist": "true",
                },
            )
            batch.raise_for_status()
            assert batch.json()["persisted"] is True

            # All 5 XAI methods via HTTP API
            xai_results = {}
            overlay_tok = None
            for method in ("gradcam", "gradcam_plus_plus", "saliency", "integrated_gradients", "occlusion"):
                resp = client.post(
                    "/api/v1/explainability/explain",
                    headers=hdr,
                    files={"image": ("sample.png", sample_bytes, "image/png")},
                    data={
                        "model_name": "convnext_tiny",
                        "experiment_id": "convnext_tiny_20261218T200724_6d91e57b",
                        "method": method,
                        "device": "cuda:0",
                        "ig_steps": "16",
                        "compute_quality": "false" if method in ("saliency", "occlusion") else "true",
                        "export_artifacts": "true" if method == "gradcam" else "false",
                        "persist_to_db": "true",
                        "prediction_id": pred_id,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                assert data["persisted"] is True
                xai_results[method] = {"latency_ms": data["latency_ms"], "target_layer": data["target_layer"], "persisted": True}
                if method == "gradcam":
                    overlay_tok = data["artifacts"]["overlay_png"]

            # Cross-model comparison
            cmp_r = client.post(
                "/api/v1/explainability/compare",
                headers=hdr,
                files={"image": ("sample.png", sample_bytes, "image/png")},
                data={"method": "gradcam", "device": "cuda:0"},
            )
            cmp_r.raise_for_status()

            # Artifact auth check
            assert client.get(f"/api/v1/artifacts/{overlay_tok}").status_code == 401
            art = client.get(f"/api/v1/artifacts/{overlay_tok}", headers=hdr)
            art.raise_for_status()
            assert art.headers["content-type"].startswith("image/png")

            # History & evaluation checks
            p_hist = client.get("/api/v1/predictions?limit=10", headers=hdr)
            p_hist.raise_for_status()
            assert p_hist.json()["total"] == 3  # 1 single + 2 batch
            e_hist = client.get("/api/v1/explanations?limit=10", headers=hdr)
            e_hist.raise_for_status()
            assert e_hist.json()["total"] == 5
            ev = client.get("/api/v1/benchmarks", headers=hdr)
            ev.raise_for_status()

        server.should_exit = True
        thread.join(timeout=5)

        report = {
            "phase": "15_corrective",
            "status": "PASSED",
            "openapi_route_count": len(openapi.json()["paths"]),
            "single_inference_persisted": True,
            "batch_inference_persisted": True,
            "xai_methods": xai_results,
            "cross_model_compare_ok": True,
            "artifact_auth_enforced": True,
            "artifact_bytes": len(art.content),
            "predictions_total": 3,
            "explanations_total": 5,
        }
        (OUT_DIR / "phase15_corrective_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        pg.teardown()


if __name__ == "__main__":
    raise SystemExit(main())
