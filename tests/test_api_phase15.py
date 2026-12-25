"""Phase 15 FastAPI backend tests (auth, RBAC, security, artifacts, GPU coordinator, API contracts)."""
from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import jwt
from fastapi.testclient import TestClient
from PIL import Image

from configs.api_config import APIConfig, load_api_config
from src.api.exceptions import ForbiddenError, GPUBusyError, NotFoundError
from src.api.main import create_app
from src.api.security.passwords import hash_password, verify_password
from src.api.security.tokens import create_access_token, create_ws_ticket, decode_token
from src.api.services.artifact_service import ArtifactService
from src.api.services.gpu_coordinator import GPUCoordinator
from tests._pg_test_helper import IsolatedTestDatabase


def _test_config(secret: str = "T" * 48) -> APIConfig:
    return APIConfig(
        env="testing",
        jwt_secret=secret,
        login_rate_limit_attempts=5,
        login_rate_limit_window_seconds=60,
        max_upload_bytes=1024 * 1024,
        gpu_queue_size=1,
        gpu_acquire_timeout_seconds=0.3,
    )


def _png_bytes(size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 40, 200)).save(buf, format="PNG")
    return buf.getvalue()


class TestPhase15Unit(unittest.TestCase):
    def test_config_requires_jwt_secret(self) -> None:
        with self.assertRaises(ValueError):
            load_api_config(environ={})
        with self.assertRaises(ValueError):
            APIConfig(jwt_secret="too-short")

    def test_argon2_and_jwt_checks(self) -> None:
        cfg = _test_config()
        pw_hash = hash_password("StrongTestPass!123")
        self.assertTrue(verify_password(pw_hash, "StrongTestPass!123"))
        self.assertFalse(verify_password(pw_hash, "WrongPassword!"))

        access, _ = create_access_token(cfg, user_id="u1", username="alice", role="admin")
        claims = decode_token(cfg, access, expected_type="access")
        self.assertEqual(claims["sub"], "u1")
        with self.assertRaises(jwt.InvalidTokenError):
            decode_token(cfg, access, expected_type="ws_ticket")

        ticket, _ = create_ws_ticket(cfg, user_id="u1", username="alice", role="admin")
        self.assertEqual(decode_token(cfg, ticket, expected_type="ws_ticket")["role"], "admin")

    def test_artifact_security_blocks_traversal_and_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "outputs"
            root.mkdir()
            good = root / "heatmap.png"
            good.write_bytes(b"png")
            secret_file = Path(td) / ".env"
            secret_file.write_text("SECRET=nope", encoding="utf-8")

            svc = ArtifactService(allowed_roots=(root,), signing_secret="S" * 48)
            token = svc.register(good)
            resolved, media = svc.resolve(token)
            self.assertEqual(resolved, good.resolve())
            self.assertEqual(media, "image/png")

            with self.assertRaises(ForbiddenError):
                svc.register(secret_file)
            with self.assertRaises(ForbiddenError):
                svc.resolve(token[:-2] + "xx")
            with self.assertRaises(NotFoundError):
                svc.resolve("invalid-token")
            with self.assertRaises(ForbiddenError):
                svc.register(root / ".." / ".env")

    def test_gpu_coordinator_queue_and_exception_cleanup(self) -> None:
        coord = GPUCoordinator(max_queue_size=1, acquire_timeout_seconds=0.15)
        with coord.acquire(owner_kind="inference", owner_id="r1", check_safety=False):
            self.assertTrue(coord.status()["busy"])
            errors: list[str] = []

            def waiter() -> None:
                try:
                    with coord.acquire(owner_kind="inference", owner_id="r2", check_safety=False):
                        pass
                except GPUBusyError as exc:
                    errors.append(str(exc))

            t = threading.Thread(target=waiter)
            t.start()
            t.join()
            self.assertEqual(len(errors), 1)

        # Exception inside lease still releases GPU
        with self.assertRaises(RuntimeError):
            with coord.acquire(owner_kind="inference", owner_id="r3", check_safety=False):
                raise RuntimeError("boom")
        self.assertFalse(coord.status()["busy"])


class TestPhase15IntegrationPG(unittest.TestCase):
    def test_full_api_auth_rbac_history_and_uploads(self) -> None:
        pg = IsolatedTestDatabase("titan_api15").setup()
        try:
            cfg = _test_config()
            app = create_app(cfg, engine_override=pg.app_engine, verify_db_on_startup=True)
            with TestClient(app) as client:
                # OpenAPI & health
                openapi = client.get("/openapi.json")
                self.assertEqual(openapi.status_code, 200)
                self.assertIn("/api/v1/inference/predict", openapi.json()["paths"])
                health = client.get("/api/v1/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["status"], "ok")

                # Unauthenticated rejected
                self.assertEqual(client.get("/api/v1/models").status_code, 401)

                # Create admin & viewer users
                state = app.state.titan
                state.auth_repo.create_user(
                    username="admin_u",
                    role="admin",
                    password_hash=hash_password("AdminPass!123"),
                )
                state.auth_repo.create_user(
                    username="viewer_u",
                    role="viewer",
                    password_hash=hash_password("ViewerPass!123"),
                )

                # Login + refresh rotation + reuse detection
                login = client.post("/api/v1/auth/login", json={"username": "admin_u", "password": "AdminPass!123"})
                self.assertEqual(login.status_code, 200)
                toks = login.json()
                admin_hdr = {"Authorization": f"Bearer {toks['access_token']}"}
                old_refresh = toks["refresh_token"]

                me = client.get("/api/v1/auth/me", headers=admin_hdr)
                self.assertEqual(me.status_code, 200)
                self.assertEqual(me.json()["role"], "admin")

                # Rotate refresh token
                ref = client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
                self.assertEqual(ref.status_code, 200)
                new_refresh = ref.json()["refresh_token"]
                self.assertNotEqual(old_refresh, new_refresh)

                # Reusing old refresh triggers 401 and revokes family
                self.assertEqual(client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh}).status_code, 401)
                self.assertEqual(client.post("/api/v1/auth/refresh", json={"refresh_token": new_refresh}).status_code, 401)

                # Models & path traversal protection
                models = client.get("/api/v1/models", headers=admin_hdr)
                self.assertEqual(models.status_code, 200)
                self.assertEqual(client.get("/api/v1/models/unknown_arch", headers=admin_hdr).status_code, 404)
                self.assertIn(client.get("/api/v1/experiments/..%2Fsecret", headers=admin_hdr).status_code, (400, 404))
                self.assertEqual(client.get("/api/v1/experiments/..secret", headers=admin_hdr).status_code, 400)

                # Viewer login & RBAC
                v_login = client.post("/api/v1/auth/login", json={"username": "viewer_u", "password": "ViewerPass!123"})
                viewer_hdr = {"Authorization": f"Bearer {v_login.json()['access_token']}"}
                self.assertEqual(
                    client.post(
                        "/api/v1/inference/predict",
                        headers=viewer_hdr,
                        files={"image": ("a.png", _png_bytes(), "image/png")},
                        data={
                            "model_name": "convnext_tiny",
                            "experiment_id": "convnext_tiny_20261218T200724_6d91e57b",
                            "device": "cpu",
                            "persist": "true",
                        },
                    ).status_code,
                    400,
                )

                # Invalid image rejected
                bad_pred = client.post(
                    "/api/v1/inference/predict",
                    headers=admin_hdr,
                    files={"image": ("bad.png", b"not-an-image", "image/png")},
                    data={
                        "model_name": "convnext_tiny",
                        "experiment_id": "convnext_tiny_20261218T200724_6d91e57b",
                        "device": "cpu",
                    },
                )
                self.assertEqual(bad_pred.status_code, 400)

                # History pagination empty DB
                hist = client.get("/api/v1/predictions?limit=10&offset=0", headers=admin_hdr)
                self.assertEqual(hist.status_code, 200)
                self.assertEqual(hist.json()["total"], 0)
                expl = client.get("/api/v1/explanations?limit=10&offset=0", headers=admin_hdr)
                self.assertEqual(expl.status_code, 200)
                self.assertEqual(expl.json()["total"], 0)

                # WS ticket
                wt = client.post("/api/v1/auth/ws-ticket", headers=admin_hdr)
                self.assertEqual(wt.status_code, 200)
                self.assertIn("ticket", wt.json())

                # Login rate limiting
                for _ in range(5):
                    client.post("/api/v1/auth/login", json={"username": "admin_u", "password": "wrong"})
                rl = client.post("/api/v1/auth/login", json={"username": "admin_u", "password": "wrong"})
                self.assertEqual(rl.status_code, 429)
        finally:
            pg.teardown()


if __name__ == "__main__":
    unittest.main()
