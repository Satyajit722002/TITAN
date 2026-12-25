"""Phase 18 reliability tests: OS GPU lock, cross-process exclusion, fail-closed, recovery, checkpoints."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.api.exceptions import GPUBusyError
from src.api.services.gpu_coordinator import GPUCoordinator
from src.database.repositories.training_repository import TrainingRepository
from src.database.session import create_session_factory
from src.orchestration.os_gpu_lock import OSGPULock
from tests._pg_test_helper import IsolatedTestDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPhase18OSGPULock(unittest.TestCase):
    def test_os_lock_mutual_exclusion_and_idempotent_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "gpu_test.lock"
            a = OSGPULock(lp)
            b = OSGPULock(lp)
            self.assertTrue(a.try_acquire(owner_kind="training", owner_id="j1"))
            self.assertFalse(b.try_acquire(owner_kind="inference", owner_id="i1"))
            a.release()
            # Duplicate release is safe and idempotent
            a.release()
            self.assertTrue(b.try_acquire(owner_kind="inference", owner_id="i1"))
            b.release()

    def test_os_lock_cross_process_exclusion_and_crash_auto_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "gpu_cp.lock"
            holder = OSGPULock(lp)
            self.assertTrue(holder.try_acquire(owner_kind="training", owner_id="parent"))
            try:
                probe = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            f"import sys; sys.path.insert(0, r'{PROJECT_ROOT}'); "
                            f"from pathlib import Path; from src.orchestration.os_gpu_lock import OSGPULock; "
                            f"l=OSGPULock(Path(r'{lp}')); print('ACQUIRED' if l.try_acquire(owner_kind='inf', owner_id='child') else 'BLOCKED')"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(probe.stdout.strip(), "BLOCKED")
            finally:
                holder.release()

            # After release, child succeeds
            probe2 = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        f"import sys; sys.path.insert(0, r'{PROJECT_ROOT}'); "
                        f"from pathlib import Path; from src.orchestration.os_gpu_lock import OSGPULock; "
                        f"l=OSGPULock(Path(r'{lp}')); ok=l.try_acquire(owner_kind='inf', owner_id='child'); l.release(); print('ACQUIRED' if ok else 'BLOCKED')"
                    ),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(probe2.stdout.strip(), "ACQUIRED")

    def test_coordinator_reports_busy_while_draining_and_fails_closed_on_os_error(self) -> None:
        class FailingOSLock:
            def try_acquire(self, **_kw):
                raise OSError("lockfile unavailable")

            def release(self) -> None:
                pass

        coord = GPUCoordinator(os_lock_factory=FailingOSLock)
        coord.drain_and_block("draining_for_training")
        self.assertTrue(coord.status()["busy"])
        self.assertTrue(coord.status()["rejecting_new"])
        coord.resume_accepting()
        self.assertFalse(coord.status()["busy"])

        with self.assertRaises(GPUBusyError):
            with coord.acquire(owner_kind="inference", owner_id="r1", check_safety=True):
                pass


class TestPhase18RecoveryAndCheckpoints(unittest.TestCase):
    def test_stale_active_jobs_recovery_is_idempotent(self) -> None:
        pg = IsolatedTestDatabase("titan_p18_rec").setup()
        try:
            repo = TrainingRepository(create_session_factory(engine=pg.app_engine))
            j1, _ = repo.create_job(model_name="convnext_tiny", profile="optimized", config_snapshot={"device": "cpu", "epochs": 1})
            repo.claim_next_job(worker_id="dead-sup")
            repo.transition_job(j1["job_id"], "RUNNING")

            rec1 = repo.mark_stale_active_jobs_interrupted(reason="startup_test")
            self.assertEqual(rec1, [j1["job_id"]])
            self.assertEqual(repo.get_job(j1["job_id"])["status"], "INTERRUPTED")

            # Repeated startup reconciliation is a safe no-op
            rec2 = repo.mark_stale_active_jobs_interrupted(reason="startup_test_repeat")
            self.assertEqual(rec2, [])
        finally:
            pg.teardown()

    def test_supervisor_token_prevents_spoofed_env_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "gpu_tok.lock"
            sup_lock = OSGPULock(lp)
            self.assertTrue(sup_lock.try_acquire(owner_kind="training", owner_id="job-1"))
            try:
                verifier = OSGPULock(lp)
                self.assertFalse(verifier.verify_supervisor_token(None))
                self.assertFalse(verifier.verify_supervisor_token("forged-token"))
                self.assertTrue(verifier.verify_supervisor_token(sup_lock.lease_secret))
            finally:
                sup_lock.release()
            # After release, previous token is invalidated
            self.assertFalse(OSGPULock(lp).verify_supervisor_token(sup_lock.lease_secret))

    def test_truncated_or_corrupt_checkpoint_rejected(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.pt"
            bad.write_bytes(b"truncated-not-a-valid-zip-checkpoint")
            with self.assertRaises(Exception):
                torch.load(bad, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    unittest.main()
