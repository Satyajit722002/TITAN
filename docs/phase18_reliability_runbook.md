# TITAN — Phase 18 Reliability, Security & Recovery Runbook

## 1. Strict GPU Ownership Lock Ordering
All cooperating TITAN GPU paths acquire locks in one fixed order to prevent deadlocks and survive PostgreSQL outages:
1. **In-process slot:** `GPUCoordinator._cond` (bounded queue, fail-closed draining flag reflected in `status()["busy"]`).
2. **OS-kernel process-lifetime lock:** `OSGPULock` (`msvcrt.locking` on Windows / `fcntl.flock` on POSIX, `outputs/orchestration/gpu_0.lock`). Remains held if PostgreSQL disconnects mid-CUDA execution; automatically released by the OS kernel if the process crashes.
3. **PostgreSQL advisory lock:** `CrossProcessGPULock` (`pg_try_advisory_lock(7174001)` on a dedicated non-pooled connection) + `titan.gpu_resource_leases` metadata.

**Limitation:** External GPU applications outside TITAN are not coordinated by `OSGPULock`.

## 2. Recovery Procedures
- **Stale `STARTING`/`RUNNING`/`STOPPING` jobs after restart:** `TrainingSupervisor.recover_on_startup()` transitions them idempotently to `INTERRUPTED` (never `COMPLETED` and never auto-spawning duplicate workers).
- **Resuming interrupted/stopped smoke or full jobs:** Use `POST /api/v1/training/jobs/{job_id}/resume` (validates `experiment_id`, restores compatible checkpoint, creates a new attempt record).
- **Safe shutdown:** Run `stop_titan.bat` (stops only `TITAN-Backend*` and `TITAN-Frontend*` windows; leaves PostgreSQL containers, volumes, datasets, and checkpoints untouched).

## 3. Legacy Standalone Training Scripts (Documented Coverage Gap)
The following scripts use standalone `argparse` CLI entry points outside `unittest` discovery:
- `tests/test_training_engine.py`
- `tests/test_training_pipeline.py`
- `tests/test_training_setup.py`
- `tests/test_validation_engine.py`
They remain available for manual bounded execution and are intentionally excluded from automated discovery to avoid unintended GPU contention.

## 4. Security Architecture Summary
- **Single-worker FastAPI:** Recommended for the 4 GiB Quadro T1000. Multi-worker deployment requires moving consumed WebSocket ticket `jti` replay tracking from bounded in-memory storage to PostgreSQL and sizing DB pools so `workers × (pool_size + max_overflow) ≤ 10`.
- **Tokens:** Short-lived HS256 JWT access tokens kept strictly in memory on the frontend; SHA-256 hashed rotating `HttpOnly` refresh tokens with reuse-detection family revocation; single-use WS tickets with Origin validation.
