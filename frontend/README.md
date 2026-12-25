# TITAN Frontend Workstation (Phase 17)

Dark-first React + TypeScript + Vite engineering workstation for the TITAN deep learning platform.

## Prerequisites
- Node.js 22+ / npm
- Running PostgreSQL 17 (`titan-postgres`, Alembic head `0004_training_orchestration`)
- Running FastAPI backend (`uvicorn src.api.main:create_app --factory --host 127.0.0.1 --port 8000`)

## Setup
```powershell
cd D:\TITAN\frontend
npm install
Copy-Item .env.example .env
```

Never place `TITAN_JWT_SECRET`, database passwords, or admin passwords in `frontend/.env` (`VITE_*` variables are public in browser bundles).

## Bootstrap Admin Account
```powershell
cd D:\TITAN
.\.venv\Scripts\python.exe .\scripts\create_admin.py --username admin --role admin
```

## Development
```powershell
cd D:\TITAN\frontend
npm run dev
```
The Vite dev server runs on `http://127.0.0.1:5173` and proxies `/api` and `/ws` to `http://127.0.0.1:8000`.

## Checks & Production Build
```powershell
npm run typecheck
npm run lint
npm test
npm run build
```

## Playwright E2E
```powershell
npx playwright install chromium
npm run test:e2e
```

## Security & Architecture Notes
- Access tokens are kept strictly **in memory** (never `localStorage`).
- Refresh sessions use backend `HttpOnly` cookies with rotation and reuse detection.
- WebSockets always mint a fresh single-use ticket via `POST /api/v1/auth/ws-ticket` on every connection/reconnect.
- Protected XAI image artifacts are fetched via `Authorization: Bearer ...` and converted to temporary object URLs that are revoked on unmount (never placing tokens in URLs).

## Documented Phase 18 Limitations
- PostgreSQL connection-loss fault injection during active GPU execution.
- Orphaned training subprocess recovery tests.
- Post-lock-change live GPU integration verification.
- Four standalone legacy CLI training scripts (`test_training_engine.py`, `test_training_pipeline.py`, `test_training_setup.py`, `test_validation_engine.py`).
- Multi-worker WebSocket ticket replay protection (currently bounded in-memory for single-worker FastAPI).
