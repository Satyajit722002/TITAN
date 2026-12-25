@echo off
title TITAN Launcher
setlocal

set "TITAN_ROOT=D:\TITAN"
set "PYTHON_EXE=%TITAN_ROOT%\.venv\Scripts\python.exe"
set "FRONTEND_DIR=%TITAN_ROOT%\frontend"

echo ==================================================
echo   TITAN ML Engineering Workstation - Launcher
echo ==================================================

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found: %PYTHON_EXE%
    pause
    exit /b 1
)

if not exist "%FRONTEND_DIR%\node_modules" (
    echo [ERROR] Frontend dependencies not found. Run "npm install" in %FRONTEND_DIR%.
    pause
    exit /b 1
)

echo [1/4] Ensuring PostgreSQL container is running (volumes preserved)...
where docker >nul 2>&1
if %errorlevel%==0 (
    docker compose -f "%TITAN_ROOT%\docker-compose.yml" up -d postgres >nul 2>&1
)

echo [2/4] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "TITAN-Backend" cmd /k "cd /d %TITAN_ROOT% && .\.venv\Scripts\python.exe -m uvicorn src.api.main:create_app --factory --host 127.0.0.1 --port 8000"

echo [3/4] Waiting for FastAPI /api/v1/health readiness (max 30s)...
set /a TRIES=0
:wait_api
set /a TRIES+=1
powershell -NoProfile -Command "try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/v1/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if %errorlevel%==0 goto api_ready
if %TRIES% GEQ 30 (
    echo [WARNING] Backend health check timed out after 30s. Check TITAN-Backend window.
    goto start_fe
)
timeout /t 1 /nobreak >nul
goto wait_api

:api_ready
echo     Backend is healthy.

:start_fe
echo [4/4] Starting React workstation on http://127.0.0.1:5173 ...
start "TITAN-Frontend" cmd /k "cd /d %FRONTEND_DIR% && npm run dev"

set /a FTRIES=0
:wait_fe
set /a FTRIES+=1
powershell -NoProfile -Command "try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:5173/' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if %errorlevel%==0 goto fe_ready
if %FTRIES% GEQ 20 (
    echo [WARNING] Frontend readiness timed out after 20s. Check TITAN-Frontend window.
    goto done
)
timeout /t 1 /nobreak >nul
goto wait_fe

:fe_ready
start "" "http://127.0.0.1:5173"

:done
echo.
echo Both services are active:
echo   Backend  : http://127.0.0.1:8000/docs
echo   Frontend : http://127.0.0.1:5173
echo To stop: run stop_titan.bat or press Ctrl+C in each window.
exit /b 0
