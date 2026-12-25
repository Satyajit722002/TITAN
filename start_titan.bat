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

REM Ensure PostgreSQL container is running (safe: never deletes volumes)
where docker >nul 2>&1
if %errorlevel%==0 (
    docker compose -f "%TITAN_ROOT%\docker-compose.yml" up -d postgres >nul 2>&1
)

echo [1/3] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "TITAN-Backend" cmd /k "cd /d %TITAN_ROOT% && .\.venv\Scripts\python.exe -m uvicorn src.api.main:create_app --factory --host 127.0.0.1 --port 8000"

echo [2/3] Starting React workstation on http://127.0.0.1:5173 ...
start "TITAN-Frontend" cmd /k "cd /d %FRONTEND_DIR% && npm run dev"

echo [3/3] Opening browser in 4 seconds...
timeout /t 4 /nobreak >nul
start "" "http://127.0.0.1:5173"

echo.
echo Both services are starting in separate windows:
echo   Backend  : http://127.0.0.1:8000/docs
echo   Frontend : http://127.0.0.1:5173
echo To stop: run stop_titan.bat or press Ctrl+C in each window.
exit /b 0
