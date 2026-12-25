@echo off
title TITAN Stopper
echo Stopping TITAN Backend and Frontend windows (PostgreSQL stays safe)...
taskkill /FI "WINDOWTITLE eq TITAN-Backend*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq TITAN-Frontend*" /T /F >nul 2>&1
echo Done. PostgreSQL container and volumes were NOT modified.
timeout /t 2 /nobreak >nul
exit /b 0
