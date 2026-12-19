@echo off
chcp 65001 >nul
title FaceNet Edge Inference Server (Port 8000)

echo ========================================================
echo   Mobile-FaceNet Edge Inference Server - One-Click Start
echo ========================================================
echo.

if exist "D:\ASSDK\platform-tools\adb.exe" (
    echo [1/2] Checking USB Android device and forwarding port 8000...
    "D:\ASSDK\platform-tools\adb.exe" devices
    "D:\ASSDK\platform-tools\adb.exe" reverse tcp:8000 tcp:8000
    echo.
) else (
    echo [1/2] Running adb reverse tcp:8000 tcp:8000...
    adb reverse tcp:8000 tcp:8000 2>nul
    echo.
)

echo [2/2] Starting PC Edge Inference Server on http://0.0.0.0:8000
echo       Live Dashboard: http://localhost:8000/dashboard
echo       Press Ctrl+C to stop the server.
echo.
"%~dp0cloud-server\.venv\Scripts\python.exe" "%~dp0cloud-server\server.py"
pause
