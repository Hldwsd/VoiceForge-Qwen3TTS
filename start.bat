@echo off
chcp 65001 >nul
title VoiceForge-Qwen3TTS Web UI
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"

set "PY=%~dp0runtime\python.exe"
if exist "%PY%" goto run

echo  [ERROR] runtime\python.exe not found.
echo          Please run install.bat first.
pause
exit /b 1

:run
netstat -ano | findstr "LISTENING" | findstr ":7860" >nul 2>nul
if not errorlevel 1 echo  [WARN] Port 7860 already in use - another instance may be running.
ver >nul

echo.
echo  ====================================
 echo   VoiceForge-Qwen3TTS Web UI (VoiceDesign)
echo   Address: http://127.0.0.1:7860
echo   Ctrl+C to stop
echo  ====================================
echo.
"%PY%" app.py
if errorlevel 1 echo  [ERROR] App exited with an error - check the log above.
echo.
pause
exit /b 0
