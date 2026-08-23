@echo off
chcp 65001 >nul
title VoiceForge-Qwen3TTS API Server
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"

set "PY=%~dp0runtime\python.exe"
if exist "%PY%" goto run

echo  [ERROR] runtime\python.exe not found.
echo          Please run install.bat first.
pause
exit /b 1

:run
netstat -ano | findstr "LISTENING" | findstr ":8010" >nul 2>nul
if not errorlevel 1 echo  [WARN] Port 8010 already in use - another instance may be running.
ver >nul

echo.
echo  ====================================
 echo   VoiceForge-Qwen3TTS API Server (VoiceClone)
echo   Address: http://127.0.0.1:8010
echo   Docs:    http://127.0.0.1:8010/docs
echo   Usage:   POST /api/voice-clone {"text":"...", "language":"Chinese"}
echo   OpenAI:  POST /v1/audio/speech
echo  ====================================
echo   [Save VRAM] auto loads Clone model only;
echo   for CPU-only set TTS_DEVICE=cpu
echo   [Streaming] OFF - requests with "stream":true return
echo   full audio; run start_api_stream.bat to enable streaming.
echo.
rem set "TTS_DEVICE=cpu"
rem set "TTS_PORT=8010"
rem set "TTS_DTYPE=bfloat16"
rem set "TTS_STREAM=1"
echo.
"%PY%" api_server.py
if errorlevel 1 echo  [ERROR] API server exited with an error - check the log above.
echo.
pause
exit /b 0
