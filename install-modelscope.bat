@echo off
chcp 65001 >nul
title VoiceForge-Qwen3TTS Installer (ModelScope)
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"

echo.
echo  ==============================================
echo   VoiceForge-Qwen3TTS Installer (ModelScope)
echo  ==============================================
echo.

set "RUNTIME=%~dp0runtime"
set "RTPY=%RUNTIME%\python.exe"
set "REQDIR=%~dp0requirements"
set "REQZIP=%REQDIR%\python-3.12.10-embed-amd64.zip"
set "PYTHONUTF8=1"

rem ---- Step 1: unpack portable Python runtime ----
if exist "%RTPY%" goto py_ready

if not exist "%REQZIP%" goto nozip
echo  [1/6] Unpacking Python runtime ...
if not exist "%RUNTIME%" mkdir "%RUNTIME%"
tar -xf "%REQZIP%" -C "%RUNTIME%" 2>nul
if exist "%RTPY%" goto write_pth

echo         tar failed, trying PowerShell Expand-Archive ...
powershell -NoProfile -Command "Expand-Archive -LiteralPath '%REQZIP%' -DestinationPath '%RUNTIME%' -Force"
if exist "%RTPY%" goto write_pth
goto unpack_fail

:write_pth
(
echo python312.zip
echo .
echo ..
echo Lib\site-packages
echo.
echo import site
) > "%RUNTIME%\python312._pth"

:py_ready
"%RTPY%" -V >nul 2>nul
if errorlevel 1 goto rt_fail
echo  [OK] Python runtime ready.

rem ---- Step 2: pip via online get-pip.py ----
"%RTPY%" -m pip --version >nul 2>nul
if errorlevel 1 goto need_pip
goto pip_ok

:need_pip
echo  [2/6] Installing pip (downloads get-pip.py, needs network) ...
curl -L -# -o "%TEMP%\get-pip.py" https://bootstrap.pypa.io/get-pip.py
if errorlevel 1 goto curl_fail
"%RTPY%" "%TEMP%\get-pip.py" --no-warn-script-location
if errorlevel 1 goto gp_fail
del "%TEMP%\get-pip.py" >nul 2>nul

:pip_ok
echo  [OK] pip ready.

rem ---- Step 3: offline dependency install ----
echo  [3/6] Installing dependencies (offline, from requirements folder) ...
"%RTPY%" -m pip install --no-index --find-links="%REQDIR%" --no-warn-script-location setuptools --disable-pip-version-check
if errorlevel 1 goto dep_fail
"%RTPY%" -m pip install --no-index --find-links="%REQDIR%" --no-warn-script-location --no-build-isolation -r "%~dp0requirements.txt" --disable-pip-version-check
if errorlevel 1 goto dep_fail
echo  [OK] All dependencies installed.

rem ---- Step 4: modelscope (online) ----
"%RTPY%" -c "import modelscope" >nul 2>nul
if errorlevel 1 goto need_ms
goto ms_ok

:need_ms
echo  [4/6] Installing modelscope (needs network) ...
"%RTPY%" -m pip install modelscope --disable-pip-version-check --no-warn-script-location
if errorlevel 1 goto ms_fail

:ms_ok
echo  [OK] modelscope ready.

rem ---- Step 5: download models from ModelScope ----
echo  [5/6] Downloading Qwen3-TTS models from ModelScope ...
echo         model-base + model-voiceDesign, about 8.4 GB total.
echo         Already-downloaded files are skipped automatically,
echo         so you can re-run this script anytime to resume.
"%RTPY%" "%~dp0download_models.py"
if errorlevel 1 goto dl_fail

rem ---- Done ----
echo.
echo  ====================================
echo   Install complete!
echo   Run start.bat to launch the Web UI
echo   or start_api.bat for the API server
echo  ====================================
pause
exit /b 0

:nozip
echo  [ERROR] Python runtime zip not found:
echo          requirements\python-3.12.10-embed-amd64.zip
pause
exit /b 1

:unpack_fail
echo  [ERROR] Failed to unpack the Python runtime zip.
pause
exit /b 1

:rt_fail
echo  [ERROR] runtime\python.exe exists but failed to run.
echo          Delete the "runtime" folder and re-run install-modelscope.bat.
pause
exit /b 1

:curl_fail
echo  [ERROR] Could not download get-pip.py. Check your network connection.
pause
exit /b 1

:gp_fail
echo  [ERROR] get-pip.py failed to run. Check your network connection.
pause
exit /b 1

:dep_fail
echo  [ERROR] Offline dependency install failed.
echo          Make sure the "requirements" folder contains all wheel files.
pause
exit /b 1

:ms_fail
echo  [ERROR] Failed to install modelscope. Check your network connection.
pause
exit /b 1

:dl_fail
echo  [ERROR] Model download failed. Check your network and re-run install-modelscope.bat
echo          (already-downloaded files will be skipped).
pause
exit /b 1
