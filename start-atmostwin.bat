@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   AtmosTwin AI - Offline-Safe Local Viva Demo Launcher
echo ============================================================

set "CACHE_ROOT=%CD%\.cache"
if not exist "%CACHE_ROOT%\pip" mkdir "%CACHE_ROOT%\pip"
if not exist "%CACHE_ROOT%\tmp" mkdir "%CACHE_ROOT%\tmp"
if not exist "%CACHE_ROOT%\npm" mkdir "%CACHE_ROOT%\npm"
if not exist "%CACHE_ROOT%\torch" mkdir "%CACHE_ROOT%\torch"
if not exist "%CACHE_ROOT%\hf" mkdir "%CACHE_ROOT%\hf"

set "PIP_CACHE_DIR=%CACHE_ROOT%\pip"
set "TEMP=%CACHE_ROOT%\tmp"
set "TMP=%CACHE_ROOT%\tmp"
set "npm_config_cache=%CACHE_ROOT%\npm"
set "TORCH_HOME=%CACHE_ROOT%\torch"
set "HF_HOME=%CACHE_ROOT%\hf"

echo [1/3] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "AtmosTwin Backend (FastAPI)" cmd /k "cd /d "%CD%" && .venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000"

echo [2/3] Starting Frontend UI on http://127.0.0.1:5173 ...
if exist "frontend\dist\index.html" (
    start "AtmosTwin Frontend (Vite Preview)" cmd /k "cd /d "%CD%\frontend" && npm run preview -- --host 127.0.0.1 --port 5173"
) else (
    start "AtmosTwin Frontend (Vite Dev)" cmd /k "cd /d "%CD%\frontend" && npm run dev -- --host 127.0.0.1 --port 5173"
)

echo [3/3] Waiting for services to warm up before opening browser...
timeout /t 5 /nobreak >nul
start "" "http://127.0.0.1:5173"

echo Launch complete! Keep both service windows open during your demo.
endlocal
