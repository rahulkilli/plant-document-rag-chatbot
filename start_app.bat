@echo off
setlocal
set ROOT=%~dp0

if "%RUN_SECTION%"=="backend" goto backend
if "%RUN_SECTION%"=="frontend" goto frontend

echo Starting backend and frontend in separate windows...
set RUN_SECTION=backend
start "Backend  (localhost:8000)"  cmd /k ""%~f0""
timeout /t 4 /nobreak >nul
set RUN_SECTION=frontend
start "Frontend (localhost:5173)" cmd /k ""%~f0""
timeout /t 5 /nobreak >nul

start http://localhost:5173

echo.
echo Both servers are running in their own windows.
echo.
echo   Press any key in THIS window to STOP everything (backend + frontend).
echo   (Windows can't detect this window's X button being clicked, so please
echo    use a keypress here - or run stop_app.bat - to shut down cleanly.)
echo.
pause >nul

call "%ROOT%stop_app.bat" --from-launcher
goto :eof


:backend
cd /d "%ROOT%backend"

if not exist "%ROOT%venv\Scripts\activate.bat" (
    echo [setup] Creating Python virtual environment...
    python -m venv "%ROOT%venv"
)

call "%ROOT%venv\Scripts\activate.bat"

echo [setup] Installing/verifying backend dependencies...
pip install -r requirements.txt

if not exist "%ROOT%backend\.env" (
    echo.
    echo [setup] No backend\.env found - run setup.bat first to create one
    echo         and add your free API keys ^(Groq required; OpenRouter, Gemini, HF optional^).
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Backend starting at http://localhost:8000
echo  Keep this window open. Press Ctrl+C to stop.
echo ============================================
echo.
python app.py

pause
goto :eof


:frontend
cd /d "%ROOT%frontend"

if not exist "node_modules" (
    echo [setup] Installing frontend dependencies...
    call npm install
)

echo.
echo ============================================
echo  Frontend starting at http://localhost:5173
echo  Keep this window open. Press Ctrl+C to stop.
echo ============================================
echo.
call npm run dev

pause
goto :eof
