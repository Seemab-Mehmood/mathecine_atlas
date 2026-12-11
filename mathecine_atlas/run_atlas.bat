@echo off
setlocal
cd /d "%~dp0"

echo ====================================================================
echo   MATHECINE Atlas - Public Portal, Pilot Volunteer & Training Hub
echo   An Initiative of MoLab Pakistan
echo ====================================================================
echo.

if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Local Python virtual environment not found at .venv\Scripts\streamlit.exe
    echo Please create the environment first:
    echo     python -m venv .venv
    echo     .venv\Scripts\pip.exe install -r requirements.txt
    echo.
    pause
    exit /b 1
)

set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
echo Starting MATHECINE Atlas locally...
echo Press Ctrl+C in this window to stop the portal.
echo.
".venv\Scripts\streamlit.exe" run atlas_app.py --server.headless false

endlocal
