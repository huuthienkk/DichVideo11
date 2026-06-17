@echo off
:: Set UTF-8 code page for this console session
chcp 65001 > nul

:: Force Python to use UTF-8 for all I/O
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

:: Disable Streamlit's file watcher subprocess (avoids cp1252 thread issue)
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

echo ===========================================
echo   DichVideo Studio
echo ===========================================
echo.

streamlit run app.py --server.port 8501

pause
