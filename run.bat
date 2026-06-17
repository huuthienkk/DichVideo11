@echo off
:: Set UTF-8 code page for this console session
chcp 65001 > nul

:: Force Python to use UTF-8 for all I/O
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

:: Disable Streamlit's file watcher subprocess (avoids cp1252 thread issue)
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

echo ===================================================
echo   DichVideo Studio - Khoi Dong va Tu Dong Thiet Lap
echo ===================================================
echo.

:: 1. Kiem tra Python
echo [*] Dang kiem tra Python...
python --version >nul 2>&1
if %errorlevel% == 0 goto python_check_ver

echo [!] Khong tim thay Python trong he thong.
echo [*] Dang co gang tu dong cai dat Python 3.11 qua winget...
winget install --id Python.Python.3.11 --exact --silent --accept-source-agreements --accept-package-agreements
if %errorlevel% neq 0 goto python_fail

echo [v] Da cai dat xong Python. Vui long tat cua so nay va chay lai file run.bat de tiep tuc!
pause
exit /b 0

:python_check_ver
python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if %errorlevel% neq 0 goto python_old
goto python_ok

:python_old
echo [!] Phien ban Python hien tai qua cu. Can Python 3.10 tro len.
pause
exit /b 1

:python_fail
echo [x] Khong the tu dong cai dat Python. Vui long cai dat thu cong tai: https://www.python.org/
pause
exit /b 1

:python_ok
echo [v] Python da san sang.

:: 2. Kiem tra FFmpeg
echo [*] Dang kiem tra FFmpeg...
ffmpeg -version >nul 2>&1
if %errorlevel% == 0 goto ffmpeg_ok

echo [!] Khong tim thay FFmpeg trong he thong (PATH).
echo [*] Dang kiem tra FFmpeg trong cac thu muc winget cuc bo...
powershell -Command "if (!(Get-Command ffmpeg -ErrorAction SilentlyContinue)) { exit 1 } else { exit 0 }" >nul 2>&1
if %errorlevel% == 0 goto ffmpeg_ok

echo [!] Khong tim thay FFmpeg. Dang tu dong cai dat FFmpeg qua winget...
winget install Gyan.FFmpeg --silent --accept-source-agreements --accept-package-agreements
if %errorlevel% neq 0 goto ffmpeg_fail

echo [v] Da cai dat xong FFmpeg. Vui long chay lai file run.bat de ap dung PATH moi.
pause
exit /b 0

:ffmpeg_fail
echo [x] Khong the tu dong cai dat FFmpeg qua winget.
echo [x] Vui long tai FFmpeg va them vao PATH de chuong trinh hoat dong.
pause
exit /b 1

:ffmpeg_ok
echo [v] FFmpeg da san sang.

:: 3. Tao va kich hoat moi truong ao Python (venv)
if exist venv goto venv_activate
echo [*] Dang tao moi truong ao Python (venv)...
python -m venv venv
if %errorlevel% neq 0 goto venv_fail
goto venv_activate

:venv_fail
echo [x] Khong the tao moi truong ao Python.
pause
exit /b 1

:venv_activate
echo [*] Dang kich hoat moi truong ao (venv)...
call venv\Scripts\activate
if %errorlevel% neq 0 goto venv_activate_fail
goto venv_ok

:venv_activate_fail
echo [x] Khong the kich hoat moi truong ao.
pause
exit /b 1

:venv_ok

:: 4. Kiem tra va cai dat thu vien phu thuoc
echo [*] Dang kiem tra cac thu vien phu thuoc...
python -c "import streamlit, edge_tts, faster_whisper, llama_cpp, piper, demucs, soundfile, torch, torchaudio, huggingface_hub" >nul 2>&1
if %errorlevel% == 0 goto libs_ok

echo [!] Phat hien thieu thu vien phu thuoc. Dang tien hanh cai dat tu requirements.txt...
python -m pip install --upgrade pip
pip install -r requirements.txt
if %errorlevel% neq 0 goto libs_fail
echo [v] Cai dat cac thu vien thanh cong!
goto libs_ok

:libs_fail
echo [x] Cai dat thu vien phu thuoc that bai. Vui long kiem tra ket noi mang hoac cai dat thu cong.
pause
exit /b 1

:libs_ok
echo [v] Cac thu vien phu thuoc da day du.

echo.
echo ===================================================
echo   Khoi chay thanh cong! Dang chay DichVideo Studio...
echo ===================================================
echo.

streamlit run app.py --server.port 8501

pause
