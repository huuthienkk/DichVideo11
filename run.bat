@echo off
:: Set UTF-8 code page for this console session
chcp 65001 > nul

:: Force Python to use UTF-8 for all I/O
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

:: Disable Streamlit's file watcher subprocess (avoids cp1252 thread issue)
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

echo ===================================================
echo   DichVideo Studio - Khởi Động & Tự Động Thiết Lập
echo ===================================================
echo.

:: 1. Kiểm tra Python
echo [*] Đang kiểm tra Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Không tìm thấy Python trong hệ thống.
    echo [*] Đang cố gắng tự động cài đặt Python 3.11 qua winget...
    winget install --id Python.Python.3.11 --exact --silent --accept-source-agreements --accept-package-agreements
    if %errorlevel% neq 0 (
        echo [x] Không thể tự động cài đặt Python. Vui lòng cài đặt thủ công tại: https://www.python.org/
        pause
        exit /b 1
    )
    echo [v] Đã cài đặt xong Python. Vui lòng tắt cửa sổ này và chạy lại file run.bat để tiếp tục!
    pause
    exit /b 0
)

python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if %errorlevel% neq 0 (
    echo [!] Phiên bản Python hiện tại quá cũ. Cần Python 3.10 trở lên.
    pause
    exit /b 1
)
echo [v] Python đã sẵn sàng.

:: 2. Kiểm tra FFmpeg
echo [*] Đang kiểm tra FFmpeg...
ffmpeg -version >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Không tìm thấy FFmpeg trong hệ thống (PATH).
    echo [*] Đang kiểm tra FFmpeg trong các thư mục winget cục bộ...
    powershell -Command "if (!(Get-Command ffmpeg -ErrorAction SilentlyContinue)) { exit 1 } else { exit 0 }" >nul 2>&1
    if %errorlevel% neq 0 (
        echo [!] Không tìm thấy FFmpeg. Đang tự động cài đặt FFmpeg qua winget...
        winget install Gyan.FFmpeg --silent --accept-source-agreements --accept-package-agreements
        if %errorlevel% neq 0 (
            echo [x] Không thể tự động cài đặt FFmpeg qua winget.
            echo [x] Vui lòng tải FFmpeg và thêm vào PATH để chương trình hoạt động.
            pause
            exit /b 1
        )
        echo [v] Đã cài đặt xong FFmpeg. Vui lòng chạy lại file run.bat để áp dụng PATH mới.
        pause
        exit /b 0
    )
)
echo [v] FFmpeg đã sẵn sàng.

:: 3. Tạo và kích hoạt môi trường ảo Python (venv)
if not exist venv (
    echo [*] Đang tạo môi trường ảo Python (venv)...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [x] Không thể tạo môi trường ảo Python.
        pause
        exit /b 1
    )
)

echo [*] Đang kích hoạt môi trường ảo (venv)...
call venv\Scripts\activate
if %errorlevel% neq 0 (
    echo [x] Không thể kích hoạt môi trường ảo.
    pause
    exit /b 1
)

:: 4. Kiểm tra và cài đặt thư viện phụ thuộc
echo [*] Đang kiểm tra các thư viện phụ thuộc...
python -c "import streamlit, edge_tts, faster_whisper, llama_cpp, piper, demucs, soundfile, torch, torchaudio, huggingface_hub" >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Phát hiện thiếu thư viện phụ thuộc. Đang tiến hành cài đặt từ requirements.txt...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [x] Cài đặt thư viện phụ thuộc thất bại. Vui lòng kiểm tra kết nối mạng hoặc cài đặt thủ công.
        pause
        exit /b 1
    )
    echo [v] Cài đặt các thư viện thành công!
) else (
    echo [v] Các thư viện phụ thuộc đã đầy đủ.
)

echo.
echo ===================================================
echo   Khởi chạy thành công! Đang chạy DichVideo Studio...
echo ===================================================
echo.

streamlit run app.py --server.port 8501

pause
