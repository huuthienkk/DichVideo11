# run.ps1 - Khởi Động & Tự Động Thiết Lập DichVideo Studio trên Windows
# Usage: .\run.ps1

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = "none"

Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "   DichVideo Studio - Khởi Động & Tự Động Thiết Lập" -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Kiểm tra Python
Write-Host "[*] Đang kiểm tra Python..."
if (!(Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[!] Không tìm thấy Python trong hệ thống." -ForegroundColor Yellow
    Write-Host "[*] Đang tự động cài đặt Python 3.11 qua winget..."
    winget install --id Python.Python.3.11 --exact --silent --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Tự động cài đặt Python thất bại. Vui lòng cài đặt thủ công tại: https://www.python.org/" -ForegroundColor Red
        Read-Host "Nhấn Enter để thoát..."
        exit 1
    }
    Write-Host "[v] Đã cài đặt xong Python. Vui lòng chạy lại file run.ps1!" -ForegroundColor Green
    Read-Host "Nhấn Enter để thoát..."
    exit 0
}

# Kiểm tra version
$pyVer = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ([double]$pyVer -lt 3.10) {
    Write-Host "[x] Phiên bản Python quá cũ ($pyVer). Cần Python 3.10 trở lên." -ForegroundColor Red
    Read-Host "Nhấn Enter để thoát..."
    exit 1
}
Write-Host "[v] Python đã sẵn sàng." -ForegroundColor Green

# 2. Kiểm tra FFmpeg
Write-Host "[*] Đang kiểm tra FFmpeg..."
if (!(Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "[!] Không tìm thấy FFmpeg." -ForegroundColor Yellow
    Write-Host "[*] Đang tự động cài đặt FFmpeg qua winget..."
    winget install Gyan.FFmpeg --silent --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Không thể tự động cài đặt FFmpeg. Vui lòng tải và cấu hình FFmpeg thủ công." -ForegroundColor Red
        Read-Host "Nhấn Enter để thoát..."
        exit 1
    }
    Write-Host "[v] Đã cài đặt xong FFmpeg. Vui lòng chạy lại file run.ps1 để áp dụng PATH mới." -ForegroundColor Green
    Read-Host "Nhấn Enter để thoát..."
    exit 0
}
Write-Host "[v] FFmpeg đã sẵn sàng." -ForegroundColor Green

# 3. Tạo và kích hoạt venv
if (!(Test-Path venv)) {
    Write-Host "[*] Đang tạo môi trường ảo Python (venv)..."
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Tạo venv thất bại." -ForegroundColor Red
        Read-Host "Nhấn Enter để thoát..."
        exit 1
    }
}

Write-Host "[*] Đang kích hoạt môi trường ảo (venv)..."
. .\venv\Scripts\Activate.ps1

# 4. Kiểm tra các thư viện
Write-Host "[*] Đang kiểm tra thư viện phụ thuộc..."
python -c "import streamlit, edge_tts, faster_whisper, llama_cpp, piper, demucs, soundfile, torch, torchaudio, huggingface_hub" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[!] Thiếu thư viện. Đang cài đặt từ requirements.txt..." -ForegroundColor Yellow
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Cài đặt các thư viện thất bại." -ForegroundColor Red
        Read-Host "Nhấn Enter để thoát..."
        exit 1
    }
    Write-Host "[v] Cài đặt các thư viện thành công!" -ForegroundColor Green
} else {
    Write-Host "[v] Các thư viện phụ thuộc đã đầy đủ." -ForegroundColor Green
}

Write-Host ""
Write-Host "===================================================" -ForegroundColor Green
Write-Host "   Khởi chạy thành công! Đang chạy DichVideo Studio..." -ForegroundColor Green
Write-Host "===================================================" -ForegroundColor Green
Write-Host ""

streamlit run app.py --server.port 8501
