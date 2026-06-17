# run.ps1 - Khoi Dong & Tu Dong Thiet Lap DichVideo Studio tren Windows
# Usage: .\run.ps1

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = "none"

Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "   DichVideo Studio - Khoi Dong va Tu Dong Thiet Lap" -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Kiem tra Python
Write-Host "[*] Dang kiem tra Python..."
if (!(Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[!] Khong tim thay Python trong he thong." -ForegroundColor Yellow
    Write-Host "[*] Dang tu dong cai dat Python 3.11 qua winget..."
    winget install --id Python.Python.3.11 --exact --silent --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Tu dong cai dat Python that bai. Vui long cai dat thu cong tai: https://www.python.org/" -ForegroundColor Red
        Read-Host "Nhan Enter de thoat..."
        exit 1
    }
    Write-Host "[v] Da cai dat xong Python. Vui long chay lai file run.ps1!" -ForegroundColor Green
    Read-Host "Nhan Enter de thoat..."
    exit 0
}

# Kiem tra version
$pyVer = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ([double]$pyVer -lt 3.10) {
    Write-Host "[x] Phien ban Python qua cu ($pyVer). Can Python 3.10 tro len." -ForegroundColor Red
    Read-Host "Nhan Enter de thoat..."
    exit 1
}
Write-Host "[v] Python da san sang." -ForegroundColor Green

# 2. Kiem tra FFmpeg
Write-Host "[*] Dang kiem tra FFmpeg..."
if (!(Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "[!] Khong tim thay FFmpeg." -ForegroundColor Yellow
    Write-Host "[*] Dang tu dong cai dat FFmpeg qua winget..."
    winget install Gyan.FFmpeg --silent --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Khong the tu dong cai dat FFmpeg. Vui long tai va cau hinh FFmpeg thu cong." -ForegroundColor Red
        Read-Host "Nhan Enter de thoat..."
        exit 1
    }
    Write-Host "[v] Da cai dat xong FFmpeg. Vui long chay lai file run.ps1 de ap dung PATH moi." -ForegroundColor Green
    Read-Host "Nhan Enter de thoat..."
    exit 0
}
Write-Host "[v] FFmpeg da san sang." -ForegroundColor Green

# 3. Tao va kich hoat venv
if (!(Test-Path venv)) {
    Write-Host "[*] Dang tao moi truong ao Python (venv)..."
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Tao venv that bai." -ForegroundColor Red
        Read-Host "Nhan Enter de thoat..."
        exit 1
    }
}

Write-Host "[*] Dang kich hoat moi truong ao (venv)..."
. .\venv\Scripts\Activate.ps1

# 4. Kiem tra cac thu vien
Write-Host "[*] Dang kiem tra thu vien phu thuoc..."
python -c "import streamlit, edge_tts, faster_whisper, llama_cpp, piper, demucs, soundfile, torch, torchaudio, huggingface_hub" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[!] Thieu thu vien. Dang cai dat tu requirements.txt..." -ForegroundColor Yellow
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[x] Cai dat cac thu vien that bai." -ForegroundColor Red
        Read-Host "Nhan Enter de thoat..."
        exit 1
    }
    Write-Host "[v] Cai dat cac thu vien thanh cong!" -ForegroundColor Green
} else {
    Write-Host "[v] Cac thu vien phu thuoc da day du." -ForegroundColor Green
}

Write-Host ""
Write-Host "===================================================" -ForegroundColor Green
Write-Host "   Khoi chay thanh cong! Dang chay DichVideo Studio..." -ForegroundColor Green
Write-Host "===================================================" -ForegroundColor Green
Write-Host ""

streamlit run app.py --server.port 8501
