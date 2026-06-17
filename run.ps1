# run.ps1 - Chạy DichVideo Studio với UTF-8 đúng trên Windows
# Usage: .\run.ps1

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = "none"

Write-Host "==========================================="
Write-Host "   DichVideo Studio"
Write-Host "==========================================="
Write-Host ""

streamlit run app.py --server.port 8501
