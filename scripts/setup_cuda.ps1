# =============================================================================
# Instalador automático del entorno CUDA local (.venv-cuda, Python 3.12 + PyTorch CUDA)
# Optimizado para GPU NVIDIA RTX 2060 (6 GB VRAM) o superior en Windows.
# Uso:
#   powershell -ExecutionPolicy Bypass -File scripts/setup_cuda.ps1
# =============================================================================
$ErrorActionPreference = "Stop"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " UNAP-CyberNLP v2.0 — Configuración de Entorno Local CUDA (GPU)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "No se encontró 'uv' en PATH. Instálalo con: winget install astral-sh.uv"
}

Write-Host "[1/4] Verificando GPU NVIDIA disponible..." -ForegroundColor Yellow
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

Write-Host "[2/4] Creando entorno virtual aislado .venv-cuda con Python 3.12..." -ForegroundColor Yellow
uv venv .venv-cuda --python 3.12

Write-Host "[3/4] Instalando PyTorch con soporte CUDA 12.4..." -ForegroundColor Yellow
uv pip install --python .venv-cuda\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124

Write-Host "[4/4] Instalando Transformers, Sentence-Transformers y dependencias..." -ForegroundColor Yellow
uv pip install --python .venv-cuda\Scripts\python.exe -r requirements-cuda.txt

Write-Host "`n[VERIFICACIÓN CUDA]" -ForegroundColor Green
& .venv-cuda\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

Write-Host "`nListo. Comandos para correr en CUDA:" -ForegroundColor Green
Write-Host "  1) Prueba rápida CNN-BiLSTM (CUDA):     .venv-cuda\Scripts\python.exe run_cuda_experiments.py --only-cnn"
Write-Host "  2) Suite completa + sincronizar PDF:    .venv-cuda\Scripts\python.exe run_cuda_experiments.py --save-model --sync-reports"
Write-Host "  3) Dashboard Web SOC en CUDA (:8086):   .venv-cuda\Scripts\python.exe app/soc_dashboard_cuda.py"
