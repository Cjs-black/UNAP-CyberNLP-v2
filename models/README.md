# Modelos Entrenados en GPU CUDA (`xlmr_unap_mitre`)

Por buenas prácticas de versionamiento en Git (límite de 100 MB por archivo), los pesos fine-tuned de **XLM-RoBERTa Base** (`model.safetensors`, ~1.06 GB) no se incluyen directamente en este repositorio.

## Reproducción del entrenamiento en GPU NVIDIA (CUDA 12.4)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_cuda.ps1
.venv-cuda\Scripts\python.exe run_cuda_experiments.py --save-model
```

Al finalizar, el checkpoint se guarda en `models/xlmr_unap_mitre/` y puede servirse en vivo mediante:
```powershell
.venv-cuda\Scripts\python.exe app/soc_dashboard_cuda.py
```

También puedes ejecutar el pipeline completo en GPU gratuita (Tesla T4) usando [`notebooks/UNAP_CyberNLP_GPU_Pipeline.ipynb`](../notebooks/UNAP_CyberNLP_GPU_Pipeline.ipynb).
