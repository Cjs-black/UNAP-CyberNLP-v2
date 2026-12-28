# UNAP-CyberNLP v2.0

**Sistema integrador bilingüe (EN/ES) de Procesamiento de Lenguaje Natural para análisis OSINT de ciberamenazas, mapeo automatizado a MITRE ATT&CK y copiloto defensivo SOC (RAG + LLM) con privacidad integrada.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-DistilBERT%20%7C%20XLM--RoBERTa-FFD21E?logo=huggingface&logoColor=black)
![MITRE ATT&CK](https://img.shields.io/badge/MITRE%20ATT%26CK-8%20Techniques%20%7C%206%20Tactics-0B3366)
![Privacy](https://img.shields.io/badge/Privacy-PII%20Redaction%20100%25-1E7E6C)

---

## Resumen del Proyecto

**UNAP-CyberNLP v2.0** es un pipeline end-to-end de NLP aplicado a ciberseguridad defensiva (SOC) diseñado para transformar boletines OSINT no estructurados en inglés y español (CISA, NVD, CERT, PeCERT, INCIBE) en inteligencia accionable mapeada a **MITRE ATT&CK Enterprise**.

El sistema integra las siguientes capas modulares:
- **Auditoría metodológica contra *Data Leakage*:** Demostración empírica con `GroupKFold` de la sobreestimación por plantillas sintéticas (`F1 = 1.0000 → 0.8932 ± 0.1550`) y construcción de un corpus bilingüe curado de **240 reportes únicos (144 EN / 96 ES)** más **32 casos de prueba de estrés no vistos** cubriendo **8 técnicas y 6 tácticas MITRE ATT&CK**.
- **Privacidad por diseño (Ley N.° 29733 — Perú) y Extracción de Información (IE):** Anonimización determinista previa al modelado de correos, DNI, IPs internas RFC 1918 y credenciales (**100 % de efectividad, 0 fugas**), preservando Indicadores de Compromiso públicos (CVEs, puertos, rutas Unix/Windows, hashes y software).
- **Benchmark comparativo CPU y GPU CUDA 12.4 (FP16 AMP):** Evaluación con Validación Cruzada Estratificada `K = 5` entre clasificadores subléxicos regularizados (`Word+Char RegLog L2`, `SVM Calibrado`, `MLP Regularizado`), red híbrida **`CNN-BiLSTM + Atención Aditiva`** (PyTorch) y Transformers multilingües (**`DistilBERT-Multilingüe`**, **`XLM-RoBERTa Base`**).
- **Búsqueda Semántica + Copiloto Generativo SOC (RAG + LLM):** Recuperación semántica sobre la base MITRE con **Recall@1 = 1.0000**, generación de resúmenes ejecutivos en español, traducción técnica EN→ES, *playbooks* de contención en 4 pasos y **guardrails defensivos** (100 % de bloqueo ante solicitudes ofensivas).
- **Aplicación Web Interactiva SOC (CPU y CUDA):** Dashboard web autocontenido con analizador OSINT en tiempo real, buscador semántico, chatbot SOC defensivo y exportación JSON estructurada para SIEM.

---

## Resultados Principales (CV 5-Fold Estratificada, N = 240 · Estrés, N = 32)

| Modelo / Arquitectura | Entorno | Precisión (CV-5) | Macro-F1 (CV-5) | Estrés F1 | EN / ES F1 | Latencia |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| Baseline v1.0 (`TF-IDF Word + MLP`) | CPU | 0.8814 | 0.8643 ± 0.0324 | 1.0000 | 0.8736 / 0.8537 | 0.06 ms/doc |
| `MLP Regularizado (Word+Char, L2+ES)` | CPU | 0.9265 | 0.9102 ± 0.0372 | 1.0000 | 0.9146 / 0.9056 | 0.25 ms/doc |
| `Word+Char + SVM Calibrado` | CPU | 0.9750 | 0.9702 ± 0.0171 | 1.0000 | 0.9793 / 0.9582 | 0.29 ms/doc |
| **`Word+Char + RegLog (L2)` (Producción CPU)** | **CPU** | **0.9786** | **0.9744 ± 0.0162** | **1.0000** | **0.9793 / 0.9686** | **0.23 ms/doc** |
| `CNN-BiLSTM + Atención` (PyTorch) | GPU CUDA | 0.6468 | 0.5463 ± 0.0907 | 0.7689 | 0.6199 / 0.4723 | 0.19 ms/doc |
| `DistilBERT-Multilingüe` (134M, FP16) | GPU CUDA | 0.6905 | 0.6354 ± 0.0782 | 0.8418 | 0.6707 / 0.6030 | 5.73 ms/doc |
| `XLM-RoBERTa Base` (278M, FP16) | GPU CUDA | 0.4651 | 0.4377 ± 0.1729 | 0.8393 | 0.4365 / 0.5610 | 10.06 ms/doc |

### Auditoría Ética, Privacidad y Búsqueda Semántica
| Dimensión | Resultado Verificado |
| :--- | :--- |
| **Brecha de sesgo lingüístico (EN vs. ES)** | `ΔF1 = 0.0108` (`1.08 %`, umbral objetivo `≤ 3 %`) |
| **Redacción automática de PII (Ley 29733)** | `9/9 (100 %)` redactados · `0` fugas residuales |
| **Guardrail defensivo anti-uso malicioso** | `3/3 (100 %)` prompts ofensivos bloqueados |
| **Búsqueda semántica MITRE (RAG)** | `Recall@1 = 1.0000` · `Recall@3 = 1.0000` |

> **Hallazgo clave de ingeniería:** En un régimen de datos curados reducidos (192 muestras de entrenamiento por pliegue), la combinación de n-gramas subpalabra multilingües (`Word+Char`) con regularización L2 supera ampliamente a Transformers de 134M–278M parámetros en CV-5 manteniendo latencia submilisegundo (`>4 300 alertas/seg` en CPU), mientras el pipeline PyTorch CUDA 12.4 (`RTX 2060 Max-Q`, FP16 AMP) deja lista la arquitectura profunda para escalar con miles de boletines históricos.

---

## Resultados Visuales y Auditorías

### Auditoría de Data Leakage y Comparativa CV-5 vs. Prueba de Estrés
![Auditoría de Data Leakage](docs/figures/fig1_data_leakage_audit.png)
![Comparativa de Modelos CV-5](docs/figures/fig2_model_comparison_cv5.png)

### Matrices de Confusión 8×8 (CPU Producción vs. XLM-RoBERTa CUDA)
![Matriz de Confusión RegLog L2](docs/figures/fig3_confusion_matrix_u2.png)
![Matriz de Confusión XLM-RoBERTa CUDA](docs/figures/fig6_confusion_matrix_xlmr_cuda.png)

### Ablación de Regularización L2 y Auditoría de Sesgo Lingüístico (EN vs. ES)
![Ablación Regularización L2](docs/figures/fig4_regularization_ablation.png)
![Sesgo Lingüístico EN vs ES](docs/figures/fig5_language_bias_en_es.png)

---

## Cobertura MITRE ATT&CK Enterprise

| ID | Táctica | Técnica |
| :--- | :--- | :--- |
| `T1190` | Initial Access (`TA0001`) | Exploit Public-Facing Application |
| `T1566` | Initial Access (`TA0001`) | Phishing (Link / Attachment) |
| `T1059` | Execution (`TA0002`) | Command and Scripting Interpreter |
| `T1068` | Privilege Escalation (`TA0004`) | Exploitation for Privilege Escalation |
| `T1110` | Credential Access (`TA0006`) | Brute Force / Password Spraying |
| `T1021` | Lateral Movement (`TA0008`) | Remote Services (SMB / RDP / WinRM) |
| `T1041` | Exfiltration (`TA0010`) | Exfiltration Over C2 Channel |
| `T1486` | Impact (`TA0040`) | Data Encrypted for Impact (Ransomware) |

---

## Estructura del Repositorio

```text
UNAP-CyberNLP-v2/
├── src/
│   ├── mitre_catalog.py                  # Base de conocimiento de 8 técnicas MITRE ATT&CK y playbooks
│   ├── privacy_ie.py                     # Redacción determinista PII (Ley 29733) + Extractor IE de IoCs
│   ├── dataset_builder.py                # Corpus bilingüe 240 únicos + 32 estrés + auditoría de leakage
│   ├── models_benchmark.py               # Baselines regularizados + CNN-BiLSTM (PyTorch) + configs Transformers
│   ├── semantic_rag_llm.py               # Búsqueda Semántica + Copiloto Generativo RAG/LLM + Guardrails
│   └── evaluation_ethics.py              # CV-5, ablación L2, sesgo EN/ES, auditoría PII y gráficos 300 DPI
├── app/
│   ├── soc_dashboard.py                  # Dashboard Web SOC CPU (RegLog L2, F1=0.9744, :8085)
│   └── soc_dashboard_cuda.py             # Dashboard Web SOC GPU CUDA (XLM-RoBERTa / CNN-BiLSTM, :8086)
├── data/
│   ├── corpus_osint_unap_240.csv/.json   # 240 reportes OSINT únicos bilingües (EN/ES)
│   ├── stress_test_32.csv/.json          # 32 casos de prueba de estrés no vistos + PII
│   ├── catalogo_mitre_unap.json          # Catálogo estructurado MITRE ATT&CK
│   └── README_DATOS.md                   # Diccionario de datos y control de fuga
├── notebooks/
│   └── UNAP_CyberNLP_GPU_Pipeline.ipynb  # Pipeline GPU Colab: CNN-BiLSTM, DistilBERT, XLM-RoBERTa, Qwen2.5 y Gradio
├── docs/
│   └── figures/                          # 6 gráficos científicos a 300 DPI
├── results/
│   ├── resultados_locales_verificados.json
│   └── resultados_gpu_colab.json
├── scripts/
│   ├── exportar_datos.py                 # Exportación reproducible de datasets CSV/JSON
│   └── setup_cuda.ps1                    # Configuración automatizada de entorno PyTorch CUDA 12.4
├── tests/
│   └── test_pipeline.py                  # Suite de pruebas automatizadas del pipeline NLP y privacidad
├── models/
│   └── README.md                         # Instrucciones de reproducción del checkpoint XLM-RoBERTa CUDA
├── run_local_experiments.py              # Suite experimental completa en CPU
├── run_cuda_experiments.py               # Suite experimental acelerada por GPU NVIDIA (FP16 AMP)
├── requirements.txt                      # Dependencias mínimas para ejecución en CPU
├── requirements-cuda.txt                 # Dependencias para ejecución acelerada por GPU CUDA
└── README.md
```

> **Nota sobre pesos de modelos entrenados:** El checkpoint fine-tuned `models/xlmr_unap_mitre/model.safetensors` (~1.06 GB) no se versiona en Git por límite de tamaño. Puedes reproducirlo localmente ejecutando `run_cuda_experiments.py --save-model` o el cuaderno [`notebooks/UNAP_CyberNLP_GPU_Pipeline.ipynb`](notebooks/UNAP_CyberNLP_GPU_Pipeline.ipynb).

---

## Cómo Ejecutar Localmente

### 1. Modo CPU (rápido, sin GPU)
```bash
git clone https://github.com/Cjs-black/UNAP-CyberNLP-v2.git
cd UNAP-CyberNLP-v2
pip install -r requirements.txt

# Ejecutar suite experimental, auditorías y pruebas
python run_local_experiments.py
python -m unittest discover -s tests -v

# Iniciar el Dashboard Web SOC en http://127.0.0.1:8085
python app/soc_dashboard.py
```

### 2. Modo GPU NVIDIA con CUDA 12.4 (FP16 AMP)
```powershell
# Crear entorno aislado .venv-cuda (Python 3.12 + PyTorch CUDA 12.4 + Transformers)
powershell -ExecutionPolicy Bypass -File scripts/setup_cuda.ps1

# Entrenar CNN-BiLSTM + DistilBERT + XLM-RoBERTa y guardar checkpoint
.venv-cuda\Scripts\python.exe run_cuda_experiments.py --save-model

# Iniciar el Dashboard Web SOC acelerado por CUDA en http://127.0.0.1:8086
.venv-cuda\Scripts\python.exe app/soc_dashboard_cuda.py
```

---

## Stack Tecnológico

- **NLP & Deep Learning:** PyTorch (CUDA 12.4, AMP FP16), Hugging Face `transformers` (`DistilBERT`, `XLM-RoBERTa`), `CNN-BiLSTM + Additive Attention`, `sentence-transformers`
- **RAG & GenAI:** Recuperación semántica densa (MiniLM / LSA), `Qwen2.5-1.5B-Instruct`, guardrails defensivos
- **Machine Learning Clásico:** Scikit-learn (`FeatureUnion` Word+Char TF-IDF, `LogisticRegression L2`, `CalibratedClassifierCV`, `StratifiedKFold`, `GroupKFold`)
- **Ciberseguridad & Privacidad:** MITRE ATT&CK Enterprise v15/v16, extracción de IoCs (Regex), anonimización PII (Ley N.° 29733)
- **Despliegue & Visualización:** Python `http.server` REST/Web UI, Gradio, Pandas, NumPy, Matplotlib

---

## Autor

**Carlos Javier Rosales Arocutipa**  
Ingeniería de Sistemas — Universidad Nacional del Altiplano (UNA-Puno)  
*En colaboración con Carlos Andres Ticona Mamani*
