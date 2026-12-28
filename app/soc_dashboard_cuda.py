"""
Aplicación Web Integradora ACELERADA POR CUDA: UNAP-CyberNLP v2.0 (GPU)
=======================================================================
Sirve el mismo Dashboard SOC Web interactivo en http://127.0.0.1:8086 pero
ejecutando inferencia neuronal en GPU NVIDIA (CUDA):
  1. Clasificador MITRE en CUDA:
     - Si existe `models/xlmr_unap_mitre/` (generado con `run_cuda_experiments.py --save-model`),
       carga el Transformer `XLM-RoBERTa` directamente en CUDA (FP16).
     - En caso contrario, entrena al vuelo la red híbrida `CNN-BiLSTM + Atención Aditiva`
       en CUDA (~3 segundos en RTX 2060) para demostración inmediata sin descargas.
  2. Búsqueda Semántica en CUDA:
     - Usa `SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")` en GPU si está
       disponible (o respaldo LSA denso en CPU si no hay conexión).
  3. (Opcional `--enable-llm`) Copiloto Generativo `Qwen/Qwen2.5-1.5B-Instruct` FP16 en CUDA.

Ejecución:
  .venv-cuda\\Scripts\\python.exe app/soc_dashboard_cuda.py
  .venv-cuda\\Scripts\\python.exe app/soc_dashboard_cuda.py --enable-llm
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import List

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError as exc:
    raise SystemExit(
        "[ERROR] PyTorch con CUDA no está instalado en este intérprete.\n"
        "Ejecuta primero: powershell -ExecutionPolicy Bypass -File scripts/setup_cuda.ps1\n"
        "Y luego inicia:  .venv-cuda\\Scripts\\python.exe app/soc_dashboard_cuda.py"
    ) from exc

from app.soc_dashboard import HTML_DASHBOARD
from run_cuda_experiments import (
    ID2LABEL,
    LABEL2ID,
    SeqDataset,
    VocabularioOSINT,
)
from src.dataset_builder import construir_corpus_osint_u2
from src.mitre_catalog import CLASES_MITRE
from src.models_benchmark import CNNBiLSTMAttentionClassifier
from src.privacy_ie import limpiar_html_y_firmas, redactar_pii
from src.semantic_rag_llm import CopilotoGenerativoSOC, MotorBusquedaSemanticaMITRE


class ClasificadorTransformerCUDA:
    """Wrapper compatible con predict_proba() sobre XLM-RoBERTa/DistilBERT en CUDA."""

    def __init__(self, model_dir: Path, device: torch.device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.classes_ = np.array(CLASES_MITRE)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        self.model.eval()
        self.nombre = f"XLM-RoBERTa (CUDA · {model_dir.name})"

    def predict_proba(self, textos: List[str]) -> np.ndarray:
        enc = self.tokenizer(
            list(textos), truncation=True, padding=True, max_length=160, return_tensors="pt"
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
                logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        return probs


class ClasificadorCNNBiLSTMCUDA:
    """Wrapper compatible con predict_proba() sobre CNN-BiLSTM + Atención en CUDA."""

    def __init__(self, device: torch.device, epochs: int = 24):
        self.device = device
        self.classes_ = np.array(CLASES_MITRE)
        self.nombre = "CNN-BiLSTM + Atención (PyTorch CUDA)"

        df = construir_corpus_osint_u2()
        X = df["texto_crudo"].apply(lambda t: redactar_pii(limpiar_html_y_firmas(t)).texto_sanitizado).values
        y = df["etiqueta_mitre"].map(LABEL2ID).values

        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)

        self.vocab = VocabularioOSINT(X)
        dl = DataLoader(SeqDataset(X, y, self.vocab), batch_size=16, shuffle=True)
        self.model = CNNBiLSTMAttentionClassifier(
            vocab_size=len(self.vocab.itos), num_classes=len(CLASES_MITRE)
        ).to(device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=2e-3, weight_decay=1e-2)
        crit = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(epochs):
            for ids, mask, lbl in dl:
                ids, mask, lbl = ids.to(device), mask.to(device), lbl.to(device)
                opt.zero_grad(set_to_none=True)
                logits, _ = self.model(ids, mask)
                loss = crit(logits, lbl)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
        self.model.eval()

    def predict_proba(self, textos: List[str]) -> np.ndarray:
        ids_list, mask_list = [], []
        for t in textos:
            ids, mask = self.vocab.encode(t, max_len=64)
            ids_list.append(ids)
            mask_list.append(mask)
        t_ids = torch.tensor(ids_list, dtype=torch.long, device=self.device)
        t_mask = torch.tensor(mask_list, dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits, _ = self.model(t_ids, t_mask)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs


def inicializar_motor_soc_cuda(
    usar_st: bool = True,
    habilitar_llm: bool = False,
) -> tuple[CopilotoGenerativoSOC, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    xlmr_dir = BASE_DIR / "models" / "xlmr_unap_mitre"
    if xlmr_dir.exists() and (xlmr_dir / "config.json").exists():
        print(f"[CUDA] Cargando XLM-RoBERTa fine-tuned desde {xlmr_dir} en {gpu_name}...")
        clasificador = ClasificadorTransformerCUDA(xlmr_dir, device)
    else:
        print(f"[CUDA] Entrenando CNN-BiLSTM + Atención al vuelo en {gpu_name} (~3 s)...")
        clasificador = ClasificadorCNNBiLSTMCUDA(device)

    motor_busqueda = MotorBusquedaSemanticaMITRE(usar_sentence_transformers=usar_st)

    llm_pipe = None
    if habilitar_llm:
        from transformers import pipeline as hf_pipeline

        print(f"[CUDA] Cargando Qwen/Qwen2.5-1.5B-Instruct FP16 en {gpu_name}...")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        try:
            llm_pipe = hf_pipeline(
                "text-generation",
                model="Qwen/Qwen2.5-1.5B-Instruct",
                dtype=dtype,
                device_map="auto",
            )
        except TypeError:
            llm_pipe = hf_pipeline(
                "text-generation",
                model="Qwen/Qwen2.5-1.5B-Instruct",
                torch_dtype=dtype,
                device_map="auto",
            )

    copiloto = CopilotoGenerativoSOC(
        clasificador=clasificador,
        motor_busqueda=motor_busqueda,
        umbral_confianza=0.55,
        llm_pipeline=llm_pipe,
    )
    etiqueta = f"CUDA ({gpu_name}) · {clasificador.nombre} · {motor_busqueda.modo}"
    return copiloto, etiqueta


def iniciar_servidor_cuda(
    host: str = "127.0.0.1",
    port: int = 8086,
    usar_st: bool = True,
    habilitar_llm: bool = False,
) -> None:
    copiloto, etiqueta = inicializar_motor_soc_cuda(usar_st=usar_st, habilitar_llm=habilitar_llm)
    html_cuda = HTML_DASHBOARD.replace(
        "SIS321 (Grupo A) · RegLog L2 (F1=0.9744) · 8 Técnicas MITRE",
        etiqueta,
    )
    print(f"[OK] Motor CUDA listo: {etiqueta}")
    print(f"[OK] Dashboard SOC CUDA disponible en http://{host}:{port}")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = html_cuda.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json({"error": "Ruta no encontrada"}, status=404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/api/analyze":
                res = copiloto.analizar_reporte(
                    alerta_id="WEB-UNAP-CUDA-LIVE",
                    fuente="Dashboard-SOC-UNAP-CUDA",
                    texto_crudo=body.get("texto", ""),
                )
                self._send_json(res)
            elif self.path == "/api/search":
                res = copiloto.motor_busqueda.buscar(body.get("consulta", ""), top_k=3)
                self._send_json({"resultados": res})
            elif self.path == "/api/chat":
                res = copiloto.responder_chatbot_soc(body.get("consulta", ""))
                self._send_json(res)
            else:
                self._send_json({"error": "Endpoint no encontrado"}, status=404)

        def log_message(self, format: str, *args) -> None:
            return

    server = HTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[UNAP-CyberNLP CUDA] Servidor detenido.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dashboard SOC UNAP acelerado por CUDA.")
    parser.add_argument("--port", type=int, default=8086)
    parser.add_argument("--no-st", action="store_true", help="Desactiva Sentence-Transformers (usa LSA offline).")
    parser.add_argument("--enable-llm", action="store_true", help="Activa Qwen2.5-1.5B-Instruct FP16 en CUDA (~3.2 GB VRAM).")
    args = parser.parse_args()
    iniciar_servidor_cuda(port=args.port, usar_st=not args.no_st, habilitar_llm=args.enable_llm)
