"""
UNAP-CyberNLP v2.0 — Suite Experimental Acelerada por CUDA (GPU Local / Colab)
==============================================================================
Entrena y evalúa en GPU NVIDIA (optimizado para 6 GB VRAM como RTX 2060 Max-Q
y compatible con GPU T4 16 GB) usando Precisión Mixta Automática (FP16 AMP) y
acumulación de gradientes:
  1. CNN-BiLSTM con Atención Aditiva (PyTorch) — CV 5-Fold + Estrés
  2. DistilBERT Multilingüe (distilbert-base-multilingual-cased) — CV 5-Fold + Estrés
  3. XLM-RoBERTa Base (xlm-roberta-base) — CV 5-Fold + Estrés
  4. (Opcional --run-llm) Búsqueda Semántica MiniLM-L12-v2 + LLM Qwen2.5-1.5B-Instruct FP16

Salida generada:
  - reports/resultados_gpu_colab.json  (compatible con scripts/importar_resultados_gpu.py)
  - reports/figures/fig6_confusion_matrix_xlmr_cuda.png (300 DPI)
  - models/xlmr_unap_mitre/ (si se activa --save-model)

Ejemplos de uso:
  # Suite completa en CUDA + sincronización automática de PDF/LaTeX/PPTX:
  .venv-cuda\\Scripts\\python.exe run_cuda_experiments.py --save-model --sync-reports

  # Prueba rápida CUDA solo con CNN-BiLSTM (~10 segundos, sin descargas):
  .venv-cuda\\Scripts\\python.exe run_cuda_experiments.py --only-cnn

  # Incluir prueba en vivo del LLM generativo Qwen2.5-1.5B-Instruct FP16:
  .venv-cuda\\Scripts\\python.exe run_cuda_experiments.py --save-model --run-llm --sync-reports
"""

import argparse
import gc
import json
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.dataset_builder import construir_corpus_osint_u2, construir_dataset_estres_no_visto
from src.mitre_catalog import CATALOGO_MITRE_UNAP, CLASES_MITRE
from src.privacy_ie import auditar_privacidad_y_ie, limpiar_html_y_firmas, redactar_pii

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:
    raise SystemExit(
        "[ERROR] PyTorch con CUDA no está instalado en este intérprete.\n"
        "Ejecuta primero: powershell -ExecutionPolicy Bypass -File scripts/setup_cuda.ps1\n"
        "Y luego corre:   .venv-cuda\\Scripts\\python.exe run_cuda_experiments.py"
    ) from exc

from src.models_benchmark import CNNBiLSTMAttentionClassifier

SEED = 42
LABEL2ID = {lbl: i for i, lbl in enumerate(CLASES_MITRE)}
ID2LABEL = {i: lbl for lbl, i in LABEL2ID.items()}


def fijar_semillas(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def limpiar_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def configurar_dispositivo(forzar_cuda: bool = False) -> Tuple[torch.device, str, bool]:
    cuda_ok = torch.cuda.is_available()
    if forzar_cuda and not cuda_ok:
        raise RuntimeError(
            "Se solicitó --require-cuda pero torch.cuda.is_available() es False. "
            "Verifica la instalación de PyTorch con soporte CUDA (scripts/setup_cuda.ps1)."
        )
    device = torch.device("cuda" if cuda_ok else "cpu")
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        nombre = f"{props.name} ({vram_gb:.1f} GB VRAM, CUDA {torch.version.cuda})"
    else:
        nombre = "CPU (sin CUDA)"
    return device, nombre, cuda_ok


# =============================================================================
# 1. CNN-BiLSTM + ATENCIÓN ADITIVA (PYTORCH CUDA)
# =============================================================================

def tokenizar_simple(texto: str) -> List[str]:
    return re.findall(r"[a-záéíóúñ0-9\-/_.]+", texto.lower())


class VocabularioOSINT:
    def __init__(self, textos: np.ndarray, min_freq: int = 1):
        conteo = Counter(tok for t in textos for tok in tokenizar_simple(t))
        self.itos = ["<PAD>", "<UNK>"] + [w for w, c in conteo.items() if c >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, texto: str, max_len: int = 64) -> Tuple[List[int], List[int]]:
        ids = [self.stoi.get(tok, 1) for tok in tokenizar_simple(texto)][:max_len]
        mask = [1] * len(ids)
        pad = max_len - len(ids)
        return ids + [0] * pad, mask + [0] * pad


class SeqDataset(Dataset):
    def __init__(self, textos, labels, vocab: VocabularioOSINT, max_len: int = 64):
        self.items = [vocab.encode(t, max_len) for t in textos]
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        ids, mask = self.items[idx]
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def entrenar_fold_cnn_bilstm(
    X_tr, y_tr, X_te, y_te, device: torch.device, epochs: int = 22
) -> Tuple[np.ndarray, float, nn.Module, VocabularioOSINT]:
    vocab = VocabularioOSINT(X_tr)
    dl_tr = DataLoader(SeqDataset(X_tr, y_tr, vocab), batch_size=16, shuffle=True)
    dl_te = DataLoader(SeqDataset(X_te, y_te, vocab), batch_size=32, shuffle=False)

    model = CNNBiLSTMAttentionClassifier(
        vocab_size=len(vocab.itos), num_classes=len(CLASES_MITRE)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for ids, mask, lbl in dl_tr:
            ids, mask, lbl = ids.to(device), mask.to(device), lbl.to(device)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(ids, mask)
            loss = crit(logits, lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    preds: List[int] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for ids, mask, _ in dl_te:
            logits, _ = model(ids.to(device), mask.to(device))
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    lat_ms = ((t1 - t0) * 1000.0) / len(X_te)
    return np.array(preds), lat_ms, model, vocab


def evaluar_cnn_bilstm_cv5(
    X_all, y_all, idiomas_all, X_est, y_est, device: torch.device, epochs: int = 22
) -> Dict[str, Any]:
    print("\n[CUDA 1/3] Evaluando CNN-BiLSTM + Atención Aditiva (CV 5-Fold)...")
    fijar_semillas(SEED)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    f1s, precs, recs, lats = [], [], [], []
    oof = np.zeros_like(y_all)

    for fold, (tr_i, te_i) in enumerate(skf.split(X_all, y_all), 1):
        preds, lat, m_fold, _ = entrenar_fold_cnn_bilstm(
            X_all[tr_i], y_all[tr_i], X_all[te_i], y_all[te_i], device, epochs=epochs
        )
        oof[te_i] = preds
        f1_f = float(f1_score(y_all[te_i], preds, average="macro"))
        f1s.append(f1_f)
        precs.append(float(precision_score(y_all[te_i], preds, average="macro", zero_division=0)))
        recs.append(float(recall_score(y_all[te_i], preds, average="macro", zero_division=0)))
        lats.append(lat)
        print(f"    Fold {fold}/5 -> Macro F1 = {f1_f:.4f} | Latencia = {lat:.3f} ms/doc")
        del m_fold
        limpiar_vram()

    preds_est, _, _, _ = entrenar_fold_cnn_bilstm(X_all, y_all, X_est, y_est, device, epochs=epochs)
    limpiar_vram()

    return {
        "Modelo": "v2.0 CNN-BiLSTM + Atención",
        "CV5_Prec": round(float(np.mean(precs)), 4),
        "CV5_Rec": round(float(np.mean(recs)), 4),
        "CV5_F1_Mean": round(float(np.mean(f1s)), 4),
        "CV5_F1_Std": round(float(np.std(f1s)), 4),
        "Stress_F1": round(float(f1_score(y_est, preds_est, average="macro")), 4),
        "F1_EN": round(float(f1_score(y_all[idiomas_all == "EN"], oof[idiomas_all == "EN"], average="macro")), 4),
        "F1_ES": round(float(f1_score(y_all[idiomas_all == "ES"], oof[idiomas_all == "ES"], average="macro")), 4),
        "Latencia_ms_doc": round(float(np.mean(lats)), 4),
    }


# =============================================================================
# 2. TRANSFORMERS MULTILINGÜES (FP16 AMP + GRAD ACCUM PARA 6 GB VRAM)
# =============================================================================

class HFTextDataset(Dataset):
    def __init__(self, textos, labels, tokenizer, max_len: int = 160):
        self.enc = tokenizer(
            list(textos), truncation=True, padding=True, max_length=max_len, return_tensors="pt"
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = self.labels[idx]
        return item


def finetune_fold_transformer_cuda(
    checkpoint: str,
    X_tr,
    y_tr,
    X_te,
    y_te,
    device: torch.device,
    epochs: int = 6,
    lr: float = 3e-5,
    wd: float = 0.01,
    batch_size: int = 8,
    grad_accum: int = 2,
    use_amp: bool = True,
):
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=len(CLASES_MITRE),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    dl_tr = DataLoader(HFTextDataset(X_tr, y_tr, tokenizer), batch_size=batch_size, shuffle=True)
    dl_te = DataLoader(HFTextDataset(X_te, y_te, tokenizer), batch_size=16, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = max(1, (len(dl_tr) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    amp_active = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active)

    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(dl_tr, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=amp_active, dtype=torch.float16):
                out = model(**batch)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

    model.eval()
    preds: List[int] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in dl_te:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", enabled=amp_active, dtype=torch.float16):
                logits = model(**batch).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    lat_ms = ((t1 - t0) * 1000.0) / len(X_te)
    return np.array(preds), lat_ms, model, tokenizer


def evaluar_transformer_cv5_cuda(
    nombre: str,
    checkpoint: str,
    X_all,
    y_all,
    idiomas_all,
    X_est,
    y_est,
    device: torch.device,
    epochs: int = 6,
    lr: float = 3e-5,
    wd: float = 0.01,
    batch_size: int = 8,
    grad_accum: int = 2,
    save_dir: Path | None = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    print(f"\n>>> Fine-tuning CUDA (FP16 AMP) para {nombre} [{checkpoint}]...")
    fijar_semillas(SEED)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    f1s, precs, recs, lats = [], [], [], []
    oof = np.zeros_like(y_all)

    for fold, (tr_i, te_i) in enumerate(skf.split(X_all, y_all), 1):
        preds, lat, m_fold, _ = finetune_fold_transformer_cuda(
            checkpoint,
            X_all[tr_i],
            y_all[tr_i],
            X_all[te_i],
            y_all[te_i],
            device=device,
            epochs=epochs,
            lr=lr,
            wd=wd,
            batch_size=batch_size,
            grad_accum=grad_accum,
        )
        oof[te_i] = preds
        f1_f = float(f1_score(y_all[te_i], preds, average="macro"))
        f1s.append(f1_f)
        precs.append(float(precision_score(y_all[te_i], preds, average="macro", zero_division=0)))
        recs.append(float(recall_score(y_all[te_i], preds, average="macro", zero_division=0)))
        lats.append(lat)
        print(f"    Fold {fold}/5 -> Macro F1 = {f1_f:.4f} | Latencia = {lat:.2f} ms/doc")
        del m_fold
        limpiar_vram()

    preds_est, _, modelo_final, tok_final = finetune_fold_transformer_cuda(
        checkpoint,
        X_all,
        y_all,
        X_est,
        y_est,
        device=device,
        epochs=epochs,
        lr=lr,
        wd=wd,
        batch_size=batch_size,
        grad_accum=grad_accum,
    )
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        modelo_final.save_pretrained(save_dir)
        tok_final.save_pretrained(save_dir)
        print(f"    [OK] Checkpoint guardado en: {save_dir}")

    del modelo_final, tok_final
    limpiar_vram()

    fila = {
        "Modelo": nombre,
        "CV5_Prec": round(float(np.mean(precs)), 4),
        "CV5_Rec": round(float(np.mean(recs)), 4),
        "CV5_F1_Mean": round(float(np.mean(f1s)), 4),
        "CV5_F1_Std": round(float(np.std(f1s)), 4),
        "Stress_F1": round(float(f1_score(y_est, preds_est, average="macro")), 4),
        "F1_EN": round(float(f1_score(y_all[idiomas_all == "EN"], oof[idiomas_all == "EN"], average="macro")), 4),
        "F1_ES": round(float(f1_score(y_all[idiomas_all == "ES"], oof[idiomas_all == "ES"], average="macro")), 4),
        "Latencia_ms_doc": round(float(np.mean(lats)), 4),
    }
    return fila, confusion_matrix(y_all, oof)


def guardar_matriz_confusion_cuda(cm: np.ndarray, out_path: Path, titulo: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(CLASES_MITRE)))
    ax.set_yticks(np.arange(len(CLASES_MITRE)))
    ax.set_xticklabels(CLASES_MITRE, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(CLASES_MITRE, fontsize=9)
    ax.set_xlabel("Técnica MITRE Predicha", fontweight="bold")
    ax.set_ylabel("Técnica MITRE Real", fontweight="bold")
    ax.set_title(titulo, fontweight="bold", color="#0B3366", pad=12)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#111111",
                fontweight="bold" if cm[i, j] > 0 else "normal",
                fontsize=9.5,
            )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Matriz de confusión CUDA guardada en: {out_path}")


def prueba_llm_rag_cuda(device: torch.device) -> Dict[str, Any]:
    """Ejecuta una inferencia real de RAG (MiniLM) + Qwen2.5-1.5B-Instruct FP16 en CUDA."""
    from sentence_transformers import SentenceTransformer
    from transformers import pipeline as hf_pipeline

    print("\n[CUDA LLM] Ejecutando demo RAG (MiniLM-L12-v2) + Qwen2.5-1.5B-Instruct (FP16)...")
    st = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=str(device))
    ids = list(CATALOGO_MITRE_UNAP.keys())
    kb_texts = [
        f"{k} {v['tactica']} {v['tecnica']} {v['descripcion_tactica']} {v['activo_afectado_unap']}"
        for k, v in CATALOGO_MITRE_UNAP.items()
    ]
    kb_embs = st.encode(kb_texts, normalize_embeddings=True)

    texto_demo = (
        "URGENT CISA ALERT: Adversaries exploit unauthenticated RCE CVE-2024-38477 "
        "in Apache server 10.10.2.15 over port 443 affecting admin@unap.edu.pe."
    )
    priv, ie, sanitizado = auditar_privacidad_y_ie(texto_demo)
    q_emb = st.encode([sanitizado], normalize_embeddings=True)[0]
    sims = kb_embs @ q_emb
    top_idx = int(np.argmax(sims))
    top_id = ids[top_idx]
    info = CATALOGO_MITRE_UNAP[top_id]
    del st
    limpiar_vram()

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        llm = hf_pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", dtype=dtype, device_map="auto")
    except TypeError:
        llm = hf_pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=dtype, device_map="auto")

    mensajes = [
        {"role": "system", "content": "Eres un analista SOC defensivo de la UNAP (Puno). Responde brevemente en español técnico."},
        {"role": "user", "content": (
            f"Alerta sanitizada: {sanitizado}\n"
            f"Técnica MITRE: {info['tecnica']} | Activo UNAP: {info['activo_afectado_unap']}\n"
            "Redacta un resumen ejecutivo en español (máximo 3 líneas) con 2 acciones de contención."
        )},
    ]
    out = llm(mensajes, max_new_tokens=140, do_sample=False)
    gen = out[0]["generated_text"]
    resumen = gen[-1]["content"] if isinstance(gen, list) else str(gen)
    del llm
    limpiar_vram()

    return {
        "texto_sanitizado": sanitizado,
        "pii_redactados": priv["total_elementos_redactados"],
        "cves_ie": ie["cves"],
        "rag_top1": {"id_tecnica": top_id, "similitud": round(float(sims[top_idx]), 4)},
        "resumen_qwen25_es": resumen,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite experimental UNAP-CyberNLP v2.0 en CUDA.")
    parser.add_argument("--only-cnn", action="store_true", help="Ejecuta solo CNN-BiLSTM + Atención (rápido, sin descargas HF).")
    parser.add_argument("--save-model", action="store_true", help="Guarda el modelo XLM-RoBERTa entrenado en models/xlmr_unap_mitre/.")
    parser.add_argument("--run-llm", action="store_true", help="Ejecuta además demo en vivo con MiniLM + Qwen2.5-1.5B-Instruct FP16.")
    parser.add_argument("--sync-reports", action="store_true", help="Actualiza automáticamente Informe PDF, LaTeX y Presentación con los resultados GPU.")
    parser.add_argument("--require-cuda", action="store_true", help="Falla si CUDA no está disponible.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size por paso para Transformers (default=8, ideal para 6 GB VRAM).")
    parser.add_argument("--grad-accum", type=int, default=2, help="Pasos de acumulación de gradientes (batch efectivo = batch_size * grad_accum).")
    parser.add_argument("--epochs", type=int, default=6, help="Épocas de fine-tuning para Transformers (default=6).")
    args = parser.parse_args()

    device, entorno_gpu, cuda_ok = configurar_dispositivo(forzar_cuda=args.require_cuda)
    print("=" * 74)
    print(" UNAP-CyberNLP v2.0 — SUITE EXPERIMENTAL ACELERADA POR CUDA")
    print("=" * 74)
    print(f" Dispositivo activo : {device} | {entorno_gpu}")
    print(f" FP16 AMP activo    : {cuda_ok} | Batch={args.batch_size} x Accum={args.grad_accum}")

    df_u2 = construir_corpus_osint_u2()
    df_estres = construir_dataset_estres_no_visto()
    X_all = df_u2["texto_crudo"].apply(lambda t: redactar_pii(limpiar_html_y_firmas(t)).texto_sanitizado).values
    y_all = df_u2["etiqueta_mitre"].map(LABEL2ID).values
    idiomas_all = df_u2["idioma"].values
    X_est = df_estres["texto_crudo"].apply(lambda t: redactar_pii(limpiar_html_y_firmas(t)).texto_sanitizado).values
    y_est = df_estres["etiqueta_mitre"].map(LABEL2ID).values

    modelos_gpu: List[Dict[str, Any]] = []
    cm_xlmr = None

    fila_cnn = evaluar_cnn_bilstm_cv5(X_all, y_all, idiomas_all, X_est, y_est, device)
    modelos_gpu.append(fila_cnn)
    print("    RESUMEN CNN-BiLSTM:", fila_cnn)

    if not args.only_cnn:
        fila_distil, _ = evaluar_transformer_cv5_cuda(
            "v2.0 DistilBERT-Multilingüe",
            "distilbert-base-multilingual-cased",
            X_all, y_all, idiomas_all, X_est, y_est,
            device=device,
            epochs=args.epochs,
            lr=3e-5,
            wd=0.01,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
        )
        modelos_gpu.append(fila_distil)
        print("    RESUMEN DistilBERT:", fila_distil)

        save_dir = (BASE_DIR / "models" / "xlmr_unap_mitre") if args.save_model else None
        fila_xlmr, cm_xlmr = evaluar_transformer_cv5_cuda(
            "v2.0 XLM-RoBERTa Base",
            "xlm-roberta-base",
            X_all, y_all, idiomas_all, X_est, y_est,
            device=device,
            epochs=args.epochs,
            lr=2e-5,
            wd=0.02,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            save_dir=save_dir,
        )
        modelos_gpu.append(fila_xlmr)
        print("    RESUMEN XLM-RoBERTa:", fila_xlmr)
        guardar_matriz_confusion_cuda(
            cm_xlmr,
            BASE_DIR / "reports" / "figures" / "fig6_confusion_matrix_xlmr_cuda.png",
            f"Matriz de Confusión 8×8 — XLM-RoBERTa Base (CUDA CV 5-Fold OOF)",
        )

    demo_llm = prueba_llm_rag_cuda(device) if args.run_llm else None

    payload = {
        "proyecto": "UNAP-CyberNLP v2.0",
        "curso": "Procesamiento de Lenguaje Natural (SIS321 — Grupo A)",
        "entorno_gpu": entorno_gpu,
        "fecha_ejecucion": datetime.now().isoformat(timespec="seconds"),
        "modelos_gpu": modelos_gpu,
        "confusion_matrix_xlmr": cm_xlmr.tolist() if cm_xlmr is not None else None,
        "demo_llm_rag_cuda": demo_llm,
    }
    out_json = BASE_DIR / "reports" / "resultados_gpu_colab.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Resultados CUDA guardados en: {out_json}")

    if args.sync_reports:
        print("[SYNC] Actualizando Informe PDF, LaTeX y Presentación con métricas CUDA...")
        subprocess.run(
            [sys.executable, str(BASE_DIR / "scripts" / "importar_resultados_gpu.py"), str(out_json)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(BASE_DIR / "scripts" / "empaquetar_entrega.py")],
            check=True,
        )


if __name__ == "__main__":
    main()
