"""
Modelos Comparativos de PLN para Mapeo OSINT -> MITRE ATT&CK (UNAP-CyberNLP v2.0).

Incluye:
1. Baseline Inicial (v1.0): TF-IDF (word 1-2) + MLP (128, 64)
2. MLP Regularizado (v2.0): TF-IDF (word+char) + MLP Regularizado (Early Stopping + L2)
3. Modelo Lineal Multilingüe (v2.0): FeatureUnion(Word + Char n-gramas) + LogisticRegression L2
4. Modelo Profundo Secuencial Híbrido: CNN-BiLSTM con Atención Aditiva (PyTorch)
5. Modelos Transformer Pre-entrenados: Fine-tuning de
   DistilBERT Multilingüe (distilbert-base-multilingual-cased) y XLM-RoBERTa (xlm-roberta-base).
"""

from typing import Dict, Any, Optional, List
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC


# =============================================================================
# A. MODELOS CLÁSICOS / BASELINES (EJECUTABLES EN CPU LOCAL Y COLAB)
# =============================================================================

def crear_modelo_u1_mlp(alpha: float = 1e-4, max_iter: int = 300, seed: int = 42) -> Pipeline:
    """Reproduce exactamente el modelo del prototipo inicial v1.0 (TF-IDF + MLP 128-64)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2500, sublinear_tf=True)),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=alpha,
            max_iter=max_iter,
            random_state=seed,
        )),
    ])


def crear_modelo_multilingue_charword_lr(C: float = 3.0, seed: int = 42) -> Pipeline:
    """
    Baseline multilingüe optimizado que combina n-gramas de palabras (1,2) y
    subpalabras/caracteres (3,5) para capturar morfología bilingüe EN/ES y tokens
    técnicos (CVEs, rutas, flags) con regularización L2.
    """
    extractor = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", extractor),
        ("clf", LogisticRegression(C=C, max_iter=1000, random_state=seed)),
    ])


def crear_modelo_multilingue_svm_calibrado(C: float = 1.0, seed: int = 42) -> Pipeline:
    """SVM lineal regularizado con calibración probabilística (Platt Scaling)."""
    extractor = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", extractor),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=C, random_state=seed),
            cv=3,
            method="sigmoid",
        )),
    ])


def crear_modelo_mlp_regularizado(
    alpha: float = 1e-2,
    early_stopping: bool = True,
    seed: int = 42,
) -> Pipeline:
    """Variante regularizada del MLP con L2 y parada temprana para estudio de ablación."""
    extractor = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=3500, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=5000, sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", extractor),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=alpha,
            early_stopping=early_stopping,
            validation_fraction=0.15,
            n_iter_no_change=12,
            max_iter=300,
            random_state=seed,
        )),
    ])


# =============================================================================
# B. MODELOS PROFUNDOS: CNN-BiLSTM + ATENCIÓN Y TRANSFORMERS MULTILINGÜES
#    (Definidos con PyTorch y HuggingFace; se activan automáticamente en Colab GPU)
# =============================================================================

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class CNNBiLSTMAttentionClassifier(nn.Module):
        """
        Arquitectura híbrida CNN-BiLSTM con mecanismo de atención aditiva.
        - Conv1D extrae patrones locales de n-gramas técnicos (ej. 'cve 2024', 'port 22', 'vssadmin').
        - BiLSTM captura dependencias secuenciales bidireccionales en el reporte OSINT.
        - Capa de Atención asigna pesos interpretables a los tokens tácticos más relevantes.
        """
        def __init__(
            self,
            vocab_size: int,
            num_classes: int = 8,
            embed_dim: int = 128,
            conv_filters: int = 128,
            lstm_hidden: int = 128,
            dropout: float = 0.35,
        ):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.conv1d = nn.Conv1d(embed_dim, conv_filters, kernel_size=3, padding=1)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.bilstm = nn.LSTM(
                input_size=conv_filters,
                hidden_size=lstm_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            # Atención aditiva (Bahdanau-style pooling)
            self.attn_proj = nn.Linear(lstm_hidden * 2, 1)
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(lstm_hidden * 2, num_classes),
            )

        def forward(self, input_ids, attention_mask=None):
            x = self.embedding(input_ids)               # (B, L, E)
            x = x.transpose(1, 2)                       # (B, E, L)
            x = self.dropout(self.relu(self.conv1d(x))) # (B, C, L)
            x = x.transpose(1, 2)                       # (B, L, C)
            h, _ = self.bilstm(x)                       # (B, L, 2H)

            scores = self.attn_proj(h).squeeze(-1)      # (B, L)
            if attention_mask is not None:
                scores = scores.masked_fill(attention_mask == 0, -1e9)
            attn_weights = torch.softmax(scores, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), h).squeeze(1)  # (B, 2H)
            logits = self.classifier(context)
            return logits, attn_weights


CONFIGURACIONES_TRANSFORMER: Dict[str, Dict[str, Any]] = {
    "distilbert_multilingue": {
        "checkpoint": "distilbert-base-multilingual-cased",
        "descripcion": "DistilBERT Multilingüe (6 capas, 134M params) — balance óptimo velocidad/precisión EN-ES",
        "max_length": 160,
        "learning_rate": 3e-5,
        "weight_decay": 0.01,
        "epochs": 6,
        "batch_size": 16,
    },
    "xlm_roberta": {
        "checkpoint": "xlm-roberta-base",
        "descripcion": "XLM-RoBERTa Base (12 capas, 278M params) — máxima comprensión semántica multilingüe EN-ES",
        "max_length": 160,
        "learning_rate": 2e-5,
        "weight_decay": 0.02,
        "epochs": 6,
        "batch_size": 16,
    },
}
