"""
Exporta los conjuntos de datos curados y el catálogo MITRE ATT&CK - UNAP
desde `src/dataset_builder.py` y `src/mitre_catalog.py` hacia `data/`
en formatos CSV y JSON listos para entrega y auditoría reproducible.

Archivos generados:
  - data/corpus_osint_unap_240.csv  y data/corpus_osint_unap_240.json
  - data/stress_test_32.csv         y data/stress_test_32.json
  - data/catalogo_mitre_unap.json
"""

import json
import sys
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.dataset_builder import (
    construir_corpus_osint_u2,
    construir_dataset_estres_no_visto,
)
from src.mitre_catalog import CATALOGO_MITRE_UNAP
from src.privacy_ie import limpiar_html_y_firmas, redactar_pii


def _enriquecer_dataframe(df):
    """Agrega metadatos MITRE y columna texto_sanitizado (Ley N.° 29733)."""
    df_out = df.copy()
    df_out["texto_sanitizado"] = df_out["texto_crudo"].apply(
        lambda t: redactar_pii(limpiar_html_y_firmas(t)).texto_sanitizado
    )
    df_out["tactica_mitre"] = df_out["etiqueta_mitre"].map(
        lambda tid: CATALOGO_MITRE_UNAP[tid]["tactica"]
    )
    df_out["tecnica_mitre"] = df_out["etiqueta_mitre"].map(
        lambda tid: CATALOGO_MITRE_UNAP[tid]["tecnica"]
    )
    df_out["severidad_base"] = df_out["etiqueta_mitre"].map(
        lambda tid: CATALOGO_MITRE_UNAP[tid]["severidad_base"]
    )
    columnas = [
        "alerta_id",
        "fuente",
        "idioma",
        "etiqueta_mitre",
        "tactica_mitre",
        "tecnica_mitre",
        "severidad_base",
        "texto_crudo",
        "texto_sanitizado",
    ]
    return df_out[columnas]


def exportar_datos_proyecto(data_dir: Path = None) -> Dict[str, str]:
    """Exporta el corpus principal (240), prueba de estrés (32) y catálogo MITRE."""
    out_dir = data_dir or (BASE_DIR / "data")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_corpus = _enriquecer_dataframe(construir_corpus_osint_u2())
    df_estres = _enriquecer_dataframe(construir_dataset_estres_no_visto())

    # Verificaciones de integridad y ausencia de duplicados (cero data leakage)
    assert len(df_corpus) == 240, f"Se esperaban 240 registros en corpus, hay {len(df_corpus)}"
    assert df_corpus["texto_crudo"].nunique() == 240, "Se detectaron textos duplicados en el corpus principal"
    assert len(df_estres) == 32, f"Se esperaban 32 casos de estrés, hay {len(df_estres)}"
    assert len(set(df_corpus["texto_crudo"]) & set(df_estres["texto_crudo"])) == 0, "Fuga detectada entre corpus y estrés"
    assert len(CATALOGO_MITRE_UNAP) == 8, f"Se esperaban 8 técnicas MITRE, hay {len(CATALOGO_MITRE_UNAP)}"

    p_corpus_csv = out_dir / "corpus_osint_unap_240.csv"
    p_corpus_json = out_dir / "corpus_osint_unap_240.json"
    p_estres_csv = out_dir / "stress_test_32.csv"
    p_estres_json = out_dir / "stress_test_32.json"
    p_mitre_json = out_dir / "catalogo_mitre_unap.json"

    df_corpus.to_csv(p_corpus_csv, index=False, encoding="utf-8")
    p_corpus_json.write_text(
        json.dumps(df_corpus.to_dict(orient="records"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    df_estres.to_csv(p_estres_csv, index=False, encoding="utf-8")
    p_estres_json.write_text(
        json.dumps(df_estres.to_dict(orient="records"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    catalogo_payload = {
        "proyecto": "UNAP-CyberNLP v2.0",
        "curso": "Procesamiento de Lenguaje Natural (SIS321 — Grupo A)",
        "estandar": "MITRE ATT&CK Enterprise v15/v16",
        "total_tecnicas": len(CATALOGO_MITRE_UNAP),
        "tecnicas": CATALOGO_MITRE_UNAP,
    }
    p_mitre_json.write_text(
        json.dumps(catalogo_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rutas = {
        "corpus_csv": str(p_corpus_csv),
        "corpus_json": str(p_corpus_json),
        "stress_csv": str(p_estres_csv),
        "stress_json": str(p_estres_json),
        "catalogo_mitre_json": str(p_mitre_json),
    }
    return rutas


def main() -> None:
    rutas = exportar_datos_proyecto()
    print("[OK] Datos exportados y verificados en data/:")
    for k, v in rutas.items():
        size = Path(v).stat().st_size
        print(f"     - {k}: {v} ({size:,} bytes)")


if __name__ == "__main__":
    main()
