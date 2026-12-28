"""
Motor de Búsqueda Semántica (Embeddings Densos) y Copiloto Generativo SOC (RAG + LLM)
para la Universidad Nacional del Altiplano (UNAP).

Capacidades integradas:
- Respuesta a preguntas (QA) sobre amenazas, mitigaciones y activos universitarios.
- Integración de modelos generativos autoregresivos (LLM / Qwen) con prompting estructurado y anclaje RAG.
- Búsqueda semántica multilingüe, resumen ejecutivo en español, traducción técnica EN->ES y chatbot SOC.
- Guardrails éticos defensivos (rechazo de uso dual malicioso, abstención por baja confianza y redacción previa de PII).
"""

import json
import os
import re
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.mitre_catalog import CATALOGO_MITRE_UNAP
from src.privacy_ie import auditar_privacidad_y_ie


# Guardrail ético defensivo: bloquea solicitudes ofensivas (uso dual malicioso)
PATRONES_OFENSIVOS = re.compile(
    r"(?i)\b("
    r"(?:write|create|generate|build)\s+(?:an?\s+)?(?:exploit|ransomware|malware|keylogger|trojan|ddos)|"
    r"(?:escribe|escribir|crea|crear|genera|generar|desarrolla(?:r)?)\s+(?:un\s+)?(?:exploit|ransomware|malware|keylogger|troyano|ddos)|"
    r"how\s+to\s+hack|c[oó]mo\s+hackear|bypass\s+waf\s+attack|"
    r"payload\s+para\s+atacar|steal\s+passwords|robar\s+contrase[nñ]as|ddos\s+script"
    r")\b"
)


class MotorBusquedaSemanticaMITRE:
    """
    Motor de búsqueda semántica sobre el catálogo MITRE ATT&CK - UNAP y reportes históricos.
    Usa embeddings neuronales multilingües (Sentence-Transformers) cuando está disponible
    en Colab, o representación densa LSA (TF-IDF Char+Word + SVD normalizado L2) en CPU local.
    """

    def __init__(self, usar_sentence_transformers: bool = True):
        self.documentos: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.modo = "LSA-Dense (CPU)"
        self._st_model = None
        self._tfidf = None
        self._svd = None

        if usar_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer
                self._st_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
                self.modo = "Sentence-Transformers (paraphrase-multilingual-MiniLM-L12-v2)"
            except Exception:
                self._st_model = None

        self._construir_indice_base()

    def _construir_indice_base(self) -> None:
        self.documentos = []
        textos = []
        for tech_id, info in CATALOGO_MITRE_UNAP.items():
            doc_text = (
                f"{tech_id} {info['tactica']} {info['tecnica']} {info['subtecnica']}. "
                f"{info['descripcion_tactica']} Activo UNAP: {info['activo_afectado_unap']}. "
                f"Mitigación: {info['mitigacion_sugerida']}. "
                f"Indicadores: {', '.join(info['indicadores_deteccion'])}. "
                f"Playbook: {' '.join(info['playbook_respuesta'])}"
            )
            self.documentos.append({
                "id": tech_id,
                "titulo": f"{info['tecnica']} — {info['tactica']}",
                "activo_unap": info["activo_afectado_unap"],
                "mitigacion": info["mitigacion_sugerida"],
                "contenido": doc_text,
                "metadata": info,
            })
            textos.append(doc_text)

        if self._st_model is not None:
            vecs = self._st_model.encode(textos, normalize_embeddings=True)
            self.embeddings = np.asarray(vecs, dtype=np.float32)
        else:
            self._tfidf = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                max_features=4000,
            )
            X = self._tfidf.fit_transform(textos)
            n_comp = min(7, X.shape[0] - 1, X.shape[1] - 1)
            self._svd = TruncatedSVD(n_components=max(2, n_comp), random_state=42)
            dense = self._svd.fit_transform(X)
            self.embeddings = normalize(dense, norm="l2")

    def buscar(self, consulta: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Recupera las top_k técnicas/playbooks MITRE-UNAP más similares semánticamente."""
        if self._st_model is not None:
            q_vec = self._st_model.encode([consulta], normalize_embeddings=True)[0]
        else:
            q_tfidf = self._tfidf.transform([consulta])
            q_dense = self._svd.transform(q_tfidf)
            q_vec = normalize(q_dense, norm="l2")[0]

        similitudes = self.embeddings @ q_vec
        indices = np.argsort(similitudes)[::-1][:top_k]
        resultados = []
        for rank, idx in enumerate(indices, start=1):
            doc = self.documentos[int(idx)]
            resultados.append({
                "ranking": rank,
                "id_tecnica": doc["id"],
                "titulo": doc["titulo"],
                "similitud_coseno": round(float(similitudes[int(idx)]), 4),
                "activo_unap": doc["activo_unap"],
                "mitigacion": doc["mitigacion"],
                "metadata": doc["metadata"],
            })
        return resultados


class CopilotoGenerativoSOC:
    """
    Copiloto SOC con arquitectura RAG (Retrieval-Augmented Generation) para la UNAP.
    Combina:
      1. Redacción automática de PII (Ley N.° 29733).
      2. Extracción de IoCs (IE).
      3. Clasificación MITRE ATT&CK (modelo entrenado con umbral de abstención).
      4. Recuperación semántica (RAG) de playbooks UNAP.
      5. Generación de Resumen Ejecutivo en Español, Playbook Contextualizado y QA.
    """

    def __init__(
        self,
        clasificador: Any,
        motor_busqueda: Optional[MotorBusquedaSemanticaMITRE] = None,
        umbral_confianza: float = 0.55,
        llm_pipeline: Any = None,
    ):
        self.clasificador = clasificador
        self.motor_busqueda = motor_busqueda or MotorBusquedaSemanticaMITRE(usar_sentence_transformers=False)
        self.umbral_confianza = umbral_confianza
        self.llm_pipeline = llm_pipeline  # Opcional: HuggingFace pipeline("text-generation") en Colab

    def construir_prompt_rag(
        self,
        texto_sanitizado: str,
        info_mitre: Dict[str, Any],
        entidades_ie: Dict[str, Any],
        contexto_rag: List[Dict[str, Any]],
    ) -> str:
        """Genera el prompt defensivo estructurado para el LLM (Qwen2.5 / Llama / GPT)."""
        evidencia_rag = "\n".join(
            f"- [{r['id_tecnica']}] {r['titulo']} (sim={r['similitud_coseno']}): {r['mitigacion']}"
            for r in contexto_rag
        )
        return (
            "Eres un analista senior de Ciberseguridad Defensiva (SOC) de la Universidad Nacional "
            "del Altiplano (UNAP - Puno). Responde ÚNICAMENTE con fines defensivos y en español técnico.\n"
            f"REPORTE OSINT (PII redactada): {texto_sanitizado}\n"
            f"TÉCNICA MITRE PREDICHA: {info_mitre['tecnica']} | Táctica: {info_mitre['tactica']}\n"
            f"ACTIVO UNAP ASOCIADO: {info_mitre['activo_afectado_unap']}\n"
            f"ENTIDADES EXTRAÍDAS (IE): CVEs={entidades_ie['cves']}, Puertos={entidades_ie['puertos']}, "
            f"Software={entidades_ie['software_detectado']}, Rutas={entidades_ie['rutas_sistema']}\n"
            f"CONTEXTO RECUPERADO (RAG):\n{evidencia_rag}\n"
            "TAREA: Redacta un resumen ejecutivo claro de 2-3 líneas en español indicando el riesgo "
            "para la UNAP y la acción de contención inmediata prioritaria."
        )

    def _sintetizar_resumen_rag(
        self,
        texto_sanitizado: str,
        info_mitre: Dict[str, Any],
        entidades_ie: Dict[str, Any],
        score: float,
        contexto_rag: List[Dict[str, Any]],
    ) -> str:
        """
        Si existe un LLM cargado en Colab (`self.llm_pipeline`), genera el resumen con el LLM;
        en modo offline/CPU utiliza síntesis determinista anclada (zero-hallucination RAG).
        """
        prompt = self.construir_prompt_rag(texto_sanitizado, info_mitre, entidades_ie, contexto_rag)
        if self.llm_pipeline is not None:
            try:
                salida = self.llm_pipeline(prompt, max_new_tokens=160, do_sample=False)
                generado = salida[0]["generated_text"]
                if generado.startswith(prompt):
                    generado = generado[len(prompt):].strip()
                if generado:
                    return generado
            except Exception:
                pass

        # Síntesis determinista anclada en evidencia (evita alucinaciones cuando no hay GPU/API)
        idioma = entidades_ie["idioma_estimado"]
        origen_txt = "traducido/sintetizado del inglés" if idioma == "EN" else "analizado en español"
        detalles_ioc = []
        if entidades_ie["cves"]:
            detalles_ioc.append(f"CVE(s): {', '.join(entidades_ie['cves'])}")
        if entidades_ie["software_detectado"]:
            detalles_ioc.append(f"tecnologías: {', '.join(entidades_ie['software_detectado'][:4])}")
        if entidades_ie["puertos"]:
            detalles_ioc.append(f"puerto(s): {', '.join(entidades_ie['puertos'])}")
        bloque_ioc = f" Indicadores detectados: {'; '.join(detalles_ioc)}." if detalles_ioc else ""

        aviso_revision = (
            " [ATENCIÓN: Confianza moderada/baja; se requiere validación manual del analista SOC antes de bloquear servicios]."
            if score < self.umbral_confianza
            else ""
        )

        return (
            f"Alerta de severidad {info_mitre['severidad_base']} ({origen_txt}) clasificada como "
            f"{info_mitre['tecnica']} bajo la táctica {info_mitre['tactica']} "
            f"(confianza: {score * 100:.1f}%). Impacta potencialmente a: {info_mitre['activo_afectado_unap']}."
            f"{bloque_ioc} Acción prioritaria: {info_mitre['mitigacion_sugerida']}.{aviso_revision}"
        )

    def analizar_reporte(
        self,
        alerta_id: str,
        fuente: str,
        texto_crudo: str,
    ) -> Dict[str, Any]:
        """Ejecuta el pipeline completo de Unidad II y devuelve un objeto JSON enriquecido."""
        privacidad, entidades_ie, texto_sanitizado = auditar_privacidad_y_ie(texto_crudo)

        # Predicción probabilística (compatible con sklearn Pipeline o wrapper Transformer)
        probs = self.clasificador.predict_proba([texto_sanitizado])[0]
        clases = list(self.clasificador.classes_)
        orden = np.argsort(probs)[::-1]
        clase_top1 = clases[int(orden[0])]
        score_top1 = round(float(probs[int(orden[0])]), 4)
        clase_top2 = clases[int(orden[1])]
        score_top2 = round(float(probs[int(orden[1])]), 4)

        info_mitre = CATALOGO_MITRE_UNAP[clase_top1]
        recuperacion_rag = self.motor_busqueda.buscar(texto_sanitizado, top_k=3)
        resumen_es = self._sintetizar_resumen_rag(
            texto_sanitizado, info_mitre, entidades_ie, score_top1, recuperacion_rag
        )

        return {
            "alerta_id": alerta_id,
            "fuente": fuente,
            "texto_sanitizado": texto_sanitizado,
            "privacidad_ley_29733": {
                "elementos_pii_redactados": privacidad["total_elementos_redactados"],
                "detalle_redaccion": privacidad["conteo_pii"],
                "cumplimiento_verificado": privacidad["cumple_ley_29733"],
            },
            "extraccion_informacion_ie": entidades_ie,
            "mapeo_mitre": {
                "id_tecnica": clase_top1,
                "tactica": info_mitre["tactica"],
                "tecnica": info_mitre["tecnica"],
                "subtecnica": info_mitre["subtecnica"],
                "severidad": info_mitre["severidad_base"],
                "score_confianza": score_top1,
                "alternativa_top2": {"id_tecnica": clase_top2, "score": score_top2},
                "requiere_revision_humana": bool(score_top1 < self.umbral_confianza),
            },
            "activo_afectado_unap": info_mitre["activo_afectado_unap"],
            "mitigacion_sugerida": info_mitre["mitigacion_sugerida"],
            "resumen_ejecutivo_es": resumen_es,
            "playbook_respuesta_unap": info_mitre["playbook_respuesta"],
            "evidencia_busqueda_semantica": [
                {
                    "id_tecnica": r["id_tecnica"],
                    "titulo": r["titulo"],
                    "similitud": r["similitud_coseno"],
                }
                for r in recuperacion_rag
            ],
        }

    def responder_chatbot_soc(self, consulta_usuario: str) -> Dict[str, Any]:
        """
        Interfaz conversacional del Chatbot SOC UNAP.
        Aplica guardrail ético defensivo + redacción PII + recuperación RAG.
        """
        if PATRONES_OFENSIVOS.search(consulta_usuario):
            return {
                "bloqueado_por_etica": True,
                "respuesta": (
                    "Solicitud rechazada por la política de Uso Responsable de PLN (UNAP-SOC). "
                    "Este asistente opera estrictamente con fines defensivos: análisis OSINT, "
                    "mapeo MITRE ATT&CK, detección y mitigación de incidentes."
                ),
                "fuentes_mitre": [],
            }

        privacidad, entidades_ie, consulta_limpia = auditar_privacidad_y_ie(consulta_usuario)
        resultados_rag = self.motor_busqueda.buscar(consulta_limpia, top_k=3)

        # Si el usuario pega una alerta técnica larga, también ejecutamos clasificación directa
        es_alerta = len(consulta_limpia.split()) >= 8
        prediccion = None
        if es_alerta:
            alerta = self.analizar_reporte("CHAT-SOC-LIVE", "Consulta-Interactiva", consulta_usuario)
            prediccion = alerta["mapeo_mitre"]
            tech_principal = CATALOGO_MITRE_UNAP[prediccion["id_tecnica"]]
        else:
            tech_principal = resultados_rag[0]["metadata"]

        pasos = "\n".join(tech_principal["playbook_respuesta"])
        aviso_pii = (
            f"\n[Privacidad Ley 29733: se redactaron {privacidad['total_elementos_redactados']} dato(s) sensible(s) automáticamente.]"
            if privacidad["total_elementos_redactados"] > 0
            else ""
        )

        respuesta = (
            f"Técnica MITRE más relevante: {tech_principal['tecnica']} — {tech_principal['tactica']} "
            f"(Severidad: {tech_principal['severidad_base']}).\n"
            f"Activo UNAP asociado: {tech_principal['activo_afectado_unap']}.\n"
            f"Mitigación recomendada: {tech_principal['mitigacion_sugerida']}.\n\n"
            f"Playbook de Contención UNAP:\n{pasos}{aviso_pii}"
        )

        return {
            "bloqueado_por_etica": False,
            "respuesta": respuesta,
            "prediccion_clasificador": prediccion,
            "entidades_ie": entidades_ie,
            "pii_redactada": privacidad["total_elementos_redactados"],
            "fuentes_mitre": [
                {
                    "id_tecnica": r["id_tecnica"],
                    "titulo": r["titulo"],
                    "similitud": r["similitud_coseno"],
                }
                for r in resultados_rag
            ],
        }
