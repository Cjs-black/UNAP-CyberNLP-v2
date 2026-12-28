# Documentación del Conjunto de Datos — UNAP-CyberNLP v2.0

**Proyecto:** *Sistema Integrador de PLN Basado en Transformers Multilingües, CNN-BiLSTM y Copiloto Generativo (RAG + LLM) para Análisis OSINT y Mapeo Automatizado a MITRE ATT&CK en la UNAP*  
**Curso:** Procesamiento de Lenguaje Natural (`SIS321 — Grupo A`, Periodo 2026-II)  
**Institución:** Universidad Nacional del Altiplano (UNAP — Puno, Perú)  
**Autores:** Carlos Javier Rosales Arocutipa · Carlos Andres Ticona Mamani  
**Docente:** Prof. Ubaldo Allca Mamani

---

## 1. Archivos Exportados

| Archivo | Formato | Registros | Descripción |
| :--- | :---: | :---: | :--- |
| `corpus_osint_unap_240.csv` | CSV (UTF-8) | 240 | Corpus principal bilingüe (EN/ES) libre de *data leakage* para entrenamiento y Validación Cruzada $K=5$. |
| `corpus_osint_unap_240.json` | JSON (UTF-8) | 240 | Versión estructurada del corpus principal de 240 reportes OSINT únicos. |
| `stress_test_32.csv` | CSV (UTF-8) | 32 | Conjunto independiente de prueba de estrés (*out-of-distribution*) con casos difíciles y PII incrustado. |
| `stress_test_32.json` | JSON (UTF-8) | 32 | Versión JSON del conjunto de prueba de estrés de 32 casos. |
| `catalogo_mitre_unap.json` | JSON (UTF-8) | 8 técnicas | Base de conocimiento MITRE ATT&CK Enterprise (v15/v16) vinculada a activos críticos UNAP y *playbooks* RAG. |

Todos los archivos se generan de manera reproducible ejecutando:

```bash
python scripts/exportar_datos.py
```

o automáticamente al correr el experimento principal (`python run_local_experiments.py`).

---

## 2. Origen Curado y Control Estricto de *Data Leakage*

El prototipo inicial (**v1.0**) multiplicaba 24 plantillas por 6 prefijos y 5 sufijos (720 registros), lo que provocaba fuga de datos (*data leakage*) entre entrenamiento y prueba ($F_1 = 1{,}0000$ artificial; caída real a $0{,}8932 \pm 0{,}1550$ bajo `GroupKFold`).

Para remediar esta falla metodológica en **UNAP-CyberNLP v2.0**, el corpus fue curado manualmente por los autores sin duplicación ni multiplicación cartesiana:

- **Unicidad verificada:** 240 reportes OSINT genuinamente distintos (**30 por técnica × 8 técnicas**), con intersección vacía (`0` textos compartidos) frente a los 32 casos de prueba de estrés.
- **Cobertura bilingüe (EN / ES):**
  - **Corpus principal (240):** **144 reportes en inglés (60%)** inspirados en boletines técnicos de CISA, NVD/CVE, CERT-CC, CERT-EU y fuentes CTI; y **96 reportes en español (40%)** inspirados en alertas de PeCERT (CSIRT Perú), INCIBE-CERT, CSIRT Américas y escenarios institucionales del CSIRT-UNAP.
  - **Prueba de estrés (32):** **16 casos en inglés (50%)** y **16 casos en español (50%)** (4 por técnica), incorporando paráfrasis novedosas, casos fronterizos entre tácticas vecinas y datos personales ficticios (correos `@unap.edu.pe`, DNI e IPs privadas RFC 1918) para validar simultáneamente generalización y redacción PII conforme a la **Ley N.° 29733 (Perú)**.

---

## 3. Esquema de Columnas (CSV y JSON)

Tanto `corpus_osint_unap_240.*` como `stress_test_32.*` comparten el siguiente esquema normalizado:

| Columna | Tipo | Descripción |
| :--- | :--- | :--- |
| `alerta_id` | `string` | Identificador único del reporte (`OSINT-UNAP-U2-0001`..`0240` o `STRESS-UNAP-001`..`032`). |
| `fuente` | `string` | Agencia o canal OSINT de referencia (ej. `CISA-AA24`, `NVD-CVE`, `PeCERT-PE`, `INCIBE-CERT`, `CSIRT-UNAP`). |
| `idioma` | `string` | Idioma del boletín: `EN` (inglés) o `ES` (español). |
| `etiqueta_mitre` | `string` | Código objetivo de técnica MITRE ATT&CK (`T1190`, `T1059`, `T1566`, `T1110`, `T1068`, `T1021`, `T1041`, `T1486`). |
| `tactica_mitre` | `string` | Táctica MITRE ATT&CK asociada (ej. `Initial Access (TA0001)`, `Impact (TA0040)`). |
| `tecnica_mitre` | `string` | Nombre oficial completo de la técnica MITRE ATT&CK. |
| `severidad_base` | `string` | Nivel de severidad institucional (`CRÍTICA`, `ALTA`, `MEDIA-ALTA`). |
| `texto_crudo` | `string` | Texto original del reporte (incluye ruido HTML/firmas y PII ficticio en casos de prueba). |
| `texto_sanitizado` | `string` | Texto tras limpieza HTML y anonimización determinista de PII conforme a la Ley N.° 29733 (`[REDACTED_EMAIL]`, `[REDACTED_ID]`, `[REDACTED_INTERNAL_IP]`, `[REDACTED_SECRET]`). |

---

## 4. Distribución por Técnica MITRE ATT&CK

| ID | Táctica MITRE | Corpus (240) | EN / ES | Estrés (32) | Activo UNAP Asociado |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **T1190** | Initial Access (`TA0001`) | 30 | 18 / 12 | 4 | Portal Web Institucional (Apache/Nginx) y APIs Públicas |
| **T1059** | Execution (`TA0002`) | 30 | 18 / 12 | 4 | Servidores de Aulas Virtuales (Moodle) y Backend Académico |
| **T1566** | Initial Access (`TA0001`) | 30 | 18 / 12 | 4 | Plataforma de Matrícula, Intranet y Correo `@unap.edu.pe` |
| **T1110** | Credential Access (`TA0006`) | 30 | 18 / 12 | 4 | Redes de Facultades, VPN, LDAP y SSH de Laboratorios |
| **T1068** | Privilege Escalation (`TA0004`) | 30 | 18 / 12 | 4 | Servidores del Centro de Cómputo y Active Directory |
| **T1021** | Lateral Movement (`TA0008`) | 30 | 18 / 12 | 4 | Red Troncal entre Facultades y Servidores de BD |
| **T1041** | Exfiltration (`TA0010`) | 30 | 18 / 12 | 4 | Repositorio de Investigación, Notas y Datos Ley 29733 |
| **T1486** | Impact (`TA0040`) | 30 | 18 / 12 | 4 | Servidores de Respaldo, ERP Universitario y SIAF |
| **Total** | **6 Tácticas MITRE** | **240** | **144 / 96** | **32** | **Infraestructura Crítica UNAP (Puno, Perú)** |

---

## 5. Estructura de `catalogo_mitre_unap.json`

Cada entrada en `tecnicas.<ID>` contiene: `id_tecnica`, `tactica`, `tecnica`, `subtecnica`, `severidad_base`, `activo_afectado_unap`, `mitigacion_id`, `mitigacion_sugerida`, `descripcion_tactica`, `playbook_respuesta` (4 pasos operativos UNAP) e `indicadores_deteccion`. Esta base alimenta directamente el motor de Búsqueda Semántica (`src/semantic_rag_llm.py`) y el Copiloto Generativo RAG + LLM.

> **Nota ética y de privacidad:** Todos los correos, números de DNI, códigos de estudiante, credenciales y direcciones IP internas incluidos en los casos de prueba son **estrictamente ficticios** y fueron diseñados únicamente para verificar el funcionamiento del módulo de anonimización (`src/privacy_ie.py`) conforme a la Ley N.° 29733 del Perú.
