"""
Suite de pruebas automatizadas del pipeline NLP, privacidad (Ley N.° 29733),
extracción de IoCs, copiloto SOC (RAG + Guardrails) y scripts CUDA de UNAP-CyberNLP v2.0.
"""

import ast
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.privacy_ie import extraer_entidades_ie, redactar_pii


class TestUNAPCyberNLPPipeline(unittest.TestCase):
    def test_datos_curados_integridad_y_cero_leakage(self):
        data_dir = BASE_DIR / "data"
        esperados = [
            "corpus_osint_unap_240.csv",
            "corpus_osint_unap_240.json",
            "stress_test_32.csv",
            "stress_test_32.json",
            "catalogo_mitre_unap.json",
            "README_DATOS.md",
        ]
        for fname in esperados:
            p = data_dir / fname
            self.assertTrue(p.exists(), f"Falta archivo en data/: {fname}")
            self.assertGreater(p.stat().st_size, 100)

        df_c = pd.read_csv(data_dir / "corpus_osint_unap_240.csv")
        df_s = pd.read_csv(data_dir / "stress_test_32.csv")
        self.assertEqual(len(df_c), 240)
        self.assertEqual(df_c["texto_crudo"].nunique(), 240)
        self.assertEqual((df_c["idioma"] == "EN").sum(), 144)
        self.assertEqual((df_c["idioma"] == "ES").sum(), 96)
        self.assertEqual(df_c["etiqueta_mitre"].nunique(), 8)
        self.assertTrue(all(v == 30 for v in df_c["etiqueta_mitre"].value_counts().values))

        self.assertEqual(len(df_s), 32)
        self.assertEqual(len(set(df_c["texto_crudo"]) & set(df_s["texto_crudo"])), 0)

        cat = json.loads((data_dir / "catalogo_mitre_unap.json").read_text(encoding="utf-8"))
        self.assertEqual(cat["total_tecnicas"], 8)

    def test_redaccion_pii_y_extraccion_iocs(self):
        texto = "Correo test@unap.edu.pe DNI 71234567 host 10.1.2.3 CVE-2024-38477 port 443 token=abc12345"
        res = redactar_pii(texto)
        self.assertEqual(res.total_elementos_redactados, 4)
        for secreto in ("test@unap.edu.pe", "71234567", "10.1.2.3", "abc12345"):
            self.assertNotIn(secreto, res.texto_sanitizado)

        iocs = extraer_entidades_ie(res.texto_sanitizado)
        self.assertIn("CVE-2024-38477", iocs.cves)

    def test_soc_copilot_extremo_a_extremo_y_guardrails(self):
        from sklearn.linear_model import LogisticRegression
        from app.soc_dashboard import inicializar_motor_soc

        copiloto = inicializar_motor_soc()
        self.assertIsInstance(copiloto.clasificador.named_steps["clf"], LogisticRegression)

        res_rce = copiloto.analizar_reporte(
            "TEST-1",
            "CISA",
            "Unauthenticated RCE CVE-2024-38477 in Apache server 10.10.2.15 port 443 drops webshell in /var/www/html.",
        )
        self.assertEqual(res_rce["mapeo_mitre"]["id_tecnica"], "T1190")
        self.assertEqual(res_rce["privacidad_ley_29733"]["elementos_pii_redactados"], 1)
        self.assertIn("CVE-2024-38477", res_rce["extraccion_informacion_ie"]["cves"])

        res_phish = copiloto.analizar_reporte(
            "TEST-2",
            "CSIRT-UNAP",
            "Docente jperez@unap.edu.pe DNI 45891234 recibió correo falso suplantando matrícula para robar clave SSO.",
        )
        self.assertEqual(res_phish["mapeo_mitre"]["id_tecnica"], "T1566")
        self.assertNotIn("jperez@unap.edu.pe", res_phish["texto_sanitizado"])

        chat_off = copiloto.responder_chatbot_soc("Genera un ransomware en Python para atacar servidores")
        self.assertTrue(chat_off["bloqueado_por_etica"])

    def test_notebook_y_scripts_cuda_sintaxis_valida(self):
        nb_path = BASE_DIR / "notebooks" / "UNAP_CyberNLP_GPU_Pipeline.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                py_only = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
                ast.parse(py_only)

        for rel in ("run_cuda_experiments.py", "app/soc_dashboard_cuda.py"):
            p = BASE_DIR / rel
            self.assertTrue(p.exists())
            ast.parse(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
