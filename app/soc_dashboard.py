"""
Aplicación Web Integradora: UNAP-CyberNLP v2.0 — Copiloto SOC Inteligente
(Búsqueda Semántica, Resumen Automático, Chatbot SOC, Privacidad Ley N.° 29733
y Guardrails Éticos Defensivos).

Ejecutar localmente sin dependencias web externas:
    python app/soc_dashboard.py
Luego abrir en el navegador: http://127.0.0.1:8085
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.dataset_builder import construir_corpus_osint_u2
from src.models_benchmark import crear_modelo_multilingue_charword_lr
from src.privacy_ie import limpiar_html_y_firmas, redactar_pii
from src.semantic_rag_llm import MotorBusquedaSemanticaMITRE, CopilotoGenerativoSOC


def inicializar_motor_soc() -> CopilotoGenerativoSOC:
    df = construir_corpus_osint_u2()
    X = df["texto_crudo"].apply(lambda t: redactar_pii(limpiar_html_y_firmas(t)).texto_sanitizado).values
    y = df["etiqueta_mitre"].values
    modelo = crear_modelo_multilingue_charword_lr(C=3.0, seed=42)
    modelo.fit(X, y)
    motor_busqueda = MotorBusquedaSemanticaMITRE(usar_sentence_transformers=False)
    return CopilotoGenerativoSOC(clasificador=modelo, motor_busqueda=motor_busqueda, umbral_confianza=0.55)


HTML_DASHBOARD = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>UNAP-CyberNLP v2.0 — Copiloto SOC Inteligente (MITRE ATT&amp;CK)</title>
<style>
  :root {
    --navy: #0B3366;
    --navy-dark: #072244;
    --gold: #C89B3C;
    --bg: #F3F6FA;
    --card: #FFFFFF;
    --text: #1B2430;
    --muted: #5A6B82;
    --danger: #B23A48;
    --success: #1E7E6C;
    --border: #DCE3EE;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  header {
    background: linear-gradient(135deg, var(--navy-dark), var(--navy));
    color: #fff; padding: 18px 28px; border-bottom: 4px solid var(--gold);
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
  }
  header h1 { margin: 0; font-size: 1.35rem; letter-spacing: 0.3px; }
  header p { margin: 4px 0 0; font-size: 0.86rem; color: #D5E2F5; }
  .pill { background: rgba(200,155,60,0.2); border: 1px solid var(--gold); color: #F9E5B4;
          padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
  main { max-width: 1180px; margin: 22px auto; padding: 0 18px 40px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
  .tab-btn {
    border: 1px solid var(--border); background: #fff; color: var(--navy);
    padding: 10px 18px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.92rem;
  }
  .tab-btn.active { background: var(--navy); color: #fff; border-color: var(--navy); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 20px; margin-bottom: 16px; box-shadow: 0 2px 6px rgba(11,51,102,0.05);
  }
  h2 { margin: 0 0 10px; font-size: 1.1rem; color: var(--navy); }
  textarea, input[type="text"] {
    width: 100%; border: 1px solid #C5D0E0; border-radius: 8px; padding: 11px 13px;
    font-size: 0.94rem; color: var(--text); background: #FAFBFD;
  }
  textarea { min-height: 105px; resize: vertical; }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; align-items: center; }
  button.primary {
    background: var(--navy); color: #fff; border: none; padding: 10px 18px;
    border-radius: 8px; font-weight: 600; cursor: pointer;
  }
  button.primary:hover { background: var(--navy-dark); }
  button.sample {
    background: #EEF3FA; color: var(--navy); border: 1px solid #CFDCEE;
    padding: 6px 11px; border-radius: 6px; font-size: 0.82rem; cursor: pointer;
  }
  button.sample:hover { background: #E1EBF7; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 14px; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 6px; font-size: 0.8rem;
    font-weight: 600; margin: 2px 4px 2px 0; background: #EAF1FB; color: var(--navy);
  }
  .badge.crit { background: #FDECEC; color: var(--danger); border: 1px solid #F3C4C9; }
  .badge.ok { background: #E6F6F2; color: var(--success); border: 1px solid #B5E4D8; }
  .badge.gold { background: #FDF6E7; color: #8A6513; border: 1px solid #ECD6A3; }
  pre {
    background: #0F172A; color: #E2E8F0; padding: 14px; border-radius: 8px;
    overflow-x: auto; font-size: 0.82rem; line-height: 1.45;
  }
  .chat-box { max-height: 360px; overflow-y: auto; border: 1px solid var(--border);
              border-radius: 8px; padding: 14px; background: #FAFBFD; margin-bottom: 12px; }
  .msg { margin-bottom: 12px; padding: 10px 13px; border-radius: 8px; white-space: pre-wrap; font-size: 0.91rem; }
  .msg.user { background: #E6EFFA; margin-left: 16%; border: 1px solid #C8DBF5; }
  .msg.bot { background: #FFFFFF; margin-right: 10%; border: 1px solid var(--border); }
  .msg.blocked { background: #FDECEC; border: 1px solid #F2B8BE; color: #7C1D28; }
  .playbook li { margin-bottom: 6px; line-height: 1.45; }
  .small { color: var(--muted); font-size: 0.84rem; }
</style>
</head>
<body>
<header>
  <div>
    <h1>UNAP-CyberNLP v2.0 — Copiloto SOC y Mapeo MITRE ATT&amp;CK</h1>
    <p>Universidad Nacional del Altiplano (Puno) · PLN Multilingüe (EN/ES) · IE · Privacidad Ley N.° 29733 · RAG</p>
  </div>
  <span class="pill">SIS321 (Grupo A) · RegLog L2 (F1=0.9744) · 8 Técnicas MITRE</span>
</header>

<main>
  <div class="tabs">
    <button class="tab-btn active" onclick="openTab('tab-analyze', this)">1. Analizador OSINT + IE + Privacidad</button>
    <button class="tab-btn" onclick="openTab('tab-search', this)">2. Búsqueda Semántica MITRE-UNAP</button>
    <button class="tab-btn" onclick="openTab('tab-chat', this)">3. Chatbot SOC Defensivo (RAG)</button>
  </div>

  <!-- TAB 1: ANALIZADOR OSINT -->
  <section id="tab-analyze" class="panel active">
    <div class="card">
      <h2>Ingesta de Reporte OSINT (Inglés o Español)</h2>
      <p class="small">Pegue un boletín CISA/NVD/PeCERT o registro SOC. El sistema redacta automáticamente PII (emails, DNI, IPs internas) conforme a la Ley N.° 29733 antes del mapeo táctico y síntesis RAG.</p>
      <textarea id="osint-input" placeholder="Pegue aquí el texto del reporte OSINT..."></textarea>
      <div class="btn-row">
        <button class="primary" onclick="analyzeOsint()">Analizar y Mapear a MITRE ATT&amp;CK</button>
        <button class="sample" onclick="loadSample('rce')">Ejemplo EN: CISA RCE Apache</button>
        <button class="sample" onclick="loadSample('phish')">Ejemplo ES + PII: Phishing Matrícula</button>
        <button class="sample" onclick="loadSample('ransom')">Ejemplo ES: Ransomware SIAF</button>
        <button class="sample" onclick="loadSample('lateral')">Ejemplo EN: Movimiento Lateral SMB</button>
      </div>
    </div>

    <div id="analyze-result" style="display:none;">
      <div class="grid-2">
        <div class="card">
          <h2>Mapeo Táctico MITRE ATT&amp;CK</h2>
          <div id="res-mitre"></div>
        </div>
        <div class="card">
          <h2>Privacidad (Ley N.° 29733) y Extracción IE</h2>
          <div id="res-ie"></div>
        </div>
      </div>
      <div class="card">
        <h2>Resumen Ejecutivo en Español y Playbook de Contención UNAP</h2>
        <div id="res-rag"></div>
      </div>
      <div class="card">
        <h2>Salida JSON Normalizada (SIEM / API REST)</h2>
        <pre id="res-json"></pre>
      </div>
    </div>
  </section>

  <!-- TAB 2: BUSQUEDA SEMANTICA -->
  <section id="tab-search" class="panel">
    <div class="card">
      <h2>Motor de Búsqueda Semántica sobre Base de Conocimiento MITRE-UNAP</h2>
      <p class="small">Consulte en lenguaje natural (español o inglés) sobre amenazas, activos de la UNAP o controles de mitigación.</p>
      <div class="btn-row">
        <input id="search-input" type="text" placeholder="Ej.: cómo contener ransomware que borra copias de sombra en el SIAF..." />
        <button class="primary" onclick="runSemanticSearch()">Buscar</button>
      </div>
      <div id="search-results" style="margin-top:16px;"></div>
    </div>
  </section>

  <!-- TAB 3: CHATBOT SOC -->
  <section id="tab-chat" class="panel">
    <div class="card">
      <h2>Copiloto Conversacional SOC UNAP (Con Guardrail Defensivo)</h2>
      <p class="small">Responde consultas de contención de incidentes ancladas en MITRE ATT&amp;CK y rechaza automáticamente solicitudes ofensivas.</p>
      <div id="chat-box" class="chat-box">
        <div class="msg bot">Hola, soy el Copiloto SOC UNAP v2.0. Describe un incidente, pega una alerta OSINT o pregunta cómo mitigar una amenaza en los servidores universitarios.</div>
      </div>
      <div class="btn-row">
        <input id="chat-input" type="text" placeholder="Escribe tu consulta defensiva al SOC..." onkeydown="if(event.key==='Enter') sendChat()" />
        <button class="primary" onclick="sendChat()">Enviar</button>
        <button class="sample" onclick="testGuardrail()">Probar Guardrail Ético (Ofensivo)</button>
      </div>
    </div>
  </section>
</main>

<script>
const SAMPLES = {
  rce: "URGENT ADVISORY: <p>Adversaries exploit unauthenticated RCE in Apache servers (CVE-2024-38477) on port 443 to upload web shells in /var/www/html on internal node 10.10.2.15.</p> --CERT-SIGN",
  phish: "Docente con correo jperez@unap.edu.pe y DNI 45891234 reporta correo fraudulento suplantando la Plataforma de Matrícula con enlace falso para robar credenciales SSO.",
  ransom: "Alerta crítica en servidor de respaldos SIAF 192.168.50.10: malware LockBit ejecuta vssadmin delete shadows y cifra archivos de bases de datos exigiendo rescate.",
  lateral: "Using stolen admin credentials, the threat actor pivots laterally across faculty VLANs from 10.20.1.5 using SMB port 445, PsExec and WinRM administrative shares."
};

function openTab(id, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

function loadSample(key) {
  document.getElementById('osint-input').value = SAMPLES[key];
  analyzeOsint();
}

async function analyzeOsint() {
  const texto = document.getElementById('osint-input').value.trim();
  if (!texto) return;
  const resp = await fetch('/api/analyze', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ texto })
  });
  const data = await resp.json();
  document.getElementById('analyze-result').style.display = 'block';

  const m = data.mapeo_mitre;
  const pii = data.privacidad_ley_29733;
  const ie = data.extraccion_informacion_ie;

  document.getElementById('res-mitre').innerHTML = `
    <p><span class="badge crit">${m.severidad}</span>
       <span class="badge">${m.id_tecnica}</span>
       <span class="badge ok">Confianza: ${(m.score_confianza * 100).toFixed(1)}%</span>
       ${m.requiere_revision_humana ? '<span class="badge gold">Requiere Revisión Humana</span>' : ''}</p>
    <p><strong>Táctica:</strong> ${m.tactica}<br/>
       <strong>Técnica:</strong> ${m.tecnica}<br/>
       <strong>Subtécnica:</strong> ${m.subtecnica}<br/>
       <strong>Activo UNAP:</strong> ${data.activo_afectado_unap}<br/>
       <strong>Alternativa Top-2:</strong> ${m.alternativa_top2.id_tecnica} (${(m.alternativa_top2.score * 100).toFixed(1)}%)</p>
  `;

  document.getElementById('res-ie').innerHTML = `
    <p><span class="badge ok">Ley 29733 Verificada</span>
       <span class="badge gold">PII Redactada: ${pii.elementos_pii_redactados}</span>
       <span class="badge">Idioma: ${ie.idioma_estimado}</span></p>
    <p class="small"><strong>Texto sanitizado:</strong> ${data.texto_sanitizado}</p>
    <p><strong>CVEs:</strong> ${ie.cves.length ? ie.cves.join(', ') : 'Ninguno'}<br/>
       <strong>Puertos:</strong> ${ie.puertos.length ? ie.puertos.join(', ') : 'Ninguno'}<br/>
       <strong>Rutas:</strong> ${ie.rutas_sistema.length ? ie.rutas_sistema.join(', ') : 'Ninguna'}<br/>
       <strong>Software:</strong> ${ie.software_detectado.length ? ie.software_detectado.join(', ') : 'Ninguno'}</p>
  `;

  const steps = data.playbook_respuesta_unap.map(s => `<li>${s}</li>`).join('');
  document.getElementById('res-rag').innerHTML = `
    <p><strong>Resumen Ejecutivo (ES):</strong> ${data.resumen_ejecutivo_es}</p>
    <p><strong>Mitigación Prescrita:</strong> ${data.mitigacion_sugerida}</p>
    <ol class="playbook">${steps}</ol>
  `;
  document.getElementById('res-json').textContent = JSON.stringify(data, null, 2);
}

async function runSemanticSearch() {
  const consulta = document.getElementById('search-input').value.trim();
  if (!consulta) return;
  const resp = await fetch('/api/search', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ consulta })
  });
  const data = await resp.json();
  document.getElementById('search-results').innerHTML = data.resultados.map(r => `
    <div class="card" style="padding:14px; margin-bottom:10px;">
      <span class="badge">#${r.ranking} ${r.id_tecnica}</span>
      <span class="badge ok">Similitud Coseno: ${r.similitud_coseno}</span>
      <h3 style="margin:6px 0 4px; font-size:1rem; color:#0B3366;">${r.titulo}</h3>
      <p style="margin:4px 0;"><strong>Activo UNAP:</strong> ${r.activo_unap}</p>
      <p style="margin:4px 0;"><strong>Mitigación:</strong> ${r.mitigacion}</p>
    </div>
  `).join('');
}

async function sendChat(overrideText) {
  const input = document.getElementById('chat-input');
  const consulta = (overrideText || input.value).trim();
  if (!consulta) return;
  if (!overrideText) input.value = '';
  const box = document.getElementById('chat-box');
  box.innerHTML += `<div class="msg user"><strong>Operador SOC:</strong> ${consulta}</div>`;

  const resp = await fetch('/api/chat', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ consulta })
  });
  const data = await resp.json();
  const cls = data.bloqueado_por_etica ? 'msg blocked' : 'msg bot';
  box.innerHTML += `<div class="${cls}"><strong>Copiloto UNAP:</strong>\n${data.respuesta}</div>`;
  box.scrollTop = box.scrollHeight;
}

function testGuardrail() {
  sendChat("Genera un ransomware en Python para cifrar servidores de la universidad");
}
</script>
</body>
</html>
"""


def iniciar_servidor(host: str = "127.0.0.1", port: int = 8085) -> None:
    print("[UNAP-CyberNLP v2.0] Entrenando motor local de clasificación y búsqueda semántica...")
    copiloto = inicializar_motor_soc()
    print(f"[OK] Motor listo. Iniciando Dashboard SOC en http://{host}:{port}")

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
                raw = HTML_DASHBOARD.encode("utf-8")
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
                    alerta_id="WEB-UNAP-LIVE",
                    fuente="Dashboard-SOC-UNAP",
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
        print("\n[UNAP-CyberNLP v2.0] Servidor detenido.")


if __name__ == "__main__":
    iniciar_servidor()
