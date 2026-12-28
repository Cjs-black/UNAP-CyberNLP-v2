"""
Módulo de Privacidad (Redacción PII - Ley N.° 29733 Perú) y Extracción de
Información (IE) de Indicadores de Compromiso (IoCs) sobre texto OSINT bilingüe.

Capacidades integradas:
- Extracción de Información (IE) de entidades técnicas de ciberseguridad (CVEs, puertos, rutas, hashes, software).
- Protección de datos personales y uso responsable de PLN previo al procesamiento en modelos neuronales o LLMs.
"""

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Any


# --- PATRONES DE PRIVACIDAD (PII - LEY N.° 29733) ---
PATRON_EMAIL = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
PATRON_DNI_PERU = re.compile(
    r"(?i)\b(?:dni|doc(?:umento)?\s*de\s*identidad|c[oó]digo\s*est(?:udiante)?)\s*[:#-]?\s*(\d{6,8})\b"
)
PATRON_IP_PRIVADA = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
)
PATRON_CREDENCIAL_EXPUESTA = re.compile(
    r"(?i)\b(?:password|passwd|pwd|api[_-]?key|token|secret)\s*[:=]\s*['\"]?([^\s'\";,]{4,})['\"]?"
)

# --- PATRONES DE EXTRACCIÓN DE INFORMACIÓN (IE - IoCs) ---
PATRON_CVE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
PATRON_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PATRON_PUERTO = re.compile(r"(?i)\b(?:port|puerto|tcp|udp)[\s/:]+(\d{1,5})\b")
PATRON_RUTA_UNIX = re.compile(r"(?<!\w)(/(?:[a-zA-Z0-9_.-]+/)+[a-zA-Z0-9_.-]*|/(?:tmp|var|etc|bin|usr|cgi-bin|wp-login\.php)[a-zA-Z0-9_./-]*)")
PATRON_RUTA_WIN = re.compile(r"\b[A-Za-z]:\\(?:[^\\\s\"'<>|]+\\)*[^\\\s\"'<>|]+")
PATRON_HASH = re.compile(r"\b(?:[a-fA-F0-9]{64}|[a-fA-F0-9]{40}|[a-fA-F0-9]{32})\b")
PATRON_SOFTWARE = re.compile(
    r"(?i)\b(Apache|Nginx|Moodle|WordPress|PHP|OpenSSH|SSH|RDP|SMB|WinRM|"
    r"PowerShell|Bash|Python|Active Directory|LDAP|VPN|Kerberos|LSASS|"
    r"PostgreSQL|MySQL|Linux Kernel|Windows Server|SIAF|vssadmin|PsExec|LockBit|BlackCat)\b"
)

# --- PREPROCESAMIENTO LÉXICO BILINGÜE (SOLO PARA BASELINE U1 TF-IDF+MLP) ---
MAPA_LEMAS_BILINGUE = {
    "adversaries": "adversary", "attackers": "attacker", "servers": "server",
    "scripts": "script", "commands": "command", "emails": "email",
    "links": "link", "credentials": "credential", "accounts": "account",
    "attempts": "attempt", "requests": "request", "vulnerabilities": "vulnerability",
    "exploiting": "exploit", "exploited": "exploit", "executing": "execute",
    "executed": "execute", "executes": "execute", "targeting": "target",
    "targets": "target", "targeted": "target", "allows": "allow",
    "leverages": "leverage", "leveraging": "leverage", "detected": "detect",
    "compromised": "compromise", "harvesting": "harvest", "guessing": "guess",
    "spraying": "spray", "applications": "application", "portals": "portal",
    "users": "user", "workstations": "workstation", "endpoints": "endpoint",
    "encrypted": "encrypt", "encrypting": "encrypt", "encrypts": "encrypt",
    "exfiltrated": "exfiltrate", "exfiltrating": "exfiltrate", "escalating": "escalate",
    "escalated": "escalate", "pivoting": "pivot",
    # Español
    "atacantes": "atacante", "adversarios": "adversario", "servidores": "servidor",
    "vulnerabilidades": "vulnerabilidad", "credenciales": "credencial",
    "correos": "correo", "enlaces": "enlace", "cuentas": "cuenta",
    "intentos": "intento", "archivos": "archivo", "cifrando": "cifrar",
    "cifrados": "cifrar", "exfiltrando": "exfiltrar", "exfiltrados": "exfiltrar",
    "ejecutando": "ejecutar", "ejecutados": "ejecutar", "explotando": "explotar",
    "usuarios": "usuario", "sistemas": "sistema", "comandos": "comando"
}

STOPWORDS_BILINGUE = {
    "the", "a", "an", "in", "on", "of", "to", "for", "and", "or", "with",
    "via", "by", "from", "is", "are", "was", "were", "that", "this", "into",
    "over", "as", "at", "be", "been", "being", "their", "its",
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del",
    "en", "con", "por", "para", "y", "o", "que", "se", "su", "sus", "al",
    "es", "son", "fue", "mediante", "sobre", "hacia", "desde", "como"
}


@dataclass
class ResultadoPrivacidad:
    texto_sanitizado: str
    conteo_pii: Dict[str, int]
    total_elementos_redactados: int
    cumple_ley_29733: bool


@dataclass
class EntidadesExtraidasIE:
    cves: List[str]
    puertos: List[str]
    rutas_sistema: List[str]
    ips_publicas: List[str]
    hashes: List[str]
    software_detectado: List[str]
    idioma_estimado: str


def redactar_pii(texto: str) -> ResultadoPrivacidad:
    """
    Detecta y anonimiza Datos Personales (PII) e infraestructura interna sensible
    antes de procesar el texto en modelos generativos o APIs externas,
    alineado a la Ley N.° 29733 (Protección de Datos Personales - Perú).
    """
    conteo = {
        "emails_institucionales_o_personales": 0,
        "dni_o_codigos_estudiante": 0,
        "ips_privadas_internas": 0,
        "credenciales_o_tokens": 0,
    }
    sanitizado = texto

    def _sub_email(_m: re.Match) -> str:
        conteo["emails_institucionales_o_personales"] += 1
        return "[REDACTED_EMAIL]"

    def _sub_dni(m: re.Match) -> str:
        conteo["dni_o_codigos_estudiante"] += 1
        return m.group(0).replace(m.group(1), "[REDACTED_ID]")

    def _sub_ip_priv(_m: re.Match) -> str:
        conteo["ips_privadas_internas"] += 1
        return "[REDACTED_INTERNAL_IP]"

    def _sub_cred(m: re.Match) -> str:
        conteo["credenciales_o_tokens"] += 1
        return m.group(0).replace(m.group(1), "[REDACTED_SECRET]")

    sanitizado = PATRON_CREDENCIAL_EXPUESTA.sub(_sub_cred, sanitizado)
    sanitizado = PATRON_EMAIL.sub(_sub_email, sanitizado)
    sanitizado = PATRON_DNI_PERU.sub(_sub_dni, sanitizado)
    sanitizado = PATRON_IP_PRIVADA.sub(_sub_ip_priv, sanitizado)

    total = sum(conteo.values())
    return ResultadoPrivacidad(
        texto_sanitizado=sanitizado,
        conteo_pii=conteo,
        total_elementos_redactados=total,
        cumple_ley_29733=True,
    )


def detectar_idioma_basico(texto: str) -> str:
    """Heurística ligera para auditar desempeño por idioma (EN vs. ES)."""
    tokens = set(re.findall(r"[a-záéíóúñ]+", texto.lower()))
    pistas_es = {
        "el", "la", "los", "las", "de", "del", "para", "mediante", "atacantes",
        "vulnerabilidad", "servidores", "correo", "contraseña", "cifrado",
        "institucional", "ejecución", "acceso", "credenciales", "alerta", "detectada",
        "fuerza", "bruta", "exfiltración", "privilegios", "lateral"
    }
    pistas_en = {
        "the", "and", "with", "from", "attackers", "adversaries", "vulnerability",
        "servers", "password", "execution", "remote", "threat", "actors",
        "detected", "brute", "force", "exfiltration", "privilege", "lateral", "ransomware"
    }
    score_es = len(tokens & pistas_es) + sum(1 for c in "áéíóúñ" if c in texto.lower())
    score_en = len(tokens & pistas_en)
    return "ES" if score_es > score_en else "EN"


def extraer_entidades_ie(texto: str) -> EntidadesExtraidasIE:
    """
    Extrae entidades técnicas estructuradas (IoCs) desde texto OSINT no estructurado.
    Nota: Se recomienda aplicar después de `redactar_pii` para no exponer IPs privadas.
    """
    cves = sorted({m.upper() for m in PATRON_CVE.findall(texto)})
    puertos = sorted({p for p in PATRON_PUERTO.findall(texto) if 1 <= int(p) <= 65535})
    rutas_unix = [m for m in PATRON_RUTA_UNIX.findall(texto) if len(m) > 2]
    rutas_win = PATRON_RUTA_WIN.findall(texto)
    rutas = sorted(set(rutas_unix + rutas_win))

    todas_ips = PATRON_IPV4.findall(texto)
    ips_publicas = sorted({
        ip for ip in todas_ips
        if not PATRON_IP_PRIVADA.fullmatch(ip)
    })

    hashes = sorted(set(PATRON_HASH.findall(texto)))
    software = sorted({m.strip() for m in PATRON_SOFTWARE.findall(texto)}, key=str.lower)
    idioma = detectar_idioma_basico(texto)

    return EntidadesExtraidasIE(
        cves=cves,
        puertos=puertos,
        rutas_sistema=rutas,
        ips_publicas=ips_publicas,
        hashes=hashes,
        software_detectado=software,
        idioma_estimado=idioma,
    )


def limpiar_html_y_firmas(texto: str) -> str:
    """Limpia ruido HTML y firmas de boletines preservando texto legible para Transformers/LLM."""
    limpio = re.sub(r"<[^>]+>", " ", texto)
    limpio = re.sub(r"--[A-Z0-9\-]+", " ", limpio)
    limpio = re.sub(r"\s+", " ", limpio).strip()
    return limpio


def preprocesar_texto_clasico_u1(texto: str) -> str:
    """
    Pipeline léxico clásico heredado de la Unidad I (extendido a bilingüe EN/ES),
    utilizado exclusivamente como baseline TF-IDF+MLP para comparación justa con
    modelos neuronales profundos (CNN-BiLSTM y Transformers).
    """
    t = limpiar_html_y_firmas(texto).lower()
    t = re.sub(r"[^a-záéíóúñ0-9\-\/\s]", " ", t)
    tokens = t.split()
    procesados = [
        MAPA_LEMAS_BILINGUE.get(tok, tok)
        for tok in tokens
        if tok not in STOPWORDS_BILINGUE and len(tok) > 1
    ]
    return " ".join(procesados)


def auditar_privacidad_y_ie(texto_crudo: str) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Ejecuta en cadena: Limpieza HTML -> Redacción PII -> Extracción IE."""
    sin_html = limpiar_html_y_firmas(texto_crudo)
    res_pii = redactar_pii(sin_html)
    res_ie = extraer_entidades_ie(res_pii.texto_sanitizado)
    return asdict(res_pii), asdict(res_ie), res_pii.texto_sanitizado
