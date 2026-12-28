"""
Catálogo ampliado MITRE ATT&CK Enterprise (v15/v16) vinculado a los activos
críticos de la Universidad Nacional del Altiplano (UNAP - Puno).

Evolución del Proyecto Final (UNAP-CyberNLP v2.0):
- Amplía de 4 a 8 técnicas MITRE cubriendo 6 tácticas clave
  (incluyendo Escalación de Privilegios, Movimiento Lateral, Exfiltración e Impacto/Ransomware).
- Incluye playbooks estructurados de contención y detección para alimentar
  el motor de Búsqueda Semántica y el Copiloto Generativo (RAG + LLM).
"""

from typing import Dict, Any

CATALOGO_MITRE_UNAP: Dict[str, Dict[str, Any]] = {
    "T1190": {
        "id_tecnica": "T1190",
        "tactica": "Initial Access (TA0001)",
        "tecnica": "Exploit Public-Facing Application (T1190)",
        "subtecnica": "T1190 / Web Exploit (RCE, SQLi, Path Traversal)",
        "severidad_base": "CRÍTICA",
        "activo_afectado_unap": "Portal Web Institucional (Apache/Nginx) y Servicios Web Públicos UNAP",
        "mitigacion_id": "M1048",
        "mitigacion_sugerida": "M1048 - Aislamiento de aplicaciones en DMZ, WAF y parcheo de emergencia",
        "descripcion_tactica": (
            "Los adversarios explotan vulnerabilidades en aplicaciones web, APIs, servidores HTTP "
            "o proxies expuestos a Internet (RCE, inyección SQL, path traversal, deserialización o "
            "desbordamiento de búfer) para obtener acceso inicial a la red universitaria."
        ),
        "playbook_respuesta": [
            "1. Identificar la versión del servicio expuesto (Apache, PHP, Moodle, proxy inverso) y verificar si aplica el CVE reportado.",
            "2. Activar reglas virtuales de bloqueo en el WAF perimetral (ModSecurity / Cloudflare) contra patrones de explotación.",
            "3. Aislar temporalmente el servidor afectado en la DMZ y revisar logs de acceso (/var/log/apache2/access.log) buscando webshells.",
            "4. Aplicar el parche oficial de seguridad del fabricante y rotar credenciales de base de datos y sesiones activas."
        ],
        "indicadores_deteccion": ["RCE", "SQLi", "CVE", "Apache", "HTTP POST", "path traversal", "webshell", "/cgi-bin/"]
    },
    "T1059": {
        "id_tecnica": "T1059",
        "tactica": "Execution (TA0002)",
        "tecnica": "Command and Scripting Interpreter (T1059)",
        "subtecnica": "T1059.001 (PowerShell) / T1059.004 (Unix Shell) / T1059.006 (Python)",
        "severidad_base": "ALTA",
        "activo_afectado_unap": "Servidores de Aulas Virtuales (Moodle) y Backend Académico Linux/Windows",
        "mitigacion_id": "M1038",
        "mitigacion_sugerida": "M1038 - Restricción de ejecución de scripts (AppLocker/SELinux) y auditoría de intérpretes",
        "descripcion_tactica": (
            "Los atacantes abusan de intérpretes de comandos y lenguajes de scripting como Bash, "
            "PowerShell, cmd.exe o Python para ejecutar cargas útiles ofuscadas, shells inversas "
            "o tareas automatizadas de post-explotación."
        ),
        "playbook_respuesta": [
            "1. Inspeccionar procesos hijos sospechosos originados desde servidores web (www-data ejecutando /bin/bash o python3).",
            "2. Habilitar PowerShell Script Block Logging (Event ID 4104) y auditd en servidores Linux académicos.",
            "3. Terminar sesiones de reverse shell activas y bloquear las direcciones IP/dominios C2 salientes en el firewall.",
            "4. Revisar tareas programadas (cron jobs, systemd timers, Scheduled Tasks) para erradicar persistencia."
        ],
        "indicadores_deteccion": ["PowerShell", "/bin/bash", "cmd.exe", "reverse shell", "base64", "cron", "payload.sh"]
    },
    "T1566": {
        "id_tecnica": "T1566",
        "tactica": "Initial Access (TA0001)",
        "tecnica": "Phishing (T1566)",
        "subtecnica": "T1566.001 (Spearphishing Attachment) / T1566.002 (Spearphishing Link)",
        "severidad_base": "ALTA",
        "activo_afectado_unap": "Plataforma de Matrícula, Intranet Docente y Correo Institucional (@unap.edu.pe)",
        "mitigacion_id": "M1049",
        "mitigacion_sugerida": "M1049 - Filtrado antiphishing (SPF/DKIM/DMARC), MFA obligatorio y concientización",
        "descripcion_tactica": (
            "Los adversarios envían correos electrónicos fraudulentos dirigidos a docentes, estudiantes "
            "o personal administrativo simulando avisos académicos, soporte TI o matrícula para robar "
            "credenciales institucionales o distribuir adjuntos maliciosos."
        ),
        "playbook_respuesta": [
            "1. Poner en cuarentena todos los mensajes coincidentes en el servidor de correo institucional mediante búsqueda por asunto/remitente.",
            "2. Bloquear el dominio suplantado y las URLs de recolección de credenciales en el DNS institucional y proxy web.",
            "3. Identificar usuarios que hicieron clic o ingresaron credenciales, revocar sus tokens SSO y forzar cambio de contraseña + MFA.",
            "4. Emitir una alerta preventiva por canales oficiales de la UNAP advirtiendo sobre la campaña de ingeniería social."
        ],
        "indicadores_deteccion": ["spearphishing", "spoofed domain", "credential harvesting", "correo fraudulento", "PDF malicioso", "enlace falso"]
    },
    "T1110": {
        "id_tecnica": "T1110",
        "tactica": "Credential Access (TA0006)",
        "tecnica": "Brute Force (T1110)",
        "subtecnica": "T1110.001 (Password Guessing) / T1110.003 (Password Spraying) / T1110.004 (Credential Stuffing)",
        "severidad_base": "MEDIA-ALTA",
        "activo_afectado_unap": "Redes Locales de Facultades, VPN Institucional, LDAP y Servidores SSH de Laboratorios",
        "mitigacion_id": "M1036",
        "mitigacion_sugerida": "M1036 - Bloqueo de cuentas por umbral (Fail2Ban), llaves SSH y políticas de contraseñas robustas",
        "descripcion_tactica": (
            "Los atacantes ejecutan intentos masivos o distribuidos de adivinación de contraseñas, "
            "password spraying o credential stuffing contra servicios de autenticación como SSH, "
            "RDP, VPN, LDAP o portales de inicio de sesión."
        ),
        "playbook_respuesta": [
            "1. Analizar registros de autenticación (/var/log/auth.log, Event ID 4625) para identificar IPs atacantes y cuentas objetivo.",
            "2. Aplicar bloqueo temporal automático mediante Fail2Ban o listas de control de acceso (ACL) en el firewall perimetral.",
            "3. Deshabilitar autenticación por contraseña en SSH exigiendo exclusivamente llaves criptográficas ED25519/RSA.",
            "4. Verificar si alguna cuenta presentó un inicio de sesión exitoso posterior a la ráfaga de intentos fallidos."
        ],
        "indicadores_deteccion": ["brute force", "password spraying", "credential stuffing", "SSH port 22", "RDP 3389", "failed logins"]
    },
    "T1068": {
        "id_tecnica": "T1068",
        "tactica": "Privilege Escalation (TA0004)",
        "tecnica": "Exploitation for Privilege Escalation (T1068)",
        "subtecnica": "T1068 / Local Kernel & SUID/Service Privilege Escalation",
        "severidad_base": "CRÍTICA",
        "activo_afectado_unap": "Servidores Linux/Windows del Centro de Cómputo y Controlador de Dominio (AD)",
        "mitigacion_id": "M1051",
        "mitigacion_sugerida": "M1051 - Actualización de kernel/SO, principio de mínimo privilegio y aislamiento de procesos",
        "descripcion_tactica": (
            "Tras obtener un punto de apoyo de bajos privilegios, el atacante explota fallas locales "
            "del kernel, binarios SUID mal configurados, sudo o controladores vulnerables para escalar "
            "a privilegios de root o NT AUTHORITY\\SYSTEM."
        ),
        "playbook_respuesta": [
            "1. Verificar la versión del kernel Linux y parches de Windows Server frente a vulnerabilidades LPE publicadas.",
            "2. Auditar permisos SUID/SGID, reglas sudoers y servicios con privilegios elevados en hosts comprometidos.",
            "3. Aislar el servidor afectado para impedir el volcado de credenciales privilegiadas (LSASS / /etc/shadow).",
            "4. Aplicar actualizaciones de seguridad del sistema operativo y reiniciar servicios bajo cuentas sin privilegios."
        ],
        "indicadores_deteccion": ["privilege escalation", "LPE", "kernel exploit", "root access", "SYSTEM", "sudo", "SUID"]
    },
    "T1021": {
        "id_tecnica": "T1021",
        "tactica": "Lateral Movement (TA0008)",
        "tecnica": "Remote Services (T1021)",
        "subtecnica": "T1021.001 (RDP) / T1021.002 (SMB/Admin Shares) / T1021.004 (SSH Pivoting)",
        "severidad_base": "ALTA",
        "activo_afectado_unap": "Red Troncal Interna entre Facultades, VLAN Administrativa y Servidores de BD",
        "mitigacion_id": "M1030",
        "mitigacion_sugerida": "M1030 - Segmentación de red por VLAN, Zero Trust interno y restricción de RDP/SMB lateral",
        "descripcion_tactica": (
            "Los adversarios utilizan credenciales válidas o tokens robados para desplazarse lateralmente "
            "entre equipos internos de la universidad empleando servicios remotos legítimos como SMB, "
            "RDP, WinRM o túneles SSH internos."
        ),
        "playbook_respuesta": [
            "1. Correlacionar conexiones internas anómalas (este-oeste) en puertos 445 (SMB), 3389 (RDP), 5985 (WinRM) y 22 (SSH).",
            "2. Revocar sesiones Kerberos/NTLM y deshabilitar temporalmente las cuentas utilizadas para el desplazamiento lateral.",
            "3. Reforzar reglas de microsegmentación entre las VLAN de laboratorios estudiantiles y los servidores centrales.",
            "4. Implementar servidores bastión (Jump Hosts) con MFA para administración remota interna."
        ],
        "indicadores_deteccion": ["lateral movement", "SMB", "PsExec", "WinRM", "pivoting", "internal RDP", "pass-the-hash"]
    },
    "T1041": {
        "id_tecnica": "T1041",
        "tactica": "Exfiltration (TA0010)",
        "tecnica": "Exfiltration Over C2 Channel (T1041)",
        "subtecnica": "T1041 / Encrypted Tunnel & Automated Data Staging Exfiltration",
        "severidad_base": "CRÍTICA",
        "activo_afectado_unap": "Repositorio de Investigación, Base de Datos de Notas y Datos Personales (Ley 29733)",
        "mitigacion_id": "M1031",
        "mitigacion_sugerida": "M1031 - Prevención de intrusiones (IDS/IPS), inspección TLS saliente y controles DLP",
        "descripcion_tactica": (
            "El atacante recopila, comprime y extrae información confidencial universitaria (registros "
            "estudiantiles, actas académicas, bases de datos o propiedad intelectual) hacia servidores "
            "externos mediante canales cifrados C2, DNS tunneling o transferencias HTTPS anómalas."
        ),
        "playbook_respuesta": [
            "1. Bloquear de inmediato las conexiones salientes hacia el destino externo sospechoso en el firewall perimetral.",
            "2. Analizar volúmenes atípicos de tráfico saliente (NetFlow/Zeek) y consultas DNS inusuales desde servidores de BD.",
            "3. Evaluar el alcance de datos personales expuestos y activar el protocolo legal de notificación (Ley N.° 29733 Perú).",
            "4. Implementar políticas DLP (Data Loss Prevention) y listas blancas de tráfico saliente en servidores críticos."
        ],
        "indicadores_deteccion": ["exfiltration", "data theft", "C2 channel", "DNS tunneling", "archive upload", "fuga de datos"]
    },
    "T1486": {
        "id_tecnica": "T1486",
        "tactica": "Impact (TA0040)",
        "tecnica": "Data Encrypted for Impact (T1486)",
        "subtecnica": "T1486 / Ransomware Encryption & Shadow Copy Deletion",
        "severidad_base": "CRÍTICA",
        "activo_afectado_unap": "Servidores de Respaldo, ERP Universitario, SIAF y Almacenamiento Central UNAP",
        "mitigacion_id": "M1053",
        "mitigacion_sugerida": "M1053 - Copias de seguridad inmutables 3-2-1 (offline/air-gapped) y EDR antiransomware",
        "descripcion_tactica": (
            "Los adversarios despliegan ransomware para cifrar archivos críticos, bases de datos "
            "institucionales y eliminar copias de sombra (vssadmin) con el fin de interrumpir la "
            "continuidad académica y exigir un rescate económico."
        ),
        "playbook_respuesta": [
            "1. Desconectar inmediatamente de la red los hosts afectados (aislamiento físico o por puerto de switch) para detener la propagación.",
            "2. NO pagar el rescate ni apagar los equipos sin preservar memoria RAM/evidencia forense si es viable.",
            "3. Verificar la integridad de las copias de seguridad inmutables (offline/3-2-1) antes de iniciar la restauración.",
            "4. Identificar la familia de ransomware (extensión y nota de rescate) y verificar descifradores en No More Ransom / CSIRT Perú."
        ],
        "indicadores_deteccion": ["ransomware", "encrypt", "vssadmin", "shadow copies", "ransom note", "cifrado masivo", "extorsión"]
    }
}

CLASES_MITRE = sorted(list(CATALOGO_MITRE_UNAP.keys()))
