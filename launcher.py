#!/usr/bin/env python3
"""
QlSAD Software Launcher
========================
Quantum Logs and Seismic Advanced Database

Pure Python stdlib — no pip install, no tkinter, no system libraries.
Opens automatically in your default browser.

Run:
    python3 launcher.py
    python3 launcher.py --port 7000
"""

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# ---------------------------------------------------------------------------
APP_VERSION = "1.0.0"
APP_NAME    = "QlSAD — Quantum Logs and Seismic Advanced Database"
LOG_LINES   = []          # shared log buffer
LOCK        = threading.Lock()

# ---------------------------------------------------------------------------
# Prerequisite checks
# ---------------------------------------------------------------------------

def _check_docker():
    if not shutil.which("docker"):
        return False, "docker not found in PATH"
    try:
        r = subprocess.run(["docker","info"], capture_output=True, timeout=8)
        if r.returncode != 0:
            return False, "Docker installed but NOT running — start Docker Desktop"
        return True, "Docker is running"
    except subprocess.TimeoutExpired:
        return False, "Docker daemon timeout — is Docker Desktop running?"
    except Exception as e:
        return False, str(e)

def _check_compose():
    try:
        r = subprocess.run(["docker","compose","version"], capture_output=True, timeout=5)
        if r.returncode == 0:
            return True, r.stdout.decode().strip()
    except Exception:
        pass
    if shutil.which("docker-compose"):
        return True, "docker-compose (v1) found"
    return False, "Docker Compose not found — install Docker Desktop"

def _check_python():
    v = sys.version_info
    ok = v.major == 3 and v.minor >= 8
    return ok, f"Python {v.major}.{v.minor}.{v.micro}"

def _check_ports():
    busy = []
    for label, port in [("8000 API",8000),("8501 Frontend",8501),
                        ("5432 PostgreSQL",5432),("6379 Redis",6379)]:
        try:
            with socket.socket() as s:
                s.settimeout(0.4)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    busy.append(label)
        except Exception:
            pass
    if busy:
        return False, f"In use: {', '.join(busy)}"
    return True, "All ports free (8000, 8501, 5432, 6379)"

def _check_env():
    p = Path(".env")
    if not p.exists():
        return False, ".env not found — fill credentials and click Save"
    content = p.read_text()
    missing = [k for k in ["DB_PASSWORD","APP_SECRET_KEY"] if f"{k}=" not in content]
    if missing:
        return False, f"Missing in .env: {', '.join(missing)}"
    return True, ".env found"

CHECKS = [
    ("Python 3.8+",    _check_python,  "Download from https://python.org"),
    ("Docker Engine",  _check_docker,  "Install Docker Desktop: https://docker.com/products/docker-desktop"),
    ("Docker Compose", _check_compose, "Included with Docker Desktop — just start it"),
    ("Port Availability", _check_ports, "Stop services using ports 8000/8501/5432/6379"),
    (".env Configuration", _check_env, "Fill in the Credentials tab and click Save"),
]

# ---------------------------------------------------------------------------
# Credential definitions
# ---------------------------------------------------------------------------

CREDENTIALS = [
    {"section":"🔐 Application", "color":"#3498db", "fields":[
        {"key":"APP_ENV",        "label":"Environment",    "default":"production",    "secret":False, "hint":"development | staging | production"},
        {"key":"APP_SECRET_KEY", "label":"Secret Key",     "default":"",              "secret":True,  "hint":"python3 -c \"import secrets; print(secrets.token_hex(32))\""},
    ]},
    {"section":"🗄️ PostgreSQL Database", "color":"#9b59b6", "fields":[
        {"key":"DB_HOST",     "label":"Host",     "default":"postgres",    "secret":False, "hint":"'postgres' with Docker / Azure PG hostname in production"},
        {"key":"DB_NAME",     "label":"Database", "default":"qlsad",       "secret":False, "hint":""},
        {"key":"DB_USER",     "label":"User",     "default":"qlsad_user",  "secret":False, "hint":""},
        {"key":"DB_PASSWORD", "label":"Password", "default":"",            "secret":True,  "hint":"Choose a strong password"},
    ]},
    {"section":"☁️ Azure AD (SharePoint)", "color":"#0078D4", "fields":[
        {"key":"AZURE_TENANT_ID",     "label":"Tenant ID",     "default":"", "secret":False, "hint":"Azure Portal → Azure AD → Overview → Directory (tenant) ID"},
        {"key":"AZURE_CLIENT_ID",     "label":"Client ID",     "default":"", "secret":False, "hint":"Azure Portal → App Registrations → Application (client) ID"},
        {"key":"AZURE_CLIENT_SECRET", "label":"Client Secret", "default":"", "secret":True,  "hint":"Azure Portal → App Registrations → Certificates & Secrets"},
    ]},
    {"section":"🤖 Azure OpenAI (AI Assistant)", "color":"#2ecc71", "fields":[
        {"key":"AZURE_OPENAI_ENDPOINT",   "label":"Endpoint",    "default":"", "secret":False, "hint":"https://your-instance.openai.azure.com"},
        {"key":"AZURE_OPENAI_API_KEY",    "label":"API Key",     "default":"", "secret":True,  "hint":"Azure Portal → Azure OpenAI → Keys and Endpoint → Key 1"},
        {"key":"AZURE_OPENAI_DEPLOYMENT", "label":"Deployment",  "default":"gpt-4o", "secret":False, "hint":"Your deployment name in Azure OpenAI Studio"},
        {"key":"AZURE_OPENAI_API_VERSION","label":"API Version", "default":"2024-02-01", "secret":False, "hint":"Leave as default"},
    ]},
    {"section":"📦 Azure Blob Storage", "color":"#f39c12", "fields":[
        {"key":"AZURE_STORAGE_ACCOUNT",   "label":"Account Name", "default":"", "secret":False, "hint":"Azure Portal → Storage accounts → your account name"},
        {"key":"AZURE_STORAGE_KEY",       "label":"Access Key",   "default":"", "secret":True,  "hint":"Azure Portal → Storage accounts → Access keys → key1"},
        {"key":"AZURE_STORAGE_CONTAINER", "label":"Container",    "default":"qlsad-data", "secret":False, "hint":"Blob container name"},
    ]},
    {"section":"🌍 Geological Defaults", "color":"#27ae60", "fields":[
        {"key":"DEFAULT_BASIN", "label":"Default Basin", "default":"SIRTE", "secret":False, "hint":"SIRTE | MURZUQ | GHADAMES | CYRENAICA"},
        {"key":"LOG_LEVEL",     "label":"Log Level",     "default":"INFO",  "secret":False, "hint":"DEBUG | INFO | WARNING | ERROR"},
    ]},
]

# ---------------------------------------------------------------------------
# HTML page
# ---------------------------------------------------------------------------

def _build_cred_form_html():
    html = ""
    for sec in CREDENTIALS:
        html += f"""
        <div class="section">
          <div class="section-title" style="color:{sec['color']}">{sec['section']}</div>
          <div class="section-body">"""
        for f in sec["fields"]:
            t = "password" if f["secret"] else "text"
            html += f"""
            <div class="field-row">
              <label class="field-label">{f['label']}</label>
              <div class="field-input-wrap">
                <input type="{t}" id="cred_{f['key']}" name="{f['key']}"
                       value="{f['default']}" autocomplete="off"
                       class="field-input" placeholder="{f['hint']}">
                {'<button type="button" class="eye-btn" onclick="togglePwd(this)">👁</button>' if f['secret'] else ''}
              </div>
              <span class="field-hint">{f['hint']}</span>
            </div>"""
        html += "</div></div>"
    return html

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QlSAD Launcher</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;background:#0d1117;color:#c9d1d9;min-height:100vh}
header{background:#010409;border-bottom:1px solid #21262d;padding:16px 28px;display:flex;align-items:center;gap:16px}
.app-icon{font-size:2rem}
.app-title{font-size:1.4rem;font-weight:700;color:#fff}
.app-sub{font-size:.85rem;color:#8b949e;margin-top:2px}
.badge{background:#1f6feb;color:#fff;font-size:.7rem;padding:2px 8px;border-radius:12px;margin-left:8px}
nav{display:flex;background:#161b22;border-bottom:1px solid #21262d;padding:0 20px}
.tab{padding:12px 20px;cursor:pointer;border-bottom:2px solid transparent;color:#8b949e;font-size:.9rem;transition:.2s}
.tab:hover{color:#c9d1d9}
.tab.active{color:#fff;border-bottom-color:#2ecc71}
.panel{display:none;padding:24px 28px;max-width:900px}
.panel.active{display:block}
/* Checks */
.check-row{display:flex;align-items:flex-start;gap:12px;background:#161b22;border:1px solid #21262d;border-radius:8px;padding:12px 16px;margin-bottom:8px;transition:.3s}
.check-icon{font-size:1.3rem;width:28px;text-align:center;flex-shrink:0;margin-top:2px}
.check-name{font-weight:600;color:#e6edf3;font-size:.95rem;min-width:180px}
.check-detail{color:#8b949e;font-size:.85rem;flex:1}
.check-fix{color:#f0883e;font-size:.8rem;margin-top:4px}
.check-row.ok{border-color:#1f4a2e}
.check-row.fail{border-color:#4a1f1f}
.check-row.warn{border-color:#4a3a1f}
/* Creds */
.section{background:#161b22;border:1px solid #21262d;border-radius:8px;margin-bottom:16px;overflow:hidden}
.section-title{padding:10px 16px;font-weight:600;font-size:.9rem;background:#0d1117;border-bottom:1px solid #21262d}
.section-body{padding:12px 16px}
.field-row{display:flex;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap}
.field-label{min-width:150px;font-size:.85rem;color:#8b949e;text-align:right}
.field-input-wrap{display:flex;align-items:center;gap:4px}
.field-input{background:#21262d;border:1px solid #30363d;border-radius:6px;color:#c9d1d9;padding:6px 10px;font-size:.85rem;width:300px;font-family:monospace;outline:none}
.field-input:focus{border-color:#388bfd}
.eye-btn{background:#21262d;border:1px solid #30363d;border-radius:6px;padding:6px 8px;cursor:pointer;color:#8b949e;font-size:.85rem}
.eye-btn:hover{color:#c9d1d9}
.field-hint{color:#484f58;font-size:.78rem;font-style:italic;flex:1}
/* Buttons */
.btn{border:none;border-radius:6px;padding:10px 20px;cursor:pointer;font-size:.9rem;font-weight:600;transition:.2s}
.btn-green{background:#238636;color:#fff}.btn-green:hover{background:#2ea043}
.btn-red{background:#da3633;color:#fff}.btn-red:hover{background:#f85149}
.btn-blue{background:#1f6feb;color:#fff}.btn-blue:hover{background:#388bfd}
.btn-grey{background:#21262d;color:#c9d1d9;border:1px solid #30363d}.btn-grey:hover{background:#30363d}
.btn:disabled{opacity:.5;cursor:not-allowed}
.btn-row{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
/* Launch grid */
.service-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:16px 0}
.svc-card{background:#161b22;border:1px solid #21262d;border-radius:8px;padding:14px;text-align:center}
.svc-name{font-size:.85rem;color:#e6edf3;font-weight:600}
.svc-status{font-size:.78rem;color:#8b949e;margin-top:4px}
.svc-card.running{border-color:#1f4a2e}
.svc-card.running .svc-status{color:#2ecc71}
/* Logs */
#log-box{background:#010409;border:1px solid #21262d;border-radius:8px;height:420px;overflow-y:auto;padding:12px;font-family:'Consolas','Courier New',monospace;font-size:.8rem;line-height:1.6}
.log-ok{color:#2ecc71}.log-warn{color:#f39c12}.log-err{color:#f85149}
.log-info{color:#58a6ff}.log-dim{color:#484f58}
/* Status bar */
#status-bar{font-size:.85rem;padding:10px 0;min-height:30px}
/* Alert */
.alert{padding:10px 14px;border-radius:6px;margin-bottom:12px;font-size:.85rem}
.alert-info{background:#1c2d3f;border:1px solid #1f6feb;color:#58a6ff}
.alert-ok{background:#1a2e1a;border:1px solid #238636;color:#2ecc71}
.alert-err{background:#2d1a1a;border:1px solid #da3633;color:#f85149}
hr{border:none;border-top:1px solid #21262d;margin:16px 0}
h2{font-size:1.1rem;color:#e6edf3;margin-bottom:8px}
p{color:#8b949e;font-size:.88rem;margin-bottom:12px}
</style>
</head>
<body>
<header>
  <span class="app-icon">🛢️</span>
  <div>
    <div class="app-title">QlSAD Launcher <span class="badge">v__VERSION__</span></div>
    <div class="app-sub">Quantum Logs and Seismic Advanced Database — Enterprise Geological Intelligence Platform</div>
  </div>
</header>

<nav>
  <div class="tab active" onclick="showTab('checks')">✅ Prerequisites</div>
  <div class="tab" onclick="showTab('creds')">🔑 Credentials</div>
  <div class="tab" onclick="showTab('launch')">🚀 Launch</div>
  <div class="tab" onclick="showTab('logs')">📋 Logs</div>
</nav>

<!-- TAB: CHECKS -->
<div id="tab-checks" class="panel active">
  <h2>System Prerequisites</h2>
  <p>All required components must be ✅ before launching QlSAD.</p>
  <div id="checks-container">
    <div style="color:#8b949e;padding:20px">Checking prerequisites…</div>
  </div>
  <div class="btn-row">
    <button class="btn btn-blue" onclick="runChecks()">🔄 Re-check All</button>
    <span id="checks-summary" style="color:#8b949e;align-self:center;font-size:.85rem"></span>
  </div>
</div>

<!-- TAB: CREDENTIALS -->
<div id="tab-creds" class="panel">
  <h2>Azure & Application Credentials</h2>
  <p>Credentials are saved to a <strong>.env</strong> file in your project folder — never sent anywhere.</p>
  <div class="alert alert-info">
    💡 Fields marked with 👁 are masked. Click the eye icon to reveal.
    Hover over any field for the hint on where to find the value.
  </div>
  <form id="cred-form" onsubmit="return false">
    __CRED_FORM__
  </form>
  <div class="btn-row">
    <button class="btn btn-green" onclick="saveCreds()">💾 Save .env File</button>
    <span id="save-status" style="align-self:center;font-size:.85rem"></span>
  </div>
</div>

<!-- TAB: LAUNCH -->
<div id="tab-launch" class="panel">
  <h2>Launch QlSAD</h2>
  <p>Starts the full Docker Compose stack: API · Frontend · Celery Workers · PostgreSQL · Redis · MinIO</p>

  <div class="service-grid">
    <div class="svc-card" id="svc-postgres"><div class="svc-name">🗄️ PostgreSQL + pgvector</div><div class="svc-status" id="st-postgres">⏸ Waiting</div></div>
    <div class="svc-card" id="svc-redis"><div class="svc-name">⚡ Redis 7</div><div class="svc-status" id="st-redis">⏸ Waiting</div></div>
    <div class="svc-card" id="svc-api"><div class="svc-name">⚙️ FastAPI (port 8000)</div><div class="svc-status" id="st-api">⏸ Waiting</div></div>
    <div class="svc-card" id="svc-frontend"><div class="svc-name">🌐 Streamlit (port 8501)</div><div class="svc-status" id="st-frontend">⏸ Waiting</div></div>
    <div class="svc-card" id="svc-worker"><div class="svc-name">👷 Celery Workers</div><div class="svc-status" id="st-worker">⏸ Waiting</div></div>
    <div class="svc-card" id="svc-beat"><div class="svc-name">📅 Celery Beat</div><div class="svc-status" id="st-beat">⏸ Waiting</div></div>
  </div>

  <div id="status-bar" style="color:#8b949e">Ready to launch.</div>

  <div class="btn-row">
    <button class="btn btn-green" id="btn-launch" onclick="launchApp()">🚀 Launch QlSAD</button>
    <button class="btn btn-red"   id="btn-stop"   onclick="stopApp()" disabled>⏹ Stop All</button>
    <button class="btn btn-blue"  onclick="window.open('http://localhost:8501','_blank')">🌐 Open App</button>
    <button class="btn btn-grey"  onclick="window.open('http://localhost:8000/docs','_blank')">📖 API Docs</button>
    <button class="btn btn-grey"  onclick="window.open('http://localhost:5555','_blank')">🌸 Flower</button>
  </div>
</div>

<!-- TAB: LOGS -->
<div id="tab-logs" class="panel" style="max-width:none">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px">
    <h2 style="margin:0">Live Logs</h2>
    <button class="btn btn-grey" style="padding:4px 10px;font-size:.78rem" onclick="clearLogs()">🗑 Clear</button>
    <button class="btn btn-grey" style="padding:4px 10px;font-size:.78rem" onclick="scrollLogs()">⬇ Bottom</button>
    <span id="log-count" style="color:#484f58;font-size:.78rem"></span>
  </div>
  <div id="log-box"></div>
</div>

<script>
let logCount = 0;
let pollTimer = null;

function showTab(name){
  document.querySelectorAll('.tab').forEach((t,i)=>{
    const names=['checks','creds','launch','logs'];
    t.classList.toggle('active', names[i]===name);
  });
  document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
}

function togglePwd(btn){
  const inp=btn.previousElementSibling;
  inp.type=inp.type==='password'?'text':'password';
}

// ---- CHECKS ----
function runChecks(){
  document.getElementById('checks-summary').textContent='Running…';
  document.getElementById('checks-container').innerHTML='<div style="color:#8b949e;padding:20px">Checking…</div>';
  fetch('/api/checks').then(r=>r.json()).then(data=>{
    let html='',ok=0,fail=0;
    data.forEach(c=>{
      const cls=c.status==='ok'?'ok':c.status==='warn'?'warn':'fail';
      const icon=c.status==='ok'?'✅':c.status==='warn'?'⚠️':'❌';
      if(c.status==='ok')ok++; else if(c.status==='fail')fail++;
      html+=`<div class="check-row ${cls}">
        <span class="check-icon">${icon}</span>
        <span class="check-name">${c.name}</span>
        <div style="flex:1">
          <div class="check-detail">${c.detail}</div>
          ${c.status!=='ok'?`<div class="check-fix">➜ ${c.fix}</div>`:''}
        </div>
      </div>`;
    });
    document.getElementById('checks-container').innerHTML=html;
    document.getElementById('checks-summary').textContent=
      fail>0?`❌ ${fail} required item(s) missing`:`✅ ${ok} passed`;
  });
}

// ---- CREDENTIALS ----
function saveCreds(){
  const data={};
  document.querySelectorAll('#cred-form .field-input').forEach(i=>{
    data[i.name]=i.value;
  });
  fetch('/api/save-env',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})
  .then(r=>r.json()).then(d=>{
    const el=document.getElementById('save-status');
    if(d.ok){el.style.color='#2ecc71';el.textContent='✅ '+d.message;}
    else{el.style.color='#f85149';el.textContent='❌ '+d.message;}
    setTimeout(runChecks,500);
  });
}

function loadCreds(){
  fetch('/api/load-env').then(r=>r.json()).then(data=>{
    Object.entries(data).forEach(([k,v])=>{
      const el=document.getElementById('cred_'+k);
      if(el)el.value=v;
    });
  });
}

// ---- LAUNCH ----
function setStatus(msg,color='#8b949e'){
  document.getElementById('status-bar').style.color=color;
  document.getElementById('status-bar').textContent=msg;
}

function setSvc(name,text,running){
  const st=document.getElementById('st-'+name);
  const card=document.getElementById('svc-'+name);
  if(st)st.textContent=text;
  if(card)card.classList.toggle('running',running);
}

function launchApp(){
  document.getElementById('btn-launch').disabled=true;
  document.getElementById('btn-stop').disabled=false;
  showTab('logs');
  setStatus('⏳ Starting services…','#f39c12');
  fetch('/api/launch',{method:'POST'}).then(r=>r.json()).then(d=>{
    if(!d.ok){
      setStatus('❌ '+d.message,'#f85149');
      document.getElementById('btn-launch').disabled=false;
      document.getElementById('btn-stop').disabled=true;
    }
  });
  startLogPoll();
}

function stopApp(){
  fetch('/api/stop',{method:'POST'}).then(r=>r.json()).then(()=>{
    setStatus('⏸ Stopping…','#f39c12');
    ['postgres','redis','api','frontend','worker','beat'].forEach(n=>setSvc(n,'⏸ Stopped',false));
  });
  document.getElementById('btn-launch').disabled=false;
  document.getElementById('btn-stop').disabled=true;
}

// ---- LOGS ----
function startLogPoll(){
  if(pollTimer)clearInterval(pollTimer);
  pollTimer=setInterval(pollLogs,800);
}

function pollLogs(){
  fetch('/api/logs?from='+logCount).then(r=>r.json()).then(data=>{
    const box=document.getElementById('log-box');
    const atBottom=box.scrollHeight-box.scrollTop-box.clientHeight<40;
    data.lines.forEach(entry=>{
      const cls={'ok':'log-ok','err':'log-err','warn':'log-warn','info':'log-info','dim':'log-dim'}[entry.tag]||'';
      const div=document.createElement('div');
      div.className=cls;
      div.textContent=entry.text;
      box.appendChild(div);
      logCount++;
    });
    if(atBottom)box.scrollTop=box.scrollHeight;
    document.getElementById('log-count').textContent=logCount+' lines';

    // Update service cards from log keywords
    const text=data.lines.map(l=>l.text.toLowerCase()).join(' ');
    if(text.includes('qlsad_postgres'))setSvc('postgres','🟢 Running',true);
    if(text.includes('qlsad_redis'))setSvc('redis','🟢 Running',true);
    if(text.includes('qlsad_api'))setSvc('api','🟢 Running',true);
    if(text.includes('qlsad_frontend'))setSvc('frontend','🟢 Running',true);
    if(text.includes('qlsad_worker'))setSvc('worker','🟢 Running',true);
    if(text.includes('qlsad_beat'))setSvc('beat','🟢 Running',true);
    if(text.includes('started successfully')||text.includes('✅ qlsad is running')){
      setStatus('✅ QlSAD is running — open http://localhost:8501','#2ecc71');
    }
  });
}

function clearLogs(){
  document.getElementById('log-box').innerHTML='';
  logCount=0;
  fetch('/api/logs/clear',{method:'POST'});
}
function scrollLogs(){
  const b=document.getElementById('log-box');
  b.scrollTop=b.scrollHeight;
}

// ---- INIT ----
window.onload=()=>{runChecks();loadCreds()};
</script>
</body>
</html>""".replace("__VERSION__", APP_VERSION).replace("__CRED_FORM__", _build_cred_form_html())

# ---------------------------------------------------------------------------
# Background Docker Compose process
# ---------------------------------------------------------------------------

_compose_proc = None

def _run_compose(cmd_args):
    global _compose_proc
    _log(f"$ docker compose {' '.join(cmd_args)}", "info")
    try:
        _compose_proc = subprocess.Popen(
            ["docker", "compose"] + cmd_args,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        for line in _compose_proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            tag = "dim"
            ll = line.lower()
            if any(w in ll for w in ["error","failed","fatal","exception"]):   tag = "err"
            elif any(w in ll for w in ["warning","warn"]):                      tag = "warn"
            elif any(w in ll for w in ["started","running","healthy","done",
                                        "created","ready","complete"]):         tag = "ok"
            elif any(w in ll for w in ["pull","build","download","push"]):      tag = "info"
            _log(line, tag)
        _compose_proc.wait()
        if _compose_proc.returncode == 0:
            _log("", "dim")
            _log("╔══════════════════════════════════════════╗", "ok")
            _log("║  ✅  QlSAD is running!                   ║", "ok")
            _log("║  🌐  http://localhost:8501                ║", "ok")
            _log("║  📖  http://localhost:8000/docs           ║", "ok")
            _log("╚══════════════════════════════════════════╝", "ok")
        else:
            _log(f"❌ Exit code {_compose_proc.returncode}", "err")
            _log("Common causes:", "err")
            _log("  • Port already in use → stop conflicting services", "err")
            _log("  • .env missing values → fill in Credentials tab", "err")
            _log("  • Docker not running  → start Docker Desktop", "err")
    except FileNotFoundError:
        _log("❌ 'docker' not found — install Docker Desktop from https://docker.com", "err")
    except Exception as e:
        _log(f"❌ {e}", "err")

def _log(text, tag="dim"):
    with LOCK:
        LOG_LINES.append({"text": f"[{time.strftime('%H:%M:%S')}]  {text}", "tag": tag})

# ---------------------------------------------------------------------------
# HTTP request handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):

    def log_message(self, *_):
        pass  # suppress default HTTP access logs

    def _send_json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html):
        body = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        qs   = parse_qs(urlparse(self.path).query)

        if path == "/" or path == "/index.html":
            self._send_html(HTML)

        elif path == "/api/checks":
            results = []
            for name, fn, fix in CHECKS:
                try:
                    ok, detail = fn()
                    status = "ok" if ok else "fail"
                except Exception as e:
                    ok, detail, status = False, str(e), "fail"
                results.append({"name": name, "status": status, "detail": detail, "fix": fix})
            self._send_json(results)

        elif path == "/api/load-env":
            data = {}
            p = Path(".env")
            if p.exists():
                for line in p.read_text().splitlines():
                    if "=" in line and not line.startswith("#"):
                        k, _, v = line.partition("=")
                        k = k.strip(); v = v.strip()
                        all_keys = [f["key"] for sec in CREDENTIALS for f in sec["fields"]]
                        if k in all_keys:
                            data[k] = v
            self._send_json(data)

        elif path == "/api/logs":
            from_idx = int(qs.get("from", ["0"])[0])
            with LOCK:
                lines = LOG_LINES[from_idx:]
            self._send_json({"lines": lines})

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""

        if path == "/api/save-env":
            try:
                data = json.loads(body) if body else {}
                lines = [
                    "# QlSAD Environment Configuration",
                    f"# Generated by QlSAD Launcher v{APP_VERSION} on {time.strftime('%Y-%m-%d %H:%M:%S')}",
                    "",
                ]
                for sec in CREDENTIALS:
                    lines.append(f"# {sec['section']}")
                    for f in sec["fields"]:
                        val = data.get(f["key"], f["default"]).strip()
                        lines.append(f"{f['key']}={val}")
                    lines.append("")
                lines += [
                    "# Infrastructure (Docker Compose internal URLs)",
                    "REDIS_URL=redis://redis:6379/0",
                    "CELERY_BROKER_URL=redis://redis:6379/0",
                    "CELERY_RESULT_BACKEND=redis://redis:6379/1",
                    "DB_PORT=5432",
                    "API_HOST=0.0.0.0",
                    "API_PORT=8000",
                    "API_CORS_ORIGINS=http://localhost:8501,http://localhost:3000,http://127.0.0.1:8501",
                    "DEFAULT_COUNTRY=LY",
                    "DEFAULT_DEPTH_UNIT=M",
                    "",
                ]
                Path(".env").write_text("\n".join(lines))
                _log(f"✅ .env saved to {Path('.env').resolve()}", "ok")
                self._send_json({"ok": True, "message": f"Saved to {Path('.env').resolve()}"})
            except Exception as e:
                self._send_json({"ok": False, "message": str(e)})

        elif path == "/api/launch":
            # Validate prereqs
            errors = []
            for name, fn, fix in CHECKS:
                try:
                    ok, detail = fn()
                    if not ok:
                        errors.append(f"{name}: {detail}")
                except Exception as e:
                    errors.append(f"{name}: {e}")

            if errors:
                msg = "; ".join(errors[:2])
                _log(f"❌ Cannot launch — {msg}", "err")
                self._send_json({"ok": False, "message": msg})
                return

            _log("🚀 Starting QlSAD via Docker Compose…", "info")
            threading.Thread(
                target=_run_compose, args=(["up", "-d"],), daemon=True
            ).start()
            self._send_json({"ok": True})

        elif path == "/api/stop":
            _log("⏹ Stopping all services…", "warn")
            threading.Thread(
                target=_run_compose, args=(["down"],), daemon=True
            ).start()
            self._send_json({"ok": True})

        elif path == "/api/logs/clear":
            with LOCK:
                LOG_LINES.clear()
            self._send_json({"ok": True})

        else:
            self.send_response(404)
            self.end_headers()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="QlSAD Launcher")
    parser.add_argument("--port", type=int, default=7654, help="Launcher UI port")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser")
    args = parser.parse_args()

    # Change to project directory
    os.chdir(Path(__file__).parent)

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"

    print("=" * 56)
    print(f"  🛢️  QlSAD Launcher v{APP_VERSION}")
    print(f"  {APP_NAME}")
    print("=" * 56)
    print(f"  ✅ Launcher started: {url}")
    print(f"  📁 Project directory: {Path('.').resolve()}")
    print()
    print("  Press Ctrl+C to stop the launcher.")
    print("=" * 56)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Launcher stopped.")
        server.shutdown()


if __name__ == "__main__":
    main()
