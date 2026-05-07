# -*- coding: utf-8 -*-
"""
KoraAI Launcher
===============
Une seule commande pour tout démarrer :

    python launch.py

Ce script :
  1. Démarre Ollama en arrière-plan (si installé)
  2. Lance le serveur KoraAI (FastAPI/Uvicorn)
  3. Ouvre automatiquement le navigateur sur l'interface
"""
import os
import sys
import time
import subprocess
import threading
import webbrowser
import urllib.request
import kora_config

# ── Config ────────────────────────────────────────────────────────────────────
PORT   = int(os.environ.get("KORA_PORT", "8000"))
HOST   = os.environ.get("KORA_HOST", "127.0.0.1")
UI_URL = f"http://{HOST}:{PORT}"

# ── Helpers ───────────────────────────────────────────────────────────────────
def _color(code, text): return f"\033[{code}m{text}\033[0m"
def info(msg):    print(_color("96", f"[KoraAI] {msg}"))
def success(msg): print(_color("92", f"[KoraAI] ✅ {msg}"))
def warn(msg):    print(_color("93", f"[KoraAI] ⚠️  {msg}"))
def banner():
    print(_color("95", r"""
  ██╗  ██╗ ██████╗ ██████╗  █████╗      █████╗ ██╗
  ██║ ██╔╝██╔═══██╗██╔══██╗██╔══██╗    ██╔══██╗██║
  █████╔╝ ██║   ██║██████╔╝███████║    ███████║██║
  ██╔═██╗ ██║   ██║██╔══██╗██╔══██║    ██╔══██║██║
  ██║  ██╗╚██████╔╝██║  ██║██║  ██║    ██║  ██║██║
  ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝  ╚═╝╚═╝
    """))
    print(_color("36", f"  Golden Data Foundry — http://{HOST}:{PORT}"))
    # ── GPU / Engine status line ───────────────────────────────────────────
    engine = kora_config.INFERENCE_ENGINE
    if kora_config.GPU_VRAM_GB > 0:
        gpu_info = f"{kora_config.GPU_NAME}  ({kora_config.GPU_VRAM_GB:.1f} GB VRAM)"
        model_short = kora_config.DEFAULT_MODEL.split('/')[-1]
        print(_color("92", f"  🖥️  GPU  : {gpu_info}"))
        print(_color("92", f"  ⚡ Engine: {engine.upper()}  |  Model: {model_short}"))
    else:
        print(_color("93", f"  ⚠️  Aucun GPU detecte — Engine: {engine.upper()} (Ollama CPU fallback)"))
        print(_color("93",  "  → Pour activer GPU: bash /mnt/d/KoraAI/deploy_to_wsl.sh"))
    print()

# ── Step 1: Ollama ────────────────────────────────────────────────────────────
def ollama_is_up():
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2):
            return True
    except Exception:
        return False

def ensure_ollama():
    if ollama_is_up():
        success("Ollama déjà en cours d'exécution")
        return

    info("Démarrage d'Ollama...")
    try:
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs
        )
    except FileNotFoundError:
        warn("'ollama' introuvable — installe-le sur https://ollama.ai")
        warn("La génération utilisera le mode fallback statistique.")
        return

    for i in range(1, 21):
        time.sleep(1)
        if ollama_is_up():
            success(f"Ollama prêt en {i}s")
            return
        print(f"  ... attente Ollama ({i}/20s)", end="\r")
    warn("Ollama n'a pas répondu en 20s — mode fallback activé")

# ── Step 2: API ready check ───────────────────────────────────────────────────
def api_is_up():
    try:
        with urllib.request.urlopen(f"http://{HOST}:{PORT}/api/health", timeout=1):
            return True
    except Exception:
        return False

def open_browser_when_ready():
    """Poll until the API responds, then open the browser (max 30 s)."""
    for _ in range(30):
        time.sleep(1)
        if api_is_up():
            success(f"Interface ouverte dans le navigateur → {UI_URL}")
            webbrowser.open(UI_URL)
            return
    warn("L'API ne répond pas — ouvre manuellement : " + UI_URL)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    banner()

    # 1. Ollama — only needed when engine is NOT gpu/unsloth
    if kora_config.INFERENCE_ENGINE == "ollama":
        ensure_ollama()
    else:
        info(f"Engine GPU actif ({kora_config.INFERENCE_ENGINE.upper()}) — Ollama ignoré.")

    # 2. Browser (in background thread, opens once API is ready)
    threading.Thread(target=open_browser_when_ready, daemon=True).start()

    # 3. API
    info(f"Démarrage du serveur KoraAI sur {UI_URL} ...")
    info("Arrêt : Ctrl+C\n")

    # Utilise `python -m uvicorn` via subprocess — fonctionne même si uvicorn
    # est installé en "user install" (~/.local) et absent du sys.path courant.
    uvicorn_check = subprocess.run(
        [sys.executable, "-m", "uvicorn", "--version"],
        capture_output=True
    )
    if uvicorn_check.returncode != 0:
        warn("uvicorn non installé : pip install uvicorn")
        sys.exit(1)

    try:
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "kora_api:app",
            "--host", HOST,
            "--port", str(PORT),
            "--log-level", "warning",
        ], check=True)
    except KeyboardInterrupt:
        print("\n")
        info("KoraAI arrêté proprement. À bientôt ! 👋")

if __name__ == "__main__":
    main()
