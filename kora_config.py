"""
KoraAI Centralized Configuration
All paths, limits, and defaults in one place.
"""
import os
import logging

# ── Paths ────────────────────────────────────────
PROFILE_PATH = os.environ.get("KORA_PROFILE_PATH", "data_profile.json")
OUTPUT_DIR   = os.environ.get("KORA_OUTPUT_DIR", "kora_relational_output")
REPORT_DIR   = os.environ.get("KORA_REPORT_DIR", "reports")
TEMP_DIR     = os.environ.get("KORA_TEMP_DIR", "temp_relational_input")
# LoRA adapter cache (persistent Docker volume: /app/lora_cache)
LORA_CACHE_DIR = os.environ.get("KORA_LORA_CACHE", "lora_cache")
# HuggingFace model cache (persistent Docker volume: /app/model_cache)
HF_HOME = os.environ.get("HF_HOME", "model_cache")
# Minimum rows in uploaded sample to trigger LoRA fine-tuning
LORA_MIN_ROWS = int(os.environ.get("KORA_LORA_MIN_ROWS", "50"))

# ── Generation Limits ────────────────────────────────────────────
MAX_RECORDS = 100_000
DEFAULT_RECORDS = 100
BATCH_SIZE = int(os.environ.get("KORA_BATCH_SIZE", "4"))
MAX_SEQ_LENGTH = 2048

# ── Wide Dataset Column Batching ─────────────────────────────────
# Max columns per LLM call. Tables wider than this use hybrid mode:
# - Text/categorical cols → LLM (contextual, domain-aware)
# - Numeric cols          → statistical sampler (fast, no LLM call)
# Surchargeable: KORA_COLUMN_BATCH_SIZE=120
COLUMN_BATCH_SIZE = int(os.environ.get("KORA_COLUMN_BATCH_SIZE", "80"))

# ── Quality Thresholds ───────────────────────────────────────────
SCHEMA_PENALTY = 20
MIN_PASS_SCORE = 70
PRIVACY_SAFE_THRESHOLD = 70

# ── Ollama Config ────────────────────────────────────────────────
OLLAMA_URL = os.environ.get("KORA_OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("KORA_OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = int(os.environ.get("KORA_OLLAMA_TIMEOUT", "120"))
ADAPTER_PATH = os.environ.get("KORA_ADAPTER_PATH", "")

# ── GPU Auto-Detection via nvidia-ml-py (anciennement pynvml) ────
def _detect_gpu():
    """
    Détecte le GPU et la VRAM via nvidia-ml-py — DGX-aware (multi-GPU NVLink).
    Additionne la VRAM de tous les GPUs visibles (NVLink unifié inclus).
    Sur un DGX A100 8×80GB → 640 GB → Tier TITAN.
    Fonctionne en WSL2 (avec drivers NVIDIA WSL) et en Windows natif.
    Retourne (vram_gb: float, gpu_name: str) ou (0.0, "No GPU") si absent.
    """
    # ── Méthode 1 : nvidia-ml-py (pynvml) ─────────────────────────────────
    try:
        # nvidia-ml-py est le nom officiel NVIDIA (pynvml est déprécié)
        try:
            import nvidia.ml as pynvml
        except ImportError:
            import pynvml  # fallback vers l'ancien paquet
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetDeviceCount()
        total_vram = 0
        gpu_name = "No GPU"
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            total_vram += info.total
            if i == 0:
                name = pynvml.nvmlDeviceGetName(handle)
                gpu_name = name.decode("utf-8") if isinstance(name, bytes) else name
        vram_gb = total_vram / (1024 ** 3)
        if device_count > 1:
            gpu_name = f"{device_count}× {gpu_name}"
        pynvml.nvmlShutdown()
        if vram_gb > 0:
            return vram_gb, gpu_name
    except Exception:
        pass

    # ── Méthode 2 : PyTorch CUDA (fallback si pynvml échoue) ──────────────
    # pynvml (ancien paquet déprécié) peut crasher silencieusement sur WSL2.
    # PyTorch detecte le GPU directement via le driver Windows passthrough.
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            gpu_name = props.name
            n = torch.cuda.device_count()
            if n > 1:
                total_vram = sum(
                    torch.cuda.get_device_properties(i).total_memory
                    for i in range(n)
                )
                vram_gb = total_vram / (1024 ** 3)
                gpu_name = f"{n}× {gpu_name}"
            return vram_gb, gpu_name
    except Exception:
        pass

    return 0.0, "No GPU"

def _select_model_for_vram(vram_gb: float) -> str:
    """Sélectionne le meilleur modèle Unsloth selon la VRAM disponible."""
    if vram_gb >= 240:   # DGX / Blackwell SuperPOD
        return "unsloth/Meta-Llama-3.1-405B-Instruct-bnb-4bit"
    elif vram_gb >= 40:  # A100 / H100 Enterprise
        return "unsloth/Llama-3.3-70B-Instruct-bnb-4bit"
    elif vram_gb >= 16:  # RTX 4090 / 5090 Pro
        return "unsloth/Llama-3.1-8B-Instruct-bnb-4bit"
    elif vram_gb >= 8:   # RTX 3060 / 5060 Laptop GPU
        return "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
    else:                # Very low VRAM (<8GB) — 1B model
        return "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"

def _is_unsloth_available() -> bool:
    """Vérifie si unsloth est installé et importable."""
    try:
        import importlib.util
        return importlib.util.find_spec("unsloth") is not None
    except Exception:
        return False

def auto_detect_engine():
    """
    Détecte automatiquement le meilleur moteur d'inférence.
    - GPU disponible + unsloth installé → engine='unsloth', modèle adapté à la VRAM
    - GPU disponible mais unsloth absent → engine='ollama' (fallback automatique)
    - Pas de GPU                         → engine='ollama' (fallback stable, 100% offline)
    Peut être surchargé via KORA_INFERENCE_ENGINE.
    Retourne (engine: str, model: str, vram_gb: float, gpu_name: str)
    """
    forced_engine = os.environ.get("KORA_INFERENCE_ENGINE", "")
    vram_gb, gpu_name = _detect_gpu()

    if forced_engine:
        # Respect de la variable d'environnement si définie manuellement
        engine = forced_engine
        model = _select_model_for_vram(vram_gb) if engine == "unsloth" else OLLAMA_MODEL
    elif vram_gb > 0 and _is_unsloth_available():
        engine = "unsloth"
        model = _select_model_for_vram(vram_gb)
    else:
        if vram_gb > 0:
            # GPU détecté mais unsloth non installé → fallback propre
            import logging as _log
            _log.getLogger("KoraAI.Config").warning(
                f"GPU détecté ({gpu_name}, {vram_gb:.1f}GB) mais 'unsloth' n'est pas installé. "
                "Fallback automatique sur Ollama. Pour activer l'accélération GPU : pip install unsloth"
            )
        engine = "ollama"
        model = OLLAMA_MODEL

    return engine, model, vram_gb, gpu_name

# ── Runtime Engine & Model (auto-détectés au chargement) ────────
_ENGINE, _DEFAULT_MODEL, GPU_VRAM_GB, GPU_NAME = auto_detect_engine()
INFERENCE_ENGINE: str = _ENGINE
DEFAULT_MODEL: str = _DEFAULT_MODEL

# ── Logging ──────────────────────────────────────────────────────
LOG_LEVEL = os.environ.get("KORA_LOG_LEVEL", "INFO").upper()
LOG_FILE = os.environ.get("KORA_LOG_FILE", "")

def setup_logging(name="KoraAI"):
    """Configure structured logging for any KoraAI module."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if LOG_FILE:
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger

_root = setup_logging("KoraAI")

# Log du moteur sélectionné au démarrage
_log = logging.getLogger("KoraAI.Config")
if GPU_VRAM_GB > 0:
    _log.info(f"🖥️  GPU détecté : {GPU_NAME} ({GPU_VRAM_GB:.1f}GB VRAM) → Engine: {INFERENCE_ENGINE} | Modèle: {DEFAULT_MODEL}")
else:
    _log.info(f"⚡ Aucun GPU détecté → Engine: {INFERENCE_ENGINE} (Ollama fallback)")
