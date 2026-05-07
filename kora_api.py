import os
import uvicorn
import uuid
import json
import subprocess
import time
import urllib.request
import logging
from enum import Enum
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Import Core KoraAI logic
from profiler import SmartProfiler
from foundry import GoldenFoundry, KoraEncoder
from quality_council import QualityCouncil
from kora_reporter import KoraReporter
from kora_exporter import KoraExporter
import kora_config

_api_logger = logging.getLogger("KoraAI.API")

# ── Ollama Auto-Start ──────────────────────────────────────────────────────────
def _ollama_is_up() -> bool:
    """Return True if Ollama is already responding."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2):
            return True
    except Exception:
        return False

def _ensure_ollama_running():
    """
    If Ollama is not running, attempt to start it as a background process.
    Waits up to 15 s for it to become reachable.
    Does nothing (and logs a warning) if `ollama` is not on PATH.
    """
    if kora_config.INFERENCE_ENGINE != "ollama":
        return   # Only relevant for Ollama engine

    if _ollama_is_up():
        _api_logger.info("Ollama is already running ✅")
        return

    _api_logger.info("Ollama not detected — attempting auto-start...")
    try:
        # Start `ollama serve` detached (no console window on Windows)
        kwargs = {}
        if os.name == "nt":           # Windows
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs
        )
    except FileNotFoundError:
        _api_logger.warning(
            "⚠️  'ollama' not found on PATH. "
            "Install Ollama from https://ollama.ai or set KORA_INFERENCE_ENGINE=fallback"
        )
        return
    except Exception as e:
        _api_logger.warning(f"⚠️  Could not start Ollama: {e}")
        return

    # Poll until ready (max 15 s)
    for i in range(15):
        time.sleep(1)
        if _ollama_is_up():
            _api_logger.info(f"✅ Ollama started successfully (took {i+1}s)")
            return
    _api_logger.warning("⚠️  Ollama did not become ready in 15 s — generation will use fallback records")


# ── API Setup ─────────────────────────────────────────────────────────
app = FastAPI(
    title="KoraAI Enterprise API",
    description="API for high-throughput synthetic data generation and processing",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from contextlib import asynccontextmanager

@asynccontextmanager
async def _lifespan(app):
    """Auto-start Ollama when the API boots."""
    import asyncio
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _ensure_ollama_running)
    yield

app.router.lifespan_context = _lifespan

# ── Global State ────────────────────────────────────────────────────
# In a real enterprise setup, this would be Redis/Celery.
# We use an in-memory dictionary for this self-contained appliance.
TASK_STORE: Dict[str, Dict[str, Any]] = {}

# ── Health Check ─────────────────────────────────────────────────────
@app.get("/api/health", tags=["System"])
def health_check():
    """Lightweight liveness probe used by the launcher to detect when the API is ready."""
    import time as _time
    return {
        "status": "ok",
        "version": "2.0.0",
        "engine": kora_config.INFERENCE_ENGINE,
        "ollama_model": kora_config.OLLAMA_MODEL,
        "ollama_up": _ollama_is_up(),
        "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
    }

class TaskStatus(str, Enum):
    PENDING = "PENDING"
    PROFILING = "PROFILING"
    GENERATING = "GENERATING"
    VERIFYING = "VERIFYING"
    EXPORTING = "EXPORTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

# ── Pydantic Models ──────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    num_records: int = Field(100, ge=1, le=1000000, description="Number of records to generate")
    table_name: Optional[str] = Field(None, description="Specific table to generate (if relational)")
    export_formats: List[str] = Field(["jsonl", "csv"], description="Formats to export: jsonl, csv, parquet, excel, sql")
    turbo: bool = Field(False, description="Enable Turbo mode (faster, slightly less accurate)")

class JobResponse(BaseModel):
    task_id: str
    status: str
    message: str

class JobPayload(BaseModel):
    req: GenerateRequest
    profile: Optional[dict] = None
    source_path: Optional[str] = None
    is_sql: bool = False

# ── Background Task Logic ────────────────────────────────────────────
def run_kora_pipeline_background(task_id: str, profile_data: dict, req: GenerateRequest, source_path: str = None, is_sql: bool = False):
    try:
        TASK_STORE[task_id]["status"] = TaskStatus.PROFILING
        import hashlib

        # 1. OPTIONAL: Fine-tune LoRA on sample (GPU only, threshold from config)
        current_model = kora_config.DEFAULT_MODEL
        if source_path and kora_config.INFERENCE_ENGINE == "unsloth":
            _tables_dict = profile_data.get("tables", {})
            first_table  = list(_tables_dict.keys())[0] if _tables_dict else None
            row_count    = _tables_dict.get(first_table, {}).get("row_count", 0) if first_table else 0

            sample_hash    = hashlib.md5(source_path.encode()).hexdigest()[:8]
            lora_cache_dir = kora_config.LORA_CACHE_DIR
            cached_adapter = os.path.join(lora_cache_dir, f"adapter_{sample_hash}")

            if os.path.exists(cached_adapter):
                _api_logger.info(f"Reusing cached LoRA adapter: {cached_adapter}")
                current_model = cached_adapter

            elif row_count >= kora_config.LORA_MIN_ROWS:
                # Fine-tune LoRA on GPU using the sample
                import importlib.util as _iutil
                if _iutil.find_spec("unsloth") is not None:
                    TASK_STORE[task_id]["message"] = (
                        f"Fine-tuning LoRA on {row_count} rows (GPU: {kora_config.GPU_NAME})..."
                    )
                    _api_logger.info(
                        f"Starting LoRA fine-tune | model={kora_config.DEFAULT_MODEL} "
                        f"| rows={row_count} | output={cached_adapter}"
                    )
                    from train_factory import GoldenTrainer
                    os.makedirs(lora_cache_dir, exist_ok=True)
                    trainer = GoldenTrainer(model_name=kora_config.DEFAULT_MODEL)
                    trainer.train(source_path, output_dir=cached_adapter)
                    current_model = cached_adapter
                    _api_logger.info(f"LoRA adapter saved to {cached_adapter}")
                else:
                    _api_logger.info("Unsloth not installed — skipping LoRA fine-tune, using base Ollama model.")
            else:
                _api_logger.info(
                    f"Sample too small ({row_count} rows < {kora_config.LORA_MIN_ROWS}) — "
                    "skipping LoRA fine-tune, using base model."
                )
        elif source_path and kora_config.INFERENCE_ENGINE != "unsloth":
            _api_logger.info("Engine is Ollama (CPU) — LoRA fine-tune requires GPU/unsloth. Skipping.")


        # 2. GENERATION 
        TASK_STORE[task_id]["status"] = TaskStatus.GENERATING
        TASK_STORE[task_id]["message"] = "Forging synthetic records..."
        foundry = GoldenFoundry(model_path=current_model, profile_data=profile_data, turbo=req.turbo)
        
        if len(profile_data.get("tables", {})) > 1:
            results = foundry.forge_relational(num_records=req.num_records, output_dir=f"kora_relational_output_{task_id}")
            is_relational = True
        else:
            results = foundry.forge(num_records=req.num_records)
            is_relational = False
        
        # 3. VERIFICATION
        TASK_STORE[task_id]["status"] = TaskStatus.VERIFYING
        TASK_STORE[task_id]["message"] = "Quality Council auditing data..."
        council = QualityCouncil(profile_data=profile_data, sample_path=source_path)
        
        if is_relational:
            audit_results = {
                'score': 100, 'issues': [], 'passed_checks': [], 'table_reports': {}
            }
            avg_score = 0
            for t_name, t_data in results.items():
                r = council.verify(t_data, table_name=t_name)
                audit_results['table_reports'][t_name] = r
                avg_score += r['score']
                # Aggregate global stats
                audit_results['issues'].extend([f"[{t_name}] {i}" for i in r.get("issues", [])])
                audit_results['passed_checks'].extend(r.get("passed_checks", []))
            
            # Remove duplicated passed checks and average the score
            audit_results['passed_checks'] = list(set(audit_results['passed_checks']))
            audit_results['score'] = round(avg_score / len(results), 2) if results else 0
        else:
            first_table = list(profile_data.get("tables", {}).keys())[0] if profile_data.get("tables") else None
            audit_results = council.verify(results, table_name=first_table)
        
        # 4. REPORTING & EXPORT
        TASK_STORE[task_id]["status"] = TaskStatus.EXPORTING
        TASK_STORE[task_id]["message"] = "Generating reports and exports..."
        
        output_dir = os.path.join("kora_exports", task_id)
        os.makedirs(output_dir, exist_ok=True)
        
        reporter = KoraReporter()
        report_path = reporter.generate_report(audit_results, results, sample_path=source_path, output_path=os.path.join(output_dir, "report.html"))
        
        exporter = KoraExporter(output_dir=output_dir)
        if isinstance(results, dict):
            exported_files = exporter.export_relational(results, formats=req.export_formats)
        else:
            exported_files = exporter.export(results, table_name="synthetic_data", formats=req.export_formats)
        
        # Save JSON output directly for UI fetching
        json_output_path = os.path.join(output_dir, "payload.json")
        with open(json_output_path, "w") as f:
            json.dump(results, f, cls=KoraEncoder)
            
        TASK_STORE[task_id]["status"] = TaskStatus.COMPLETED
        TASK_STORE[task_id]["message"] = "KoraAI Pipeline: Success! All artifacts ready."
        TASK_STORE[task_id]["progress"] = 100
        TASK_STORE[task_id]["artifacts"] = {
            "report_path": report_path,
            "json_payload": json_output_path,
            "exported_files": exported_files,
            "overall_score": audit_results.get("score", 0)
        }
        
    except Exception as e:
        import traceback
        print(f"❌ Background Pipeline Crash: {str(e)}")
        print(traceback.format_exc())
        TASK_STORE[task_id]["status"] = TaskStatus.FAILED
        TASK_STORE[task_id]["error"] = str(e)
        TASK_STORE[task_id]["message"] = f"Error: {str(e)}"

# ── API Endpoints ────────────────────────────────────────────────────
@app.get("/api/v1/health")
async def health_check_v1():
    return {"status": "ok", "engine": kora_config.INFERENCE_ENGINE}

@app.get("/api/v1/system/hardware")
async def get_hardware_status():
    """Détecte le GPU via pynvml et retourne le tier de puissance KoraAI."""
    vram_gb = kora_config.GPU_VRAM_GB
    gpu_name = kora_config.GPU_NAME
    engine = kora_config.INFERENCE_ENGINE
    model = kora_config.DEFAULT_MODEL

    if vram_gb >= 240:
        return {"status": "TITAN", "vram": f"{vram_gb:.0f}GB VRAM", "gpu": gpu_name, "engine": engine, "model": model, "color": "#f97316"}
    elif vram_gb >= 40:
        return {"status": "ENTERPRISE", "vram": f"{vram_gb:.0f}GB VRAM", "gpu": gpu_name, "engine": engine, "model": model, "color": "#22c55e"}
    elif vram_gb >= 16:
        return {"status": "PRO", "vram": f"{vram_gb:.0f}GB VRAM", "gpu": gpu_name, "engine": engine, "model": model, "color": "#6366f1"}
    elif vram_gb > 0:
        return {"status": "STANDARD", "vram": f"{vram_gb:.0f}GB VRAM", "gpu": gpu_name, "engine": engine, "model": model, "color": "#94a3b8"}
    else:
        return {"status": "OLLAMA/CPU", "vram": "0GB VRAM", "gpu": "No GPU", "engine": engine, "model": kora_config.OLLAMA_MODEL, "color": "#6366f1"}

@app.get("/api/v1/system/reports")
async def get_recent_reports():
    """Returns a list of recent reports found in the kora_exports directory."""
    reports = []
    base_dir = "kora_exports"
    if os.path.exists(base_dir):
        for task_id in os.listdir(base_dir):
            task_dir = os.path.join(base_dir, task_id)
            if os.path.isdir(task_dir):
                report_path = os.path.join(task_dir, "report.html")
                if os.path.exists(report_path):
                    reports.append({
                        "id": task_id,
                        "date": os.path.getmtime(report_path),
                        "url": f"/api/v1/download/{task_id}/report.html"
                    })
    reports.sort(key=lambda x: x["date"], reverse=True)
    return {"reports": reports[:6]}

@app.post("/api/v1/profile", response_model=JobResponse)
async def upload_and_profile(file: UploadFile = File(...)):
    """Upload a CSV/JSONL file to generate a data profile. Runs synchronously since it's fast."""
    os.makedirs("uploads", exist_ok=True)
    file_path = os.path.join("uploads", file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())
        
    try:
        # SmartProfiler expects a path or list of paths
        profiler = SmartProfiler(file_path)
        profile_data = profiler.analyze()
        
        # Return the raw profile
        return JSONResponse(status_code=200, content={"status": "success", "profile": profile_data})
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/generate", response_model=JobResponse)
async def start_generation(payload: JobPayload, background_tasks: BackgroundTasks):
    """
    Start an asynchronous generation job. 
    Requires the profile JSON in the request body (or saved to disk in a full implementation).
    """
    req = payload.req
    profile = payload.profile
    source_path = payload.source_path
    is_sql = payload.is_sql

    if not profile:
        # Fallback to local data_profile.json
        if not os.path.exists("data_profile.json"):
            raise HTTPException(status_code=400, detail="No profile provided and data_profile.json not found locally.")
        with open("data_profile.json", "r") as f:
            profile = json.load(f)

    task_id = str(uuid.uuid4())
    TASK_STORE[task_id] = {
        "status": TaskStatus.PENDING,
        "progress": 0,
        "config": req.dict()
    }
    
    background_tasks.add_task(run_kora_pipeline_background, task_id, profile, req, source_path, is_sql)
    
    return JobResponse(
        task_id=task_id, 
        status=TaskStatus.PENDING, 
        message=f"Generation job {task_id} added to the background queue."
    )

@app.get("/api/v1/status/{task_id}")
async def get_job_status(task_id: str):
    """Get the current status of a generation job."""
    if task_id not in TASK_STORE:
        raise HTTPException(status_code=404, detail="Task ID not found")
        
    return TASK_STORE[task_id]

@app.get("/api/v1/download/{task_id}/{filename}")
async def download_artifact(task_id: str, filename: str):
    """Download an exported file from a completed job."""
    file_path = os.path.join("kora_exports", task_id, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
        
    return FileResponse(path=file_path, filename=filename)

# ── Static Frontend Serving ───────────────────────────────────────────
UI_DIR = os.path.join(os.path.dirname(__file__), "kora-ui", "dist")

if os.path.isdir(UI_DIR):
    # Mount static files (js, css, assets)
    app.mount("/assets", StaticFiles(directory=os.path.join(UI_DIR, "assets")), name="assets")
    
    # Catch-all route to serve the SPA `index.html` for any non-API routes
    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        
        # Check if they are requesting a specific file that exists in dist (like favicon.ico)
        specific_file = os.path.join(UI_DIR, full_path)
        if os.path.isfile(specific_file):
            return FileResponse(specific_file)
            
        # Otherwise, serve the React index.html
        return FileResponse(os.path.join(UI_DIR, "index.html"))
else:
    # Fallback if UI is not built: redirect root to /docs instead of 404
    @app.get("/")
    async def root_redirect():
        return RedirectResponse(url="/docs")

if __name__ == "__main__":
    import uvicorn
    # Try high-performance loop on Linux
    try:
        import uvloop
        uvloop.install()
        print("⚡ KoraAI: uvloop high-performance event loop installed.")
    except ImportError:
        pass
    uvicorn.run(app, host="0.0.0.0", port=8000)
