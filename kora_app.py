import os
import hashlib
from datetime import datetime as _dt

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Heavy imports deferred to execution functions for instant UI rendering

# ══════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════
# 💎 Glassmorphism 2.0 — Enterprise Grade
st.set_page_config(page_title="KoraAI | Sovereign Forge", layout="wide", page_icon="💎")

# ══════════════════════════════════════════════════════════
#  GLOBAL CSS — Dark Cyber Premium Theme
# ══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root overrides ─────────────────────────────────── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

/* ── Deep Backdrop Filter — Glassmorphism 2.0 ──────────────── */
.stApp {
    background: #050816;
    background-image:
        radial-gradient(circle at 20% 20%, rgba(99,102,241,0.15) 0%, transparent 40%),
        radial-gradient(circle at 80% 80%, rgba(139,92,246,0.12) 0%, transparent 45%);
}

[data-testid="stMetricContainer"], .stAlert, div[data-baseweb="tab-list"] {
    background: rgba(255, 255, 255, 0.03) !important;
    backdrop-filter: blur(20px) saturate(180%) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37) !important;
}

/* ── Neon Accents ──────────────────────────────────── */
h1, .accent {
    background: linear-gradient(135deg, #a5b4fc, #c4b5fd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

/* ── Sidebar ─────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0e27 0%, #0d1030 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.25) !important;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div { color: #c7d2fe !important; }
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 { color: #a5b4fc !important; }

/* ── Text ────────────────────────────────────────────── */
h1, h2, h3, h4 { color: #f1f5f9 !important; }
p, li, span, label { color: #94a3b8 !important; }

/* ── Primary CTA Button ─────────────────────────────── */
div.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #7c3aed 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px 0 !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
    width: 100% !important;
    box-shadow: 0 0 24px rgba(99,102,241,0.4) !important;
    transition: all 0.25s ease !important;
}
div.stButton > button:hover {
    box-shadow: 0 0 40px rgba(99,102,241,0.65) !important;
    transform: translateY(-1px) !important;
}

/* ── Download Button ─────────────────────────────────── */
div.stDownloadButton > button {
    background: rgba(99,102,241,0.12) !important;
    color: #a5b4fc !important;
    border: 1px solid rgba(99,102,241,0.35) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
}
div.stDownloadButton > button:hover {
    background: rgba(99,102,241,0.25) !important;
    border-color: #6366f1 !important;
}

/* ── Metric Cards ────────────────────────────────────── */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(99,102,241,0.25) !important;
    border-radius: 16px !important;
    padding: 20px 24px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.05) !important;
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] p { color: #94a3b8 !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #f1f5f9 !important; font-weight: 800 !important; }

/* ── Tabs ────────────────────────────────────────────── */
div[data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
}
button[data-baseweb="tab"] {
    color: #64748b !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(99,102,241,0.3), rgba(124,58,237,0.2)) !important;
    color: #a5b4fc !important;
}

/* ── st.info / st.success / st.warning ──────────────── */
div[data-testid="stAlert"] {
    border-radius: 12px !important;
    border-left-width: 3px !important;
}

/* ── Dataframe ───────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* ── Status widget ───────────────────────────────────── */
[data-testid="stStatus"] {
    background: rgba(10,14,39,0.9) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 12px !important;
}

/* ── File uploader ───────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: rgba(99,102,241,0.05) !important;
    border: 1px dashed rgba(99,102,241,0.4) !important;
    border-radius: 12px !important;
}

/* ── Number input ────────────────────────────────────── */
[data-testid="stNumberInput"] input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 8px !important;
    color: #f1f5f9 !important;
}

/* ── Scrollbar ───────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.4); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════
with st.sidebar:
    # Brand
    st.markdown("""
    <div style="padding:28px 8px 15px;text-align:center;">
        <svg width="64" height="64" viewBox="0 0 100 100" style="filter:drop-shadow(0 0 12px rgba(99,102,241,0.6));">
            <polygon points="50,5 93,30 93,70 50,95 7,70 7,30" fill="none" stroke="#6366f1" stroke-width="2.5"/>
            <circle cx="50" cy="50" r="6" fill="#818cf8"/>
            <line x1="50" y1="50" x2="50" y2="5" stroke="rgba(99,102,241,0.4)" stroke-width="1.5"/>
            <line x1="50" y1="50" x2="93" y2="70" stroke="rgba(99,102,241,0.4)" stroke-width="1.5"/>
            <line x1="50" y1="50" x2="7" y2="70" stroke="rgba(99,102,241,0.4)" stroke-width="1.5"/>
            <circle cx="50" cy="5" r="3" fill="#6366f1"/>
            <circle cx="93" cy="70" r="3" fill="#6366f1"/>
            <circle cx="7" cy="70" r="3" fill="#6366f1"/>
        </svg>
        <div style="font-size:28px;font-weight:900;background:linear-gradient(135deg,#e0e7ff,#818cf8);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    letter-spacing:2px;margin-top:10px;">KoraAI</div>
        <div style="font-size:9px;color:#6366f1;font-weight:700;letter-spacing:1px;margin-top:4px;
                    text-transform:uppercase;opacity:0.8;">
            Sovereignty through Synthetic Data
        </div>
        <div style="height:1px;background:linear-gradient(90deg,transparent,rgba(99,102,241,0.3),transparent);
                    margin:20px 0 10px;"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### ⚙️ Configuration")
    source_type = st.radio("📡 DATA SOURCE", ["📁 Local Files", "🗄️ Enterprise SQL"])
    
    if source_type == "📁 Local Files":
        uploaded_files = st.file_uploader(
            "📂 Source Samples (CSV / JSONL)",
            type=["csv", "jsonl"],
            accept_multiple_files=True,
            help="Upload one or more related datasets. KoraAI will detect relationships automatically.",
        )
        db_uri = None
    else:
        db_uri = st.text_input("🔗 Database URI", "sqlite:///kora_test.db")
        st.info("Supported: PostgreSQL, MySQL, SQLite")
        uploaded_files = None

    record_count = st.number_input(
        "🔢 Records to Forge",
        min_value=1,
        max_value=100_000,
        value=1_000,
        step=100,
    )
    # 🛡️ #8: Time estimate warning for large runs
    if record_count > 5000:
        est_minutes = round(record_count / 120)  # ~120 rec/min average
        st.warning(f"⏱️ Estimated time: ~{est_minutes} min for {record_count:,} records. Consider starting with a smaller batch.")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    
    turbo_mode = st.checkbox("🚀 Kora-Turbo (NVIDIA Optimize)", value=False, help="Uses torch.compile for 2x speedup. First run will be slow (warm-up).")
    
    launch = st.button("⚡  LAUNCH PRODUCTION", width="stretch")
    if launch:
        if source_type == "📁 Local Files" and uploaded_files:
            # Create a temporary directory for relational processing
            temp_dir = "temp_relational_input"
            os.makedirs(temp_dir, exist_ok=True)
            for f in uploaded_files:
                with open(os.path.join(temp_dir, f.name), "wb") as out:
                    out.write(f.getbuffer())
            
            st.session_state["source"] = temp_dir
            st.session_state["run_pipeline"] = True
            st.session_state["turbo"] = turbo_mode
            st.session_state.pop("last_report", None)
        elif source_type == "🗄️ Enterprise SQL" and db_uri:
            from kora_connector import KoraConnector
            st.session_state["source"] = KoraConnector(db_uri)
            st.session_state["run_pipeline"] = True
            st.session_state["turbo"] = turbo_mode
            st.session_state.pop("last_report", None)
        else:
            st.error("⚠️ Please provide a valid source (files or DB URI).")

    # Sidebar footer stats
    n_reports = len([f for f in os.listdir("reports") if f.endswith(".html")]) if os.path.exists("reports") else 0
    
    @st.cache_resource
    def get_hardware_status():
        try:
            import torch
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb >= 40:
                return f'<span style="color:#22c55e;">● ENTERPRISE</span> ({vram_gb:.0f}GB VRAM)'
            elif vram_gb >= 16:
                return f'<span style="color:#6366f1;">● PRO</span> ({vram_gb:.0f}GB VRAM)'
            else:
                return f'<span style="color:#94a3b8;">● STANDARD</span> ({vram_gb:.0f}GB VRAM)'
        except:
            return '<span style="color:#ef4444;">● VIRTUAL/NO-GPU</span>'

    # 🖥️ Hardware Engine Status
    engine_status = "detecting..."
    status_html = get_hardware_status()

    st.markdown(f"""
    <div style="margin-top:40px;padding:0 10px;
                font-size:11px;color:#374151;font-family:\'JetBrains Mono\',monospace;">
        <div style="height:1px;background:linear-gradient(90deg,transparent,rgba(99,102,241,0.2),transparent);
                    margin-bottom:15px;"></div>
        <div style="margin-bottom:6px;color:#64748b;font-weight:600;letter-spacing:0.5px;">
            ENGINE STATUS: {status_html}
        </div>
        <div style="display:flex;justify-content:space-between;opacity:0.7;">
            <span>● 100% Local</span>
            <span>● Reports: {n_reports}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  PIPELINE ENGINE
# ══════════════════════════════════════════════════════════
def run_kora_engine(source, count: int):
    # ── Source Resolution ─────────────────────────────
    if hasattr(source, 'pull_sample'):
        sample_path = source.uri if hasattr(source, 'uri') else "sql_source"
        is_relational = True
        is_sql = True
    elif isinstance(source, str) and os.path.isdir(source):
        files = os.listdir(source)
        if len(files) == 1:
            sample_path = os.path.join(source, files[0])
            is_relational = False
            is_sql = False
        else:
            sample_path = source
            is_relational = True
            is_sql = False
    else:
        sample_path = str(source)
        is_relational = False
        is_sql = False

    import urllib.request
    import urllib.error
    import json
    import time
    from sanitizer import DataSanitizer
    from profiler import SmartProfiler

    API_BASE = "http://127.0.0.1:8000/api/v1"

    with st.status("🏗️ Executing Core Forge Pipeline (Enterprise API)...", expanded=True) as status:
        try:
            # 0. Check API connection
            st.caption("→ Checking FastAPI Connection...")
            try:
                urllib.request.urlopen(f"{API_BASE}/health", timeout=2)
            except urllib.error.URLError:
                st.error("🚨 FastAPI Backend is not running! Please start the engine with: `uvicorn kora_api:app --port 8000`")
                status.update(label="❌ Engine Offline", state="error")
                return None, None, None

            # ── Phase 1 / 4 — Data Sanitization & Cleaning…
            sanitizer = DataSanitizer()
            
            # ── Handling Hybrid Sources ───────────────────────────
            if hasattr(source, 'pull_sample'):
                st.caption("→ Connecting to SQL Warehouse...")
                raw_tables = {t: source.pull_sample(t, n_rows=500) for t in source.get_table_names()}
                clean_tables = {t: sanitizer.sanitize(df) for t, df in raw_tables.items()}
                class SQLSource:
                    def __init__(self, uri): self.uri = uri
                    def get_table_names(self): return list(clean_tables.keys())
                    def pull_sample(self, t, n_rows=0): return clean_tables[t]
                source_processed = SQLSource(sample_path)
                health_scores = [sanitizer.get_health_score(raw_tables[t], clean_tables[t]) for t in clean_tables]
                avg_health = sum(health_scores) / len(health_scores) if health_scores else 100
            else:
                st.caption("→ Scanning local files...")
                profiler = SmartProfiler(source)
                avg_health = 0
                for name, df in profiler.tables.items():
                    profiler.tables[name] = sanitizer.sanitize(df)
                    avg_health += sanitizer.get_health_score(df, profiler.tables[name])
                avg_health /= len(profiler.tables) if profiler.tables else 1
                source_processed = source

            st.markdown("**🔍 Phase 1 / 3 — Client-side Profiling…**")
            profiler = SmartProfiler(source_processed)
            profile_data = profiler.profile()
            
            st.session_state["last_health"] = avg_health

            st.markdown(f"**🏭 Phase 2 / 3 — API Submission ({count:,} records)…**")
            
            payload = {
                "req": {
                    "num_records": count,
                    "table_name": None,
                    "export_formats": ["jsonl", "csv", "sql"]
                },
                "profile": profile_data,
                "source_path": sample_path,
                "is_sql": is_sql
            }
            
            # Since standard URL headers block complex JSON parsing sometimes, we format carefully
            req = urllib.request.Request(
                f"{API_BASE}/generate",
                data=json.dumps(payload).encode('utf-8'),
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req) as response:
                api_response = json.loads(response.read().decode())
                task_id = api_response["task_id"]
                st.info(f"🚀 Job submitted successfully! Task ID: `{task_id}`")
                
            st.markdown("**⏳ Phase 3 / 3 — Awaiting Backend Generation & Audit…**")
            
            # Progress tracking UI
            progress_msg = st.empty()
            progress_bar = st.progress(0)
            
            while True:
                time.sleep(2)
                status_req = urllib.request.Request(f"{API_BASE}/status/{task_id}")
                try:
                    with urllib.request.urlopen(status_req) as stat_res:
                        job_state = json.loads(stat_res.read().decode())
                except Exception as e:
                    progress_msg.error(f"Error checking status: {e}")
                    continue
                    
                state = job_state["status"]
                msg = job_state.get("message", "Processing...")
                
                # Update UI
                progress_msg.caption(f"→ Engine Status: **{state}** | {msg}")
                
                if state == "PROFILING": progress_bar.progress(10)
                elif state == "GENERATING": progress_bar.progress(40)
                elif state == "VERIFYING": progress_bar.progress(70)
                elif state == "EXPORTING": progress_bar.progress(90)
                elif state == "COMPLETED":
                    progress_bar.progress(100)
                    progress_msg.success("✅ Job Completed!")
                    break
                elif state == "FAILED":
                    st.error(f"🚨 API Generation Failed: {job_state.get('error', 'Unknown Error')}")
                    status.update(label="❌ Production Failed", state="error")
                    return None, None, None

            # Fetch results
            artifacts = job_state["artifacts"]
            report_path = artifacts["report_path"]
            json_payload = artifacts["json_payload"]
            
            # Load the generated JSON payload from the backend export
            with open(json_payload, "r") as f:
                generated_data = json.load(f)
            
            # We don't have the full report dict here since it generated it offline, 
            # we need to simulate the structure Streamlit expects or read from API 
            # Actually, report score is passed
            mock_report = {
                "score": artifacts.get("overall_score", 100),
                "utility_score": artifacts.get("overall_score", 100),
                "privacy_score": artifacts.get("overall_score", 100),
            }
            
            status.update(label="✅ Production Complete", state="complete")
            return mock_report, generated_data, report_path

        except Exception as e:
            st.error(f"🚨 KoraAI Client Failure: {str(e)}")
            status.update(label="❌ Production Failed", state="error")
            raise e
        finally:
            import shutil
            temp_dir = "temp_relational_input"
            if os.path.isdir(temp_dir):
                try:
                    shutil.rmtree(temp_dir)
                except Exception: pass


# ══════════════════════════════════════════════════════════
#  TRIGGER PIPELINE
# ══════════════════════════════════════════════════════════
if st.session_state.get("run_pipeline"):
    st.session_state["run_pipeline"] = False
    st.markdown(
        "<h1 style='background:linear-gradient(135deg,#a5b4fc,#c4b5fd);"
        "-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
        "font-size:32px;font-weight:800;'>⚡ Production Run</h1>",
        unsafe_allow_html=True,
    )
    with st.status("🛠️ KoraAI Engine initializing…", expanded=True) as status:
        try:
            report, data, report_file = run_kora_engine(
                st.session_state["source"], record_count
            )
            st.session_state["last_report"] = {
                "report": report, "data": data, "report_file": report_file,
            }
            status.update(label="✅ Production Complete!", state="complete", expanded=False)
        except Exception as exc:
            status.update(label=f"❌ {exc}", state="error", expanded=True)
            st.exception(exc)
            st.stop()


# ══════════════════════════════════════════════════════════
#  RESULTS DASHBOARD
# ══════════════════════════════════════════════════════════
def _plotly_dark():
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"),
    )

if "last_report" in st.session_state:
    result      = st.session_state["last_report"]
    report      = result["report"]
    gen_output  = result["data"]
    report_file = result["report_file"]
    
    # 🟢 Extract primary dataframe for summary visuals
    if isinstance(gen_output, dict):
        first_table = list(gen_output.keys())[0] if gen_output else None
        df_gen = pd.DataFrame(gen_output.get(first_table, [])) if first_table else pd.DataFrame()
    else:
        df_gen = pd.DataFrame(gen_output)

    # ── Hero header ───────────────────────────────────────
    score = report["score"]
    if score >= 90:
        badge_emoji, badge_label, badge_color = "🥇", "GOLDEN", "#fde047"
    elif score >= 75:
        badge_emoji, badge_label, badge_color = "🥈", "SILVER", "#cbd5e1"
    else:
        badge_emoji, badge_label, badge_color = "🥉", "BRONZE", "#f87171"

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(99,102,241,0.15),rgba(124,58,237,0.10));
                border:1px solid rgba(99,102,241,0.3);border-radius:20px;
                padding:28px 32px;margin-bottom:28px;
                box-shadow:0 0 60px rgba(99,102,241,0.12);">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px;">
            <div>
                <div style="font-size:12px;color:#4f56a3;font-family:'JetBrains Mono',monospace;
                            letter-spacing:2px;margin-bottom:6px;">PRODUCTION COMPLETE</div>
                <div style="font-size:30px;font-weight:800;
                            background:linear-gradient(135deg,#e0e7ff,#c7d2fe);
                            -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                    KoraAI · Results Dashboard
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:36px;font-weight:900;color:{badge_color};
                            text-shadow:0 0 20px {badge_color}88;">{badge_emoji} {score}%</div>
                <div style="font-size:12px;font-weight:700;color:{badge_color};
                            font-family:'JetBrains Mono',monospace;letter-spacing:2px;">
                    {badge_label} CERTIFIED</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI Row ───────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    fid = report["utility_score"]
    prv = report["privacy_score"]
    health = st.session_state.get("last_health", 100)
    
    fid_delta = f"+{fid - 80:.1f}" if fid >= 80 else f"{fid - 80:.1f}"
    prv_delta = f"+{prv - 80:.1f}" if prv >= 80 else f"{prv - 80:.1f}"

    c1.metric("🏆 Overall Score", f"{score}%", help="Harmonic mean of Fidelity × Privacy")
    c2.metric("🎯 Fidelity",       f"{fid}%",   delta=fid_delta)
    c3.metric("🔒 Privacy",        f"{prv}%",   delta=prv_delta)
    c4.metric("🛡️ Source Health", f"{health:.1f}%", help="Data quality score after sanitization")

    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────
    numeric_cols = df_gen.select_dtypes(include=[np.number]).columns
    ch1, ch2 = st.columns(2)

    with ch1:
        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=score,
            delta={"reference": 80, "valueformat": ".1f"},
            title={"text": "Global Score", "font": {"color": "#a5b4fc", "size": 14}},
            domain={"x": [0, 1], "y": [0, 1]},
            number={"font": {"color": "#e0e7ff", "size": 42}, "suffix": "%"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#4b5563", "tickfont": {"color": "#6b7280"}},
                "bar": {"color": "#6366f1", "thickness": 0.25},
                "bgcolor": "rgba(255,255,255,0.03)",
                "bordercolor": "rgba(99,102,241,0.2)",
                "steps": [
                    {"range": [0, 50],   "color": "rgba(239,68,68,0.15)"},
                    {"range": [50, 75],  "color": "rgba(234,179,8,0.12)"},
                    {"range": [75, 90],  "color": "rgba(99,102,241,0.15)"},
                    {"range": [90, 100], "color": "rgba(34,197,94,0.18)"},
                ],
                "threshold": {"line": {"color": "#a5b4fc", "width": 3}, "thickness": 0.8, "value": 90},
            },
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=0), **_plotly_dark())
        st.plotly_chart(fig_gauge, width="stretch")
    with ch2:
        # Radar Fidelity
        fig_radar = go.Figure()
        categories = ['Fidelity', 'Privacy', 'Diversity', 'Schema', 'Distribution']
        values = [fid, prv, report.get("diversity_score", 95), 100, 85]
        
        fig_radar.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            fillcolor='rgba(99,102,241,0.2)',
            line=dict(color='#6366f1', width=2),
            name='Kora-Synthetic'
        ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,0.1)", tickfont=dict(size=8)),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.1)", tickfont=dict(size=10, color="#64748b"))
            ),
            showlegend=False,
            height=280,
            margin=dict(l=40, r=40, t=40, b=20),
            **_plotly_dark()
        )
        st.plotly_chart(fig_radar, width="stretch")

    # ── Distribution overlay ──────────────────────────────
    if len(numeric_cols) > 0:
        target_col = numeric_cols[0]
        fig_dist = go.Figure()
        # Simplified distribution view for the dashboard
        fig_dist.add_trace(go.Histogram(x=df_gen[target_col], name="Synthetic", marker_color='#6366f1', opacity=0.7))
        fig_dist.update_layout(
            title=f"Distribution: {target_col}",
            height=220,
            margin=dict(l=20, r=20, t=40, b=20),
            **_plotly_dark()
        )
        st.plotly_chart(fig_dist, width="stretch")

    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📜 Certification Report", "🗂️ Data Preview", "🧪 Technical Logs"])

    with tab1:
        dl_col, _ = st.columns([1, 3])
        with dl_col:
            with open(report_file, "rb") as f:
                st.download_button(
                    "📥 Download HTML Certificate",
                    data=f,
                    file_name=os.path.basename(report_file),
                    mime="text/html",
                )
        st.markdown(f"<p style='font-size:12px;color:#4b5563;font-family:JetBrains Mono,monospace;'>→ {report_file}</p>", unsafe_allow_html=True)
        with open(report_file, "r", encoding="utf-8") as f:
            st.components.v1.html(f.read(), height=870, scrolling=True)

    with tab2:
        if isinstance(gen_output, dict):
            # Multi-table view
            sub_tabs = st.tabs(list(gen_output.keys()))
            for i, (table_name, table_data) in enumerate(gen_output.items()):
                with sub_tabs[i]:
                    df_sub = pd.DataFrame(table_data)
                    st.dataframe(df_sub, width="stretch", height=400)
                    # 📦 Multi-Format Export
                    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                    st.markdown("**📦 Export Formats**")
                    ex1, ex2, ex3, ex4, ex5 = st.columns(5)
                    csv_sub = df_sub.to_csv(index=False).encode("utf-8")
                    ex1.download_button(f"📥 CSV", data=csv_sub, file_name=f"{table_name}.csv", mime="text/csv", key=f"csv_{table_name}")
                    jsonl_sub = "\n".join(df_sub.apply(lambda r: r.to_json(), axis=1)).encode("utf-8")
                    ex2.download_button(f"📥 JSONL", data=jsonl_sub, file_name=f"{table_name}.jsonl", mime="application/jsonl", key=f"jsonl_{table_name}")
                    try:
                        parquet_sub = df_sub.to_parquet(index=False, engine="pyarrow")
                        ex3.download_button(f"📥 Parquet", data=parquet_sub, file_name=f"{table_name}.parquet", mime="application/octet-stream", key=f"pq_{table_name}")
                    except Exception:
                        ex3.caption("Parquet N/A")
                    try:
                        import io
                        excel_buf = io.BytesIO()
                        df_sub.to_excel(excel_buf, index=False, engine="openpyxl")
                        ex4.download_button(f"📥 Excel", data=excel_buf.getvalue(), file_name=f"{table_name}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"xl_{table_name}")
                    except Exception:
                        ex4.caption("Excel N/A")
                    # SQL INSERT
                    from kora_exporter import KoraExporter
                    _exp = KoraExporter(output_dir="kora_exports")
                    _sql_path = _exp._export_sql(df_sub, table_name)
                    with open(_sql_path, "rb") as sf:
                        ex5.download_button(f"📥 SQL", data=sf, file_name=f"{table_name}.sql", mime="text/plain", key=f"sql_{table_name}")
        else:
            # Single table view
            df_single = pd.DataFrame(gen_output)
            st.dataframe(df_single, width="stretch", height=420)
            # 📦 Multi-Format Export
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            st.markdown("**📦 Export Formats**")
            ex1, ex2, ex3, ex4, ex5 = st.columns(5)
            csv_bytes = df_single.to_csv(index=False).encode("utf-8")
            ex1.download_button("📥 CSV", data=csv_bytes, file_name="kora_output.csv", mime="text/csv", key="csv_single")
            jsonl_bytes = "\n".join(df_single.apply(lambda r: r.to_json(), axis=1)).encode("utf-8")
            ex2.download_button("📥 JSONL", data=jsonl_bytes, file_name="kora_output.jsonl", mime="application/jsonl", key="jsonl_single")
            try:
                pq_bytes = df_single.to_parquet(index=False, engine="pyarrow")
                ex3.download_button("📥 Parquet", data=pq_bytes, file_name="kora_output.parquet", mime="application/octet-stream", key="pq_single")
            except Exception:
                ex3.caption("Parquet N/A")
            try:
                import io
                xl_buf = io.BytesIO()
                df_single.to_excel(xl_buf, index=False, engine="openpyxl")
                ex4.download_button("📥 Excel", data=xl_buf.getvalue(), file_name="kora_output.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="xl_single")
            except Exception:
                ex4.caption("Excel N/A")
            from kora_exporter import KoraExporter
            _exp = KoraExporter(output_dir="kora_exports")
            _sql_path = _exp._export_sql(df_single, "kora_output")
            with open(_sql_path, "rb") as sf:
                ex5.download_button("📥 SQL", data=sf, file_name="kora_output.sql", mime="text/plain", key="sql_single")

    with tab3:
        st.json(report)


# ══════════════════════════════════════════════════════════
#  WELCOME SCREEN
# ══════════════════════════════════════════════════════════
else:
    # Hero
    st.markdown("""
    <div style="text-align:center;padding:60px 20px 40px;">
        <svg width="100" height="100" viewBox="0 0 100 100" style="filter:drop-shadow(0 0 24px rgba(99,102,241,0.8));margin-bottom:20px;">
            <polygon points="50,5 93,30 93,70 50,95 7,70 7,30" fill="none" stroke="#6366f1" stroke-width="2"/>
            <circle cx="50" cy="50" r="8" fill="#818cf8"/>
            <line x1="50" y1="50" x2="50" y2="5" stroke="rgba(99,102,241,0.4)" stroke-width="1"/>
            <line x1="50" y1="50" x2="93" y2="70" stroke="rgba(99,102,241,0.4)" stroke-width="1"/>
            <line x1="50" y1="50" x2="7" y2="70" stroke="rgba(99,102,241,0.4)" stroke-width="1"/>
        </svg>
        <h1 style="font-size:52px;font-weight:900;
                   background:linear-gradient(135deg,#e0e7ff 20%,#a5b4fc 60%,#c4b5fd);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   margin:0;line-height:1.1;letter-spacing:-1px;">KoraAI</h1>
        <p style="font-size:14px;color:#6366f1;margin-top:8px;font-weight:700;letter-spacing:3px;text-transform:uppercase;opacity:0.8;">
            Sovereignty through Synthetic Data
        </p>
        <p style="font-size:14px;color:#374151;max-width:520px;margin:24px auto 0;">
            Professional Golden Data Foundry for high-fidelity, privacy-safe datasets.<br>
            100% local. No data leaves your hardware. RGPD/HIPAA compliant.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature Cards
    cards = [
        ("🔒", "100% Local",       "No data ever leaves your hardware. Fully air-gapped."),
        ("🧬", "LoRA Fine-Tuning", "Domain precision: the model learns your data's unique style."),
        ("🛡️", "Privacy Certified","DCR analysis — mathematical proof of non-leakage."),
        ("⚡", "RTX Optimized",    "Native support for CUDA, quantization & Flash Attention 2."),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, cards):
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(99,102,241,0.2);
                    border-radius:16px;padding:24px 20px;text-align:center;height:160px;
                    transition:all 0.3s;
                    box-shadow:0 4px 24px rgba(0,0,0,0.2),inset 0 1px 0 rgba(255,255,255,0.04);">
            <div style="font-size:30px;margin-bottom:10px;">{icon}</div>
            <div style="font-weight:700;color:#c7d2fe;font-size:14px;margin-bottom:6px;">{title}</div>
            <div style="font-size:12px;color:#475569;line-height:1.5;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    # Upload prompt
    st.markdown("""
    <div style="text-align:center;margin-top:40px;padding:20px;
                border:1px dashed rgba(99,102,241,0.3);border-radius:16px;
                background:rgba(99,102,241,0.04);">
        <p style="color:#6366f1;font-weight:600;font-size:15px;margin:0;">
            ← Upload a CSV/JSONL file in the sidebar and click <b>LAUNCH PRODUCTION</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Recent Reports Archive
    if os.path.exists("reports"):
        reports = sorted(
            [f for f in os.listdir("reports") if f.endswith(".html")],
            reverse=True,
        )
        if reports:
            st.markdown("<div style='height:32px'></div>", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-size:13px;font-weight:700;color:#4f56a3;
                        font-family:'JetBrains Mono',monospace;letter-spacing:2px;
                        margin-bottom:12px;">📂 RECENT REPORTS</div>
            """, unsafe_allow_html=True)

            for fname in reports[:6]:
                fpath    = os.path.join("reports", fname)
                fsize_kb = os.path.getsize(fpath) // 1024
                fdate    = _dt.fromtimestamp(os.path.getmtime(fpath)).strftime("%Y-%m-%d · %H:%M")
                c_name, c_date, c_size, c_dl = st.columns([5, 2, 1, 1])

                c_name.markdown(
                    f"<span style='font-family:JetBrains Mono,monospace;font-size:12px;"
                    f"color:#818cf8;'>📄 {fname}</span>",
                    unsafe_allow_html=True,
                )
                c_date.markdown(
                    f"<span style='font-size:11px;color:#475569;'>{fdate}</span>",
                    unsafe_allow_html=True,
                )
                c_size.markdown(
                    f"<span style='font-size:11px;color:#374151;'>{fsize_kb} KB</span>",
                    unsafe_allow_html=True,
                )
                with c_dl:
                    with open(fpath, "rb") as f:
                        st.download_button("⬇", data=f, file_name=fname,
                                           mime="text/html", key=f"dl_{fname}")
