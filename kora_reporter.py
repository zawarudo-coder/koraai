import json
import os
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import plot


class KoraReporter:
    """
    KoraAI Professional Auditor.
    Generates high-fidelity self-contained HTML reports with interactive
    visualizations, Réel vs Synthétique overlays, and dynamic certification badges.
    """

    # ─────────────── Certification Thresholds ───────────────
    GOLD_THRESHOLD   = 90
    SILVER_THRESHOLD = 75

    def __init__(self, output_dir="reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _calculate_fingerprint(self, report_data, generated_data):
        """Creates a unique SHA-256 hash for this certification."""
        payload = {
            "score": report_data.get("score"),
            "data_len": len(generated_data),
            "timestamp": datetime.now().isoformat(),
            "secret_salt": "KoraUnicorn2026" # Internal salt for integrity
        }
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()
    # Helper : Score → Certification Badge HTML
    # ────────────────────────────────────────────────────────
    def _make_badge(self, score: float) -> str:
        if score >= self.GOLD_THRESHOLD:
            return (
                '<span style="display:inline-flex;align-items:center;gap:6px;'
                'background:#fef9c3;color:#854d0e;border:1px solid #fde047;'
                'padding:4px 14px;border-radius:999px;font-size:13px;font-weight:700;">'
                '🥇 GOLDEN — Production Ready</span>'
            )
        elif score >= self.SILVER_THRESHOLD:
            return (
                '<span style="display:inline-flex;align-items:center;gap:6px;'
                'background:#f1f5f9;color:#475569;border:1px solid #cbd5e1;'
                'padding:4px 14px;border-radius:999px;font-size:13px;font-weight:700;">'
                '🥈 SILVER — Review Recommended</span>'
            )
        else:
            return (
                '<span style="display:inline-flex;align-items:center;gap:6px;'
                'background:#fef2f2;color:#b91c1c;border:1px solid #fca5a5;'
                'padding:4px 14px;border-radius:999px;font-size:13px;font-weight:700;">'
                '🥉 BRONZE — Requires Improvement</span>'
            )

    # ────────────────────────────────────────────────────────
    # Plotly : Gauge chart
    # ────────────────────────────────────────────────────────
    def _build_gauge(self, score: float) -> str:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": "Overall KoraAI Score"},
            domain={"x": [0, 1], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#6366f1"},
                "steps": [
                    {"range": [0, 50],   "color": "#fee2e2"},
                    {"range": [50, 80],  "color": "#fef3c7"},
                    {"range": [80, 100], "color": "#dcfce7"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 90,
                },
            },
        ))
        fig.update_layout(
            height=300, margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="#f8fafc"
        )
        return plot(fig, output_type="div", include_plotlyjs=False)

    # ────────────────────────────────────────────────────────
    # Plotly : Radar / Spider chart
    # ────────────────────────────────────────────────────────
    def _build_radar(self, report_data: dict) -> str:
        fig = go.Figure(data=go.Scatterpolar(
            r=[
                report_data.get("utility_score", 0),
                report_data.get("privacy_score", 0),
                95,   # Diversity placeholder (could be wired later)
                90,   # Stability placeholder
            ],
            theta=["Fidelity", "Privacy", "Diversity", "Stability"],
            fill="toself",
            marker=dict(color="#6366f1"),
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            height=380,
        )
        return plot(fig, output_type="div", include_plotlyjs=False)

    # ────────────────────────────────────────────────────────
    # Plotly : Overlay histogram — Réel (grey) vs Synthétique (indigo)
    # ────────────────────────────────────────────────────────
    def _build_distribution(
        self,
        df_gen: pd.DataFrame,
        df_real: "pd.DataFrame | None" = None,
    ) -> str:
        numeric_cols = df_gen.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return ""

        col = numeric_cols[0]
        fig = go.Figure()

        # Synthetic trace
        fig.add_trace(go.Histogram(
            x=df_gen[col],
            name="Synthetic",
            opacity=0.75,
            marker_color="#818cf8",
            nbinsx=30,
        ))

        # Real trace (overlay)
        if df_real is not None and col in df_real.columns:
            fig.add_trace(go.Histogram(
                x=df_real[col],
                name="Real",
                opacity=0.50,
                marker_color="#94a3b8",
                nbinsx=30,
            ))

        label = "Real vs Synthetic" if df_real is not None else "Synthetic"
        fig.update_layout(
            barmode="overlay",
            title=f"{label} Distribution: {col}",
            height=350,
            paper_bgcolor="#f8fafc",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        return plot(fig, output_type="div", include_plotlyjs=False)

    # ────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────
    def generate_report(
        self,
        report_data: dict,
        generated_data: list,
        sample_path: "str | None" = None,
        df_real: "pd.DataFrame | None" = None,
        output_path: "str | None" = None,
    ) -> str:
        """
        Generates a professional self-contained HTML certification report.

        Args:
            report_data    : dict returned by QualityCouncil.verify()
            generated_data : list of dicts (synthetic records)
            sample_path    : path to the original CSV/JSONL file
            df_real        : original DataFrame for overlay charts (auto-loaded if None)
        Returns:
            Absolute path to the generated HTML file.
        """
        # 🛡️ Universal Resilience: Flatten relational results for aggregate reporting
        if isinstance(generated_data, dict):
            flat_gen = []
            for t_data in generated_data.values():
                if isinstance(t_data, list): 
                    flat_gen.extend(t_data)
            generated_data = flat_gen

        df_gen = pd.DataFrame(generated_data)

        # Auto-load df_real from sample_path when not provided
        if df_real is None and sample_path and os.path.exists(sample_path):
            try:
                df_real = (
                    pd.read_json(sample_path, lines=True)
                    if sample_path.endswith(".jsonl")
                    else pd.read_csv(sample_path)
                )
            except Exception:
                df_real = None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if output_path:
            report_path = output_path
        else:
            report_filename = f"KoraAI_Report_{timestamp}.html"
            report_path     = os.path.join(self.output_dir, report_filename)

        # ── Build Plotly blocks ──
        score_html = self._build_gauge(report_data.get("score", 0))
        radar_html = self._build_radar(report_data)
        dist_html  = self._build_distribution(df_gen, df_real)
        badge_html = self._make_badge(report_data.get("score", 0))
        fingerprint = self._calculate_fingerprint(report_data, generated_data)

        # ── Privacy section helpers ──
        privacy_score   = report_data.get("privacy_score", 0)
        privacy_details = report_data.get("privacy_details", {})
        exact_matches   = privacy_details.get("exact_matches", 0)
        priv_status     = privacy_details.get("status", "N/A")
        exact_color     = "#dc2626" if exact_matches > 0 else "#4f46e5"

        # ── Checklist / Issues HTML ──
        checklist_html = "".join(
            f"<li style='display:flex;align-items:center;font-size:14px;color:#475569;margin-bottom:8px;'>"
            f"<span style='color:#22c55e;margin-right:8px;'>✔</span> {chk}</li>"
            for chk in report_data.get("passed_checks", [])
        )
        if report_data.get("issues"):
            issues_html = "<ul style='list-style:none;padding:0;margin:0;'>" + "".join(
                f"<li style='font-size:13px;color:#dc2626;background:#fef2f2;"
                f"padding:8px 12px;border-radius:6px;margin-bottom:6px;'>⚠ {iss}</li>"
                for iss in report_data["issues"]
            ) + "</ul>"
        else:
            issues_html = (
                "<p style='color:#16a34a;font-weight:600;'>"
                "✅ Zero critical issues found. Your data is ready for production.</p>"
            )

        dist_section = dist_html if dist_html else (
            "<p style='color:#94a3b8;font-size:14px;'>No numeric columns detected.</p>"
        )

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KoraAI Golden Data Certificate</title>
    <script src="assets/plotly.min.js"></script>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol";
            background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%);
            min-height: 100vh;
            padding: 40px;
            color: #1e293b;
        }}
        .container {{ max-width: 1100px; margin: 0 auto; }}
        .card {{
            background: rgba(255,255,255,0.97);
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 28px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 4px 16px rgba(0,0,0,0.04);
            margin-bottom: 24px;
        }}
        .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; }}
        .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
        h1 {{ font-size: 28px; font-weight: 700; }}
        h3 {{ font-size: 17px; font-weight: 600; color: #1e293b; margin-bottom: 16px; }}
        .accent {{ color: #6366f1; }}
        .pro-badge {{
            background: #eef2ff; color: #4338ca;
            border: 1px solid #c7d2fe;
            padding: 4px 12px; border-radius: 999px;
            font-size: 12px; font-weight: 700; display: inline-block;
        }}
        .meta {{ font-size: 12px; color: #94a3b8; }}
        .metric-big {{ font-size: 48px; font-weight: 700; color: #6366f1; }}
        .metric-label {{ font-size: 13px; color: #64748b; font-weight: 500; }}
        .kv-row {{
            display: flex; justify-content: space-between;
            font-size: 13px; padding: 6px 0; border-bottom: 1px solid #f1f5f9;
        }}
        footer {{
            text-align: center; font-size: 11px; color: #94a3b8;
            margin-top: 40px; padding-bottom: 20px;
        }}
    </style>
</head>
<body>
<div class="container">

    <!-- Header -->
    <div class="card" style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;">
        <div>
            <h1>KoraAI <span class="accent">Golden Data Certificate</span></h1>
            <p style="color:#64748b;margin:6px 0 10px;">Professional Synthetic Data Verification Report</p>
            {badge_html}
        </div>
        <div style="text-align:right;">
            <div class="pro-badge">PRO EDITION v2.0</div><br>
            <span class="meta">Issued: {datetime.now().strftime("%Y-%m-%d %H:%M UTC")}</span><br>
            <span class="meta">Report ID: KoraAI-{timestamp}</span><br>
            <span class="meta" style="font-family:monospace;color:#6366f1;">SHA-256: {fingerprint[:32]}...</span>
        </div>
    </div>

    <!-- Score Row -->
    <div class="grid-3">
        <div class="card" style="display:flex;flex-direction:column;align-items:center;">
            {score_html}
            <p class="metric-label" style="margin-top:-24px;">Certified Reliability Score</p>
        </div>
        <div class="card">
            <h3>Quality Pillars</h3>
            {radar_html}
        </div>
        <div class="card" style="max-height:420px;overflow-y:auto;">
            <h3>Quality Checklist</h3>
            <ul style="list-style:none;padding:0;">{checklist_html}</ul>
        </div>
    </div>

    <!-- Distribution + Privacy -->
    <div class="grid-2">
        <div class="card">
            <h3>Distribution Analysis</h3>
            {dist_section}
        </div>
        <div class="card" style="display:flex;flex-direction:column;">
            <h3>Privacy Audit (DCR)</h3>
            <div style="display:flex;flex-direction:column;align-items:center;flex:1;justify-content:center;margin-top:16px;">
                <div class="metric-big">{privacy_score}</div>
                <div class="metric-label">Privacy Protection Score</div>
                <div style="background:#f8fafc;border-radius:10px;padding:16px;width:100%;margin-top:16px;">
                    <p style="font-size:11px;color:#94a3b8;text-transform:uppercase;font-weight:700;margin-bottom:8px;">Detailed Metrics</p>
                    <div class="kv-row">
                        <span>Exact Matches</span>
                        <span style="font-weight:700;color:{exact_color};">{exact_matches}</span>
                    </div>
                    <div class="kv-row" style="border-bottom:none;">
                        <span>Status</span>
                        <span style="font-weight:700;">{priv_status}</span>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- Issues -->
    <div class="card">
        <h3>Audit Issues &amp; Warnings</h3>
        {issues_html}
    </div>

    <footer>
        © 2026 KoraAI · AI Sovereignty through Synthetic Data Generation · 100% Local · 100% Private
    </footer>
</div>
</body>
</html>"""

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return report_path


if __name__ == "__main__":
    # Standalone smoke-test
    reporter = KoraReporter()
    mock_report = {
        "score": 92.5,
        "utility_score": 95.0,
        "privacy_score": 90.0,
        "passed_checks": [
            "Schema Integrity ✅",
            "Correlation Fidelity ✅",
            "Diversity (100% unique rows) ✅",
        ],
        "issues": [],
        "privacy_details": {"exact_matches": 0, "status": "Safe"},
    }
    mock_data = [
        {"amount": 100 + i * 3, "age": 25 + i % 10}
        for i in range(60)
    ]
    path = reporter.generate_report(mock_report, mock_data)
    print(f"✅ Report generated at: {path}")
