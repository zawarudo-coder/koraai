import React, { useState } from 'react';
import { Layers, Zap, Shield, Database, UploadCloud, Play, Download, Server } from 'lucide-react';
import './App.css';

function App() {
  const [sourceType, setSourceType] = useState<'files' | 'sql'>('files');
  const [recordCount, setRecordCount] = useState<number>(1000);
  const [dbUri, setDbUri] = useState<string>('sqlite:///kora_test.db');
  const [isGenerating, setIsGenerating] = useState(false);
  const [files, setFiles] = useState<FileList | null>(null);

  const [taskId, setTaskId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<string>('IDLE');
  const [jobMessage, setJobMessage] = useState<string>('');
  const [progress, setProgress] = useState<number>(0);
  const [artifacts, setArtifacts] = useState<any>(null);

  const [hardware, setHardware] = useState<any>(null);
  const [reports, setReports] = useState<any[]>([]);

  React.useEffect(() => {
    // Fetch initial system status
    const fetchSystem = async () => {
      try {
        const API_BASE = "http://127.0.0.1:8000/api/v1";
        const hwRes = await fetch(`${API_BASE}/system/hardware`);
        if (hwRes.ok) setHardware(await hwRes.json());

        const rpRes = await fetch(`${API_BASE}/system/reports`);
        if (rpRes.ok) {
          const rpData = await rpRes.json();
          setReports(rpData.reports || []);
        }
      } catch (e) {
        console.error("System backend offline", e);
      }
    };
    fetchSystem();
  }, []);

  const startGeneration = async () => {
    setIsGenerating(true);
    setJobStatus('SUBMITTING');
    setProgress(5);
    setJobMessage('Uploading configuration and checking API...');

    try {
      const API_BASE = "http://127.0.0.1:8000/api/v1";

      // 1. If files exist, upload and profile first (Simulation for now assuming local path or we pass the raw file to backend)
      // Since our FastAPI takes the profile JSON, we'll hit `/api/v1/profile`
      let profile = null;
      let source_path = dbUri;

      if (sourceType === 'files' && files && files.length > 0) {
        setJobMessage('Uploading sample dataset for profiling...');
        const formData = new FormData();
        formData.append("file", files[0]);

        const resProf = await fetch(`${API_BASE}/profile`, {
          method: 'POST',
          body: formData,
        });
        if (!resProf.ok) throw new Error("Failed to profile source data.");
        const profData = await resProf.json();
        profile = profData.profile;
        source_path = `uploads/${files[0].name}`; // backend saves it here temporarily
      }

      setJobMessage('Submitting generation task to GPU Cluster...');

      // 2. Submit Generation Task
      const payload = {
        req: {
          num_records: recordCount,
          table_name: null,
          export_formats: ["jsonl", "csv", "sql"]
        },
        profile: profile,
        source_path: source_path,
        is_sql: sourceType === 'sql'
      };

      const resGen = await fetch(`${API_BASE}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!resGen.ok) throw new Error("Failed to submit generation task.");
      const genData = await resGen.json();

      const newTaskId = genData.task_id;
      setTaskId(newTaskId);
      setJobStatus('PENDING');

      // 3. Poll Status
      const pollInterval = setInterval(async () => {
        try {
          const resStat = await fetch(`${API_BASE}/status/${newTaskId}`);
          if (!resStat.ok) return;
          const statData = await resStat.json();

          setJobStatus(statData.status);
          setJobMessage(statData.message || statData.status);

          if (statData.status === 'PROFILING') setProgress(15);
          else if (statData.status === 'GENERATING') setProgress(45);
          else if (statData.status === 'VERIFYING') setProgress(75);
          else if (statData.status === 'EXPORTING') setProgress(90);
          else if (statData.status === 'COMPLETED') {
            setProgress(100);
            setArtifacts(statData.artifacts);
            clearInterval(pollInterval);
          } else if (statData.status === 'FAILED') {
            setJobMessage(`Error: ${statData.error}`);
            clearInterval(pollInterval);
          }
        } catch (e) {
          console.error("Polling error", e);
        }
      }, 2000);

    } catch (e: any) {
      setJobStatus('FAILED');
      setJobMessage(e.message || "Unknown error occurred");
    }
  };

  return (
    <div className="app-container">
      {/* Sidebar Configuration */}
      <aside className="sidebar pb-8">
        <div className="brand-container animate-fade-in">
          <Layers size={48} className="text-gradient mx-auto mb-2" strokeWidth={1.5} />
          <h1 className="brand-title text-gradient">KoraAI</h1>
          <div className="brand-subtitle">Sovereignty through Synthetic Data</div>
        </div>

        <div className="animate-slide-up" style={{ animationDelay: '0.1s' }}>
          <h3 className="text-secondary text-sm font-semibold mb-4 flex items-center gap-2">
            <Server size={16} /> Configuration
          </h3>

          <div className="input-group">
            <label className="input-label">📡 DATA SOURCE</label>
            <div className="flex gap-2 mb-3">
              <button
                className={`btn ${sourceType === 'files' ? 'btn-primary' : 'btn-secondary'} !py-2 !px-3 !text-xs`}
                onClick={() => setSourceType('files')}
              >
                Local Files
              </button>
              <button
                className={`btn ${sourceType === 'sql' ? 'btn-primary' : 'btn-secondary'} !py-2 !px-3 !text-xs`}
                onClick={() => setSourceType('sql')}
              >
                Enterprise SQL
              </button>
            </div>

            {sourceType === 'files' ? (
              <div className="kora-file-drop">
                <UploadCloud size={32} className="mx-auto text-muted mb-2" />
                <p className="text-sm font-semibold text-secondary">Drop CSV / JSONL</p>
                <input
                  type="file"
                  multiple
                  accept=".csv,.jsonl"
                  className="hidden"
                  onChange={(e) => setFiles(e.target.files)}
                />
                <button
                  className="btn btn-secondary mt-3 !py-1.5 !px-4 !text-xs"
                  onClick={() => (document.querySelector('input[type="file"]') as HTMLInputElement)?.click()}
                >
                  Browse Files
                </button>
                {files && files.length > 0 && (
                  <p className="text-xs text-primary mt-2">{files.length} file(s) selected</p>
                )}
              </div>
            ) : (
              <input
                type="text"
                className="kora-input"
                value={dbUri}
                onChange={(e) => setDbUri(e.target.value)}
                placeholder="Database URI"
              />
            )}
          </div>

          <div className="input-group">
            <label className="input-label">🔢 RECORDS TO FORGE</label>
            <input
              type="number"
              className="kora-input"
              value={recordCount}
              onChange={(e) => setRecordCount(parseInt(e.target.value) || 1000)}
              min={1}
              max={1000000}
            />
          </div>

          <div className="mt-6 flex flex-col gap-2 relative">
            <button
              className="btn btn-primary uppercase w-full"
              onClick={startGeneration}
              disabled={isGenerating || (sourceType === 'files' && !files)}
            >
              <Zap size={18} /> {isGenerating ? 'INITIALIZING...' : 'LAUNCH PRODUCTION'}
            </button>
          </div>

          {/* System Status Display */}
          <div className="mt-8 pt-6 border-t border-indigo-500/20">
            <div className="text-xs font-semibold text-secondary tracking-wide mb-3 flex justify-between items-center">
              <span>ENGINE STATUS</span>
              {hardware ? (
                <span style={{ color: hardware.color }} className="flex items-center gap-1 font-mono">
                  ● {hardware.status}
                </span>
              ) : (
                <span className="text-red-400 font-mono">● OFFLINE</span>
              )}
            </div>

            <div className="flex justify-between items-center text-xs opacity-70 font-mono">
              <span className="flex items-center gap-1">
                <Shield size={12} /> 100% Local
              </span>
              <span>{hardware?.vram || "Detecting..."}</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content relative overflow-y-auto">
        {!isGenerating ? (
          <div className="hero animate-slide-up" style={{ animationDelay: '0.2s', paddingBottom: '4rem' }}>
            <Layers size={64} className="mx-auto text-gradient mb-6" style={{ filter: 'drop-shadow(0 0 24px rgba(99,102,241,0.8))' }} strokeWidth={1} />
            <h1 className="hero-title text-gradient mb-0 leading-tight">KoraAI</h1>
            <p className="text-secondary font-bold tracking-[0.2em] uppercase mb-8 text-sm mt-2">
              Sovereignty through Synthetic Data
            </p>
            <div className="bg-indigo-950/30 border border-indigo-500/20 rounded-xl p-6 max-w-2xl mx-auto mb-8 text-left backdrop-blur-sm shadow-xl">
              <p className="text-sm text-indigo-100/90 leading-relaxed mb-4">
                <strong className="text-indigo-300">Welcome to KoraAI Unicorn Edition.</strong> This is the Professional Golden Data Foundry for high-fidelity, privacy-safe datasets.
                100% local. No data leaves your hardware. Fully RGPD/HIPAA compliant via DCR analysis.
              </p>

              <h3 className="text-xs uppercase tracking-wider text-indigo-400 font-bold mb-2">How to Launch:</h3>
              <ol className="text-sm text-indigo-100/70 space-y-2 list-decimal list-outside ml-4">
                <li>Make sure your <code className="bg-black/30 px-1 py-0.5 rounded text-xs">kora_api.py</code> FastAPI backend is running.</li>
                <li>In the sidebar, select your <strong className="text-indigo-300">Data Source</strong> (Upload a CSV/JSONL file or enter an SQL URI).</li>
                <li>Set the number of <strong className="text-indigo-300">Records to Forge</strong>.</li>
                <li>Click the <strong className="text-indigo-300">LAUNCH PRODUCTION</strong> button to begin the asynchronous hardware-accelerated generation.</li>
              </ol>
            </div>

            <div className="feature-grid max-w-4xl mx-auto">
              <div className="glass-panel feature-card hover:translate-y-[-2px] transition-transform">
                <Shield className="feature-icon text-indigo-400" />
                <div className="feature-title">100% Local</div>
                <div className="feature-desc">No data ever leaves your hardware. Fully air-gapped.</div>
              </div>
              <div className="glass-panel feature-card hover:translate-y-[-2px] transition-transform">
                <Database className="feature-icon text-indigo-400" />
                <div className="feature-title">Privacy Certified</div>
                <div className="feature-desc">DCR analysis — mathematical proof of non-leakage.</div>
              </div>
              <div className="glass-panel feature-card hover:translate-y-[-2px] transition-transform">
                <Zap className="feature-icon text-indigo-400" />
                <div className="feature-title">RTX Optimized</div>
                <div className="feature-desc">Native Ollama Integration for extreme throughput.</div>
              </div>
            </div>

            {/* Recent Reports Area */}
            {reports.length > 0 && (
              <div className="mt-16 text-left max-w-4xl mx-auto animate-fade-in" style={{ animationDelay: '0.4s' }}>
                <h3 className="text-xs uppercase tracking-widest text-[#4f56a3] font-bold mb-4 font-mono">📂 Recent Reports</h3>
                <div className="grid grid-cols-2 gap-3">
                  {reports.map((r) => (
                    <a key={r.id} href={`http://127.0.0.1:8000${r.url}`} target="_blank" rel="noreferrer"
                      className="flex items-center justify-between p-3 rounded-lg border border-indigo-500/20 bg-indigo-900/10 hover:bg-indigo-900/20 hover:border-indigo-500/40 transition-all group">
                      <div className="flex items-center gap-3">
                        <Play size={16} className="text-indigo-400 group-hover:text-indigo-300" />
                        <div>
                          <div className="text-xs font-mono text-indigo-200">Session {r.id.substring(0, 8)}</div>
                          <div className="text-[10px] text-indigo-400/60 mt-0.5">{new Date(r.date * 1000).toLocaleString()}</div>
                        </div>
                      </div>
                      <Download size={14} className="text-indigo-500/50 group-hover:text-indigo-400" />
                    </a>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="dashboard animate-fade-in w-full max-w-5xl mx-auto">
            {/* Dashboard Header */}
            <div className="glass-panel px-8 py-6 mb-6 flex justify-between items-center" style={{ background: 'linear-gradient(135deg, rgba(99,102,241,0.15), rgba(124,58,237,0.10))' }}>
              <div>
                <div className="mono text-xs tracking-wider mb-1" style={{ color: '#4f56a3' }}>JOB {jobStatus}</div>
                <h2 className="text-2xl font-bold text-gradient">KoraAI · Quality Council</h2>
              </div>
              <div className="text-right">
                {jobStatus === 'COMPLETED' ? (
                  <div className="text-3xl font-black text-white flex items-center gap-3">
                    <span className="text-green-500">🥇</span> {artifacts?.overall_score ?? 100}%
                  </div>
                ) : jobStatus === 'FAILED' ? (
                  <div className="text-3xl font-black text-red-500">Failed</div>
                ) : (
                  <div className="text-3xl font-black text-white"><span className="animate-pulse">●</span> {progress}%</div>
                )}
              </div>
            </div>

            <div className="status-panel">
              <div className="flex justify-between text-sm font-semibold mb-2">
                <span className={`text-gradient ${jobStatus === 'FAILED' && '!text-red-400'}`}>Engine Status: {jobStatus}</span>
                <span>{progress}%</span>
              </div>
              <div className="progress-track">
                <div className={`progress-bar transition-all duration-500 ease-out`} style={{ width: `${progress}%`, background: jobStatus === 'FAILED' ? '#ef4444' : jobStatus === 'COMPLETED' ? '#22c55e' : '' }}></div>
              </div>
              <p className="text-xs text-muted mono mt-2">➜ {jobMessage}</p>
            </div>

            {/* Results Actions */}
            {jobStatus === 'COMPLETED' && artifacts && (
              <div className="mt-8 animate-slide-up glass-panel p-6">
                <h3 className="text-lg font-bold mb-4 flex items-center gap-2"><Database size={20} className="text-indigo-400" /> Export Artifacts Ready</h3>
                <div className="flex gap-4 flex-wrap">
                  <a href={`http://127.0.0.1:8000/api/v1/download/${taskId}/report.html`} target="_blank" rel="noreferrer" className="btn btn-primary flex-1 !py-3">
                    <Play size={18} /> View HTML Audit Report
                  </a>
                </div>

                <div className="mt-6 flex gap-3 text-sm">
                  {Object.keys(artifacts.exported_files || {}).map(tableName => (
                    <div key={tableName} className="flex-1 border border-indigo-500/30 rounded-lg p-4 bg-indigo-900/10">
                      <div className="font-mono text-xs text-indigo-300 mb-2 truncate">Table: {tableName}</div>
                      <div className="flex gap-2">
                        <a href={`http://127.0.0.1:8000/api/v1/download/${taskId}/${tableName}.csv`} className="btn btn-secondary !py-1 flex-1 !text-xs"><Download size={14} /> CSV</a>
                        <a href={`http://127.0.0.1:8000/api/v1/download/${taskId}/${tableName}.jsonl`} className="btn btn-secondary !py-1 flex-1 !text-xs"><Download size={14} /> JSONL</a>
                        <a href={`http://127.0.0.1:8000/api/v1/download/${taskId}/${tableName}.sql`} className="btn btn-secondary !py-1 flex-1 !text-xs"><Download size={14} /> SQL</a>
                      </div>
                    </div>
                  ))}
                </div>

                <button className="btn btn-secondary mt-6 w-full" onClick={() => { setIsGenerating(false); setProgress(0); setJobStatus('IDLE'); }}>
                  Start New Forge Session
                </button>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
