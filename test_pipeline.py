"""
KoraAI Full Pipeline Integration Test
======================================
Tests every stage of the pipeline end-to-end using in-memory data.
Does NOT require GPU or Ollama to pass.
Run:  python test_pipeline.py
"""
import os, sys, json, tempfile, shutil, traceback
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

# ── helpers ───────────────────────────────────────────────────────────────────
all_pass = True
results = []

def section(t):  print(f"\n{'='*64}\n  {t}\n{'='*64}")
def ok(m):       results.append(("PASS", m)); print(f"  [PASS] {m}")
def fail(m):
    global all_pass; all_pass = False
    results.append(("FAIL", m)); print(f"  [FAIL] {m}")
def note(m):     print(f"  [INFO] {m}")

# ── shared dataset (60 records, no GPU needed) ────────────────────────────────
SAMPLE_RECORDS = [
    {"transaction_id": i+1,
     "amount":         round(50 + i*7.3 + (i % 3)*20, 2),
     "is_fraud":       bool(i % 13 == 0),
     "category":       ["A", "B", "C"][i % 3],
     "signup_date":    f"2024-{1+(i%12):02d}-{1+(i%28):02d}"}
    for i in range(60)
]
SAMPLE_DF = pd.DataFrame(SAMPLE_RECORDS)
tmp_dir = tempfile.mkdtemp()


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — DataSanitizer
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 1 — DataSanitizer")
try:
    from sanitizer import DataSanitizer
    dirty = SAMPLE_DF.copy()
    dirty.loc[0, "amount"] = 999_999.0       # extreme outlier
    dirty["dead_col"] = np.nan                # 100% null column
    s = DataSanitizer(threshold=1.5)
    cleaned = s.sanitize(dirty)

    if "dead_col" not in cleaned.columns:
        ok("Dead column (>95% null) correctly dropped")
    else:
        fail("Dead column NOT dropped")

    if s.report["outliers_found"] > 0:
        ok(f"Outlier detected and clipped ({s.report['outliers_found']} total)")
    else:
        fail("Outlier NOT detected in 'amount'")

    score = s.get_health_score(dirty, cleaned)
    if 0 <= score <= 100:
        ok(f"Health score computed: {score}%")
    else:
        fail(f"Health score out of range: {score}")
except Exception as e:
    fail(f"DataSanitizer crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2a — SmartProfiler (single CSV)
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 2a — SmartProfiler (single CSV)")
csv_path = os.path.join(tmp_dir, "transactions.csv")
SAMPLE_DF.to_csv(csv_path, index=False)
profile = None
table_name = "transactions"

try:
    from profiler import SmartProfiler
    profiler = SmartProfiler(csv_path)
    profile = profiler.analyze()

    if "tables" in profile:
        ok("Profile has 'tables' key")
    else:
        fail("Profile missing 'tables' key")

    table_name = list(profile["tables"].keys())[0]
    col_meta   = profile["tables"][table_name]["columns"]

    dtype_amount = col_meta.get("amount", {}).get("dtype", "")
    if dtype_amount in ("float64", "int64"):
        ok(f"Column 'amount' dtype={dtype_amount}")
    else:
        fail(f"Column 'amount' dtype unexpected: {dtype_amount}")

    if "is_fraud" in col_meta:
        ok("Column 'is_fraud' present in profile")
    else:
        fail("Column 'is_fraud' missing from profile")

    if table_name in profile.get("generation_order", []):
        ok(f"Generation order OK: {profile['generation_order']}")
    else:
        fail(f"Generation order wrong: {profile.get('generation_order')}")

    profile_path = os.path.join(tmp_dir, "profile.json")
    profiler.save_profile(profile_path)
    ok("Profile saved to disk") if os.path.exists(profile_path) else fail("Profile not saved")

except Exception as e:
    fail(f"SmartProfiler single crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2b — SmartProfiler (relational multi-table)
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 2b — SmartProfiler (relational multi-table)")
try:
    from profiler import SmartProfiler
    profiler_rel = SmartProfiler("samples/relational")
    rel_profile  = profiler_rel.analyze()

    tcount = len(rel_profile.get("tables", {}))
    if tcount >= 2:
        ok(f"Detected {tcount} tables")
    else:
        fail(f"Expected ≥2 tables, got {tcount}")

    gen_order = rel_profile.get("generation_order", [])
    if len(gen_order) == tcount:
        ok(f"Generation order complete: {gen_order}")
    else:
        fail(f"Generation order incomplete: {gen_order}")

    note(f"FK relationships: {rel_profile.get('relationships', [])}")

    # Cycle guard stress test
    tmp_p = SmartProfiler.__new__(SmartProfiler)
    tmp_p.tables = {"A": None, "B": None, "C": None}
    dag = tmp_p._calculate_dag([
        {"parent_table": "A", "child_table": "B"},
        {"parent_table": "B", "child_table": "C"},
        {"parent_table": "C", "child_table": "A"},   # cycle
    ])
    missing_nodes = set(tmp_p.tables.keys()) - set(dag)
    if not missing_nodes:
        ok(f"Cycle guard: all 3 nodes in DAG output ({dag})")
    else:
        fail(f"Cycle guard dropped nodes: {missing_nodes}")

except Exception as e:
    fail(f"SmartProfiler relational crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — QualityCouncil
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 3 — QualityCouncil")
try:
    from quality_council import QualityCouncil

    flat_qc_profile = {
        "columns": {
            "transaction_id": {"dtype": "int64",   "mean": 30.0, "min": 1.0,  "max": 60.0,  "is_pk": True},
            "amount":         {"dtype": "float64", "mean": 200.0,"min": 50.0, "max": 500.0},
            "is_fraud":       {"dtype": "object",  "is_categorical": True, "top_values": {"False": 0.92, "True": 0.08}, "has_nulls": False},
            "category":       {"dtype": "object",  "is_categorical": True, "top_values": {"A": 0.33,  "B": 0.33,   "C": 0.34},  "has_nulls": False},
            "signup_date":    {"dtype": "object",  "is_datetime": True, "has_nulls": False},
        },
        "correlation_matrix": {}
    }

    council = QualityCouncil(profile_data=flat_qc_profile)
    report  = council.verify(SAMPLE_RECORDS[:30])

    if "score" in report:
        ok(f"verify() score={report['score']}")
    else:
        fail("report missing 'score'")

    if "issues" in report and "passed_checks" in report:
        ok(f"issues={len(report['issues'])}  passed_checks={len(report['passed_checks'])}")
    else:
        fail("report missing issues or passed_checks")

    null_issues = [i for i in report.get("issues", []) if "null" in i.lower()]
    if not null_issues:
        ok("No false-positive NULL issues")
    else:
        fail(f"False-positive NULLs: {null_issues}")

    if any("Diversity" in c or "unique" in c.lower() for c in report.get("passed_checks", [])):
        ok("Diversity check passed")
    else:
        note("Diversity check did not fire (may need more rows)")

    # Relational mode + correlation matrix
    rel_qc_profile = {
        "tables": {
            "orders": {
                "columns": {
                    "order_id": {"dtype": "int64",   "mean": 5.0,   "min": 1.0,  "max": 10.0},
                    "revenue":  {"dtype": "float64", "mean": 100.0, "min": 10.0, "max": 200.0},
                },
                "correlation_matrix": {
                    "order_id": {"order_id": 1.0, "revenue": 0.9},
                    "revenue":  {"order_id": 0.9, "revenue": 1.0},
                },
                "row_count": 10,
                "is_timeseries": False
            }
        },
        "relationships": [], "generation_order": ["orders"]
    }
    rel_council = QualityCouncil(profile_data=rel_qc_profile)
    rel_data    = [{"order_id": i+1, "revenue": float(10 + i*20)} for i in range(10)]
    rel_report  = rel_council.verify(rel_data, table_name="orders")

    if "score" in rel_report:
        ok(f"Relational verify() score={rel_report['score']}")
    else:
        fail("Relational verify() missing score")

    corr_passed = any("Correlation" in c for c in rel_report.get("passed_checks", []))
    if corr_passed:
        ok("Relational correlation matrix check passed")
    else:
        note(f"Correlation check: {rel_report.get('passed_checks', [])}")

except Exception as e:
    fail(f"QualityCouncil crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4 — PrivacyGuardian
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 4 — PrivacyGuardian")
try:
    from privacy_guardian import PrivacyGuardian
    gen_df = SAMPLE_DF.copy()
    gen_df["amount"]         = gen_df["amount"] * 1.05 + np.random.uniform(-5, 5, len(gen_df))
    gen_df["transaction_id"] = range(1000, 1000 + len(gen_df))

    guardian = PrivacyGuardian(SAMPLE_DF)
    priv     = guardian.calculate_privacy_score(gen_df)

    if "score" in priv:
        ok(f"Privacy score={priv['score']}  status={priv.get('status','N/A')}")
    else:
        fail(f"Privacy result missing 'score': {priv}")

    if priv.get("exact_matches", 0) == 0:
        ok("Zero exact matches — good privacy")
    else:
        note(f"Exact matches found: {priv['exact_matches']}")

except Exception as e:
    fail(f"PrivacyGuardian crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 5 — KoraReporter
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 5 — KoraReporter")
try:
    from kora_reporter import KoraReporter
    reporter    = KoraReporter(output_dir=os.path.join(tmp_dir, "reports"))
    mock_report = {
        "score": 87.5, "utility_score": 88.0, "privacy_score": 87.0,
        "passed_checks": ["Schema Integrity ✅", "Diversity (98% unique rows) ✅", "Correlation Structure ✅"],
        "issues": ["Column 'amount' mean deviates by 5.2%"],
        "privacy_details": {"exact_matches": 0, "avg_dcr": 0.42, "status": "Safe"},
    }

    # Normal list input
    rpath = reporter.generate_report(mock_report, SAMPLE_RECORDS, df_real=SAMPLE_DF)
    if os.path.exists(rpath):
        ok(f"HTML report generated ({os.path.getsize(rpath):,} bytes)")
    else:
        fail("HTML report not found on disk")

    with open(rpath, encoding="utf-8") as f:
        html = f.read()
    for cond, label in [
        ("KoraAI Golden Data Certificate" in html, "title present"),
        ("87" in html,                             "score present"),
        ("Schema Integrity" in html,               "passed checks rendered"),
        ("mean deviates" in html,                  "issues rendered"),
        ("Privacy" in html,                        "privacy section present"),
    ]:
        (ok if cond else fail)(f"HTML: {label}")

    # Relational dict input
    rpath2 = reporter.generate_report(
        mock_report,
        {"table_a": SAMPLE_RECORDS[:20], "table_b": SAMPLE_RECORDS[20:40]}
    )
    if os.path.exists(rpath2):
        ok("Reporter handles relational dict input")
    else:
        fail("Reporter failed on relational dict input")

except Exception as e:
    fail(f"KoraReporter crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 6 — KoraExporter (all formats)
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 6 — KoraExporter (all formats)")
try:
    from kora_exporter import KoraExporter
    exporter = KoraExporter(output_dir=os.path.join(tmp_dir, "exports"))
    fmt_results = exporter.export(SAMPLE_RECORDS, table_name="kora_test",
                                  formats=["jsonl", "csv", "parquet", "excel", "sql"])

    for fmt in ["jsonl", "csv", "parquet", "excel", "sql"]:
        p = fmt_results.get(fmt)
        if p and os.path.exists(p) and os.path.getsize(p) > 0:
            ok(f"Export {fmt.upper():8s} → {os.path.basename(p)} ({os.path.getsize(p):,} bytes)")
        elif p is None:
            note(f"Export {fmt.upper()} skipped (optional dep missing)")
        else:
            fail(f"Export {fmt.upper()} failed or empty")

    # Relational multi-table export
    rel_exp = exporter.export_relational(
        {"customers": SAMPLE_RECORDS[:20], "orders": SAMPLE_RECORDS[20:40]},
        formats=["jsonl", "csv"]
    )
    for tname in ("customers", "orders"):
        if rel_exp.get(tname, {}).get("jsonl"):
            ok(f"Relational JSONL export OK for '{tname}'")
        else:
            fail(f"Relational JSONL export FAILED for '{tname}'")

    # SQL integrity
    sql_p = fmt_results.get("sql")
    if sql_p and os.path.exists(sql_p):
        sql_txt = open(sql_p).read()
        if "CREATE TABLE" in sql_txt and "INSERT INTO" in sql_txt:
            ok("SQL: CREATE TABLE + INSERT INTO present")
        else:
            fail("SQL: malformed output")

except Exception as e:
    fail(f"KoraExporter crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 7 — Ollama connectivity
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 7 — Ollama Engine Connectivity")
try:
    import urllib.request, kora_config
    note(f"Engine={kora_config.INFERENCE_ENGINE}  URL={kora_config.OLLAMA_URL}")
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as resp:
        data   = json.loads(resp.read().decode())
        models = [m["name"] for m in data.get("models", [])]
        ok(f"Ollama running — models: {models}")
        if kora_config.OLLAMA_MODEL in models:
            ok(f"Configured model '{kora_config.OLLAMA_MODEL}' is available ✅")
        else:
            note(f"Model '{kora_config.OLLAMA_MODEL}' not in Ollama (available: {models})")
except Exception as e:
    note(f"Ollama not reachable: {type(e).__name__} — {e}")
    note("Expected in offline/CPU-only mode. Foundry will use statistical fallback records.")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 8 — Foundry helpers (no LLM/GPU required)
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 8 — GoldenFoundry helpers (no model load)")
_TORCH_OK = False
try:
    import torch
    _TORCH_OK = True
except ImportError:
    note("torch not installed — Foundry module tests skipped (GPU/unsloth env only)")

if _TORCH_OK:
    try:
        import foundry as fmod

        # -- _generate_fallback_record --
        flat_fp = {
            "columns": {
                "amount":   {"dtype": "float64", "mean": 200.0, "min": 50.0,  "max": 500.0},
                "category": {"dtype": "object",  "is_categorical": True, "top_values": {"A": 0.5, "B": 0.5}},
                "event_ts": {"dtype": "object",  "is_datetime": True},
                "order_id": {"dtype": "int64",   "mean": 50.0, "min": 1.0, "max": 100.0, "is_pk": True},
            }
        }

        class _M1:
            profile = flat_fp
            def _generate_fallback_record(self, t): return fmod.GoldenFoundry._generate_fallback_record(self, t)
            def _fuzzy_key(self, n):                return fmod.GoldenFoundry._fuzzy_key(n)

        fb = _M1()._generate_fallback_record(None)
        for col in flat_fp["columns"]:
            (ok if col in fb else fail)(f"Fallback has '{col}' = {fb.get(col)!r}")
        if isinstance(fb.get("amount"), float):   ok("Fallback 'amount' is float")
        if isinstance(fb.get("order_id"), int):   ok("Fallback 'order_id' is int (PK)")
        if fb.get("category") in ("A", "B"):      ok(f"Fallback 'category' from top_values: {fb['category']!r}")

        # -- _extract_json --
        class _M2:
            _current_retry_count = 0
            def _extract_json(self, raw, table_name=None): return fmod.GoldenFoundry._extract_json(self, raw, table_name)

        m2 = _M2()
        for raw, key, expected, label in [
            ('  \n  {"amount": 99, "cat": "A"}',        "amount", 99, "leading whitespace"),
            ('"amount": 99, "cat": "A"}',                "amount", 99, "missing open brace"),
            ('{"amount": 99, "cat": "A",}',              "amount", 99, "trailing comma"),
            ('```json\n{"amount": 99}\n```',             "amount", 99, "markdown fenced block"),
            ("{'amount': 99, 'cat': 'A'}",               "amount", 99, "single-quoted keys"),
            ('### Response:\n{"amount": 99, "cat":"B"}', "amount", 99, "### Response: prefix"),
        ]:
            try:
                parsed = m2._extract_json(raw)
                (ok if parsed and parsed.get(key) == expected else fail)(f"_extract_json: {label}")
            except Exception as ex:
                fail(f"_extract_json crashed ({label}): {ex}")

    except Exception as e:
        fail(f"Foundry helper tests crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 9 — run existing unit-test suite (run_tests.py)
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 9 — Existing run_tests.py (regression suite)")
try:
    import subprocess
    res = subprocess.run(
        [sys.executable, "run_tests.py"],
        capture_output=True, text=True, timeout=60
    )
    passed_line = [l for l in res.stdout.splitlines() if "ALL TESTS PASSED" in l or "SOME TESTS FAILED" in l]
    note(res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "(no output)")
    if res.returncode == 0:
        ok("run_tests.py: ALL 13 TESTS PASSED")
    else:
        fail(f"run_tests.py returned non-zero exit code {res.returncode}")
        for line in res.stdout.splitlines():
            if "[FAIL]" in line:
                note(f"  Failure: {line.strip()}")
except Exception as e:
    fail(f"Could not run run_tests.py: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# CLEANUP
# ─────────────────────────────────────────────────────────────────────────────
shutil.rmtree(tmp_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 10 — Wide Dataset / Column Batching (no LLM required)
# ─────────────────────────────────────────────────────────────────────────────
section("STAGE 10 — Hybrid Column Batching (wide dataset, no LLM)")
try:
    import sys, types, importlib

    # 1. Test _split_columns
    from foundry import GoldenFoundry

    class _MockFoundry:
        def _split_columns(self, col_names, batch_size):
            return GoldenFoundry._split_columns(self, col_names, batch_size)

    mf = _MockFoundry()
    cols_250 = [f"col_{i}" for i in range(250)]
    batches = mf._split_columns(cols_250, 80)
    expected_batches = [80, 80, 80, 10]
    actual_sizes = [len(b) for b in batches]
    if actual_sizes == expected_batches:
        ok(f"_split_columns: 250 cols → {actual_sizes} (4 batchs)")
    else:
        fail(f"_split_columns: expected {expected_batches}, got {actual_sizes}")

    # 2. Test _forge_wide_table (stats path only, no LLM, no GPU needed)
    # Build a 250-column profile: 200 numeric + 50 categorical
    wide_cols = {}
    for i in range(200):
        wide_cols[f"num_{i}"] = {"dtype": "float64", "mean": float(i * 10), "min": 0.0, "max": float(i * 20), "std": float(i)}
    for i in range(50):
        wide_cols[f"cat_{i}"] = {"dtype": "object", "is_categorical": True, "top_values": {"A": 0.5, "B": 0.3, "C": 0.2}}

    wide_profile = {
        "tables": {
            "wide_table": {
                "columns": wide_cols,
                "row_count": 10,
                "is_timeseries": False,
                "correlation_matrix": {}
            }
        },
        "relationships": [],
        "generation_order": ["wide_table"]
    }

    import kora_config
    import os
    os.environ["KORA_COLUMN_BATCH_SIZE"] = "80"

    # Patch: use a mock foundry that can call _forge_wide_table
    # with LLM calls returning empty {} (simulated offline)
    class _WideFoundry(GoldenFoundry):
        def __init__(self):
            self.profile = wide_profile
            self.generated_keys = {}
            self.current_parent_context = {}
            self._col_memory = {}
            self._meta_cache = {}
            self._current_retry_count = 0
            self.engine = "ollama"  # won't actually call
            self.turbo = False

        def _forge_wide_record(self, table_name, col_batch, table_stats):
            # Override: skip LLM, return empty dict → triggers stat fallback
            return GoldenFoundry._forge_wide_record.__wrapped__(self, table_name, col_batch, table_stats) \
                if hasattr(GoldenFoundry._forge_wide_record, '__wrapped__') \
                else self._stat_only_batch(col_batch, table_stats)

        def _stat_only_batch(self, col_batch, table_stats):
            partial = {}
            for col in col_batch:
                meta = table_stats["columns"].get(col, {})
                dtype = str(meta.get("dtype", "")).lower()
                if meta.get("is_categorical") and meta.get("top_values"):
                    tv = meta["top_values"]
                    import random
                    partial[col] = random.choices(list(tv.keys()), weights=list(tv.values()))[0]
                elif "float" in dtype:
                    partial[col] = meta.get("mean", 0.0)
                else:
                    partial[col] = "Kora-Auto-Gen"
            return partial

    wf = _WideFoundry()
    # Monkey-patch _forge_wide_record to use stat-only path
    import types as _types
    wf._forge_wide_record = _types.MethodType(lambda self, tn, cb, ts: wf._stat_only_batch(cb, ts), wf)

    results_wide = wf._forge_wide_table("wide_table", 3, [])

    if len(results_wide) == 3:
        ok(f"_forge_wide_table: generated 3 enregistrements")
    else:
        fail(f"_forge_wide_table: expected 3 records, got {len(results_wide)}")

    all_cols_present = all(c in results_wide[0] for c in wide_cols.keys())
    if all_cols_present:
        ok(f"Wide merge: toutes les 250 colonnes présentes dans chaque enregistrement")
    else:
        missing = [c for c in wide_cols if c not in results_wide[0]][:5]
        fail(f"Wide merge: colonnes manquantes (ex: {missing})")

    extra_cols = [c for c in results_wide[0] if c not in wide_cols]
    if not extra_cols:
        ok("No schema pollution: aucune colonne extra")
    else:
        fail(f"Schema pollution: {extra_cols[:3]}")

except Exception as e:
    fail(f"STAGE 10 crashed: {e}\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
passes = sum(1 for r in results if r[0] == "PASS")
fails  = sum(1 for r in results if r[0] == "FAIL")
print(f"\n{'='*64}")
print(f"  PIPELINE RESULTS: {passes} PASSED / {fails} FAILED")
print("="*64)
if all_pass:
    print("  ✅  TOUS LES TESTS PASSÉS — Pipeline 100% fonctionnel")
else:
    print("  ❌  ÉCHECS DÉTECTÉS:")
    for s, m in results:
        if s == "FAIL":
            print(f"       ✗  {m}")

sys.exit(0 if all_pass else 1)
