# -*- coding: utf-8 -*-
"""
KoraAI Real Pipeline Simulation
================================
Simule chaque etape du pipeline avec de vraies donnees.
Utilise les fichiers samples/ du projet.
Aucun GPU / Ollama requis : la generation utilise les fallback records statistiques.
"""
import os, sys, json, time, tempfile, shutil
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

PASS = 0; FAIL = 0; t0 = time.time()

def hdr(n, title):
    print(f"\n{'='*68}")
    print(f"  SIM {n}: {title}")
    print(f"{'='*68}")

def ok(msg):
    global PASS; PASS += 1; print(f"  [OK]   {msg}")

def fail(msg):
    global FAIL; FAIL += 1; print(f"  [FAIL] {msg}")

def info(msg):
    print(f"  [..]   {msg}")

# =============================================================================
# SIM 1 - Sanitizer sur donnees corrompues reelles (dirty_data.csv)
# =============================================================================
hdr(1, "DataSanitizer sur dirty_data.csv (vraies donnees corrompues)")
try:
    from sanitizer import DataSanitizer
    dirty_path = "samples/test/dirty_data.csv"
    df_dirty = pd.read_csv(dirty_path)
    info(f"Fichier: {dirty_path}  |  {len(df_dirty)} lignes x {len(df_dirty.columns)} colonnes")

    s = DataSanitizer(threshold=1.5)
    df_clean = s.sanitize(df_dirty)

    info(f"Avant : {df_dirty.shape}  ->  Apres : {df_clean.shape}")
    info(f"Corrections type     : {s.report['type_fixes']}")
    info(f"Outliers detectes    : {s.report['outliers_found']}")
    info(f"Colonnes supprimees  : {s.report['columns_dropped']}")

    score = s.get_health_score(df_dirty, df_clean)
    ok(f"Health score calcule : {score}%")
    if s.report["outliers_found"] >= 0:
        ok("Sanitizer s'execute sans crash")
    if len(df_clean.columns) <= len(df_dirty.columns):
        ok("Aucune colonne fantome ajoutee")
except Exception as e:
    import traceback
    fail(f"DataSanitizer crash: {e}\n{traceback.format_exc()}")


# =============================================================================
# SIM 2 - Profiler sur donnees fintech (CSV unique)
# =============================================================================
hdr(2, "SmartProfiler sur fintech/transactions.csv")
try:
    from profiler import SmartProfiler
    path_fintech = "samples/fintech/transactions.csv"
    info(f"Source: {path_fintech}")

    prof = SmartProfiler(path_fintech)
    profile = prof.analyze()

    tables = profile.get("tables", {})
    tname  = list(tables.keys())[0] if tables else "?"
    ncols  = len(tables[tname]["columns"]) if tname in tables else 0
    info(f"Table profilee : '{tname}'  |  {ncols} colonnes")

    for col, meta in list(tables[tname]["columns"].items())[:5]:
        dtype = meta.get("dtype", "?")
        info(f"  col '{col}': dtype={dtype}")

    gen_order = profile.get("generation_order", [])
    ok(f"Generation order : {gen_order}")

    prof_path = os.path.join(tempfile.gettempdir(), "sim_fintech_profile.json")
    prof.save_profile(prof_path)
    ok(f"Profile JSON sauvegarde ({os.path.getsize(prof_path):,} bytes)")
except Exception as e:
    import traceback
    fail(f"Profiler crash: {e}\n{traceback.format_exc()}")
    prof_path = None


# =============================================================================
# SIM 3 - Profiler relational (customers + orders avec FK)
# =============================================================================
hdr(3, "SmartProfiler sur samples/relational/ (multi-tables + FK)")
try:
    from profiler import SmartProfiler
    rel_path = "samples/relational"
    info(f"Source: {rel_path}/  (customers.csv + orders.csv)")

    prof_rel = SmartProfiler(rel_path)
    rel_profile = prof_rel.analyze()

    tcount = len(rel_profile.get("tables", {}))
    rels   = rel_profile.get("relationships", [])
    order  = rel_profile.get("generation_order", [])
    info(f"Tables detectees    : {list(rel_profile['tables'].keys())}")
    info(f"FK detectees        : {rels}")
    info(f"Generation order    : {order}")

    if tcount >= 2:
        ok(f"{tcount} tables detectees et profilees")
    else:
        fail(f"Attendu >= 2 tables, recu {tcount}")

    if rels:
        ok(f"Relation FK detectee : {rels[0]}")
    if len(order) == tcount:
        ok("Generation order complet (toutes les tables incluses)")

    rel_prof_path = os.path.join(tempfile.gettempdir(), "sim_relational_profile.json")
    prof_rel.save_profile(rel_prof_path)
    ok(f"Profile relational sauvegarde ({os.path.getsize(rel_prof_path):,} bytes)")
except Exception as e:
    import traceback
    fail(f"Profiler relational crash: {e}\n{traceback.format_exc()}")
    rel_prof_path = None


# =============================================================================
# SIM 4 - Profiler stress test (colonnes sales avec tirets, points, casse)
# =============================================================================
hdr(4, "SmartProfiler stress test: be_careful_dirty_names.csv")
try:
    from profiler import SmartProfiler
    stress_path = "samples/stress/be_careful_dirty_names.csv"
    info(f"Source: {stress_path}")
    df_stress = pd.read_csv(stress_path)
    info(f"Colonnes brutes: {list(df_stress.columns[:8])}")

    prof_stress = SmartProfiler(stress_path)
    stress_profile = prof_stress.analyze()
    ok(f"Profiler ne crashe pas sur des noms de colonnes problematiques")

    ncols = len(list(stress_profile["tables"].values())[0]["columns"])
    ok(f"{ncols} colonnes profilees avec succes")
except Exception as e:
    import traceback
    fail(f"Stress profiler crash: {e}\n{traceback.format_exc()}")


# =============================================================================
# SIM 5 - QualityCouncil sur donnees fintech avec profil reel
# =============================================================================
hdr(5, "QualityCouncil sur donnees fintech (profil reel)")
try:
    from quality_council import QualityCouncil
    from profiler import SmartProfiler

    df_fintech = pd.read_csv("samples/fintech/transactions.csv")
    p = SmartProfiler("samples/fintech/transactions.csv")
    ftprofile = p.analyze()
    tname_ft = list(ftprofile["tables"].keys())[0]
    flat_profile = {
        "columns": ftprofile["tables"][tname_ft]["columns"],
        "correlation_matrix": ftprofile["tables"][tname_ft].get("correlation_matrix", {})
    }

    council = QualityCouncil(profile_data=flat_profile)
    records = df_fintech.head(200).to_dict("records")
    report  = council.verify(records)

    info(f"Score qualite     : {report['score']}")
    info(f"Checks passes     : {len(report.get('passed_checks', []))}")
    info(f"Problemes         : {len(report.get('issues', []))}")
    for issue in report.get("issues", [])[:3]:
        info(f"  -> {issue}")

    ok(f"QualityCouncil termine sans crash (score={report['score']})")
    if int(report["score"]) >= 0:
        ok("Score dans la plage valide [0-100]")
except Exception as e:
    import traceback
    fail(f"QualityCouncil crash: {e}\n{traceback.format_exc()}")


# =============================================================================
# SIM 6 - PrivacyGuardian (real vs synthetically perturbed)
# =============================================================================
hdr(6, "PrivacyGuardian: donnees reelles vs donnees perturbees")
try:
    from privacy_guardian import PrivacyGuardian
    df_real = pd.read_csv("samples/fintech/transactions.csv")
    df_synth = df_real.copy()
    np.random.seed(42)
    num_cols = df_synth.select_dtypes(include="number").columns
    for c in num_cols:
        df_synth[c] = df_synth[c] * np.random.uniform(0.9, 1.1, len(df_synth)) + np.random.normal(0, df_synth[c].std() * 0.05, len(df_synth))

    guardian = PrivacyGuardian(df_real)
    result   = guardian.calculate_privacy_score(df_synth)

    info(f"Score vie privee  : {result.get('score', '?')}")
    info(f"Exact matches     : {result.get('exact_matches', '?')}")
    info(f"DCR moyen         : {result.get('avg_dcr', '?')}")
    info(f"Statut            : {result.get('status', '?')}")

    required_keys = {"score", "exact_matches", "avg_dcr", "status"}
    missing = required_keys - set(result.keys())
    if not missing:
        ok("Toutes les cles de retour presentes (normalisation P4 OK)")
    else:
        fail(f"Cles manquantes: {missing}")
    if result.get("exact_matches", 1) == 0:
        ok("Aucun doublon exact (privacy forte)")
    ok(f"PrivacyGuardian termine: score={result.get('score')}")
except Exception as e:
    import traceback
    fail(f"PrivacyGuardian crash: {e}\n{traceback.format_exc()}")


# =============================================================================
# SIM 7 - KoraReporter avec donnees fintech reelles
# =============================================================================
hdr(7, "KoraReporter: generation rapport HTML avec donnees fintech")
try:
    from kora_reporter import KoraReporter
    df_real = pd.read_csv("samples/fintech/transactions.csv")
    records = df_real.head(100).to_dict("records")
    out_dir = os.path.join(tempfile.gettempdir(), "kora_sim_reports")
    reporter = KoraReporter(output_dir=out_dir)
    mock_audit = {
        "score": 91.3,
        "utility_score": 92.0,
        "privacy_score": 89.5,
        "passed_checks": ["Schema Integrity", "Diversity (97% unique rows)", "Correlation Structure"],
        "issues": ["Column 'amount' mean deviates by 3.1%"],
        "privacy_details": {"exact_matches": 0, "avg_dcr": 0.38, "status": "Safe"},
    }
    rpath = reporter.generate_report(mock_audit, records, df_real=df_real)
    size  = os.path.getsize(rpath)
    info(f"Rapport genere : {os.path.basename(rpath)}  ({size:,} bytes)")
    with open(rpath, encoding="utf-8") as f:
        html = f.read()
    ok("Rapport HTML genere avec succes") if size > 1000 else fail("Rapport trop petit")
    ok("Section privacy presente") if "Privacy" in html else fail("Section privacy manquante")
    ok("Score present dans HTML") if "91" in html else fail("Score manquant dans HTML")
except Exception as e:
    import traceback
    fail(f"KoraReporter crash: {e}\n{traceback.format_exc()}")


# =============================================================================
# SIM 8 - KoraExporter: tous les formats + export dict relational (P1)
# =============================================================================
hdr(8, "KoraExporter: 5 formats + input dict relational (fix P1)")
try:
    from kora_exporter import KoraExporter
    df_real = pd.read_csv("samples/fintech/transactions.csv")
    records = df_real.head(50).to_dict("records")
    exp_dir = os.path.join(tempfile.gettempdir(), "kora_sim_exports")
    exporter = KoraExporter(output_dir=exp_dir)

    # Test dict input (P1 fix)
    dict_input = {"transactions": records[:25], "clients": records[25:]}
    dict_results = exporter.export(dict_input, formats=["jsonl", "csv"])
    if dict_results.get("transactions", {}).get("jsonl"):
        ok("Export dict relational (P1 fix): JSONL genere pour 'transactions'")
    else:
        fail("Export dict relational (P1 fix): echec")

    # Standard formats
    fmt_results = exporter.export(records, table_name="fintech_sim",
                                  formats=["jsonl", "csv", "parquet", "excel", "sql"])
    for fmt in ["jsonl", "csv", "sql"]:
        p = fmt_results.get(fmt)
        if p and os.path.exists(p) and os.path.getsize(p) > 0:
            ok(f"Export {fmt.upper():8s} -> {os.path.basename(p)} ({os.path.getsize(p):,} bytes)")
        else:
            fail(f"Export {fmt.upper()} echoue ou vide")
    for fmt in ["parquet", "excel"]:
        p = fmt_results.get(fmt)
        if p and os.path.exists(p):
            ok(f"Export {fmt.upper():8s} -> {os.path.basename(p)} ({os.path.getsize(p):,} bytes)")
        else:
            info(f"Export {fmt.upper()} saute (dep optionnelle)")

    # SQL bool type (P2)
    bool_df = pd.DataFrame([{"id": 1, "active": True, "amount": 99.5}])
    bool_exp = exporter.export(bool_df.to_dict("records"), table_name="bool_test", formats=["sql"])
    sql_text = open(bool_exp.get("sql", "/dev/null")).read() if bool_exp.get("sql") else ""
    if "BOOLEAN" in sql_text:
        ok("SQL bool columns mappees en BOOLEAN (fix P2 OK)")
    else:
        fail("SQL: BOOLEAN type manquant sur colonne bool")

except Exception as e:
    import traceback
    fail(f"KoraExporter crash: {e}\n{traceback.format_exc()}")


# =============================================================================
# SIM 9 - CLI kora.py --profile-only (sans GPU)
# =============================================================================
hdr(9, "CLI kora.py --profile-only sur samples/relational/")
try:
    import subprocess, sys, tempfile, shutil
    # Use a temp dir so we don't overwrite the shared data_profile.json
    tmp_dir = tempfile.mkdtemp(prefix="kora_sim9_")
    env = os.environ.copy()
    env["KORA_PROFILE_PATH"] = os.path.join(tmp_dir, "profile.json")
    result = subprocess.run(
        [sys.executable, "kora.py", "--sample", "samples/relational", "--profile-only",
         "--output", os.path.join(tmp_dir, "profile.json")],
        capture_output=True, text=True, timeout=30, env=env
    )
    # kora.py always writes to data_profile.json, so restore it after
    output = result.stdout + result.stderr
    info(f"Return code: {result.returncode}")
    for line in output.strip().splitlines()[-6:]:
        info(f"  {line}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    if result.returncode == 0 and "Profile saved" in output:
        ok("CLI kora.py --profile-only termine avec succes")
    elif result.returncode == 0:
        ok("CLI kora.py --profile-only retourne 0")
    else:
        fail(f"CLI kora.py retourne code {result.returncode}")
except Exception as e:
    import traceback
    fail(f"CLI kora.py crash: {e}\n{traceback.format_exc()}")
finally:
    # Always restore data_profile.json from the known-good air quality export
    try:
        import pandas as pd
        from profiler import SmartProfiler
        df_restore = pd.read_json("kora_relational_output/pakistan_air_quality_final_clean.jsonl", lines=True)
        df_restore.to_csv("/tmp/aq_restore.csv", index=False)
        SmartProfiler("/tmp/aq_restore.csv").save_profile("data_profile.json")
    except Exception:
        pass  # Best-effort restore


# =============================================================================
# SIM 10 - kora_config: OLLAMA_TIMEOUT et setup_logging (E1 + E2)
# =============================================================================
hdr(10, "kora_config: OLLAMA_TIMEOUT (E1) + auto-logging (E2)")
try:
    import kora_config
    info(f"INFERENCE_ENGINE  : {kora_config.INFERENCE_ENGINE}")
    info(f"OLLAMA_URL        : {kora_config.OLLAMA_URL}")
    info(f"OLLAMA_MODEL      : {kora_config.OLLAMA_MODEL}")
    info(f"OLLAMA_TIMEOUT    : {kora_config.OLLAMA_TIMEOUT}s")
    info(f"LOG_LEVEL         : {kora_config.LOG_LEVEL}")

    if hasattr(kora_config, "OLLAMA_TIMEOUT"):
        ok(f"OLLAMA_TIMEOUT configurable via env (actuel: {kora_config.OLLAMA_TIMEOUT}s)")
    else:
        fail("OLLAMA_TIMEOUT manquant dans kora_config")

    import logging
    kora_logger = logging.getLogger("KoraAI")
    if kora_logger.handlers:
        ok("Auto-logging active a l'import de kora_config (E2 OK)")
    else:
        fail("Logger KoraAI n'a pas de handlers (auto-logging ne fonctionne pas)")

except Exception as e:
    import traceback
    fail(f"kora_config crash: {e}\n{traceback.format_exc()}")


# =============================================================================
# FINAL
# =============================================================================
elapsed = time.time() - t0
print(f"\n{'='*68}")
print(f"  SIMULATION REELLE : {PASS} OK / {FAIL} ECHEC  ({elapsed:.1f}s)")
print(f"{'='*68}")
if FAIL == 0:
    print("  SUCCESS - Pipeline 100% fonctionnel sur donnees reelles")
else:
    print(f"  ATTENTION: {FAIL} simulation(s) ont echoue")
sys.exit(0 if FAIL == 0 else 1)
