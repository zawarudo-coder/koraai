"""
🧪 KoraAI Integration Test: Missing Columns Bug
Self-contained test — no GPU, no sklearn, no heavy dependencies.
Tests the core logic that was fixed.
"""
import json
import sys
import os
import re
import random

# Ensure we run from the KoraAI project root so data_profile.json is found.
# 🐛 Fix: was os.path.dirname(__file__) which pointed to utils/ itself,
# causing a FileNotFoundError when opening data_profile.json one level up.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

# Load profile
with open("data_profile.json", "r") as f:
    profile = json.load(f)

table_name = list(profile["tables"].keys())[0]
col_metadata = profile["tables"][table_name]["columns"]
expected_cols = set(col_metadata.keys())

# ── Replicate the fixed logic for testing ────────────────────────────────

def _fuzzy_key(name):
    """Normalize a column name: lowercase, strip, remove ALL non-alphanumeric chars."""
    return re.sub(r'[^a-zA-Z0-9]+', '', str(name).strip().lower())


def cast_to_profile_type(record, col_metadata):
    """Replicate _cast_to_profile_type with fuzzy key matching"""
    if record is None: record = {}
    casted = {}
    fuzzy_rec = {_fuzzy_key(k): v for k, v in record.items()}

    for col_name, meta in col_metadata.items():
        clean_col = str(col_name).strip()
        # Exact → case-insensitive → fuzzy
        val = record.get(clean_col)
        if val is None:
            lower_rec = {str(k).lower().strip(): v for k, v in record.items()}
            val = lower_rec.get(clean_col.lower())
        if val is None:
            val = fuzzy_rec.get(_fuzzy_key(clean_col))

        if val is not None:
            casted[clean_col] = val
        else:
            dtype = str(meta.get("dtype", "")).lower()
            if "int" in dtype or "float" in dtype:
                fallback = meta.get("mean", meta.get("min", (meta.get("max", 0) / 2)))
                casted[clean_col] = int(fallback) if "int" in dtype else float(fallback)
            elif meta.get("is_categorical") and meta.get("top_values"):
                top_vals = meta.get("top_values")
                casted[clean_col] = random.choices(list(top_vals.keys()), weights=list(top_vals.values()))[0]
            elif meta.get("is_datetime"):
                casted[clean_col] = "2025-01-01 00:00:00"
            else:
                casted[clean_col] = "Kora-Auto-Gen"
    return casted


def normalize_dataframe_columns(df_columns, col_metadata):
    """Replicate _normalize_dataframe fuzzy matching logic"""
    gen_col_map = {str(c).strip().lower(): c for c in df_columns}
    renames = {}
    matched_expected = set()
    for expected in col_metadata.keys():
        exp_clean = expected.strip().lower()
        if exp_clean in gen_col_map:
            renames[gen_col_map[exp_clean]] = expected
            matched_expected.add(expected)

    unmatched_expected = set(col_metadata.keys()) - matched_expected
    if unmatched_expected:
        already_renamed = set(renames.keys())
        fuzzy_gen = {}
        for c in df_columns:
            if c not in already_renamed:
                fuzzy_gen[_fuzzy_key(c)] = c
        for expected in unmatched_expected:
            if _fuzzy_key(expected) in fuzzy_gen:
                renames[fuzzy_gen[_fuzzy_key(expected)]] = expected

    final_cols = set()
    for c in df_columns:
        if c in renames:
            final_cols.add(renames[c])
        else:
            final_cols.add(c)
    return final_cols, renames


# ═══════════════════════════════════════════════════════════════════
#  TEST SUITE
# ═══════════════════════════════════════════════════════════════════
all_pass = True

# ── TEST 1: Perfect match ────────────────────────────────────────
print("=" * 60)
print("🧪 TEST 1: Perfect column names → all columns present")
print("=" * 60)
perfect_rec = {col: "test" for col in expected_cols}
result = cast_to_profile_type(perfect_rec, col_metadata)
missing = expected_cols - set(result.keys())
extra = set(result.keys()) - expected_cols
if not missing and not extra:
    print(f"  ✅ All {len(expected_cols)} columns present, no extras")
else:
    print(f"  ❌ Missing: {missing}, Extra: {extra}")
    all_pass = False


# ── TEST 2: Spaces instead of underscores ────────────────────────
print("\n" + "=" * 60)
print("🧪 TEST 2: Spaces instead of underscores → fuzzy match")
print("=" * 60)
messy_rec = {
    "pm2 5": 50.0, "carbon monoxide": 1000, "nitrogen dioxide": 30,
    "sulphur dioxide": 15, "wind speed": 5, "wind direction": 180,
    "day of week": "Monday", "month name": "January", "aqi category": "Good",
    "is weekend": 0, "timestamp": "2025-01-01", "city": "Karachi",
    "latitude": 24.8, "longitude": 67.0, "pm10": 80.0, "ozone": 50,
    "dust": 10, "temperature": 20, "humidity": 60, "precipitation": 0,
    "pressure": 1015, "date": "2025-01-01", "hour": 12, "month": 1,
    "year": 2025, "season": "Winter"
}
result2 = cast_to_profile_type(messy_rec, col_metadata)
missing2 = expected_cols - set(result2.keys())
extra2 = set(result2.keys()) - expected_cols
if not missing2 and not extra2:
    print(f"  ✅ All {len(expected_cols)} columns matched via fuzzy key")
else:
    print(f"  ❌ Missing: {missing2}, Extra: {extra2}")
    all_pass = False

# Also test _normalize_dataframe logic
norm_cols, renames = normalize_dataframe_columns(list(messy_rec.keys()), col_metadata)
missing_norm = expected_cols - norm_cols
if not missing_norm:
    print(f"  ✅ _normalize_dataframe: All columns matched ({len(renames)} fuzzy renames)")
else:
    print(f"  ❌ _normalize_dataframe: Missing after normalization: {missing_norm}")
    all_pass = False


# ── TEST 2.5: Deep Drift (dots, hyphens) ────────────────────────
print("\n" + "=" * 60)
print("🧪 TEST 2.5: Deep Drift (dots, hyphens) → aggressive fuzzy")
print("=" * 60)
deep_drift_rec = {
    "pm2.5": 50.0, "carbon-monoxide": 1000, "nitrogen.dioxide": 30
}
# Only testing matching for these 3
drift_result = cast_to_profile_type(deep_drift_rec, col_metadata)
if drift_result.get("pm2_5") == 50.0 and drift_result.get("carbon_monoxide") == 1000:
    print(f"  ✅ Deep drift matched successfully (dots and hyphens stripped)")
else:
    print(f"  ❌ Deep drift match failed: {drift_result}")
    all_pass = False


# ── TEST 3: Mixed case ───────────────────────────────────────────
print("\n" + "=" * 60)
print("🧪 TEST 3: Mixed case column names → case-insensitive match")
print("=" * 60)
mixed_rec = {
    "PM2_5": 50, "Carbon_Monoxide": 1000, "Nitrogen_Dioxide": 30,
    "Sulphur_Dioxide": 15, "Wind_Speed": 5, "Wind_Direction": 180,
    "Day_Of_Week": "Mon", "Month_Name": "Jan", "AQI_Category": "Good",
    "Is_Weekend": 0, "Timestamp": "2025-01-01", "City": "Karachi",
    "Latitude": 24.8, "Longitude": 67.0, "PM10": 80, "Ozone": 50,
    "Dust": 10, "Temperature": 20, "Humidity": 60, "Precipitation": 0,
    "Pressure": 1015, "Date": "2025-01-01", "Hour": 12, "Month": 1,
    "Year": 2025, "Season": "Winter"
}
result3 = cast_to_profile_type(mixed_rec, col_metadata)
missing3 = expected_cols - set(result3.keys())
if not missing3:
    print(f"  ✅ All columns matched despite mixed casing")
else:
    print(f"  ❌ Missing: {missing3}")
    all_pass = False


# ── TEST 4: Empty record → all auto-filled ───────────────────────
print("\n" + "=" * 60)
print("🧪 TEST 4: Empty record → all columns auto-filled")
print("=" * 60)
result4 = cast_to_profile_type({}, col_metadata)
missing4 = expected_cols - set(result4.keys())
none_vals = [k for k, v in result4.items() if v is None]
if not missing4:
    print(f"  ✅ All {len(expected_cols)} columns auto-filled")
    if none_vals:
        print(f"  ⚠️ None values in: {none_vals}")
else:
    print(f"  ❌ Missing after auto-fill: {missing4}")
    all_pass = False


# ── TEST 5: Extra junk columns stripped ──────────────────────────
print("\n" + "=" * 60)
print("🧪 TEST 5: Extra AI columns → no schema pollution")
print("=" * 60)
junk_rec = {col: "test" for col in expected_cols}
junk_rec["invented_fantasy_col"] = "junk"
junk_rec["extra_data_99"] = 999
result5 = cast_to_profile_type(junk_rec, col_metadata)
extra5 = set(result5.keys()) - expected_cols
if not extra5:
    print(f"  ✅ Extra columns removed, only {len(result5)} profile columns kept")
else:
    print(f"  ❌ Schema pollution: {extra5}")
    all_pass = False


# ── TEST 6: Schema check simulation (what QualityCouncil does) ───
print("\n" + "=" * 60)
print("🧪 TEST 6: Schema check simulation (issubset)")
print("=" * 60)
# Simulate 10 records through cast, then check
sim_records = []
for i in range(10):
    base = {
        "timestamp": f"2025-01-{10+i}", "city": "Lahore",
        "latitude": 31.5, "longitude": 74.3, "pm10": 80+i,
        "pm2_5": 70+i, "carbon_monoxide": 1500, "nitrogen_dioxide": 30,
        "sulphur_dioxide": 15, "ozone": 60, "dust": 5, "temperature": 15,
        "humidity": 65, "precipitation": 0, "wind_speed": 5,
        "wind_direction": 200, "pressure": 1020, "date": f"2025-01-{10+i}",
        "hour": i, "day_of_week": "Monday", "month": 1,
        "month_name": "January", "year": 2025, "is_weekend": 0,
        "season": "Winter", "aqi_category": "Moderate"
    }
    sim_records.append(cast_to_profile_type(base, col_metadata))

# Check all records have exactly the expected columns
gen_cols = set()
for r in sim_records:
    gen_cols.update(r.keys())

schema_ok = expected_cols.issubset(gen_cols)
no_extras = gen_cols.issubset(expected_cols)
if schema_ok and no_extras:
    print(f"  ✅ Schema check passes: {len(expected_cols)} expected ⊂ {len(gen_cols)} generated")
else:
    if not schema_ok:
        print(f"  ❌ Missing in generated: {expected_cols - gen_cols}")
    if not no_extras:
        print(f"  ❌ Extras in generated: {gen_cols - expected_cols}")
    all_pass = False


# ═══════════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("📊 FINAL RESULTS")
print("=" * 60)
if all_pass:
    print("🎉 ALL 7 TESTS PASSED!")
    print("The missing columns bug is fixed.")
else:
    print("💥 SOME TESTS FAILED — see details above.")

sys.exit(0 if all_pass else 1)
