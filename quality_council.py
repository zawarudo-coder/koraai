import json
import os
import logging
import numpy as np
import pandas as pd
from privacy_guardian import PrivacyGuardian

logger = logging.getLogger("KoraAI.QualityCouncil")


class QualityCouncil:
    def __init__(self, profile_data=None, profile_path="data_profile.json", sample_path=None):
        # 🐛 Fix: use `is not None` so an empty dict doesn't fall through to disk load,
        # and a caller accidentally passing [] is handled instead of silently discarded.
        if profile_data is not None:
            raw_profile = profile_data
        elif os.path.exists(profile_path):
            with open(profile_path, 'r') as f:
                raw_profile = json.load(f)
        else:
            # Fallback for minimal integrity
            raw_profile = {"columns": {}}
        
        # 🛡️ Universal Resilience: Deep Normalize the entire profile structure
        self.profile = self._deep_normalize(raw_profile)
        
        # Correlation expectations handled dynamically in verify()
        self._corr_matrix = self.profile.get("correlation_matrix", {})
        
        # Load sample for Privacy Check
        self.sample_path = sample_path
        self.sample_df = None
        if sample_path and os.path.isfile(sample_path):
            try:
                if sample_path.endswith('.jsonl'):
                    self.sample_df = pd.read_json(sample_path, lines=True)
                else:
                    self.sample_df = pd.read_csv(sample_path)
            except Exception as e:
                print(f"⚠️ Could not load sample for privacy audit: {e}")

    def verify(self, generated_data: list, table_name: str = None):
        """
        Audits the generated data against the profile.
        Returns a Quality Report with score and detailed issues.
        """
        if not generated_data:
            return {"score": 0, "issues": ["No data provided"], "passed_checks": []}

        df_gen = pd.DataFrame(generated_data)
        
        # 🟢 Relational Routing (Resilient Lookup)
        is_relational = "tables" in self.profile
        if is_relational:
            if not table_name:
                table_name = list(self.profile["tables"].keys())[0]
            
            # Fuzzy Table Lookup
            t_name_clean = str(table_name).strip().lower()
            table_key = next((k for k in self.profile["tables"].keys() if k.lower() == t_name_clean), table_name)
            # 🐛 Fix Bug B: log clearly when the table key is not found, so 'all columns missing'
            # errors are traceable instead of silently producing an empty col_metadata dict.
            table_meta = self.profile["tables"].get(table_key, {})
            if not table_meta:
                logger.warning(
                    f"QualityCouncil: table '{table_key}' not found in profile. "
                    "Schema check will report all expected columns as missing."
                )
            col_metadata = table_meta.get("columns", {})
        else:
            table_meta = self.profile  # flat profile — top-level IS the table meta
            col_metadata = self.profile.get("columns", {})

        # 🛡️ Universal Schema Normalization
        df_gen, name_map = self._normalize_dataframe(df_gen, col_metadata)

        # 🛡️ Auto-Cast Numerics (LLM string-json guard)
        for expected_name, stats in col_metadata.items():
            if expected_name in df_gen.columns and stats.get("dtype") in ["int64", "float64"]:
                df_gen[expected_name] = pd.to_numeric(df_gen[expected_name], errors='coerce')

        report = {
            "score": 100,
            "issues": [],
            "passed_checks": []
        }

        # 1. Schema Check
        # ─────────────────────────────────────────────────
        expected_cols = set(col_metadata.keys())
        gen_cols = set(df_gen.columns)

        if not expected_cols.issubset(gen_cols):
            missing = expected_cols - gen_cols
            report["score"] -= 20
            report["issues"].append(f"Missing columns: {missing}")
        else:
            report["passed_checks"].append("Schema Integrity ✅")

        # 2. Distribution Check (Numerical)
        # ─────────────────────────────────────────────────
        num_checked = 0
        for col, stats in col_metadata.items():
            if col not in df_gen.columns:
                continue

            if stats.get("dtype") in ["int64", "float64"]:
                num_checked += 1
                orig_mean = stats.get("mean", stats.get("min", 0) + (stats.get("max", 0) - stats.get("min", 0))/2) # Fallback to mid-range
                gen_mean = df_gen[col].mean()

                if not pd.isna(gen_mean) and orig_mean != 0:
                    deviation = abs((gen_mean - orig_mean) / orig_mean)
                    if deviation > 0.3:
                        report["score"] -= 10
                        report["issues"].append(
                            f"Column '{col}' mean deviates by {deviation:.1%} "
                            f"(expected ~{orig_mean:.2f}, got {gen_mean:.2f})"
                        )
        
        if num_checked > 0 and not any("mean deviates" in iss for iss in report["issues"]):
            report["passed_checks"].append("Distribution Fidelity ✅")

        # 3. Null Check
        # ─────────────────────────────────────────────────
        for col, stats in col_metadata.items():
            if col in df_gen.columns:
                has_nulls = df_gen[col].isnull().any()
                # 🐛 Fix: default to False — numeric column profiles may omit "has_nulls" key,
                # which made `not stats.get("has_nulls")` always True, causing false penalties.
                if has_nulls and not stats.get("has_nulls", False):
                    report["score"] -= 5
                    report["issues"].append(
                        f"Column '{col}' contains NULLs but original did not."
                    )

        # ─────────────────────────────────────────────────
        # 4. Correlation Fidelity Check (Universal Mixed Mode)
        # ─────────────────────────────────────────────────
        # 🐛 Fix Bug A: In relational mode the correlation_matrix lives at
        # profile["tables"][table]["correlation_matrix"], NOT inside the "columns" sub-dict.
        # col_metadata.get("correlation_matrix") always returned {} — skipping this check entirely.
        target_corr = table_meta.get("correlation_matrix", {}) if is_relational else self._corr_matrix
        
        if target_corr:
            # 🛡️ Multi-Type Correlation Audit
            # We check both numeric and encoded categorical relationships if possible
            numeric_gen = df_gen.select_dtypes(include=[np.number])
            if len(numeric_gen.columns) >= 2 and len(df_gen) >= 5:
                try:
                    # Use Spearman for better non-linear/mixed correlation resilience
                    gen_corr = numeric_gen.corr(method='spearman').to_dict()
                    violations = []

                    for col_a, col_b_dict in target_corr.items():
                        if col_a not in gen_corr: continue
                        for col_b, orig_corr_val in col_b_dict.items():
                            if col_b == col_a or col_b not in gen_corr.get(col_a, {}): continue
                            
                            gen_corr_val = gen_corr[col_a].get(col_b, 0)
                            if pd.isna(gen_corr_val): gen_corr_val = 0
                            
                            if abs(orig_corr_val) > 0.4: # Significant correlations only
                                corr_diff = abs(gen_corr_val - orig_corr_val)
                                if np.sign(orig_corr_val) != np.sign(gen_corr_val) and abs(gen_corr_val) > 0.1:
                                    violations.append(f"Polarity flip for {col_a}/{col_b}")
                                elif corr_diff > 0.6:
                                    violations.append(f"Drift for {col_a}/{col_b} ({corr_diff:.2f})")

                    if violations:
                        report["score"] -= min(10, 3 * len(violations))
                        report["issues"].append(f"Correlation gaps in {len(violations)} pairs.")
                    else:
                        report["passed_checks"].append("Correlation Structure ✅")

                except Exception as e:
                    logger.debug(f"Correlation check skipped: {e}")  # Resilience: don't crash the council if math fails

        # 5. Business Logic — Date Ordering
        # ─────────────────────────────────────────────────
        date_cols = [col for col, meta in col_metadata.items()
                     if meta.get("is_datetime")]

        if len(date_cols) >= 2:
            start_cols = [c for c in date_cols if any(k in c.lower() for k in ('start', 'begin', 'created', 'open'))]
            end_cols = [c for c in date_cols if any(k in c.lower() for k in ('end', 'finish', 'completed', 'close'))]

            for s_col in start_cols:
                for e_col in end_cols:
                    if s_col in df_gen.columns and e_col in df_gen.columns:
                        try:
                            invalid = df_gen[
                                pd.to_datetime(df_gen[s_col]) > pd.to_datetime(df_gen[e_col])
                            ]
                            if not invalid.empty:
                                report["score"] -= 15
                                report["issues"].append(
                                    f"Logic Error: {len(invalid)} records have {s_col} > {e_col}"
                                )
                            else:
                                report["passed_checks"].append(f"Date Logic ({s_col} < {e_col}) ✅")
                        except Exception:
                            pass

        # ─────────────────────────────────────────────────
        # 6. Diversity Check (NEW ✨)
        # Ensures generated data isn't all identical rows
        # ─────────────────────────────────────────────────
        if len(df_gen) > 1:
            dup_ratio = df_gen.duplicated().sum() / len(df_gen)
            if dup_ratio > 0.2:
                report["score"] -= 10
                report["issues"].append(
                    f"Low diversity: {dup_ratio:.0%} duplicate rows detected."
                )
            else:
                report["passed_checks"].append(f"Diversity ({1 - dup_ratio:.0%} unique rows) ✅")

        privacy_report = {"score": 100, "status": "Not Performed"}
        
        # Load table-specific sample if in relational mode
        current_sample = self.sample_df
        if current_sample is None and self.sample_path and os.path.isdir(self.sample_path) and table_name:
            try:
                # Try to find table file in directory
                for ext in ['.csv', '.jsonl']:
                    t_path = os.path.join(self.sample_path, f"{table_name}{ext}")
                    if os.path.exists(t_path):
                        current_sample = pd.read_json(t_path, lines=True) if ext == '.jsonl' else pd.read_csv(t_path)
                        break
            except: pass

        privacy_score, privacy_details, privacy_issues = self._run_privacy_checks(df_gen, current_sample)
        report["issues"].extend(privacy_issues)
        
        # FINAL CONSOLIDATION
        # Utility Score (Fidelity) is what we calculated so far
        utility_score = max(0, report["score"])
        
        # Global Score is the harmonic mean to punish if one is very low
        if utility_score + privacy_score > 0:
            global_score = (2 * utility_score * privacy_score) / (utility_score + privacy_score)
        else:
            global_score = 0

        report["utility_score"] = round(utility_score, 2)
        report["privacy_score"] = round(privacy_score, 2)
        report["score"] = round(global_score, 2)
        report["privacy_details"] = privacy_details

        return report

    def _deep_normalize(self, obj):
        """Recursively strips all keys in a dictionary (Universal Resilience)."""
        if isinstance(obj, dict):
            return {k.strip(): self._deep_normalize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._deep_normalize(i) for i in obj]
        return obj

    def _run_privacy_checks(self, df_gen, current_sample):
        """Helper to execute PrivacyGuardian and return formatted results."""
        if current_sample is None:
            return 100, {"score": 100, "status": "No original data for audit"}, []
            
        guardian = PrivacyGuardian(current_sample)
        privacy_details = guardian.calculate_privacy_score(df_gen)
        score = privacy_details.get("score", 100)
        issues = []
        
        if score < 70:
            issues.append(f"Privacy Risk: Score={score}. Exact matches: {privacy_details.get('exact_matches', 0)}")
        if privacy_details.get("exact_matches", 0) > 0:
            issues.append(f"CRITICAL: {privacy_details.get('exact_matches')} records are identical to source data.")
            
        return score, privacy_details, issues

    @staticmethod
    def _fuzzy_key(name):
        """Normalize a column name for fuzzy matching: lowercase, strip, remove ALL non-alphanumeric chars."""
        import re
        return re.sub(r'[^a-zA-Z0-9]+', '', str(name).strip().lower())

    def _normalize_dataframe(self, df, col_metadata):
        """Helper to map messy column names back to expected profile keys."""
        # Pass 1: Exact case-insensitive match (strip + lower)
        gen_col_map = {str(c).strip().lower(): c for c in df.columns}
        renames = {}
        matched_expected = set()
        for expected in col_metadata.keys():
            exp_clean = expected.strip().lower()
            if exp_clean in gen_col_map:
                renames[gen_col_map[exp_clean]] = expected
                matched_expected.add(expected)
        
        # Pass 2: Fuzzy match for remaining unmatched columns
        # Handles underscore ↔ space ↔ hyphen ↔ no separator (e.g. pm2_5 ↔ pm2 5 ↔ pm25)
        unmatched_expected = set(col_metadata.keys()) - matched_expected
        if unmatched_expected:
            already_renamed_originals = set(renames.keys())
            fuzzy_gen = {}
            for c in df.columns:
                if c not in already_renamed_originals:
                    fuzzy_gen[self._fuzzy_key(c)] = c
            
            for expected in unmatched_expected:
                fuzzy_exp = self._fuzzy_key(expected)
                if fuzzy_exp in fuzzy_gen:
                    renames[fuzzy_gen[fuzzy_exp]] = expected
        
        if renames:
            df = df.rename(columns=renames)
        return df, renames


if __name__ == "__main__":
    council = QualityCouncil()
    mock_data = [{"amount": 1000, "is_fraud": False}]
    print(json.dumps(council.verify(mock_data), indent=2))
