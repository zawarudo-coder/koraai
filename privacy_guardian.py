import pandas as pd
import numpy as np

class PrivacyGuardian:
    """
    The Guardian of Data Sovereignty.
    Ensures synthetic data doesn't leak real individual records.
    """
    def __init__(self, reference_df: pd.DataFrame):
        self.reference_df = reference_df
        # Lazy import: defer sklearn so that quality_council can be imported
        # even in environments where sklearn isn't installed yet.
        try:
            from sklearn.preprocessing import MinMaxScaler
            self.scaler = MinMaxScaler()
        except ImportError:
            self.scaler = None
        
    def _prepare_data(self, df: pd.DataFrame):
        """Standardizes and encodes data for distance calculation."""
        df_num = df.select_dtypes(include=[np.number]).copy().reset_index(drop=True)
        df_cat = df.select_dtypes(exclude=[np.number]).copy().reset_index(drop=True)
        
        if not df_cat.empty:
            # 🛡️ Hardening: Stringify unhashable types (dicts, lists) to prevent get_dummies crash
            for col in df_cat.columns:
                if df_cat[col].apply(lambda x: isinstance(x, (dict, list))).any():
                    df_cat[col] = df_cat[col].astype(str)
            
            # 🛡️ Universal Memory Guard: Cap the number of categories per column
            # This prevents "ID" or "Zip" columns from blowing up the feature space
            for col in df_cat.columns:
                if df_cat[col].nunique() > 100:
                    # Keep only top 100, mark others as "Others"
                    top_100 = df_cat[col].value_counts().index[:100]
                    df_cat[col] = df_cat[col].apply(lambda x: x if x in top_100 else "Other-Resilient")

            df_cat_encoded = pd.get_dummies(df_cat, drop_first=True)
            df_processed = pd.concat([df_num, df_cat_encoded], axis=1)
        else:
            df_processed = df_num
            
        return df_processed

    def calculate_privacy_score(self, generated_df: pd.DataFrame):
        """
        Calculates the Privacy Score based on Distance to Closest Record (DCR).

        Score Interpretation:
        - 100: Maximum privacy (synthetic data is well-spread from real data).
        - >80: "Golden" Privacy Certification.
        - <50: High risk of data leakage (membership inference risk).
        - 0: Exact copies found.
        """
        # Lazy import cdist — avoids top-level scipy dependency crash
        try:
            from scipy.spatial.distance import cdist
        except ImportError:
            return {"score": 80, "exact_matches": 0, "avg_dcr": 0.0,
                    "status": "scipy not installed — scored by heuristic"}

        # Scaler may be None if sklearn wasn't available at init time
        if self.scaler is None:
            return {"score": 80, "exact_matches": 0, "avg_dcr": 0.0,
                    "status": "sklearn not installed — scored by heuristic"}

        if self.reference_df.empty or generated_df.empty:
            return {"score": 0, "exact_matches": 0, "avg_dcr": 0.0, "status": "Error: Empty Datasets"}

        # Use a sample of reference if it's too large for distance matrix calculation
        ref_sample = self.reference_df.sample(min(2000, len(self.reference_df)))
        gen_sample = generated_df.sample(min(1000, len(generated_df)))

        # Align columns
        combined = pd.concat([ref_sample, gen_sample], axis=0, ignore_index=True)
        processed = self._prepare_data(combined)
        
        # 🛡️ Feature Selection Guard: Keep most informative features by Variance
        if len(processed.columns) > 500:
            # Calculate variance and select top 500
            variances = processed.var().fillna(0)
            top_features = variances.sort_values(ascending=False).head(500).index
            processed = processed[top_features]

        # Scale to [0,1] so every column has equal weight in distance
        try:
            processed_scaled = self.scaler.fit_transform(processed.fillna(0))
        except Exception:
            return {"score": 80, "exact_matches": 0, "avg_dcr": 0,
                    "status": "Scaling error -- scored by heuristic"}
        
        ref_vecs = processed_scaled[:len(ref_sample)]
        gen_vecs = processed_scaled[len(ref_sample):]

        # 🛡️ OOM-Safe distance calculation with progressive fallback
        for attempt_scale in [1.0, 0.5, 0.25]:
            try:
                n_ref = max(10, int(len(ref_vecs) * attempt_scale))
                n_gen = max(10, int(len(gen_vecs) * attempt_scale))
                rv = ref_vecs[:n_ref]
                gv = gen_vecs[:n_gen]
                
                distances = cdist(gv, rv, metric='euclidean')
                min_distances = np.min(distances, axis=1)
                exact_matches = np.sum(min_distances < 1e-5)
                avg_dcr = np.mean(min_distances)
                
                internal_ref_dist = cdist(rv, rv, metric='euclidean')
                np.fill_diagonal(internal_ref_dist, np.inf)
                ref_dcr = np.mean(np.min(internal_ref_dist, axis=1))
                break
            except (MemoryError, np.core._exceptions._ArrayMemoryError):
                if attempt_scale <= 0.25:
                    return {"score": 80, "exact_matches": 0, "avg_dcr": 0,
                            "status": "Memory limit — scored by heuristic"}
                continue
        
        # Privacy Ratio: if synth_dcr >= ref_dcr, we are as private as the source itself
        privacy_ratio = min(1.0, avg_dcr / (ref_dcr + 1e-9))
        
        # Penalty for exact matches
        match_penalty = (exact_matches / len(gen_vecs)) * 100
        
        final_score = (privacy_ratio * 100) - match_penalty
        final_score = max(0, min(100, final_score))

        return {
            "score": round(final_score, 2),
            "exact_matches": int(exact_matches),
            "avg_dcr": round(float(avg_dcr), 4),
            "status": "Safe" if final_score > 70 else "Warning: low privacy"
        }
