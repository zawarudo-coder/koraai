import pandas as pd
import numpy as np

class DataSanitizer:
    def __init__(self, threshold=1.5):
        self.threshold = threshold
        self.report = {
            "cleaned_rows": 0,
            "outliers_found": 0,
            "type_fixes": 0,
            "columns_dropped": 0,
            "issues": []
        }

    def sanitize(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the dataframe using statistical methods before profiling.
        """
        # 🛡️ Reset report per-call to prevent accumulation across tables
        self.report = {
            "cleaned_rows": 0,
            "outliers_found": 0,
            "type_fixes": 0,
            "columns_dropped": 0,
            "issues": []
        }

        if df.empty:
            self.report["issues"].append("Empty dataframe provided for sanitization.")
            return df

        df_clean = df.copy()

        for col in df_clean.columns:
            # Skip datetime64 columns — no coercion or IQR needed
            if pd.api.types.is_datetime64_any_dtype(df_clean[col]):
                continue

            # 1. Basic Type Sanitization (Fixing numbers hidden in strings)
            if df_clean[col].dtype == 'object':
                # 🛡️ Universal Numeric Recovery (Currency, Commas, Spaces)
                clean_col_data = df_clean[col].astype(str).str.replace(r'[$,€£ ]', '', regex=True).replace(',', '', regex=True)
                numeric_try = pd.to_numeric(clean_col_data, errors='coerce')
                
                # If >30% look like numbers, we recover them (lower threshold for mixed data)
                if numeric_try.notnull().sum() / len(df_clean) > 0.3:
                    df_clean[col] = numeric_try
                    self.report["type_fixes"] += 1

            # 2. Outlier Detection (IQR) for numeric columns
            # Outlier detection (only for scalar numeric non-boolean columns)
            if (pd.api.types.is_numeric_dtype(df_clean[col])
                    and df_clean[col].dtype != bool
                    and not (df_clean[col].apply(lambda x: isinstance(x, (dict, list))).any() if not df_clean[col].empty else False)):
                col_data = df_clean[col].dropna()
                if not col_data.empty:
                    q1 = col_data.quantile(0.25)
                    q3 = col_data.quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - (self.threshold * iqr)
                    upper_bound = q3 + (self.threshold * iqr)

                    outliers = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
                    outlier_count = outliers.sum()

                    if outlier_count > 0:
                        self.report["outliers_found"] += outlier_count
                        # 🛡️ Strategy: Clip outliers to bounds to preserve row integrity
                        df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
                        self.report["issues"].append(f"Column '{col}': {outlier_count} outliers clipped.")

            # 3. Sparsity / Constant Check
            if df_clean[col].nunique() == 1:
                self.report["issues"].append(f"Column '{col}' is constant (Stagnant Data).")

        # 4. 🛡️ Nuanced Null Cleanup (Selective Resilience)
        # Instead of dropping any row with ONE null, we drop rows that are MOSTLY null (>70%)
        initial_rows = len(df_clean)
        # thresh = minimum number of NON-NULL values required to keep a row.
        # We keep rows that have at least 30% non-null values (i.e., drop rows >70% null).
        min_non_null = max(1, int(0.3 * len(df_clean.columns)))
        df_clean = df_clean.dropna(thresh=min_non_null)
        
        # Also drop columns that are >95% null
        cols_to_drop = [c for c in df_clean.columns if df_clean[c].isnull().mean() > 0.95]
        if cols_to_drop:
            df_clean = df_clean.drop(columns=cols_to_drop)
            self.report["columns_dropped"] += len(cols_to_drop)
            self.report["issues"].append(f"Dropped {len(cols_to_drop)} dead columns (>95% null).")

        self.report["cleaned_rows"] = initial_rows - len(df_clean)
        
        return df_clean

    def get_health_score(self, df_original, df_clean):
        """Calculates a health percentage for the source data."""
        if len(df_original) == 0: return 0
        
        # Penalties
        row_loss_penalty = (self.report["cleaned_rows"] / len(df_original)) * 100
        outlier_penalty = (self.report["outliers_found"] / (len(df_original) * len(df_original.columns))) * 50
        
        score = 100 - row_loss_penalty - outlier_penalty
        return max(0, min(100, round(score, 2)))

if __name__ == "__main__":
    # Smoke Test
    data = {
        'price': [10, 12, 11, 1000, 9, 10, None], # 1000 is an outlier
        'age': [30, 25, 40, 35, 28, 32, 30],
        'name': ['A', 'B', 'C', 'D', 'E', 'F', 'G']
    }
    df = pd.DataFrame(data)
    sanitizer = DataSanitizer()
    df_clean = sanitizer.sanitize(df)
    print(f"Health Score: {sanitizer.get_health_score(df, df_clean)}%")
    print(sanitizer.report)
    print(df_clean)
