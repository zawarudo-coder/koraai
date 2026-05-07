"""
KoraAI Multi-Format Exporter
Exports generated data to Parquet, Excel, CSV, JSONL, and SQL INSERT formats.
100% Offline — No external dependencies beyond pandas + openpyxl.
"""
import os
import json
import logging
import pandas as pd

logger = logging.getLogger("KoraAI.Exporter")


class KoraExporter:
    """Universal data exporter for KoraAI synthetic data."""

    SUPPORTED_FORMATS = ["jsonl", "csv", "parquet", "excel", "sql"]

    def __init__(self, output_dir="kora_exports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def export(self, data, table_name="synthetic_data", formats=None):
        """
        Export data to multiple formats at once.
        
        Args:
            data: list of dicts OR pd.DataFrame
            table_name: base name for output files
            formats: list of format strings (default: all supported)
        
        Returns:
            dict of {format: filepath}
        """
        if formats is None:
            formats = self.SUPPORTED_FORMATS

        # Convert to DataFrame if needed
        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, pd.DataFrame):
            df = data
        elif isinstance(data, dict):
            # Relational dict {table_name: records} — delegate to export_relational
            logger.info("export() received a dict — delegating to export_relational()")
            return self.export_relational(data, formats=formats)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

        if df.empty:
            logger.warning("Empty dataset — nothing to export.")
            return {}

        results = {}
        safe_name = table_name.replace(" ", "_").replace("/", "_")

        for fmt in formats:
            fmt = fmt.lower().strip()
            try:
                if fmt == "jsonl":
                    results[fmt] = self._export_jsonl(df, safe_name)
                elif fmt == "csv":
                    results[fmt] = self._export_csv(df, safe_name)
                elif fmt == "parquet":
                    results[fmt] = self._export_parquet(df, safe_name)
                elif fmt == "excel":
                    results[fmt] = self._export_excel(df, safe_name)
                elif fmt == "sql":
                    results[fmt] = self._export_sql(df, safe_name)
                else:
                    logger.warning(f"Unknown format: {fmt}")
            except Exception as e:
                logger.error(f"Export to {fmt} failed: {e}")
                results[fmt] = None

        return results

    def _export_jsonl(self, df, name):
        path = os.path.join(self.output_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(row.to_dict(), default=str, ensure_ascii=False) + "\n")
        logger.info(f"Exported JSONL: {path} ({len(df)} records)")
        return path

    def _export_csv(self, df, name):
        path = os.path.join(self.output_dir, f"{name}.csv")
        df.to_csv(path, index=False, encoding="utf-8")
        logger.info(f"Exported CSV: {path} ({len(df)} records)")
        return path

    def _export_parquet(self, df, name):
        path = os.path.join(self.output_dir, f"{name}.parquet")
        # Serialize complex object columns (dicts/lists) to JSON strings
        # to avoid pyarrow ArrowInvalid on mixed-type columns
        df_safe = df.copy()
        for col in df_safe.select_dtypes(include=["object"]).columns:
            if df_safe[col].apply(lambda x: isinstance(x, (dict, list))).any():
                df_safe[col] = df_safe[col].apply(
                    lambda x: json.dumps(x, default=str) if isinstance(x, (dict, list)) else x
                )
        df_safe.to_parquet(path, index=False, engine="pyarrow")
        logger.info(f"Exported Parquet: {path} ({len(df)} records)")
        return path

    def _export_excel(self, df, name):
        path = os.path.join(self.output_dir, f"{name}.xlsx")
        # Cap at 1M rows (Excel limit)
        export_df = df.head(1_048_576) if len(df) > 1_048_576 else df
        export_df.to_excel(path, index=False, engine="openpyxl")
        if len(df) > 1_048_576:
            logger.warning(f"Excel export capped at 1,048,576 rows (original: {len(df)})")
        logger.info(f"Exported Excel: {path} ({len(export_df)} records)")
        return path

    def _export_sql(self, df, name):
        """Generate SQL INSERT statements file."""
        path = os.path.join(self.output_dir, f"{name}.sql")
        safe_table = name.replace("-", "_")
        
        with open(path, "w", encoding="utf-8") as f:
            # Header
            f.write(f"-- KoraAI Synthetic Data Export\n")
            f.write(f"-- Table: {safe_table}\n")
            f.write(f"-- Records: {len(df)}\n\n")
            
            # CREATE TABLE
            col_defs = []
            for col in df.columns:
                dtype = str(df[col].dtype)
                if "bool" in dtype:
                    sql_type = "BOOLEAN"
                elif "int" in dtype:
                    sql_type = "INTEGER"
                elif "float" in dtype:
                    sql_type = "REAL"
                elif "datetime" in dtype:
                    sql_type = "TIMESTAMP"
                else:
                    max_len = df[col].astype(str).str.len().max()
                    sql_type = f"VARCHAR({max(50, int(max_len * 1.5))})"
                col_defs.append(f'    "{col}" {sql_type}')
            
            f.write(f'CREATE TABLE IF NOT EXISTS "{safe_table}" (\n')
            f.write(",\n".join(col_defs))
            f.write("\n);\n\n")
            
            # INSERT statements (batched for performance)
            cols_str = ", ".join(f'"{c}"' for c in df.columns)
            
            batch_size = 100
            for i in range(0, len(df), batch_size):
                batch = df.iloc[i:i+batch_size]
                f.write(f'INSERT INTO "{safe_table}" ({cols_str}) VALUES\n')
                
                rows = []
                for _, row in batch.iterrows():
                    vals = []
                    for val in row.values:
                        if pd.isna(val):
                            vals.append("NULL")
                        elif isinstance(val, (int, float)):
                            vals.append(str(val))
                        else:
                            escaped = str(val).replace("'", "''")
                            vals.append(f"'{escaped}'")
                    rows.append(f"  ({', '.join(vals)})")
                
                f.write(",\n".join(rows))
                f.write(";\n\n")
        
        logger.info(f"Exported SQL: {path} ({len(df)} records)")
        return path

    def export_relational(self, results_map, formats=None):
        """
        Export a full relational dataset (multiple tables).
        
        Args:
            results_map: dict of {table_name: list_of_dicts}
            formats: list of format strings
        
        Returns:
            dict of {table_name: {format: filepath}}
        """
        all_results = {}
        for table_name, data in results_map.items():
            all_results[table_name] = self.export(data, table_name=table_name, formats=formats)
        return all_results


if __name__ == "__main__":
    # Smoke test
    test_data = [
        {"id": 1, "name": "Karachi", "pm10": 85.3, "date": "2025-01-15"},
        {"id": 2, "name": "Lahore", "pm10": 120.7, "date": "2025-01-16"},
        {"id": 3, "name": "Islamabad", "pm10": 45.1, "date": "2025-01-17"},
    ]
    
    exporter = KoraExporter(output_dir="kora_exports_test")
    results = exporter.export(test_data, table_name="air_quality_demo")
    
    print("📦 Export Results:")
    for fmt, path in results.items():
        if path:
            size = os.path.getsize(path)
            print(f"  ✅ {fmt.upper():8s} → {path} ({size:,} bytes)")
        else:
            print(f"  ❌ {fmt.upper():8s} → Failed")
