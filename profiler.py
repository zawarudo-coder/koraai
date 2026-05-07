import pandas as pd
import json
import numpy as np
import os

class SmartProfiler:
    def __init__(self, sample_paths_or_dir_or_connector):
        """
        sample_paths_or_dir_or_connector: Can be a path, a dir, or a KoraConnector object.
        """
        self.tables = {} # table_name -> df
        
        if hasattr(sample_paths_or_dir_or_connector, 'pull_sample'):
            self.connector = sample_paths_or_dir_or_connector
            self._load_from_connector()
        else:
            self.sample_paths = self._resolve_paths(sample_paths_or_dir_or_connector)
            self._load_all_data()

    def _load_from_connector(self):
        for table in self.connector.get_table_names():
            self.tables[table] = self.connector.pull_sample(table, n_rows=500)

    def _resolve_paths(self, input_val):
        if isinstance(input_val, list):
            return input_val
        if os.path.isdir(input_val):
            return [os.path.join(input_val, f) for f in os.listdir(input_val) 
                    if f.endswith(('.csv', '.jsonl'))]
        return [input_val]

    def _load_all_data(self):
        for path in self.sample_paths:
            name = os.path.basename(path).split('.')[0]
            try:
                if path.endswith('.jsonl'):
                    df = pd.read_json(path, lines=True)
                elif path.endswith('.csv'):
                    df = pd.read_csv(path)
                else:
                    continue
                self.tables[name.strip()] = df
            except Exception as e:
                # 🐛 Fix: skip corrupt/unreadable files instead of crashing the whole profiler
                import logging
                logging.getLogger("KoraAI.Profiler").warning(f"Skipping file '{path}': {e}")

    def analyze(self):
        """
        Extracts types, distributions, and RELATIONS between tables.
        Results are cached to avoid recomputation.
        """
        if hasattr(self, '_cached_profile') and self._cached_profile:
            return self._cached_profile

        multi_profile = {
            "tables": {},
            "relationships": [], # list of {from_table, from_col, to_table, to_col}
            "generation_order": []
        }

        # 1. Profile each table individually
        for table_name, df in self.tables.items():
            multi_profile["tables"][table_name] = self._profile_single_table(df)

        # 2. Detect Relationships (PK/FK)
        multi_profile["relationships"] = self._detect_relationships()

        # 3. Determine Generation Order (DAG)
        multi_profile["generation_order"] = self._calculate_dag(multi_profile["relationships"])

        self._cached_profile = multi_profile
        return multi_profile

    def _profile_single_table(self, df):
        profile = {
            "columns": {},
            "row_count": len(df),
            "is_timeseries": False,
            "time_col": None,
            "frequency": None,
            "correlation_matrix": df.corr(numeric_only=True).to_dict() if not df.select_dtypes(include=[np.number]).empty else {}
        }

        # Datetime column discovery
        dt_cols = []

        for col in df.columns:
            col_data = df[col]
            dtype = str(col_data.dtype)

            # 🛡️ Enhanced PK Detection candidate
            # Don't just look for "id". Look for code, ref, num, key, uuid etc.
            pk_keywords = {"id", "uuid", "code", "ref", "num", "key", "pk", "no_"}
            col_lower = col.lower()
            is_pk_candidate = (col_data.nunique() == len(df)) and any(k in col_lower for k in pk_keywords)

            col_profile = {
                "dtype": dtype,
                "has_nulls": bool(col_data.isnull().any()),
                "unique_ratio": col_data.nunique() / len(df) if len(df)>0 else 0,
                "is_pk": is_pk_candidate
            }

            if pd.api.types.is_numeric_dtype(col_data):
                col_profile.update({
                    "min": float(col_data.min()) if not col_data.empty else 0,
                    "max": float(col_data.max()) if not col_data.empty else 0,
                    "mean": float(col_data.mean()) if not col_data.empty else 0,
                    "std": float(col_data.std()) if not col_data.empty else 0
                })
            else:
                is_datetime = False
                try:
                    import warnings
                    # 🛡️ Robust Date Parsing (Global Formats)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        parsed_dt = pd.to_datetime(col_data, errors='coerce', dayfirst=False, yearfirst=False)
                    if not parsed_dt.isnull().all() and parsed_dt.nunique() > 1:
                        is_datetime = True
                        dt_cols.append((col, parsed_dt))
                except: pass
                
                val_counts = col_data.value_counts(normalize=True).head(10).to_dict()
                col_profile.update({
                    "top_values": val_counts,
                    "is_categorical": col_data.nunique() < 50, # Expanded for more complex domains
                    "is_datetime": is_datetime
                })
            # Normalize column key in profile
            profile["columns"][col.strip()] = col_profile

        # Time-Series Detection
        if dt_cols:
            # We pick the one with most unique values as the primary time index
            best_col, best_data = max(dt_cols, key=lambda x: x[1].nunique())
            
            # Check for regularity using unique timestamps (handles multi-asset logs)
            unique_stamps = pd.Series(best_data.unique()).sort_values()
            if len(unique_stamps) > 1:
                diffs = unique_stamps.diff().dropna()
                mode_diff = diffs.mode()
                if not mode_diff.empty:
                    profile["is_timeseries"] = True
                    profile["time_col"] = best_col
                    profile["frequency"] = str(mode_diff[0])
                    # Detect potential "Entities" (tickers, users, etc.) for density detection
                    entity_candidates = [col for col, cprof in profile["columns"].items() 
                                         if cprof.get("is_categorical") and col != best_col]
                    # Entity columns usually have many unique values but less than 'is_categorical' limit
                    entity_cols = [c for c in entity_candidates if df[c].nunique() > 1]
                    profile["entity_cols"] = entity_cols
                    # Detect density (records per tick)
                    profile["records_per_tick"] = max(1, round(len(best_data) / len(unique_stamps)))
                    
        return profile

    def _detect_relationships(self):
        rels = []
        table_names = list(self.tables.keys())
        
        # Primary Keys lookup
        pks = {} # table -> col
        pk_keywords = ["id", "uuid", "code", "ref", "num", "key", "pk", "no_"]
        for tname, df in self.tables.items():
            for col in df.columns:
                if (df[col].nunique() == len(df)) and any(k in col.lower() for k in pk_keywords):
                    pks[tname] = col
                    break

        # Search for FKs
        for tname, df in self.tables.items():
            for col in df.columns:
                col_clean = col.strip()
                # 🛡️ Robust FK Detection: Match naming OR value overlap
                for other_tname, pk_col in pks.items():
                    if other_tname == tname: continue
                    
                    # Heuristic A: Naming symmetry (e.g. user_id in orders table)
                    name_match = (other_tname.lower() in col.lower()) or (col.lower() == pk_col.lower())
                    
                    # Heuristic B: Value overlap validation (Resilience check)
                    # We check if values in current column exist in the target PK
                    set_a = set(df[col].dropna().unique())
                    set_b = set(self.tables[other_tname][pk_col].unique())
                    
                    if not set_a: continue
                    
                    intersection = set_a.intersection(set_b)
                    overlap_ratio = len(intersection) / len(set_a)
                    
                    if (name_match and overlap_ratio > 0.3) or overlap_ratio > 0.8:
                        rels.append({
                            "parent_table": other_tname,
                            "parent_col": pk_col,
                            "child_table": tname,
                            "child_col": col_clean
                        })
        return rels

    def _calculate_dag(self, relationships):
        """Topological sort for generation order. Falls back gracefully on cyclic graphs."""
        nodes = list(self.tables.keys())
        adj = {n: [] for n in nodes}
        in_degree = {n: 0 for n in nodes}
        
        for rel in relationships:
            parent = rel["parent_table"]
            child = rel["child_table"]
            if child in adj.get(parent, []):
                continue  # Skip duplicate edges to avoid inflating in_degree
            adj[parent].append(child)
            in_degree[child] += 1
            
        queue = [n for n in nodes if in_degree[n] == 0]
        order = []
        
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)
        
        # Cycle guard: any nodes not yet emitted (stuck in a cycle) are appended last
        remaining = [n for n in nodes if n not in order]
        if remaining:
            import logging
            logging.getLogger("KoraAI.Profiler").warning(
                f"Cycle detected in FK graph — appending in arbitrary order: {remaining}"
            )
            order.extend(remaining)
                    
        return order

    def save_profile(self, output_path="data_profile.json"):
        profile = self.analyze()
        with open(output_path, "w") as f:
            json.dump(profile, f, indent=4)
        print(f"Profile saved to {output_path}")
        return output_path

if __name__ == "__main__":
    import sys
    # Use command line arg if provided, otherwise default to relational sample
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "samples/relational"
    
    if os.path.exists(target_dir):
        print(f"🔬 Profiling: {target_dir}")
        profiler = SmartProfiler(target_dir)
        profiler.save_profile("data_profile.json")
        prof = profiler.analyze()
        print("Tables detected:", list(prof["tables"].keys()))
        for tname, stats in prof["tables"].items():
            if stats.get("is_timeseries"):
                print(f"📈 {tname} is a Time-Series (Col: {stats['time_col']}, Freq: {stats['frequency']})")
