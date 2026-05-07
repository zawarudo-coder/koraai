import os
import json
import pandas as pd
import numpy as np
from profiler import SmartProfiler
from foundry import GoldenFoundry
from quality_council import QualityCouncil
from privacy_guardian import PrivacyGuardian
from kora_reporter import KoraReporter
from kora_exporter import KoraExporter

def stress_test():
    print("🚀 Starting KoraAI Enterprise Stress Test (Wide + Relational)")

    # 1. Create a massive synthetic profile
    wide_cols = {}
    for i in range(300):
        wide_cols[f"num_{i}"] = {"dtype": "float64", "mean": float(i), "min": 0.0, "max": float(i*2), "std": 1.0}
    for i in range(100):
        wide_cols[f"cat_{i}"] = {"dtype": "object", "is_categorical": True, "top_values": {"A": 0.5, "B": 0.5}}

    profile = {
        "tables": {
            "wide_table": {
                "columns": wide_cols,
                "row_count": 100,
                "is_timeseries": False,
                "correlation_matrix": {}
            },
            "child_table": {
                "columns": {
                    "id": {"dtype": "int64", "is_pk": True},
                    "wide_id": {"dtype": "int64"},
                    "val": {"dtype": "float64", "mean": 10.0, "min": 0.0, "max": 20.0}
                },
                "row_count": 100,
                "is_timeseries": False,
                "correlation_matrix": {}
            }
        },
        "relationships": [
            {"parent_table": "wide_table", "parent_col": "num_0", "child_table": "child_table", "child_col": "wide_id"}
        ],
        "generation_order": ["wide_table", "child_table"]
    }

    with open("stress_profile.json", "w") as f:
        json.dump(profile, f)

    try:
        foundry = GoldenFoundry(profile_path="stress_profile.json")
        results = foundry.forge_relational(num_records=20)

        print(f"✅ Generated {len(results['wide_table'])} records for wide_table")
        print(f"✅ Generated {len(results['child_table'])} records for child_table")

        # Verify wide table integrity
        first_rec = results['wide_table'][0]
        if len(first_rec) >= 400:
            print(f"✅ Wide table integrity check passed: {len(first_rec)} columns present")
        else:
            print(f"❌ Wide table failure: Only {len(first_rec)} columns generated")

    except Exception as e:
        print(f"❌ Stress test crashed: {e}")
    finally:
        if os.path.exists("stress_profile.json"):
            os.remove("stress_profile.json")

if __name__ == "__main__":
    stress_test()
