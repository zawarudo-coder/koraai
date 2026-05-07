import time
import os
import json
# Imports deferred for faster initialization

def run_benchmark(records=20):
    print(f"--- 🚀 KoraAI Performance Benchmark ({records} records) ---")
    
    # Ensure profile exists
    if not os.path.exists("data_profile.json"):
        print("❌ Error: data_profile.json not found. Run profiler first.")
        return

    import torch
    from foundry import GoldenFoundry

    start_time = time.time()
    
    # Load foundry
    foundry = GoldenFoundry(profile_path="data_profile.json", turbo=True)
    load_time = time.time() - start_time
    print(f"✅ Model Load Time: {load_time:.2f}s")

    gen_start = time.time()
    # Use simple forge for benchmark consistency
    data = foundry.forge(num_records=records)
    gen_time = time.time() - gen_start
    
    # Correctly count records if relational
    total_records = 0
    if isinstance(data, dict):
        total_records = sum(len(v) for v in data.values())
    else:
        total_records = len(data)

    rps = total_records / gen_time
    print(f"\n--- Results ---")
    print(f"Total Time: {gen_time:.2f}s")
    print(f"Speed: {rps:.2f} records/sec")
    print(f"Records Forged: {total_records}")
    
    return rps

if __name__ == "__main__":
    run_benchmark(20)
