import argparse
import os
import json
import time
import logging

# Imports deferred inside main() for faster CLI boot

logger = logging.getLogger("KoraAI.CLI")

def main():
    parser = argparse.ArgumentParser(description="KoraAI: Golden Data Foundry (CLI Edition)")
    parser.add_argument("--sample", type=str, required=True, help="Path to input sample (CSV/JSONL or Folder)")
    parser.add_argument("--count", type=int, default=100, help="Number of records to generate per table")
    parser.add_argument("--model", type=str, default="", help="Path to LoRA adapter or model name (default: auto-detect)")
    parser.add_argument("--output", type=str, default="kora_output", help="Output directory for generated data")
    parser.add_argument("--turbo", action="store_true", help="Enable Kora-Turbo (NVIDIA torch.compile optimization)")
    parser.add_argument("--profile-only", action="store_true", help="Only profile the data, don't generate")
    parser.add_argument("--skip-verify", action="store_true", help="Skip quality verification step")
    
    args = parser.parse_args()

    from profiler import SmartProfiler

    # Step 1: Profiling (Multi-Table Support)
    print(f"[1/3] Profiling source: {args.sample}")
    profiler = SmartProfiler(args.sample)
    profile_path = "data_profile.json"
    profiler.save_profile(profile_path)

    if args.profile_only:
        print(f"[OK] Profile saved to {profile_path}")
        return

    # Defer heavy GPU imports until we know we need to generate
    from foundry import GoldenFoundry
    from quality_council import QualityCouncil
    from kora_reporter import KoraReporter

    is_relational = os.path.isdir(args.sample)
    
    # Resolve model
    model_path = args.model if args.model else "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
    
    # Step 2: Generation
    print(f"\n[2/3] 🏭 Heating up the Foundry...")
    foundry = GoldenFoundry(
        model_path=model_path,
        profile_path=profile_path,
        sample_path=args.sample if not is_relational else None,
        turbo=args.turbo
    )
    
    if is_relational:
        # Multi-table mode
        gen_output = foundry.forge_relational(num_records=args.count, output_dir=args.output)
        first_table = list(gen_output.keys())[0] if gen_output else None
        generated_data = gen_output.get(first_table, [])
        print(f"      -> Forged {len(gen_output)} tables in {args.output}/")
    else:
        # Single table mode
        first_table = None
        generated_data = foundry.forge(num_records=args.count)
        output_file = os.path.join(args.output, "kora_synthetic_data.jsonl")
        os.makedirs(args.output, exist_ok=True)
        with open(output_file, "w") as f:
            for rec in generated_data:
                f.write(json.dumps(rec) + "\n")
        print(f"      -> Forged {len(generated_data)} records. Saved to {output_file}")
        gen_output = generated_data

    if args.skip_verify:
        print(f"\n✅ Generation Complete! (verification skipped)")
        return

    # Step 3: Audit & Report
    print(f"\n[3/3] ⚖️ Summoning the Quality Council...")
    council = QualityCouncil(profile_path=profile_path, sample_path=args.sample)
    report = council.verify(generated_data, table_name=first_table)
    
    print(f"      -> Quality Score: {report['score']}%")
    
    reporter = KoraReporter()
    report_file = reporter.generate_report(report, generated_data, sample_path=args.sample if not is_relational else None)
    print(f"\n✅ Production Complete!")
    print(f"📜 Certification Report: {report_file}")

if __name__ == "__main__":
    main()
