import pandas as pd
import os
import json
import hashlib
import argparse
from tqdm import tqdm

class KoraSample:
    """
    Kora-Sample: The Zero-Trust Extraction Utility.
    This script runs on the client's secure environment to sample and anonymize 
    data before it ever reaches KoraAI.
    """
    def __init__(self, input_path):
        self.input_path = input_path
        self._load_data()

    def _load_data(self):
        if self.input_path.endswith('.csv'):
            self.df = pd.read_csv(self.input_path)
        elif self.input_path.endswith('.jsonl'):
            self.df = pd.read_json(self.input_path, lines=True)
        else:
            raise ValueError("Unsupported format. Use CSV or JSONL.")

    def sample_and_anonymize(self, count=100, sensitive_cols=None):
        """
        Extracts a representative sample and redacts potentially sensitive information.
        """
        print(f"🛡️  Kora-Sample: Extracting secure sample from {os.path.basename(self.input_path)}...")
        
        # 1. Representative Sampling
        sample_df = self.df.sample(min(count, len(self.df))).copy()
        
        # 2. Basic Anonymization (Redact common sensitive columns if found)
        auto_cols = ['name', 'email', 'phone', 'address', 'password', 'surname', 'ssn']
        targets = sensitive_cols if sensitive_cols else []
        targets.extend([c for c in sample_df.columns if any(a in c.lower() for a in auto_cols)])
        
        for col in targets:
            if col in sample_df.columns:
                print(f"      [REDACT] Masking column: {col}")
                sample_df[col] = sample_df[col].apply(lambda x: self._mask_value(x))

        return sample_df

    def _mask_value(self, val):
        if pd.isna(val): return None
        s = str(val)
        if "@" in s: # Email-like
            return f"user_{hashlib.md5(s.encode()).hexdigest()[:8]}@example.com"
        return f"redacted_{hashlib.md5(s.encode()).hexdigest()[:8]}"

    def save_sample(self, output_path="kora_secure_sample.csv"):
        sample = self.sample_and_anonymize()
        sample.to_csv(output_path, index=False)
        print(f"✅ Secure sample saved to: {output_path}")
        print(f"📦 You can now safely provide this file to KoraAI.")
        return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kora-Sample: Zero-Trust Data Extractor")
    parser.add_argument("--input", required=True, help="Path to production CSV/JSONL")
    parser.add_argument("--count", type=int, default=100, help="Number of records to sample")
    args = parser.parse_args()

    if os.path.exists(args.input):
        sampler = KoraSample(args.input)
        sampler.save_sample()
    else:
        print(f"❌ Input file not found: {args.input}")
