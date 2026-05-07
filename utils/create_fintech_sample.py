import pandas as pd
import numpy as np
import os

def create_fintech_sample():
    data = {
        "transaction_id": [f"TXN_{i:04d}" for i in range(1, 101)],
        "account_id": [f"ACC_{np.random.randint(1000, 1010)}" for _ in range(100)],
        "amount": np.random.uniform(10, 5000, size=100).round(2),
        "currency": np.random.choice(["USD", "EUR", "GBP"], size=100),
        "merchant": np.random.choice(["Amazon", "Apple", "Netflix", "Starbucks", "Uber"], size=100),
        "category": np.random.choice(["Shopping", "Tech", "Entertainment", "Food", "Transport"], size=100),
        "timestamp": pd.date_range(start="2023-01-01", periods=100, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    }
    
    df = pd.DataFrame(data)
    target_dir = "/mnt/d/KoraAI/samples/fintech"
    os.makedirs(target_dir, exist_ok=True)
    df.to_csv(os.path.join(target_dir, "transactions.csv"), index=False)
    print(f"✅ Created {target_dir}/transactions.csv")

if __name__ == "__main__":
    create_fintech_sample()
