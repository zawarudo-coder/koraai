import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def create_timeseries_data():
    os.makedirs("samples/timeseries", exist_ok=True)
    
    # Generate 100 rows of sensor data (hourly)
    start_date = datetime(2023, 1, 1, 0, 0, 0)
    data = []
    
    temp = 20.0
    for i in range(100):
        current_time = start_date + timedelta(hours=i)
        # Random walk for temperature
        temp += np.random.normal(0, 0.5)
        data.append({
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "sensor_id": "SN-001",
            "temperature": round(temp, 2),
            "humidity": round(50 + np.random.normal(0, 2), 2)
        })
    
    df = pd.DataFrame(data)
    df.to_csv("samples/timeseries/sensor_data.csv", index=False)
    print("✅ Created time-series test data in samples/timeseries/sensor_data.csv")

if __name__ == "__main__":
    create_timeseries_data()
