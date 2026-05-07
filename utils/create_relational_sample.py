import pandas as pd
import os

def create_test_relational_data():
    # 1. Customers (Parent Table)
    customers = pd.DataFrame({
        "customer_id": [1001, 1002, 1003, 1004, 1005],
        "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
        "email": ["alice@example.com", "bob@example.com", "charlie@example.com", "david@example.com", "eve@example.com"],
        "signup_date": ["2023-01-01", "2023-02-15", "2023-03-20", "2023-04-10", "2023-05-05"]
    })
    
    # 2. Orders (Child Table)
    orders = pd.DataFrame({
        "order_id": [5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008],
        "customer_id": [1001, 1001, 1002, 1003, 1003, 1003, 1004, 1005],
        "amount": [120.50, 45.00, 300.00, 15.00, 250.75, 10.00, 99.99, 150.00],
        "order_date": ["2023-06-01", "2023-06-05", "2023-06-10", "2023-06-15", "2023-06-20", "2023-06-25", "2023-07-01", "2023-07-05"]
    })
    
    os.makedirs("samples/relational", exist_ok=True)
    customers.to_csv("samples/relational/customers.csv", index=False)
    orders.to_csv("samples/relational/orders.csv", index=False)
    print("✅ Created relational test data in samples/relational/")

if __name__ == "__main__":
    create_test_relational_data()
