import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.sql import quoted_name
import logging

class KoraConnector:
    """
    Enterprise Database Bridge for KoraAI.
    Enables direct connection to SQL warehouses (PostgreSQL, MySQL, SQLite).
    """
    def __init__(self, connection_uri: str):
        self.uri = connection_uri
        self.engine = create_engine(connection_uri)
        self.inspector = inspect(self.engine)
        # Sanitized URI for logging (hides passwords)
        safe_uri = connection_uri.split("@")[-1] if "@" in connection_uri else connection_uri
        logging.info(f"KoraConnector: Initialized for {safe_uri}")

    def get_table_names(self):
        return self.inspector.get_table_names()

    def get_schema(self, table_name: str):
        """Extracts column types and metadata for the SmartProfiler."""
        columns = self.inspector.get_columns(table_name)
        # Convert to Kora-compatible schema
        schema = {}
        for col in columns:
            schema[col['name']] = {
                'type': str(col['type']),
                'nullable': col['nullable'],
                'default': col['default']
            }
        return schema

    def pull_sample(self, table_name: str, n_rows: int = 100) -> pd.DataFrame:
        """Fetches a statistically significant sample for profiling."""
        # 🛡️ Safe query: validate table name against inspector to prevent SQL injection
        valid_tables = self.inspector.get_table_names()
        if table_name not in valid_tables:
            raise ValueError(f"Table '{table_name}' not found. Available: {valid_tables}")
        n_rows = max(1, min(int(n_rows), 100000))  # Sanitize limit
        query = text(f'SELECT * FROM "{table_name}" LIMIT :limit')
        with self.engine.connect() as conn:
            return pd.read_sql_query(query, conn, params={"limit": n_rows})

    def push_synthetic(self, df: pd.DataFrame, target_table: str):
        """Writes forged data to a synthetic twin table."""
        # Append 'kora_' prefix to avoid overwriting real data
        synthetic_table_name = f"kora_{target_table}"
        df.to_sql(synthetic_table_name, self.engine, if_exists='append', index=False)
        logging.info(f"KoraConnector: Pushed {len(df)} records to {synthetic_table_name}")

if __name__ == "__main__":
    # Smoke test with SQLite
    connector = KoraConnector("sqlite:///kora_test.db")
    print(f"Detected Tables: {connector.get_table_names()}")
