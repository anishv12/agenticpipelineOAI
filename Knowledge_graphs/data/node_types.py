import pandas as pd

def load_node_types(parquet_path):
    df = pd.read_parquet(parquet_path)
    return dict(zip(df["node_id"], df["node_type"]))
