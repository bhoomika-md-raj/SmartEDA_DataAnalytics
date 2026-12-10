import pandas as pd
import os
import json

def load_dataset(path):

    ext = os.path.splitext(path)[1].lower()

    # ---------------- CSV ----------------
    if ext == ".csv":
        return pd.read_csv(path)

    # ---------------- EXCEL ----------------
    elif ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    # ---------------- JSON ----------------
    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # handle list of records OR dict format
        return pd.DataFrame(data)

    # ---------------- PARQUET ----------------
    elif ext == ".parquet":
        return pd.read_parquet(path)

    else:
        raise ValueError("Unsupported file format")