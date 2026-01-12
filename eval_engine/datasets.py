import pandas as pd
from pathlib import Path

def load_dataset(path: str):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    return {
        "data": df,
        "meta": {
            "path": str(path),
            "rows": len(df),
            "columns": list(df.columns)
        }
    }
