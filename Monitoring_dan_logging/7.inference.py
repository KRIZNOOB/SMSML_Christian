import json
import os
from pathlib import Path

import pandas as pd
import requests


MODEL_SERVER_URL = os.getenv("MODEL_SERVER_URL", "http://localhost:5001/invocations")
HEADERS = {"Content-Type": "application/json"}
DATA_PATH = os.getenv(
    "DATA_PATH",
    str(Path(__file__).resolve().parents[1] / "Membangun_model" / "bank_transactions_data_preprocessing.csv"),
)


def build_payload() -> dict:
    df = pd.read_csv(DATA_PATH)
    drop_cols = [
        "TransactionID",
        "AccountID",
        "TransactionDate",
        "PreviousTransactionDate",
        "TransactionType_Debit",
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    features = df.drop(columns=drop_cols)

    sample = features.iloc[[0]]
    return {
        "dataframe_split": {
            "columns": list(sample.columns),
            "data": sample.values.tolist(),
        }
    }


def main() -> None:
    payload = build_payload()
    response = requests.post(MODEL_SERVER_URL, json=payload, headers=HEADERS, timeout=10)
    response.raise_for_status()

    print("Status:", response.status_code)
    print("Response:", json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
