import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
import requests
from prometheus_client import Counter, Gauge, Histogram, start_http_server


MODEL_SERVER_URL = os.getenv("MODEL_SERVER_URL", "http://localhost:5001/invocations")
HEADERS = {"Content-Type": "application/json"}
DATA_PATH = os.getenv(
    "DATA_PATH",
    str(Path(__file__).resolve().parents[1] / "Membangun_model" / "bank_transactions_data_preprocessing.csv"),
)
POLL_INTERVAL_SECONDS = float(os.getenv("POLL_INTERVAL_SECONDS", "5"))

REQUEST_TOTAL = Counter("model_request_total", "Total number of requests sent")
REQUEST_SUCCESS_TOTAL = Counter(
    "model_request_success_total", "Total number of successful requests"
)
REQUEST_ERROR_TOTAL = Counter(
    "model_request_error_total", "Total number of failed requests"
)
REQUEST_LATENCY_SECONDS = Histogram(
    "model_request_latency_seconds", "Model request latency in seconds"
)
RESPONSE_SIZE_BYTES = Histogram(
    "model_response_size_bytes", "Model response size in bytes"
)
PRED_TRUE_TOTAL = Counter(
    "model_prediction_true_total", "Total count of True predictions"
)
PRED_FALSE_TOTAL = Counter(
    "model_prediction_false_total", "Total count of False predictions"
)
PRED_TRUE_RATE = Gauge(
    "model_prediction_true_rate", "Share of True predictions (0-1)"
)
MODEL_SERVER_UP = Gauge("model_server_up", "Model server reachable (1/0)")
LAST_REQUEST_TIMESTAMP = Gauge(
    "model_last_request_timestamp", "Unix timestamp of last request"
)
DATASET_ROWS = Gauge("model_dataset_rows", "Number of rows in dataset file")


def load_payload() -> dict:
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

    DATASET_ROWS.set(float(len(features)))

    sample = features.iloc[[0]]
    payload = {
        "dataframe_split": {
            "columns": list(sample.columns),
            "data": sample.values.tolist(),
        }
    }
    return payload


def parse_predictions(payload: str) -> list[int]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return []

    if isinstance(data, dict) and "predictions" in data:
        values = data["predictions"]
    else:
        values = data

    if not isinstance(values, list):
        return []

    results = []
    for value in values:
        try:
            results.append(int(round(float(value))))
        except (TypeError, ValueError):
            continue
    return results


def send_request(session: requests.Session, payload: dict) -> None:
    REQUEST_TOTAL.inc()
    start_time = time.perf_counter()

    try:
        response = session.post(MODEL_SERVER_URL, json=payload, headers=HEADERS, timeout=10)
        latency = time.perf_counter() - start_time
        REQUEST_LATENCY_SECONDS.observe(latency)
        RESPONSE_SIZE_BYTES.observe(float(len(response.content)))

        LAST_REQUEST_TIMESTAMP.set(time.time())

        if response.ok:
            REQUEST_SUCCESS_TOTAL.inc()
            MODEL_SERVER_UP.set(1)

            predictions = parse_predictions(response.text)
            true_count = sum(1 for p in predictions if p == 1)
            false_count = sum(1 for p in predictions if p == 0)

            if true_count:
                PRED_TRUE_TOTAL.inc(true_count)
            if false_count:
                PRED_FALSE_TOTAL.inc(false_count)

            total = true_count + false_count
            if total > 0:
                PRED_TRUE_RATE.set(true_count / total)
        else:
            REQUEST_ERROR_TOTAL.inc()
            MODEL_SERVER_UP.set(0)
    except requests.RequestException:
        REQUEST_ERROR_TOTAL.inc()
        MODEL_SERVER_UP.set(0)


def run_loop() -> None:
    session = requests.Session()
    payload = load_payload()

    while True:
        send_request(session, payload)
        time.sleep(POLL_INTERVAL_SECONDS)


def main() -> None:
    start_http_server(8000)
    thread = threading.Thread(target=run_loop, daemon=True)
    thread.start()

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
