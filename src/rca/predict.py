"""Rank services in an unlabeled RCAEval-format Parquet file."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from rca.data import prepare_metrics
from rca.demo import rank_incident
from rca.final import MODEL_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="Parquet with time and service_metric columns.")
    parser.add_argument("--start", type=int, required=True, help="Fault start time in Unix seconds.")
    args = parser.parse_args()
    if not args.metrics.is_file() or not MODEL_PATH.is_file():
        parser.error("Provide an existing metrics file and fit the local forest with python -m rca.final.")
    frame = prepare_metrics(pd.read_parquet(args.metrics))
    result = rank_incident(frame, args.start, joblib.load(MODEL_PATH))
    if result["status"] != "ok":
        parser.exit(2, f"Cannot score the first minute: {result['status']}.\n")
    print(f"{result['pre_rows']} pre-fault rows, {result['post_rows']} first-minute rows")
    print("Rank   Forest score   Service")
    for i, (service, score) in enumerate(result["ranking"], 1):
        print(f"{i:>4}   {score:>12.4f}   {service}")


if __name__ == "__main__":
    main()
