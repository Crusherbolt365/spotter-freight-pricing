"""Batch inference using the equipment-specific follow-up model."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from experiment import predict
from src.train import validate_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--model", default=str(Path(__file__).parent / "candidate_model.joblib")
    )
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    validate_input(frame, False)
    bundle = joblib.load(args.model)  # Only load trusted, locally trained artifacts.
    values = predict(bundle["name"], bundle["models"], frame)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Predicted rates must be finite and positive")
    pd.DataFrame({"load_id": frame.load_id, "predicted_rate": values}).to_csv(
        args.output, index=False, float_format="%.2f"
    )


if __name__ == "__main__":
    main()
