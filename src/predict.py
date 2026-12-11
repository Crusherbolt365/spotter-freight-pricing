"""Batch inference with a saved, locally trained model."""

import argparse

import joblib
import numpy as np
import pandas as pd

from src.train import ROOT, validate_input


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default=str(ROOT / "artifacts/model.joblib"))
    args = p.parse_args()
    frame = pd.read_csv(args.input)
    validate_input(frame, False)
    saved = joblib.load(args.model)  # Load only locally trained/trusted artifacts.
    values = np.exp(
        np.mean([np.log(m.predict(frame)) for m in saved["models"]], axis=0)
    )
    pd.DataFrame({"load_id": frame.load_id, "predicted_rate": values}).to_csv(
        args.output, index=False, float_format="%.2f"
    )


if __name__ == "__main__":
    main()
