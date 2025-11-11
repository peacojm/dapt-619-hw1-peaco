#!/usr/bin/env python
import argparse
import sys
import joblib
import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def find_model(models_dir: Path) -> Path:
    candidates = list(models_dir.glob("*.joblib")) + list(models_dir.glob("*.pkl"))
    if not candidates:
        raise FileNotFoundError(f"No model artifact found in {models_dir} (expected .joblib or .pkl)")
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description="Score Geyser dataset using pre-trained linear model.")
    parser.add_argument("--data", type=str, default="data/geyser.csv",
                        help="Path to input geyser CSV (must contain 'eruptions' and ideally 'waiting').")
    parser.add_argument("--models_dir", type=str, default="models",
                        help="Directory containing the saved model artifact.")
    parser.add_argument("--out_csv", type=str, default="data/scored/geyser_scored.csv",
                        help="Output CSV with actual and predicted waiting.")
    parser.add_argument("--plot", type=str, default="plots/geyser_predictions.png",
                        help="Path to save Actual vs Predicted plot.")
    args = parser.parse_args()

    data_path = Path(args.data)
    models_dir = Path(args.models_dir)
    out_csv = Path(args.out_csv)
    plot_path = Path(args.plot)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        alt = list(Path("data").glob("*geyser*.csv")) + list(Path("data").glob("*Geyser*.csv"))
        if alt:
            data_path = alt[0]
        else:
            raise FileNotFoundError(f"Input data not found at {args.data} and no *geyser*.csv in ./data")

    df = pd.read_csv(data_path)

    if "eruptions" not in df.columns:
        raise ValueError("Input data must have an 'eruptions' column.")
    if "waiting" not in df.columns:
        print("Warning: 'waiting' column not found; plot of actual vs predicted will be skipped.", file=sys.stderr)

    model_path = find_model(models_dir)
    pipeline = joblib.load(model_path)

    preds = pipeline.predict(df[["eruptions"]])

    keep_cols = []
    if "eruptions" in df.columns: keep_cols.append("eruptions")
    if "waiting" in df.columns: keep_cols.append("waiting")
    scored = df[keep_cols].copy()
    scored["predicted_waiting"] = preds

    scored.to_csv(out_csv, index=False)

    if "waiting" in df.columns:
        plt.figure()
        plt.scatter(scored["waiting"], scored["predicted_waiting"])
        plt.xlabel("Actual waiting")
        plt.ylabel("Predicted waiting")
        plt.title("Geyser: Actual vs Predicted Waiting")
        lo = np.nanmin([scored["waiting"].min(), scored["predicted_waiting"].min()])
        hi = np.nanmax([scored["waiting"].max(), scored["predicted_waiting"].max()])
        plt.plot([lo, hi], [lo, hi])
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()

    print(f"Scored CSV written to: {out_csv}")
    if plot_path.exists():
        print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
