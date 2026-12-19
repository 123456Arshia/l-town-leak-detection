"""Generate one day of artificial, five-minute inputs for the published predictor."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from leakml.data import SIGNAL_FILES
from leakml.paths import MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="destination for four sensor CSV files")
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in SIGNAL_FILES.values()):
        parser.error("choose a directory without existing sensor CSVs")

    builder = joblib.load(MODEL)["detector"]["builder"]
    index = pd.date_range("2020-01-06", periods=288, freq="5min", name="Timestamp")
    angle = 2 * np.pi * np.arange(len(index))[:, None] / len(index)
    for group, filename in SIGNAL_FILES.items():
        columns = builder.input_columns_[group]
        centers = np.array([builder.imputation_values_[group][name] for name in columns])
        phase = np.arange(len(columns)) / 5
        amplitude = 0.03 * np.maximum(np.abs(centers), 1.0)
        values = centers + amplitude * np.sin(angle + phase)
        if group == "demands":
            values = np.maximum(values, 0.0)
        pd.DataFrame(values, index=index, columns=columns).to_csv(
            directory / filename, float_format="%.8g"
        )
    print(f"Wrote {len(index)} artificial timestamps to {directory}")


if __name__ == "__main__":
    main()
