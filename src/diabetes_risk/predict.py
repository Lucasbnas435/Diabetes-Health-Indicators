"""Score new respondents with the selected model.

Usage: python -m diabetes_risk.predict people.csv --output scored.csv
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from .config import MODELS
from .data import validate


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Return the diabetes probability and one flag per operating point."""
    validate(df, require_target=False)
    metadata = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    X = df[metadata["features"]].astype("int16")
    models = [joblib.load(MODELS / f"{m}.joblib") for m in metadata["members"]]
    p = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    flags = {f"flag_{k}": (p >= t).astype(int) for k, t in metadata["thresholds"].items()}
    return pd.DataFrame({"probability": p, **flags}, index=df.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    df.join(predict(df)).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
