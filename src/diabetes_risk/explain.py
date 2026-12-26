"""SHAP values of the selected model on a sample of the test set.

Usage: python -m diabetes_risk.explain
"""

import json

import joblib
import numpy as np
import shap

from .config import ARTIFACTS, MODELS, SEED
from .data import load_split, save_json


def main() -> None:
    _, X, _, _ = load_split()
    champion = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))["champion"]
    pipeline = joblib.load(MODELS / f"{champion}.joblib")
    X = pipeline[:-1].transform(X.sample(4000, random_state=SEED))
    model = pipeline[-1]
    values = np.asarray(shap.TreeExplainer(model).shap_values(X))
    importance = dict(zip(X.columns, np.abs(values).mean(axis=0).tolist(), strict=True))
    save_json("shap", dict(sorted(importance.items(), key=lambda kv: -kv[1])))
    np.savez(ARTIFACTS / "shap.npz", values=values, X=X.to_numpy(), columns=X.columns.to_numpy(str))


if __name__ == "__main__":
    main()
