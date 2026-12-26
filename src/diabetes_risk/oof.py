"""Out-of-fold predictions and final fit of one model, on the full training set.

Both feature sets are evaluated; ``finalize.py`` picks one per model.

Usage: python -m diabetes_risk.oof --model lightgbm --features raw
"""

import argparse

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from .config import ARTIFACTS, CV_FOLDS, SEED
from .data import load_split, read_json
from .features import add_features
from .models import RF_FINAL_DEPTH, RF_FINAL_TREES, TUNED, make_model

FEATURE_SETS = ["raw", "engineered"]


def final_params(name: str) -> dict:
    if name == "logistic_regression":
        return {}
    params = read_json(f"tuning_{name}")["params"]
    if name == "random_forest":
        params |= {"n_estimators": RF_FINAL_TREES, "max_depth": RF_FINAL_DEPTH}
    return params


def build(name: str, feature_set: str):
    """Pipeline that always takes the 21 raw columns, whichever feature set it uses."""
    step = FunctionTransformer(add_features if feature_set == "engineered" else None)
    return make_pipeline(step, make_model(name, final_params(name)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logistic_regression", *TUNED], required=True)
    parser.add_argument("--features", choices=FEATURE_SETS, required=True)
    args = parser.parse_args()
    X, _, y, _ = load_split()
    model = build(args.model, args.features)

    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(X, y):
        fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = fitted.predict_proba(X.iloc[va])[:, 1]
    ARTIFACTS.mkdir(exist_ok=True)
    np.save(ARTIFACTS / f"oof_{args.model}_{args.features}.npy", oof)
    path = ARTIFACTS / f"{args.model}_{args.features}.joblib"
    joblib.dump(model.fit(X, y), path, compress=("xz", 6))


if __name__ == "__main__":
    main()
