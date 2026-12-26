"""Reproduce the original notebook's pipeline and measure how much leakage inflated it.

leaky   duplicates dropped -> oversample -> split   (the original order)
honest  duplicates dropped -> split -> oversample the training part only

``official`` applies the honest version of the original recipe to the project's current
train/test split, so the original and the new models can be compared on the same people.

Usage: python -m diabetes_risk.audit --model lightgbm
"""

import argparse

import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .config import LEGACY_DROPPED, NUMERIC, SEED, TARGET
from .data import load_raw, load_split, save_json
from .evaluate import ranking_metrics, threshold_metrics
from .models import TUNED, make_model

ORIGINAL_PARAMS = {"xgboost": {"n_estimators": 500}}


def original_frame() -> tuple[pd.DataFrame, pd.Series]:
    df = load_raw().drop_duplicates().drop(columns=LEGACY_DROPPED)
    return df.drop(columns=TARGET), df[TARGET]


def splits() -> dict:
    X, y = original_frame()
    Xb, yb = RandomOverSampler(random_state=SEED).fit_resample(X, y)
    leaky = train_test_split(Xb, yb, test_size=0.2, random_state=SEED)
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    Xo, yo = RandomOverSampler(random_state=SEED).fit_resample(Xt, yt)
    return {"leaky": leaky, "honest": (Xo, Xe, yo, ye)}


def official_split() -> tuple:
    X, X_test, y, y_test = load_split()
    train = X.assign(**{TARGET: y}).drop_duplicates().drop(columns=LEGACY_DROPPED)
    Xo, yo = RandomOverSampler(random_state=SEED).fit_resample(
        train.drop(columns=TARGET), train[TARGET]
    )
    return Xo, X_test.drop(columns=LEGACY_DROPPED), yo, y_test


def contamination() -> dict:
    """Share of test rows whose exact copy (answers and label) is in the training set."""
    out = {}
    for name, (Xt, Xe, yt, ye) in splits().items():
        seen = pd.MultiIndex.from_frame(Xt.assign(y=yt).drop_duplicates())
        hit = pd.MultiIndex.from_frame(Xe.assign(y=ye)).isin(seen)
        mask = (ye == 1).to_numpy()
        out[name] = {
            "all": float(hit.mean()),
            "diabetic": float(hit[mask].mean()),
            "non_diabetic": float(hit[~mask].mean()),
        }
    return out


def scaler_effect() -> dict:
    """Isolate the effect of fitting the scaler before the split."""
    X, y = original_frame()
    X = X.astype(float)
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    out = {}
    for name, reference in {"fitted_on_all": X, "fitted_on_train": Xt}.items():
        s = MinMaxScaler().fit(reference[NUMERIC])
        a, b = Xt.copy(), Xe.copy()
        a[NUMERIC], b[NUMERIC] = s.transform(a[NUMERIC]), s.transform(b[NUMERIC])
        model = LogisticRegression(max_iter=2000).fit(a, yt)
        out[name] = ranking_metrics(ye, model.predict_proba(b)[:, 1])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*TUNED, "contamination"], required=True)
    name = parser.parse_args().model
    if name == "contamination":
        save_json("audit_contamination", {"copies": contamination(), "scaler": scaler_effect()})
        return
    out = {}
    for variant, (Xt, Xe, yt, ye) in (splits() | {"official": official_split()}).items():
        model = make_model(name, ORIGINAL_PARAMS.get(name)).fit(Xt, yt)
        p = model.predict_proba(Xe)[:, 1]
        out[variant] = ranking_metrics(ye, p) | threshold_metrics(ye, p, 0.5)
    save_json(f"audit_{name}", out)


if __name__ == "__main__":
    main()
