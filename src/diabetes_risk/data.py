"""Loading, validation and the single train/test split used everywhere."""

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    BINARY,
    DATASET,
    FEATURES,
    RESULTS,
    SEED,
    TARGET,
    TEST_SIZE,
)  # fmt: skip

VALID_RANGES = {
    **{c: (0, 1) for c in [*BINARY, TARGET]},
    "BMI": (10, 100),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}


def validate(df: pd.DataFrame, require_target: bool = True) -> None:
    """Raise ``ValueError`` when columns, missing values or ranges are not as documented."""
    expected = [*FEATURES, TARGET] if require_target else FEATURES
    if missing := sorted(set(expected) - set(df.columns)):
        raise ValueError(f"Missing columns: {missing}")
    if df[expected].isna().any().any():
        raise ValueError("Dataset contains missing values")
    for col in expected:
        low, high = VALID_RANGES[col]
        if not df[col].between(low, high).all():
            raise ValueError(f"{col} has values outside [{low}, {high}]")


def load_raw() -> pd.DataFrame:
    """Return the validated dataset, one row per respondent (duplicates kept)."""
    df = pd.read_csv(DATASET)
    validate(df)
    return df.astype("int16")


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return ``X_train, X_test, y_train, y_test`` (stratified, natural prevalence)."""
    df = load_raw()
    return tuple(
        train_test_split(
            df[FEATURES], df[TARGET], test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
        )
    )


def profile_ids(X: pd.DataFrame) -> pd.Series:
    """Identify rows sharing exactly the same answers to all questions."""
    return X.groupby(list(X.columns), sort=False).ngroup()


def save_json(name: str, payload) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
