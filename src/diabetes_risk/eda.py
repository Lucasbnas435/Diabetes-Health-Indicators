"""Statistical analysis: effect sizes, adjusted odds ratios and prevalence tables.

Relations with the target are computed on the training set only.

Usage: python -m diabetes_risk.eda
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .config import BINARY, FEATURES, NUMERIC, ORDINAL, TARGET
from .data import load_raw, load_split, save_json

BMI_BINS = [0, 18.5, 25, 30, 35, 40, 100]
BMI_LABELS = ["<18.5", "18.5-24", "25-29", "30-34", "35-39", "40+"]
AGE_LABELS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64",
              "65-69", "70-74", "75-79", "80+"]  # fmt: skip


def bmi_class(bmi: pd.Series) -> pd.Series:
    return pd.cut(bmi, BMI_BINS, labels=BMI_LABELS, right=False)


def quality(df: pd.DataFrame) -> dict:
    dup = df.duplicated()
    labels = df.groupby(FEATURES)[TARGET].agg(["nunique", "size"])
    return {
        "rows": len(df),
        "missing": int(df.isna().sum().sum()),
        "prevalence": float(df[TARGET].mean()),
        "duplicate_rows": int(dup.sum()),
        "prevalence_in_duplicates": float(df.loc[dup, TARGET].mean()),
        "prevalence_after_dropping": float(df.loc[~dup, TARGET].mean()),
        "rows_with_conflicting_labels": int(labels.loc[labels["nunique"] > 1, "size"].sum()),
        "bmi_over_60": int((df["BMI"] > 60).sum()),
    }


def association(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Chi-squared test with Holm correction, plus effect sizes.

    ``auc`` is the probability that a random diabetic outranks a random non-diabetic on that
    feature (the Mann-Whitney effect size); 0.5 means no separation.
    """
    rows = []
    for col in FEATURES:
        values = bmi_class(X[col]) if col == "BMI" else X[col]
        table = pd.crosstab(values, y)
        chi2, p, _, _ = chi2_contingency(table, correction=False)
        rows.append({"feature": col, "cramers_v": float(np.sqrt(chi2 / len(y))), "p": float(p),
                     "auc": float(roc_auc_score(y, X[col]))})  # fmt: skip
    adjusted = multipletests([r["p"] for r in rows], method="holm")[1]
    for row, p in zip(rows, adjusted, strict=True):
        row["p_holm"] = float(p)
    return sorted(rows, key=lambda r: -r["cramers_v"])


def odds_ratios(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Mutually adjusted odds ratios, per level (ordinals), 5 BMI points or 10 days."""
    Z = X.astype(float)
    units = {"BMI": 5, "MentHlth": 10, "PhysHlth": 10}
    for col, unit in units.items():
        Z[col] /= unit
    Z = sm.add_constant(Z)
    fit = sm.Logit(y, Z).fit(disp=0)
    ci = np.exp(fit.conf_int())
    suffix = {c: f" (+{u})" for c, u in units.items()} | {c: " (+1 level)" for c in ORDINAL}
    rows = [
        {"feature": c + suffix.get(c, ""), "odds_ratio": float(np.exp(fit.params[c])),
         "low": float(ci.loc[c, 0]), "high": float(ci.loc[c, 1]),
         "vif": float(variance_inflation_factor(Z.values, Z.columns.get_loc(c)))}
        for c in FEATURES
    ]  # fmt: skip
    return sorted(rows, key=lambda r: -r["odds_ratio"])


def prevalence(X: pd.DataFrame, y: pd.Series) -> dict:
    keys = {
        "Age": X["Age"].map(dict(enumerate(AGE_LABELS, 1))),
        "BMI": bmi_class(X["BMI"]).astype(str),
        "GenHlth": X["GenHlth"].map({1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair",
                                     5: "Poor"}),
        "Income": X["Income"].map({1: "<10k", 2: "10-15k", 3: "15-20k", 4: "20-25k", 5: "25-35k",
                                   6: "35-50k", 7: "50-75k", 8: "75k+"}),
    }  # fmt: skip
    out = {}
    for name, key in keys.items():
        t = y.groupby(key).agg(["mean", "size"])
        t = t.loc[key.iloc[np.argsort(X[name].to_numpy(), kind="stable")].unique()]
        out[name] = [
            {"level": k, "rate": float(r["mean"]), "n": int(r["size"])} for k, r in t.iterrows()
        ]
    cells = y.groupby([bmi_class(X["BMI"]), X["Age"]], observed=False).agg(["mean", "size"])
    rate = cells["mean"].where(cells["size"] >= 30).unstack()  # hide unstable small cells
    out["bmi_by_age"] = [[None if pd.isna(v) else float(v) for v in row] for row in rate.values]
    return out


def main() -> None:
    X, _, y, _ = load_split()
    save_json(
        "eda",
        {
            "quality": quality(load_raw()),
            "association": association(X, y),
            "odds_ratios": odds_ratios(X, y),
            "prevalence": prevalence(X, y),
            "max_abs_correlation": {
                c: float(X.corr()[c].drop(c).abs().max()) for c in [*NUMERIC, *ORDINAL, *BINARY]
            },
        },
    )


if __name__ == "__main__":
    main()
