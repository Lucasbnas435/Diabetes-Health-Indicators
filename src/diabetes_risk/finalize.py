"""Choose model and thresholds on out-of-fold predictions, then score the test set once.

Usage: python -m diabetes_risk.finalize
"""

import json
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import ARTIFACTS, FEATURES, MODELS, SCREENING_RECALL
from .data import load_split, save_json
from .evaluate import (
    best_f1_threshold,
    bootstrap_ci,
    interval,
    ranking_metrics,
    recall_threshold,
    threshold_metrics,
)
from .models import ENSEMBLE, TUNED
from .oof import FEATURE_SETS

SINGLE = ["logistic_regression", *TUNED]
# Serving three models instead of one must buy at least this much out-of-fold PR-AUC.
ENSEMBLE_MIN_GAIN = 0.002
# Engineered features hide the original ones, so they are used only where they clearly help.
ENGINEERED_MIN_GAIN = 0.001


def with_ensemble(p: dict) -> dict:
    return p | {"ensemble": np.mean([p[m] for m in ENSEMBLE], axis=0)}


def choose(oof_pr_auc: dict) -> str:
    best = max(SINGLE, key=oof_pr_auc.get)
    gain = oof_pr_auc["ensemble"] - oof_pr_auc[best]
    return "ensemble" if gain >= ENSEMBLE_MIN_GAIN else best


def choose_features(raw: float, engineered: float) -> str:
    return "engineered" if engineered - raw >= ENGINEERED_MIN_GAIN else "raw"


def subgroups(X: pd.DataFrame, y, p, thresholds: dict) -> list[dict]:
    groups = {
        "Sex": pd.cut(X["Sex"], [-1, 0, 1], labels=["Female", "Male"]),
        "Age": pd.cut(X["Age"], [0, 5, 8, 10, 13], labels=["18-44", "45-59", "60-69", "70+"]),
        "Income": pd.cut(X["Income"], [0, 4, 6, 8], labels=["<$25k", "$25-50k", ">$50k"]),
    }
    rows = []
    for variable, values in groups.items():
        for value in values.cat.categories:
            m = (values == value).to_numpy()
            row = {"variable": variable, "group": str(value), "n": int(m.sum()),
                   "prevalence": float(y[m].mean()), "mean_predicted": float(p[m].mean()),
                   "roc_auc": float(roc_auc_score(y[m], p[m]))}  # fmt: skip
            for name, t in thresholds.items():
                s = threshold_metrics(y[m], p[m], t)
                row[name] = {k: s[k] for k in ("recall", "precision", "specificity")}
            rows.append(row)
    return rows


def main() -> None:
    X, X_test, y, y_test = load_split()
    y, y_test = y.to_numpy(), y_test.to_numpy()

    # 1. Every decision below uses out-of-fold predictions from the training set.
    candidates = {
        m: {f: np.load(ARTIFACTS / f"oof_{m}_{f}.npy") for f in FEATURE_SETS} for m in SINGLE
    }
    feature_scores = {
        m: {f: ranking_metrics(y, p)["pr_auc"] for f, p in c.items()} for m, c in candidates.items()
    }
    feature_set = {m: choose_features(**s) for m, s in feature_scores.items()}
    MODELS.mkdir(exist_ok=True)
    for m, f in feature_set.items():
        shutil.copyfile(ARTIFACTS / f"{m}_{f}.joblib", MODELS / f"{m}.joblib")

    oof = with_ensemble({m: candidates[m][feature_set[m]] for m in SINGLE})
    cv = {m: ranking_metrics(y, p) for m, p in oof.items()}
    champion = choose({m: s["pr_auc"] for m, s in cv.items()})
    thresholds = {
        m: {
            "balanced": best_f1_threshold(y, p),
            "screening": recall_threshold(y, p, SCREENING_RECALL),
        }
        for m, p in oof.items()
    }

    # 2. The test set is only scored from here on.
    fitted = {m: joblib.load(MODELS / f"{m}.joblib") for m in SINGLE}
    test = with_ensemble({m: f.predict_proba(X_test)[:, 1] for m, f in fitted.items()})
    roc = bootstrap_ci(y_test, test, roc_auc_score)
    pr = bootstrap_ci(y_test, test, average_precision_score)
    results = {}
    for m, p in test.items():
        results[m] = {
            "cv": cv[m],
            "test": ranking_metrics(y_test, p)
            | {"roc_auc_ci": interval(roc[m]), "pr_auc_ci": interval(pr[m])},
            "pr_auc_minus_champion_ci": interval(pr[m] - pr[champion]),
            "default": threshold_metrics(y_test, p, 0.5),
        } | {k: threshold_metrics(y_test, p, t) for k, t in thresholds[m].items()}

    p = test[champion]
    seen = pd.MultiIndex.from_frame(X[FEATURES].drop_duplicates())
    unseen = ~pd.MultiIndex.from_frame(X_test[FEATURES]).isin(seen)
    observed, predicted = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
    save_json(
        "final",
        {
            "champion": champion,
            "n_train": len(y),
            "n_test": len(y_test),
            "prevalence_test": float(y_test.mean()),
            "feature_sets": {"cv_pr_auc": feature_scores, "chosen": feature_set},
            "models": results,
            "unseen_profiles": {"share": float(unseen.mean())}
            | {"prevalence": float(y_test[unseen].mean())}
            | ranking_metrics(y_test[unseen], p[unseen]),
            "calibration": {"observed": observed.tolist(), "predicted": predicted.tolist()},
            "subgroups": subgroups(X_test, y_test, p, thresholds[champion]),
        },
    )
    np.savez(ARTIFACTS / "test_predictions.npz", y=y_test, **test)
    metadata = {
        "champion": champion,
        "members": ENSEMBLE if champion == "ensemble" else [champion],
        "thresholds": thresholds[champion],
        "features": FEATURES,
    }
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
