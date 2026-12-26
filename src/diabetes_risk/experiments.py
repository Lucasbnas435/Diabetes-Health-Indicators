"""Controlled comparisons behind each modelling decision. Training data only.

Usage: python -m diabetes_risk.experiments --part imbalance   (see ``main`` for all parts)
"""

import argparse

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CV_FOLDS, FEATURES, LEGACY_DROPPED, SEED
from .data import load_split, profile_ids, read_json, save_json
from .evaluate import best_f1_threshold, ranking_metrics, threshold_metrics
from .features import add_features
from .models import make_model

# Fixed, moderate settings: these experiments compare data decisions, not hyperparameters.
LGBM = {"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 20, "min_child_samples": 100}
CV = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)


def cv_scores(factory, X, y, splits, drop_duplicates=False, mask=None) -> dict:
    """Mean and standard deviation of fold metrics, plus pooled out-of-fold predictions."""
    folds, oof = [], np.zeros(len(y))
    for tr, va in splits:
        Xt, yt = X.iloc[tr], y.iloc[tr]
        if drop_duplicates:
            keep = ~Xt.assign(_y=yt).duplicated()
            Xt, yt = Xt[keep], yt[keep]
        oof[va] = factory().fit(Xt, yt).predict_proba(X.iloc[va])[:, 1]
        folds.append(ranking_metrics(y.iloc[va], oof[va]))
    out = {k: float(np.mean([f[k] for f in folds])) for k in folds[0]}
    out |= {f"{k}_std": float(np.std([f[k] for f in folds], ddof=1)) for k in folds[0]}
    out["at_0.5"] = threshold_metrics(y, oof, 0.5)
    out["at_best_f1"] = threshold_metrics(y, oof, best_f1_threshold(y, oof))
    if mask is not None:
        out["unique_profiles"] = ranking_metrics(y[mask], oof[mask])
    return out


def features_part(X, y) -> dict:
    kept = [c for c in FEATURES if c not in LEGACY_DROPPED]
    sets = {"original_18": X[kept], "all_21": X, "all_21_plus_engineered": add_features(X)}
    return {
        f"{model}/{name}": cv_scores(lambda m=model, p=params: make_model(m, p), data, y,
                                     CV.split(X, y))
        for model, params in {"lightgbm": LGBM, "logistic_regression": {}}.items()
        for name, data in sets.items()
    }  # fmt: skip


def imbalance_part(X, y) -> dict:
    def lgbm(**extra):
        return make_model("lightgbm", LGBM | extra)

    factories = {
        "none": lgbm,
        "class_weight": lambda: lgbm(class_weight="balanced"),
        "random_oversampling": lambda: make_pipeline(RandomOverSampler(random_state=SEED), lgbm()),
        "random_undersampling": lambda: make_pipeline(
            RandomUnderSampler(random_state=SEED), lgbm()
        ),
    }
    return {k: cv_scores(f, X, y, CV.split(X, y)) for k, f in factories.items()}


def duplicates_part(X, y) -> dict:
    """Do repeated answer profiles inflate the evaluation?"""
    groups = profile_ids(X)
    unique = (groups.map(groups.value_counts()) == 1).to_numpy()
    grouped = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SEED)

    def lgbm():
        return make_model("lightgbm", LGBM)

    return {
        "keep_random_folds": cv_scores(lgbm, X, y, CV.split(X, y), mask=unique),
        "keep_grouped_folds": cv_scores(lgbm, X, y, grouped.split(X, y, groups), mask=unique),
        "drop_in_training": cv_scores(lgbm, X, y, CV.split(X, y), drop_duplicates=True,
                                      mask=unique),
    }  # fmt: skip


def learning_curve_part(X, y) -> dict:
    """Would more rows help? Same validation folds, growing training subsets."""
    rng = np.random.default_rng(SEED)
    out = {}
    for share in (0.05, 0.1, 0.25, 0.5, 1.0):
        splits = [(rng.permutation(tr)[: int(share * len(tr))], va) for tr, va in CV.split(X, y)]
        scores = cv_scores(lambda: make_model("lightgbm", LGBM), X, y, splits)
        out[str(len(splits[0][0]))] = {k: v for k, v in scores.items() if "at_" not in k}
    return out


def forest_depth_part(X, y) -> dict:
    """The subsampled search picked the shallowest depth allowed: recheck it on all rows."""
    base = read_json("tuning_random_forest")["params"]
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    X = add_features(X)
    return {
        f"depth_{d}": cv_scores(
            lambda d=d: make_model("random_forest", base | {"max_depth": d}), X, y, cv.split(X, y)
        )
        for d in (6, 8, 11, 14)
    }


def main() -> None:
    parts = {
        "features": features_part,
        "imbalance": imbalance_part,
        "duplicates": duplicates_part,
        "learning_curve": learning_curve_part,
        "forest_depth": forest_depth_part,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=parts, required=True)
    part = parser.parse_args().part
    X, _, y, _ = load_split()
    save_json(f"experiment_{part}", parts[part](X, y))


if __name__ == "__main__":
    main()
