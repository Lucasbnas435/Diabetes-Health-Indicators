"""Model factories and hyperparameter search spaces."""

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import N_JOBS, SEED

TUNED = ["decision_tree", "random_forest", "xgboost", "lightgbm"]
LABELS = {
    "logistic_regression": "Logistic Regression (baseline)",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "ensemble": "Soft-voting ensemble",
}
# The ensemble averages the probabilities of these models with equal weights.
ENSEMBLE = ["random_forest", "xgboost", "lightgbm"]
# More trees only reduce variance in a forest, so the search can use fewer of them.
RF_FINAL_TREES = 300
# The subsampled search chose depth 8, its lower bound; 11 is best on all training rows
# (see ``experiments.py --part forest_depth``).
RF_FINAL_DEPTH = 11


def make_model(name: str, params: dict | None = None):
    params = params or {}
    if name == "logistic_regression":
        # The scaler lives inside the pipeline, so it is refitted on each training fold.
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **params))
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=N_JOBS, **params)
    if name == "xgboost":
        return XGBClassifier(random_state=SEED, n_jobs=N_JOBS, tree_method="hist", **params)
    if name == "lightgbm":
        return LGBMClassifier(random_state=SEED, n_jobs=N_JOBS, verbose=-1, **params)
    raise ValueError(f"Unknown model: {name}")


def suggest(name: str, trial) -> dict:
    """Search space of each model."""
    if name == "decision_tree":
        return {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 600, log=True),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 1e-7, 1e-3, log=True),
        }
    if name == "random_forest":
        return {
            "n_estimators": 80,  # raised to RF_FINAL_TREES once the search is over
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_int("max_depth", 8, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60, log=True),
            "max_features": trial.suggest_float("max_features", 0.1, 0.6),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 60, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30, log=True),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30, log=True),
        }
    raise ValueError(f"No search space for: {name}")
