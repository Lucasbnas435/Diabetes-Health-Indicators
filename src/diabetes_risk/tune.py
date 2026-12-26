"""Hyperparameter search, using training data only.

The search optimises PR-AUC with 3-fold CV on a stratified subsample of the training set.
The chosen configuration is later re-estimated on the full training set (see ``oof.py``).

Usage: python -m diabetes_risk.tune --model lightgbm --trials 25
"""

import argparse

import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .config import SEED
from .data import load_split, save_json
from .features import add_features
from .models import TUNED, make_model, suggest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TUNED, required=True)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--rows", type=int, default=60_000)
    args = parser.parse_args()

    X, _, y, _ = load_split()
    X, _, y, _ = train_test_split(X, y, train_size=args.rows, stratify=y, random_state=SEED)
    X = add_features(X)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

    def objective(trial):
        params = suggest(args.model, trial)
        trial.set_user_attr("params", params)
        model = make_model(args.model, params)
        return cross_val_score(model, X, y, cv=cv, scoring="average_precision").mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=args.trials)
    save_json(
        f"tuning_{args.model}",
        {
            "params": study.best_trial.user_attrs["params"],
            "cv_pr_auc": study.best_value,
            "trials": args.trials,
            "rows": args.rows,
            "history": [t.value for t in study.trials],
        },
    )


if __name__ == "__main__":
    main()
