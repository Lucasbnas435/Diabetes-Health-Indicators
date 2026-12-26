# Methodology

## Protocol

```
253,680 rows
 ├── 80% training (202,944) ── statistics on the target, tuning, experiments,
 │                             feature sets, model choice, thresholds
 └── 20% test (50,736) ─────── final evaluation only
```

The split is stratified, uses a fixed seed and is defined once, in `data.load_split`. These rules avoid leakage:

1. The split precedes every fitted operation.
2. Anything fitted (scaler, resampler, model) is fitted on training folds only.
3. Engineered features use only values of their own row.
4. Selection rules were written in code and use out-of-fold predictions only.
5. The test set keeps the natural prevalence.

The original recipe was also scored on this test set (`official` in `src/docs/results/audit_*.json`), only to
give a fair comparison. It influenced no decision.

## Statistical analysis

Computed on the training set by `eda.py`.

- **Association:** chi-squared with Holm correction. Cramér's V ranks the features.
- **Adjusted odds ratios:** a logistic regression with all 21 answers. Variance inflation factors are all below 1.8,
  so collinearity is not a concern.

![Association](figures/association.png)
![Odds ratios](figures/odds_ratios.png)
![Prevalence](figures/prevalence.png)

`CholCheck` (OR 3.5) and `HvyAlcoholConsump` (OR 0.45) illustrate why these are not causal effects. People
diagnosed with diabetes have their cholesterol checked and are advised to drink less, which probably
explains both.

## Experiments

5-fold cross-validation on the training set, LightGBM with fixed settings (`experiments.py`).

### Class imbalance

| Strategy | ROC-AUC | PR-AUC | Brier | F1 at 0.5 | F1 at best threshold |
|---|---|---|---|---|---|
| **None (chosen)** | 0.831 | 0.437 | **0.096** | 0.257 | 0.472 |
| Class weights | 0.831 | 0.436 | 0.174 | 0.443 | 0.472 |
| Random oversampling | 0.831 | 0.435 | 0.174 | 0.443 | 0.473 |
| Random undersampling | 0.830 | 0.432 | 0.177 | 0.442 | 0.471 |

Resampling only shifts the probabilities. Choosing the threshold gives the same decisions without losing calibration.

### Features

Eight engineered features were tested, such as age × BMI and the number of cardiometabolic conditions. PR-AUC:

| Model | 21 raw | + engineered | Chosen |
|---|---|---|---|
| Logistic Regression | 0.407 | 0.416 | engineered |
| Decision Tree | 0.411 | 0.414 | engineered |
| Random Forest | 0.429 | 0.430 | raw |
| XGBoost | 0.436 | 0.436 | raw |
| LightGBM | 0.435 | 0.436 | raw |

Rule: engineered features need a gain of at least 0.001, because they hide the original variables in the
explanations. Boosting already learns these interactions.

### Repeated profiles

| Setting | ROC-AUC | PR-AUC |
|---|---|---|
| **Keep, random folds (chosen)** | 0.831 | 0.437 |
| Keep, identical profiles in the same fold | 0.831 | 0.437 |
| Drop repeated rows from training | 0.831 | 0.436 |

### Amount of data

![Learning curve](figures/learning_curve.png)

Doubling the training rows from 81,000 to 162,000 adds 0.005 PR-AUC, compared with 0.015 from 8,000 to 16,000.

## Tuning

Optuna (TPE) maximised PR-AUC with 3-fold cross-validation: 40 trials for the Decision Tree, 20 for Random
Forest, 25 for XGBoost and 30 for LightGBM. Two simplifications kept the cost reasonable:

- The search used a stratified sample of 60,000 training rows, with the engineered features. The resulting
  settings were then evaluated on the full training set with both feature sets, and those are the
  cross-validated scores reported.
- A smaller sample favours simpler models. The Random Forest search ended at the lowest depth allowed (8), so depths
  6, 8, 11 and 14 were compared on all training rows. Depth 11 won (PR-AUC 0.4292 against 0.4279) and is used, with
  300 trees instead of 80.

The best trials differ by about 0.001 or less, so a longer search is unlikely to change the conclusions.

## Selection

- **Model:** best out-of-fold PR-AUC, which is XGBoost (0.4362). The ensemble would need to beat it by 0.002 to
  justify serving three models; it scored 0.4356.
- **Balanced threshold (0.235):** maximises out-of-fold F1.
- **Screening threshold (0.136):** the highest threshold with at least 80% out-of-fold recall. It gave 79.9% on the test set.

## Test results

![Confusion matrices](figures/confusion_matrices.png)

- Intervals are 95% percentile bootstrap intervals (300 resamples, shared by all models so differences are paired).
- The difference in PR-AUC to XGBoost includes zero for LightGBM (-0.0016 to 0.0008) and the ensemble (-0.0017 to 0.0006).
  It excludes zero for Random Forest (-0.0094 to -0.0038), Decision Tree and Logistic Regression.
- Test PR-AUC (0.424) is slightly below cross-validation (0.436). The standard deviation between folds is about 0.009.
- For the 87% of test rows whose exact answers never occur in training, ROC-AUC is 0.818. This group excludes the most
  common healthy profiles, which are the easiest cases.

Full numbers are in [`results/final.json`](results/final.json).
