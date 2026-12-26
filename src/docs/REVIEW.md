# Review of the original analysis

The original notebook is kept at [`src/legacy/original_notebook.ipynb`](../legacy/original_notebook.ipynb).
This review lists what was wrong, how much it mattered and what replaced it. All numbers can be
reproduced with `python -m diabetes_risk.audit`.

## 1. Oversampling before the split (critical: data leakage)

```python
X_balanced, Y_balanced = over_sampler.fit_resample(X, Y)                  # copies rows
X_train, X_test, ... = train_test_split(X_balanced, Y_balanced, ...)      # spreads the copies
```

`RandomOverSampler` balances the classes by repeating diabetic rows, about 5.5 times each. Splitting
afterwards sends copies of the same person to both sides:

| Test rows with an exact copy in training | Diabetic | Non-diabetic |
|---|---|---|
| Original order | **99.1%** | 6.6% |
| Split first | 0.7% | 6.5% |

A model that memorises rows gets the diabetic class almost free. The more a model can memorise, the
larger the illusion:

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Random Forest | 93.7% → 82.2% | 99.2% → **33.0%** | 0.990 → 0.769 |
| Decision Tree | 91.6% → 77.4% | 99.4% → **28.7%** | 0.920 → 0.576 |
| XGBoost | 78.6% → 73.2% | 84.2% → 69.4% | 0.867 → 0.791 |
| LightGBM | 74.6% → 70.6% | 79.7% → 79.1% | 0.824 → 0.819 |

*(leaky → honest; same settings, only the order of the two steps changes)*

The leak also **reversed the ranking**: LightGBM looked like the worst model and was actually the best.
The audit reproduces the original confusion matrices exactly for XGBoost and LightGBM, and within
0.3 points of accuracy for the other two.

**Fix.** The split is the first operation. Any resampling happens inside the training folds.

## 2. Testing on an artificial population (serious)

The test set was also balanced to 50% diabetic, while the real rate is 14%. Precision depends on the
prevalence, so the reported precision was unattainable in practice: for LightGBM, which barely suffered from
the leak, it falls from 72% to 32% at the natural prevalence.

**Fix.** The test set keeps the natural prevalence.

## 3. Accuracy as the headline metric (serious)

At 13.9% prevalence, always answering "no diabetes" gives 86.1% accuracy. There was also no baseline, no
cross-validation, no uncertainty and no tuning.

**Fix.** PR-AUC guides every decision, and ROC-AUC, Brier score, F1, recall and precision are reported with
a logistic baseline and bootstrap confidence intervals.

## 4. Preprocessing decided on the full dataset (leak in principle, no measurable effect)

`MinMaxScaler` was fitted, and columns were selected, before the split.

- **Scaler:** fitting it on all rows or on the training rows gives *identical* results, because both contain
  the same minimum and maximum. Tree models do not need scaling at all.
- **Column selection:** removing `Fruits`, `NoDocbcCost` and `AnyHealthcare` changes the cross-validated PR-AUC
  from 0.437 to 0.436, less than the variation between folds.

**Fix.** Scaling exists only inside the logistic regression pipeline and is refitted in each fold. All 21
columns are kept.

## 5. Dropping "duplicates" (moderate)

24,206 repeated rows were removed. The file has no respondent ID and only coarse answers, so
identical rows are most likely different people. Only 1.0% of them are diabetic, against 13.9% overall:
removing them discards healthy people and raises the prevalence to 15.3%.

**Fix.** Rows are kept. To make sure that this is not a new leak, cross-validation was repeated with all
identical profiles forced into the same fold: ROC-AUC is 0.831 either way.

## 6. Statistical testing (moderate)

- With about 230,000 rows, the chi-squared test rejects independence for *every* variable, so it selected nothing.
- `Age`, `Education` and `Income` were excluded as ordinal, but the test is valid for ordinal variables. It
  only ignores their order.
- Columns were dropped by their individual correlation. `Fruits` was dropped and `Smoker` kept, although after
  adjustment `Fruits` keeps an association (OR 0.93, 95% CI 0.90-0.96) and `Smoker` does not (0.99, 0.96-1.02).

**Fix.** Effect sizes (Cramér's V, single-feature AUC), Holm-corrected p-values and mutually adjusted odds ratios.

## 7. Reproducibility (minor)

Library versions were not recorded, paths were absolute, and the Random Forest was described as exported but
was not in the repository.

**Fix.** Pinned dependencies, relative paths, all models included, and tests that rebuild the published results
from the saved model.
