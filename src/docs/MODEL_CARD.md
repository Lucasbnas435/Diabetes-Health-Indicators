# Model card: diabetes risk, BRFSS 2015

| | |
|---|---|
| Model | XGBoost, 500 trees of depth 4, 21 raw features |
| File | `src/models/xgboost.joblib`, thresholds in `src/models/metadata.json` |
| Output | Probability of reporting prediabetes or diabetes, plus two flags |
| Training data | 202,944 answers to the CDC BRFSS 2015 survey |
| Evaluation data | 50,736 answers from the same survey |

## Intended use

Education, and a demonstration of leakage-free modelling on survey data. It is **not** meant for diagnosis,
treatment, insurance, employment or any decision about a real person.

## Performance

ROC-AUC 0.827 (95% CI 0.822-0.832), PR-AUC 0.424 (0.413-0.436), Brier score 0.097.

At the screening threshold, out of 1,000 people like those in the survey, about 366 are flagged; 111 of them have
prediabetes or diabetes and 28 cases are missed.

Predicted probabilities can be read as rates: in the highest-risk tenth of the test set the model predicts 49% and 47% have
the condition.

## Performance by subgroup

| Group | People | Observed rate | Mean prediction | ROC-AUC | Screening recall |
|---|---|---|---|---|---|
| Female | 28,531 | 12.9% | 13.1% | 0.838 | 79% |
| Male | 22,205 | 15.2% | 15.0% | 0.813 | 81% |
| Age 18-44 | 10,962 | 4.2% | 4.1% | 0.856 | **45%** |
| Age 45-59 | 15,148 | 11.5% | 11.7% | 0.829 | 74% |
| Age 60-69 | 13,222 | 19.0% | 18.8% | 0.804 | 86% |
| Age 70+ | 11,404 | 20.6% | 20.8% | 0.739 | 85% |
| Income below US$ 25k | 11,418 | 22.7% | 22.5% | 0.786 | 90% |
| Income US$ 25-50k | 12,455 | 15.5% | 15.8% | 0.803 | 82% |
| Income above US$ 50k | 26,863 | 9.5% | 9.4% | 0.834 | 68% |

![Subgroups](figures/subgroups.png)

Probabilities are calibrated in every group, but a single threshold **misses more than half of the cases among
people aged 18-44**, and about a third among people with higher incomes. A real screening programme would need thresholds by age.

## Limitations

- **Not a forecast.** Answers and diagnosis were collected at the same time. The model recognises people who already
  report a diagnosis, and some inputs (general health, cholesterol checks) may be consequences of it.
- **Self-reported data.** Undiagnosed people count as non-diabetic, so some "false positives" may be real cases.
- **Merged target.** Prediabetes and diabetes cannot be told apart.
- **No survey weights.** The rates describe this sample, not the population of the United States.
- **2015, United States, telephone survey.** Performance elsewhere or today is unknown.
- **No laboratory data.** Without measurements such as HbA1c or glucose, a much higher performance is unlikely.

## Security

`joblib` files can execute code when loaded. Load only the files of this repository, with the pinned library versions.
