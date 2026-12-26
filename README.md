# Diabetes Health Indicators

Statistical analysis and machine learning on the CDC's BRFSS 2015 survey, predicting whether a person
reports **no diabetes (0)** or **prediabetes/diabetes (1)** from 21 health and lifestyle answers.

Author: [Lucas Barbosa Nascimento](https://github.com/Lucasbnas435)

> **Version 2.** The first version of this project reported up to 93.96% accuracy. That number was
> caused by **data leakage** and has been retracted. This version measures the leak, fixes it and
> rebuilds the analysis. See the [review of the original analysis](src/docs/REVIEW.md).

## Results

Test set of 50,736 people never used for any modelling decision, at the natural prevalence of 13.9%:

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier | F1 (balanced) |
|---|---|---|---|---|
| **XGBoost (selected)** | **0.827** (0.822-0.832) | **0.424** (0.413-0.436) | 0.097 | 0.468 |
| LightGBM | 0.827 (0.822-0.832) | 0.424 (0.413-0.435) | 0.097 | 0.470 |
| Soft-voting ensemble | 0.827 (0.822-0.832) | 0.424 (0.414-0.435) | 0.097 | 0.468 |
| Random Forest | 0.823 (0.818-0.828) | 0.418 (0.408-0.429) | 0.098 | 0.465 |
| Decision Tree | 0.816 (0.811-0.820) | 0.402 (0.392-0.413) | 0.099 | 0.454 |
| Logistic Regression (baseline) | 0.820 (0.815-0.825) | 0.401 (0.390-0.413) | 0.099 | 0.457 |

XGBoost was selected by cross-validation on the training set. LightGBM and the ensemble are
statistically tied with it.

![Model comparison](src/docs/figures/model_comparison.png)

The selected model is published with two operating points:

| Operating point | Threshold | Recall | Precision | Specificity | Accuracy | Use |
|---|---|---|---|---|---|---|
| Balanced | 0.235 | 60.5% | 38.2% | 84.1% | 80.8% | Best F1 |
| Screening | 0.136 | 79.9% | 30.4% | 70.4% | 71.7% | Finds 80% of cases by flagging 37% of people |

**Why is accuracy lower than before?** Because the old number was wrong, and because accuracy is
misleading here: answering "no diabetes" for everyone gives 86.1% accuracy and finds nobody.

![ROC, precision-recall and calibration curves](src/docs/figures/champion_curves.png)

### The leak, in one picture

The original notebook duplicated diabetic rows *before* splitting the data, so **99.1% of the diabetic
people in its test set had an exact copy in the training set**. Splitting first shows the real
performance of those same models:

![Effect of the leak](src/docs/figures/leakage.png)

### Real improvement

Original recipe (with the leak removed) against the new models, on the same test set:

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Decision Tree | 0.590 → **0.816** | 0.189 → **0.402** | 0.290 → **0.454** |
| Random Forest | 0.782 → **0.823** | 0.313 → **0.418** | 0.351 → **0.465** |
| XGBoost | 0.800 → **0.827** | 0.379 → **0.424** | 0.435 → **0.468** |
| LightGBM | 0.826 → **0.827** | 0.421 → **0.424** | 0.446 → **0.470** |

F1 uses the original 0.5 threshold for the old models and the balanced threshold for the new ones.
LightGBM was already near the limit; its gain is mostly in calibration (Brier 0.170 → 0.097).

## Main findings

- **Age and BMI reinforce each other.** The diabetes rate goes from about 1% in young people of normal
  weight to 50% at age 70-74 with a BMI of 40 or more.
- **General health, blood pressure, BMI, age and cholesterol** drive the predictions.
- **Smoking and vegetable intake add nothing** once the other answers are known.
- **Resampling is unnecessary.** Oversampling, undersampling and class weights reach the same F1 as
  simply choosing the threshold, and they ruin the calibration of the probabilities.
- **The questionnaire seems to be the limit.** All tuned models end between 0.816 and 0.827 ROC-AUC, and
  additional rows bring diminishing gains.

![Diabetes rate by age and BMI](src/docs/figures/bmi_by_age.png)
![SHAP summary](src/docs/figures/shap_summary.png)

## Documentation

| Document | Content |
|---|---|
| [Notebook](src/notebook/diabetes_health_indicators.ipynb) | The full story, executed, with tables and figures |
| [REVIEW.md](src/docs/REVIEW.md) | Every problem found in the original analysis, its measured effect and the fix |
| [METHODOLOGY.md](src/docs/METHODOLOGY.md) | Data, validation protocol, experiments, tuning and evaluation |
| [MODEL_CARD.md](src/docs/MODEL_CARD.md) | Intended use, performance by subgroup and limitations |

## Getting started

Requires Python 3.12 or newer. The dataset and trained models are included.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Score new people from a CSV containing the 21 columns listed below:

```bash
python -m diabetes_risk.predict people.csv --output scored.csv
```

The output adds `probability`, `flag_balanced` and `flag_screening`. From Python:

```python
from diabetes_risk.predict import predict

predict(df)
```

### Reproducing everything

Each stage is a module that writes JSON to `src/docs/results`. Stages on the same line are independent
and can run in parallel; each uses 2 threads unless `DIABETES_N_JOBS` is set. The random forest and XGBoost
stages are the slowest (up to about 20 minutes each on an 8-thread laptop running several stages at once).

```bash
# 1. Audit of the original pipeline, and statistics
python -m diabetes_risk.audit --model contamination   # also: decision_tree random_forest xgboost lightgbm
python -m diabetes_risk.eda

# 2. Hyperparameter search (trials: 40, 20, 25 and 30)
python -m diabetes_risk.tune --model decision_tree --trials 40   # also: random_forest xgboost lightgbm

# 3. Experiments behind the modelling decisions
python -m diabetes_risk.experiments --part imbalance   # also: features duplicates learning_curve forest_depth

# 4. Cross-validated predictions and final fit: every model with --features raw and engineered
python -m diabetes_risk.oof --model xgboost --features raw   # also: logistic_regression decision_tree random_forest lightgbm

# 5. Selection, test evaluation, explanation and figures (in this order)
python -m diabetes_risk.finalize
python -m diabetes_risk.explain
python -m diabetes_risk.plots
```

## Project structure

```
.
├── pyproject.toml              Pinned dependencies and tool settings
├── tests/                      Tests of the split, features, thresholds and saved model
└── src
    ├── dataset/                BRFSS 2015 CSV
    ├── diabetes_risk/          Python package
    │   ├── data.py             Loading, validation and the single train/test split
    │   ├── features.py         Row-wise engineered features
    │   ├── models.py           Model factories and search spaces
    │   ├── evaluate.py         Metrics, thresholds and confidence intervals
    │   ├── audit.py            Reproduction and measurement of the original leak
    │   ├── eda.py              Effect sizes, odds ratios and prevalence
    │   ├── tune.py             Hyperparameter search
    │   ├── experiments.py      Controlled comparisons behind each decision
    │   ├── oof.py              Cross-validated predictions and final fits
    │   ├── finalize.py         Model selection and test evaluation
    │   ├── explain.py          SHAP values
    │   ├── plots.py            Figures
    │   └── predict.py          Scoring of new people
    ├── docs/                   Documentation, figures and results (JSON)
    ├── models/                 Trained models and thresholds
    ├── notebook/               Main notebook
    └── legacy/                 Original notebook, models and results (invalid, kept for reference)
```

## Dataset

The [Behavioral Risk Factor Surveillance System](https://www.cdc.gov/brfss/) is a yearly telephone
survey by the CDC. This project uses a cleaned extract of the 2015 edition with 253,680 answers, from
[Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and
[UCI](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators).

| Column | Meaning |
|---|---|
| `Diabetes_binary` | **Target.** 0 = no diabetes, 1 = prediabetes or diabetes |
| `HighBP` | Diagnosed with high blood pressure |
| `HighChol` | Diagnosed with high cholesterol |
| `CholCheck` | Cholesterol check in the past 5 years |
| `BMI` | Body mass index |
| `Smoker` | Smoked at least 100 cigarettes in life |
| `Stroke` | Ever had a stroke |
| `HeartDiseaseorAttack` | Coronary heart disease or myocardial infarction |
| `PhysActivity` | Physical activity in the past 30 days, excluding work |
| `Fruits` / `Veggies` | Eats fruit / vegetables at least once a day |
| `HvyAlcoholConsump` | Heavy drinking (men: 14+ drinks per week, women: 7+) |
| `AnyHealthcare` | Has any health coverage |
| `NoDocbcCost` | Could not see a doctor because of cost in the past 12 months |
| `GenHlth` | General health, 1 (excellent) to 5 (poor) |
| `MentHlth` / `PhysHlth` | Days of poor mental / physical health in the past 30 days |
| `DiffWalk` | Serious difficulty walking or climbing stairs |
| `Sex` | 0 = female, 1 = male |
| `Age` | 13 groups: 1 = 18-24, 2 = 25-29, ..., 13 = 80 or older |
| `Education` | 1 = never attended school, ..., 6 = college graduate |
| `Income` | Household income, 1 = below US$ 10,000, ..., 8 = US$ 75,000 or more |

Yes/no columns use 1 for yes and 0 for no.

## Disclaimer

This is an educational project, not a medical device. It must not be used to diagnose or treat anyone.

## Contact

- GitHub: https://github.com/Lucasbnas435
- LinkedIn: https://linkedin.com/in/lucasbnas
- E-mail: lucasbnas435@gmail.com
