# Job Salary Prediction — EDA, Classification & Regression

An end-to-end machine learning pipeline on an HR dataset: exploratory data
analysis, preprocessing, multiclass classification, and regression, built
with `pandas` and `scikit-learn`.

## Problem

Given attributes about an employee (experience, education, industry,
company size, remote-work status, skills, etc.), predict:

- **Classification** — the employee's vacation-benefit tier (`No Vacation`,
  `Small`, `Medium`, `Large`)
- **Regression** — the employee's `salary`

## Dataset

~64,000 records, split into train (~51,200 / 80%), validation (~12,800 /
20%), and an unlabeled test set (~16,000). Features include numeric
attributes (`experience_years`, `skills_count`, `certifications`,
`proficiencies`, `aggregated_score`) and categorical attributes
(`job_title`, `education_level`, `industry`, `company_size`, `location`,
`remote_work`, `experience_bracket`).

> The raw CSV files are not included in this repository. Drop your copies
> into `data/` as `train.csv`, `test.csv`, and (optionally) `kaggle_test.csv`
> before running the notebook.

## Approach

1. **EDA** — descriptive statistics and distribution plots for numeric and
   categorical attributes, class-balance analysis for the target, and
   correlation analysis (Pearson, ANOVA, Chi-squared) between features and
   targets.
2. **Preprocessing** — dropped a redundant feature found via correlation
   analysis, median imputation for missing values, IQR-based outlier
   handling, one-hot encoding for categoricals, and standardization for
   numeric features (all fit on the training set only, to avoid leakage).
3. **Classification** — Decision Tree baseline with a hyperparameter
   ablation (`max_depth`, `min_samples_leaf`), followed by a Random Forest
   for comparison.
4. **Regression** — Linear Regression baseline with a Ridge (L2) ablation
   over a range of `alpha` values.
5. **Evaluation** — confusion matrix and per-class precision/recall/F1 for
   the best classifier; train-vs-validation RMSE curves for the regression
   ablation.

## Results

| Task | Best model | Metric |
|---|---|---|
| Classification | Random Forest (n=200, depth=20, min_leaf=2) | Accuracy 0.757, Macro F1 0.668 |
| Regression | Ridge (alpha=0.01) | RMSE 8002.6, R² 0.954 |

![Train vs Val RMSE — Ridge vs LinearRegression](assets/ridge_vs_linearregression_rmse.png)

The full write-up, with all EDA charts, tables, and discussion, is in
[`report/report.pdf`](report/report.pdf).

## Repository structure

```
.
├── notebooks/
│   └── job_salary_prediction.ipynb   # full pipeline: EDA → preprocessing → modeling → evaluation
├── report/
│   ├── report.pdf                    # write-up with charts, tables, and analysis
│   └── report.docx
├── assets/
│   └── ridge_vs_linearregression_rmse.png
└── data/                             # not tracked — see note above
```

## Running it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
jupyter notebook notebooks/job_salary_prediction.ipynb
```

## Tech stack

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `scipy`
