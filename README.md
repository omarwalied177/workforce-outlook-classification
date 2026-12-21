# Workforce Outlook Classification

Predict the 2030 employment outlook of a job posting (`future_outlook`, four classes) from the posting's own
attributes: title, industry, country, company size, employment type, required education, experience level,
salary, remote share, AI adoption level, skill transferability and routine-task share.

**Live interface:** [workforce-outlook-classifier.streamlit.app](https://workforce-outlook-classifier.streamlit.app/)
**Notebook:** [`Workforce_Outlook_Classification.ipynb`](Workforce_Outlook_Classification.ipynb)

Data: the course's own files, `workforce_train_data.csv` (16,000 rows, 20 columns) and
`workforce_test_data.csv` (4,000 rows). They are not redistributed here; put them in `data/` to rerun the
notebook. The app does not need them, it loads the exported model.

## The finding: the label leaks through two columns

`future_outlook` is generated from `automation_risk_pct` and `projected_growth_2030`. A random forest trained
on those two columns alone scores **100.0%** on the 4,000 test rows, and a depth-3 decision tree 97.85%. That is
not a model of the labour market, it is the label's own rule read back out:

```
|--- projected_growth_2030 <= 14.9
|   |--- automation_risk_pct <= 70.0
|   |   |--- automation_risk_pct <= 35.0  ->  Stable
|   |   |--- automation_risk_pct >  35.0  ->  Transforming
|   |--- automation_risk_pct >  70.0      ->  At Risk / Declining
|--- projected_growth_2030 >  14.9
|   |--- automation_risk_pct <= 35.0      ->  High Demand
|   |--- automation_risk_pct >  35.0      ->  Transforming
```

Both columns are dropped and never used as features. Dropping two columns is not enough, though, because
anything computed from them carries the same information. Every other column is tested twice: can a cubic fit
rebuild a banned column from it (R² ≥ 0.95), and does it still move with a banned column *inside a single job
title* (|corr| > 0.5)?

| column | R² from automation risk | R² from projected growth | within-title corr | decision |
|---|---|---|---|---|
| `estimated_openings_2030` | 0.918 | 0.961 | -0.359 | **drop**, proxy for growth |
| `retraining_feasibility_score` | 0.968 | 0.900 | -0.762 | **drop**, proxy for risk |
| `workplace_flexibility_index` | 0.000 | 0.000 | 0.003 | **drop**, it is `remote_work_ratio` rescaled |
| `repetitive_task_score` | 0.907 | 0.872 | -0.007 | keep, an attribute |
| `skill_transferability` | 0.797 | 0.764 | -0.004 | keep, an attribute |
| `median_salary_usd` | 0.743 | 0.627 | -0.737 | keep, an attribute |
| `remote_work_ratio` | 0.000 | 0.000 | 0.004 | keep |

`top_skills_required` goes too, for a different reason: every one of the 20 job titles has exactly one skills
string for all of its rows, so the column is a second copy of `job_title`. The final feature contract is 16
columns: four numeric, four engineered, three ordinal, five nominal.

The two task scores are the interesting case. Across the file they correlate strongly with automation risk
(0.95 and -0.87), but inside a single title the correlation is about zero, so they describe the job rather than
restate the label. That distinction is what the audit is for.

## Results

Eleven classifiers, one split (12,800 train / 3,200 validation / 4,000 test, seed 42), the same preprocessing,
scored once on the test file. Ranked by macro F1, because `Stable` is 5% of the rows and accuracy hides that.

![Class balance](figures/01_target_distribution.png)

| # | model | trained on | test accuracy | test macro F1 | Stable recall |
|---|---|---|---|---|---|
| 1 | **Hist Gradient Boosting** (shipped) | raw 12,800 | 91.17 | **84.50** | 90.45 |
| 2 | Gradient Boosting | SMOTE 22,396 | **91.53** | 83.49 | 68.34 |
| 3 | SVC, RBF, balanced weights | raw 12,800 | 89.45 | 82.44 | 98.49 |
| 4 | Linear SVM (SGD) | SMOTE 22,396 | 89.00 | 81.62 | 93.97 |
| 5 | Decision Tree | raw 12,800 | 88.95 | 81.62 | 92.46 |
| 6 | Random Forest | raw 12,800 | 90.15 | 83.01 | 93.47 |
| 7 | k-Nearest Neighbours | SMOTE 22,396 | 89.75 | 82.34 | 90.45 |
| 8 | Gaussian NB | SMOTE 22,396 | 78.67 | 65.02 | 98.49 |
| 9 | Logistic Regression | raw 12,800 | 90.20 | 83.02 | 92.46 |
| 10 | LDA | SMOTE 22,396 | 89.72 | 82.23 | 84.92 |
| 11 | Linear Regression on one-hot targets | SMOTE 22,396 | 89.85 | 82.31 | 82.91 |

Hist Gradient Boosting is first on macro F1. Gradient Boosting edges it on raw accuracy (91.53 against 91.17) while
losing 22 points of Stable recall (68.34 against 90.45), which is why the ranking uses macro F1. The balanced
SVC has the best Stable recall of the eleven (98.49) and a lower macro F1 than four other models. The
hyperparameters are the ones in the notebook, not a search: `max_iter=300`, `learning_rate=0.08`,
`l2_regularization=1.0` and `class_weight="balanced"` for the shipped model, and each model's own settings are
in its notebook cell.

Imbalance is handled two different ways across the comparison, so the ranking is not a clean statement about
algorithms: six models train on the 22,396 SMOTE rows and five on the raw 12,800, and all five of the raw-row
models also carry `class_weight="balanced"`. The notebook says which is which.

![Validation comparison](figures/13_model_comparison.png)

### The model in this repo, and the numbers on screen

`workforce_outlook_model.joblib` here is the shipped model refitted from the same CSVs, seed, split, SMOTE
settings and hyperparameters on scikit-learn 1.7.2 (Python 3.10.12, numpy 2.2.6, pandas 2.3.3). Eight of the
eleven models reproduce the notebook's test scores exactly. Three move, and the cause is the scikit-learn
build, not the data:

| model | refit: accuracy / macro F1 / Stable recall | notebook: accuracy / macro F1 / Stable recall |
|---|---|---|
| Hist Gradient Boosting | 90.92 / 84.10 / 89.95 | 91.17 / 84.50 / 90.45 |
| Gradient Boosting | 91.53 / 83.52 / 68.84 | 91.53 / 83.49 / 68.34 |
| Random Forest | 90.40 / 83.23 / 90.45 | 90.15 / 83.01 / 93.47 |
| the other eight | identical to the notebook | - |

The rank order is the same in both runs and Hist Gradient Boosting is first either way. The app loads this
refitted model, so the figures in its header (90.9% accuracy, 84.1% macro F1, 89.9% Stable recall) are the
refit's, not the notebook's. `metrics.json` holds both blocks for every model, with the split sizes.

## The interface

Two entry points, one model, one `engineer_frame()` and one preprocessing path, so a row typed into the form
and the same row inside a CSV get the same answer.

- **Single profile.** The twelve fields as a form; one prediction, the four class probabilities, the model's
  overall permutation importance, and **what moved this prediction**: each field is swept across its whole
  range with the other eleven held fixed, and the table shows how far the probability of the predicted class
  travels. That is a statement about one row, not about the model.
- **Batch CSV.** Upload a file with the same twelve columns (a template is downloadable in the app) and every
  row is predicted at once: counts per class, the confidence distribution, a preview table, and a download that
  keeps every input column and adds `predicted_outlook`, `prob_*` per class, `confidence`, `row_status` and
  `rejected_reason`. Up to 5,000 rows per file.

Bad input is reported, never guessed at. A missing column, a file with no rows, an unknown job title, a value
outside its range, a salary that is not a number or a completely empty row are listed with the row number and
the reason, and every other row is still predicted. Rejected rows appear in the download with their reason
instead of being silently dropped.

The artifact the app loads is the one the notebook's export cell writes: the scored classifier plus the fitted
preprocessors and the feature contract, so the interface cannot drift from the analysis. `RawFrameModel` in
`app.py` composes the preprocessors back into the order the notebook used; nothing is refitted at load time.

## Repository layout

```
Workforce_Outlook_Classification.ipynb   the analysis, executed, no errors (its 13 figures are inside it)
app.py                                   Streamlit interface
workforce_outlook_model.joblib           shipped model + fitted preprocessors + feature contract
metrics.json                             every model's validation and test metrics, seed, split sizes
requirements.txt                         what the app needs
figures/                                 the two figures this README shows
```

## Run it

```bash
pip install -r requirements.txt
mkdir -p data     # then put workforce_train_data.csv and workforce_test_data.csv in data/
jupyter notebook Workforce_Outlook_Classification.ipynb
streamlit run app.py
```

The notebook is seeded (`SEED = 42`) and uses the course split, so a rerun reproduces its tables. It was run on
Python 3.12.10 with numpy 2.5.4 and pandas 3.0.6, which is why the refit above differs slightly.

## What is in the notebook

1. Load the data, structural audit, class balance
2. The leakage audit: mechanism, the two-column experiment, the proxy tests, the column decisions
3. EDA on the clean column set, each block ending in the decision it supports
4. Feature engineering: `seniority_index`, `salary_log`, `is_remote`, `fully_remote`, each audited against the leak
5. Preprocessing inside a pipeline: every transform fitted on the training rows only
6. Class imbalance: SMOTE 12,800 → 22,396, 5,599 per class
7. Eleven classifiers, each with its own cell, validation scores and test scores
8. Model export: the shipped model, both metric blocks, permutation importance
