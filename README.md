# Workforce Outlook Classification

Course project for the Machine Learning course: predict the 2030 employment outlook of a job
(`future_outlook`, 4 classes) from its profile, on the 20,000-row Workforce dataset.

**Live interface:** [workforce-outlook-classifier.streamlit.app](https://workforce-outlook-classifier.streamlit.app/)
**Notebook:** [`Workforce_Outlook_Classification.ipynb`](Workforce_Outlook_Classification.ipynb)

## The point of this version: the label leak

The dataset generates `future_outlook` **from** `automation_risk_pct` and `projected_growth_2030`. A random
forest trained on those two columns alone scores **100.0%** on the 4,000 held-out rows, and a depth-3 tree
scores 97.9%. That is not a model, it is the label's own formula read backwards.

This version removes those two columns, and then audits every other column with two tests:

| test | why |
|---|---|
| can a cubic fit rebuild a banned column from it (R² ≥ 0.95)? | catches columns that are the banned column in different units |
| does it still track a banned column **inside a single job title** (|corr| > 0.5)? | catches re-encodings that survive the first test |

What the audit found:

| column | verdict | evidence |
|---|---|---|
| `automation_risk_pct`, `projected_growth_2030` | **dropped** | label generator inputs, named by the brief |
| `estimated_openings_2030` | **dropped** | rebuilt from projected growth, R² 0.96; floored at 50 for declining jobs |
| `retraining_feasibility_score` | **dropped** | rebuilds automation risk, R² 0.97; within-title correlation -0.76 |
| `workplace_flexibility_index` | **dropped** | remote_work_ratio rescaled, R² 0.95 |
| `top_skills_required` | **dropped** | constant string per job title (100% of titles) |
| `repetitive_task_score`, `skill_transferability` | kept | high correlation overall, but within-title correlation ≈ 0.00: attributes, not proxies |

Section 9 of the notebook prices each decision. Putting the banned pair back is worth about **+14.5 macro F1
and +8 accuracy points**; the openings proxy about +1.9; the retraining score about +1.3. The shipped model is
the strict one, and both numbers are in the notebook so the choice can be defended either way.

## Results

Twelve classifiers, one split, one preprocessing pipeline, tuned on a validation slice of the training file
and scored once on the course test file. Ranked by macro F1, because `Stable` is 5% of the data and accuracy
hides that.

| rank | model | accuracy | macro F1 | MCC | Stable recall |
|---|---|---|---|---|---|
| 1 | **Hist Gradient Boosting** (shipped) | 0.9130 | **0.8436** | 0.875 | 0.864 |
| 2 | Gradient Boosting | **0.9225** | 0.8318 | **0.885** | 0.533 |
| 3 | Logistic Regression | 0.8990 | 0.8277 | 0.859 | 0.935 |
| 4 | Linear SVM (SGD) | 0.9080 | 0.8265 | 0.866 | 0.709 |
| 5 | Random Forest | 0.9212 | 0.8233 | 0.883 | 0.482 |
| 6 | Decision Tree | 0.8858 | 0.8126 | 0.841 | 0.930 |
| 7 | k-Nearest Neighbours | 0.9172 | 0.8108 | 0.877 | 0.427 |
| 8 | Extra Trees | 0.9160 | 0.8099 | 0.875 | 0.437 |
| 9 | Linear Regression (OLS) | 0.9050 | 0.7932 | 0.858 | 0.412 |
| 10 | MLP Neural Net | 0.9065 | 0.7859 | 0.860 | 0.352 |
| 11 | AdaBoost | 0.8722 | 0.7037 | 0.808 | 0.131 |
| 12 | Gaussian NB | 0.7680 | 0.6358 | 0.704 | 0.990 |

The two leaders are statistically different but not in one direction: on accuracy Gradient Boosting wins
(McNemar p = 0.009), on macro F1 Hist Gradient Boosting wins by 1.2 points, and the whole gap is the rare
class. Soft voting over RF + HGB + LR reaches 0.8460 macro F1, which is inside the ±0.005 cross-validation
spread, so the single 0.67 MB model ships.

## The interface

Two entry points, both running the same exported pipeline, so a row typed into the form and the same row
inside a CSV get the same answer:

- **Single profile** — the twelve fields as a form; one prediction, the four class probabilities, the model's
  overall permutation importance, and **what moved this prediction**: each field is swept across its whole
  range with the other eleven held fixed, and the table shows how far the probability of the predicted class
  travels. That is a statement about one row, not about the model.
- **Batch CSV** — upload a file with the same twelve columns (a template is downloadable in the app), and
  every row is predicted at once: counts per class, the confidence distribution, a preview table, and a
  download that keeps every input column and adds `predicted_outlook`, `prob_*` per class, `confidence`,
  `row_status` and `rejected_reason`. Up to 5,000 rows per file.

Bad input is reported, never guessed at. A missing column, a file with no rows, an unknown job title, a value
outside 0-1, a salary that is not a number, or a completely empty row are listed with the row number and the
reason, and every other row is still predicted. Nothing is silently dropped: rejected rows appear in the
download with their reason.

## Repository layout

```
Workforce_Outlook_Classification.ipynb   the full analysis (executed, all outputs real)
app.py                                   Streamlit interface (loads one exported pipeline)
workforce_outlook_model.joblib           the shipped pipeline + feature contract (0.67 MB)
requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
mkdir -p data   # then put workforce_train_data.csv and workforce_test_data.csv in data/
jupyter notebook Workforce_Outlook_Classification.ipynb   # reproduces every number and figure
streamlit run app.py                                      # the interface
```

The notebook is seeded (`SEED = 42`) and the split is the course's own, so a rerun reproduces the tables.
Training all twelve models, the sweeps, the ensembles and the ablation takes about ten minutes on one CPU.

## What is in the notebook

1. Structural audit and class balance
2. **Leakage audit**: mechanism, the two-column experiment, the proxy tests, the column decision table, and what the leak did to the old scores
3. EDA on the clean column set only, each block ending in the decision it supports
4. Feature engineering with a proxy audit on every derived feature
5. Preprocessing inside a pipeline (every transform fitted on training rows only)
6. Class weights vs SMOTE, measured
7. Twelve models with a stated reason each, plus five hyperparameter sweeps
8. Test-set comparison, confusion matrix, calibration, permutation importance, error analysis, McNemar, 5-fold CV
9. Stacking, soft voting, and the feature-set ablation
10. Conclusions, bonus map, exported pipeline

Dataset: Workforce Outlook Classification, course-provided (`workforce_train_data.csv`, 16,000 rows;
`workforce_test_data.csv`, 4,000 rows). The two CSVs are not redistributed here: put them in `data/` before
running the notebook. The Streamlit app does not need them, it loads the exported pipeline.
