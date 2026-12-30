# Wadi Fitness Clubs – Membership Renewal Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rililil/wadi-fitness-renewal-prediction/blob/main/Retaj_Alghubyni_ML.ipynb)

**Author:** Retaj Alghubyni

## Project Overview
A machine learning project that predicts which gym members will not renew their membership, so the retention team knows who to call first. The team can call only 20% of the memberships that expire each month, so the model ranks members from highest to lowest risk.

On the final test months, the model selected 505 members to call, and 58% of them did not renew. The expected saving is SAR 31,025.

## Features
- Ranks expiring memberships by their risk of non-renewal.
- Finds and removes columns that leak the outcome.
- Validates on later months, the way the model would be used.
- Chooses the call threshold from the cost of a call and the cost of a lost member.
- Reports errors for each membership plan.
- Compares models with 95% confidence intervals.

## Project Workflow
```mermaid
flowchart TD
    A["Membership data (12,000 rows)"] --> B["Leakage audit: remove 2 columns"]
    B --> C["Split by time: development and test months"]
    C --> D["Pipeline: impute, encode, scale"]
    D --> E["Compare: simple rule, logistic regression, boosted trees"]
    E --> F["Choose the threshold from costs and the 20% call limit"]
    F --> G["Final test on the last 4 months"]
    G --> H["Call list for the retention team"]
```

## Technologies Used
- Python
- pandas and NumPy
- scikit-learn
- Matplotlib
- Google Colab

## Repository Structure
| File | Content |
|:---|:---|
| `Retaj_Alghubyni_ML.ipynb` | The full project, from data loading to the final test |
| `wadi_renewals.csv` | Synthetic membership data |
| `results/` | Charts, metrics and the run log |
| `requirements-lock.txt` | Exact package versions |

## Setup and Run
**In Google Colab**
1. Click the **Open In Colab** button at the top of this page.
2. Choose **Runtime > Run all**.
3. Find the charts and tables in the `results` folder. The data downloads automatically.

**On your computer:** see [10. Reproduce](#10-reproduce).

## Limitations
- The data is synthetic, so the model needs testing on real memberships.
- Recall is lowest for the monthly plan.
- Savings are estimated from assumed costs, not measured from real calls.

## Future Improvements
- Improve the results for the monthly plan.
- Track performance over time, because the non-renewal rate rose in the test months.
- Build a simple interface that shows the monthly call list.

---

# Project Report

### 1. Framing
Predict non-renewal before the expiry month; one membership expiry per row. All 12,000 supplied rows assumed eligible; no row exclusions. Call SAR 25; lapse SAR 600; success 25%; monthly capacity 20%. Exclude IDs, age, dates as inputs and the two outcome-derived fields.
### 2. Baseline

| model           |    AP |   saving_per_row |
|:----------------|------:|-----------------:|
| Low visits rule | 0.407 |            8.632 |
| No action       | 0.23  |            0     |

### 3. Pipeline and validation
Median imputation, one-hot encoding, scaling for linear model, fitted in each training fold. Four expanding monthly folds with a one-month gap. Final test: 2026-03 to 2026-06, evaluated after the model, features and threshold were fixed (this run: 2026-12-30).

**Why time-ordered folds:** the model is used to predict future months, so it is always trained on past months and validated on later ones. A random split would mix future rows into training and could make the score look too good. The one-month gap keeps the training months separate from the month being predicted.

### 4. Leakage audit
Two columns leak the outcome. Both were checked on development data only.

- **`exit_survey_score`:** a cross-tab with the target showed that all 7,351 renewed memberships have a score of 0 and all 2,116 lapsed ones have a score from 1 to 5. It appears to be filled in after a member leaves, so it would not exist at prediction time.
- **`member_lapse_rate`:** for members with a single development record, the rate equals their own outcome in 89% of cases, so it appears to be calculated from the target itself.

Validation ROC AUC before and after removing them:

| stage               |   mean_AUC |   std_AUC |   change |
|:--------------------|-----------:|----------:|---------:|
| Both suspect fields |      1     |     0     |  nan     |
| Remove exit survey  |      0.912 |     0.006 |   -0.088 |
| Remove both         |      0.779 |     0.011 |   -0.133 |

### 5. Models

| model               |   AP mean |   AP std |   AUC mean |   AUC std |   saving_per_row mean |   saving_per_row std |
|:--------------------|----------:|---------:|-----------:|----------:|----------------------:|---------------------:|
| Gradient boosting   |     0.485 |    0.038 |      0.76  |     0.016 |                 9.584 |                1.295 |
| Logistic regression |     0.522 |    0.023 |      0.779 |     0.011 |                10.469 |                1.422 |
| Low visits rule     |     0.407 |    0.041 |      0.722 |     0.013 |                 8.632 |                1.39  |
| No action           |     0.23  |    0.025 |      0.5   |     0     |                 0     |                0     |

### 6. Metrics and threshold
![PR](results/precision_recall.png)
![Calibration](results/calibration.png)

**Threshold:** a call costs SAR 25 and is expected to save 25% of SAR 600 = SAR 150 when the member would have left, so a call pays off above a probability of 25 / 150 = 0.167. Validation savings were the same from 0.167 up to 0.318, because the 20% monthly call limit was already full, so the highest of these thresholds (0.318) was fixed before the test.

**Final test result (2026-03 to 2026-06, 2,533 expiries):**

| Metric | Value |
|:---|---:|
| Average precision | 0.549 |
| ROC AUC | 0.756 |
| Members called | 505 (19.9%) |
| Precision | 0.576 |
| Recall | 0.385 |
| Expected saving | SAR 31,025 (12.25 per expiry) |

### 7. Errors by slice
Weakest linear slice: monthly. Approximate recall interval: 0.141 to 0.233.
Selected model (logistic regression), validation errors by plan:

| plan      |    n |   rate |   recall |   FPR |    AP |   saving_per_row |
|:----------|-----:|-------:|---------:|------:|------:|-----------------:|
| annual    | 1364 |  0.212 |    0.422 | 0.139 | 0.46  |            8.449 |
| monthly   | 1378 |  0.199 |    0.182 | 0.036 | 0.486 |            3.81  |
| quarterly | 1363 |  0.196 |    0.371 | 0.078 | 0.467 |            7.502 |
| student   | 1308 |  0.319 |    0.691 | 0.277 | 0.626 |           22.802 |

Tested change (visit_decline feature, tree model), effect on every plan:

| plan      |    n |   recall |   FPR |    AP |   saving_per_row |   recall_new |   FPR_new |   AP_new |   saving_per_row_new |   recall_change |
|:----------|-----:|---------:|------:|------:|-----------------:|-------------:|----------:|---------:|---------------------:|----------------:|
| annual    | 1364 |    0.377 | 0.138 | 0.432 |            7.276 |        0.401 |     0.128 |    0.431 |                8.101 |           0.024 |
| monthly   | 1378 |    0.215 | 0.04  | 0.442 |            4.554 |        0.208 |     0.048 |    0.429 |                4.209 |          -0.007 |
| quarterly | 1363 |    0.337 | 0.093 | 0.439 |            6.383 |        0.326 |     0.09  |    0.438 |                6.163 |          -0.011 |
| student   | 1308 |    0.645 | 0.292 | 0.573 |           20.738 |        0.664 |     0.285 |    0.585 |               21.617 |           0.019 |

### 8. Comparison
Minimum worthwhile effect: 2.0 SAR/row. Member-cluster paired intervals:

| model    |   effect |   lo95 |   hi95 |   adjusted_lower |   adjusted_upper |
|:---------|---------:|-------:|-------:|-----------------:|-----------------:|
| tree     |   -0.887 | -1.513 | -0.305 |           -1.602 |           -0.218 |
| improved |   -0.61  | -1.212 | -0.028 |           -1.296 |            0.074 |

Decision: linear.

Linear vs low-visits rule: 1.83 SAR/row, 95% CI 0.96 to 2.71. Better than the rule, but the 2.0 SAR minimum is not established: undecided.

### 9. Who is harmed, and limits
Misses lose retention opportunities; false alarms waste staff time and may annoy members. Synthetic data, assumed feature timing, modeled rather than causal savings; repeated members and temporal dependence limit generalisation. No IDs or age used as model features.
### 10. Reproduce
Python 3.13. `python -m pip install -r requirements-lock.txt` then `jupyter nbconvert --to notebook --execute Retaj_Alghubyni_ML.ipynb --output Retaj_Alghubyni_ML_executed.ipynb` from the repository directory. Seed 42. See results/run_log.json for environment and data hash.

---

## Acknowledgment
This project was developed as part of the Machine Learning Foundations and Model Evaluation (AE-201) training program at [SDAIA Academy](https://sdaiaacademy.github.io/ae-201/).

SDAIA Academy on GitHub: https://github.com/SDAIAAcademy
