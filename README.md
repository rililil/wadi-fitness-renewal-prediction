# Wadi Fitness Clubs — retention decisions

Predicts which gym members will not renew, so the retention team knows who to call first.

**Author:** Retaj Alghubyni

**Program:** Final project (Capstone) for AE-201, [SDAIA Academy](https://github.com/SDAIAAcademy)

## 1. Framing
Predict non-renewal before the expiry month; one membership expiry per row. All 12,000 supplied rows assumed eligible; no row exclusions. Call SAR 25; lapse SAR 600; success 25%; monthly capacity 20%. Exclude IDs, age, dates as inputs and the two outcome-derived fields.
## 2. Baseline

| model           |    AP |   saving_per_row |
|:----------------|------:|-----------------:|
| Low visits rule | 0.407 |            8.632 |
| No action       | 0.23  |            0     |

## 3. Pipeline and validation
Median imputation, one-hot encoding, scaling for linear model, fitted in each training fold. Four expanding monthly folds with a one-month gap. Test: [Period('2026-03', 'M'), Period('2026-04', 'M'), Period('2026-05', 'M'), Period('2026-06', 'M')]; opened 2026-12-30T00:06:59.746865+00:00.
## 4. Leakage audit
Exit survey is suspected post-outcome; member lapse rate is suspected outcome-derived. Development-only cross-tab and aggregate checks in notebook.

| stage               |   mean_AUC |   std_AUC |   change |
|:--------------------|-----------:|----------:|---------:|
| Both suspect fields |      1     |     0     |  nan     |
| Remove exit survey  |      0.912 |     0.006 |   -0.088 |
| Remove both         |      0.779 |     0.011 |   -0.133 |

## 5. Models

| model               |   AP mean |   AP std |   AUC mean |   AUC std |   saving_per_row mean |   saving_per_row std |
|:--------------------|----------:|---------:|-----------:|----------:|----------------------:|---------------------:|
| Gradient boosting   |     0.485 |    0.038 |      0.76  |     0.016 |                 9.584 |                1.295 |
| Logistic regression |     0.522 |    0.023 |      0.779 |     0.011 |                10.469 |                1.422 |
| Low visits rule     |     0.407 |    0.041 |      0.722 |     0.013 |                 8.632 |                1.39  |
| No action           |     0.23  |    0.025 |      0.5   |     0     |                 0     |                0     |

## 6. Metrics and threshold
![PR](results/precision_recall.png)
![Calibration](results/calibration.png)
Frozen threshold 0.3182, break-even 0.1667. Final result: {"AP": 0.5487600666595062, "AUC": 0.755881673731181, "coverage": 0.19936833793920253, "recall": 0.38543046357615895, "precision": 0.5762376237623762, "FPR": 0.1203599550056243, "FP": 214, "FN": 464, "saving_per_row": 12.248322147651006, "expected_cost": 421975.0, "Brier": 0.18041648479603462, "threshold": 0.3182051282051282, "model": "linear", "n": 2533, "total_expected_saving": 31025.0}.
## 7. Errors by slice
Weakest linear slice: monthly. Approximate recall interval: 0.141 to 0.233.
Selected model (logistic regression), validation errors by plan:

| plan      |    n |  rate | recall |   FPR |    AP | saving_per_row |
|:----------|-----:|------:|-------:|------:|------:|---------------:|
| annual    | 1364 | 0.212 |  0.422 | 0.139 | 0.460 |          8.449 |
| monthly   | 1378 | 0.199 |  0.182 | 0.036 | 0.486 |          3.810 |
| quarterly | 1363 | 0.196 |  0.371 | 0.078 | 0.467 |          7.502 |
| student   | 1308 | 0.319 |  0.691 | 0.277 | 0.626 |         22.802 |

Tested change (visit_decline feature, tree model), effect on every plan:

| plan      |    n |   recall |   FPR |    AP |   saving_per_row |   recall_new |   FPR_new |   AP_new |   saving_per_row_new |   recall_change |
|:----------|-----:|---------:|------:|------:|-----------------:|-------------:|----------:|---------:|---------------------:|----------------:|
| annual    | 1364 |    0.377 | 0.138 | 0.432 |            7.276 |        0.401 |     0.128 |    0.431 |                8.101 |           0.024 |
| monthly   | 1378 |    0.215 | 0.04  | 0.442 |            4.554 |        0.208 |     0.048 |    0.429 |                4.209 |          -0.007 |
| quarterly | 1363 |    0.337 | 0.093 | 0.439 |            6.383 |        0.326 |     0.09  |    0.438 |                6.163 |          -0.011 |
| student   | 1308 |    0.645 | 0.292 | 0.573 |           20.738 |        0.664 |     0.285 |    0.585 |               21.617 |           0.019 |

## 8. Comparison
Minimum worthwhile effect: 2.0 SAR/row. Member-cluster paired intervals:

| model    |   effect |   lo95 |   hi95 |   adjusted_lower |   adjusted_upper |
|:---------|---------:|-------:|-------:|-----------------:|-----------------:|
| tree     |   -0.887 | -1.513 | -0.305 |           -1.602 |           -0.218 |
| improved |   -0.61  | -1.212 | -0.028 |           -1.296 |            0.074 |

Decision: linear.

Linear vs low-visits rule: 1.83 SAR/row, 95% CI 0.96 to 2.71. Better than the rule, but the 2.0 SAR minimum is not established: undecided.

## 9. Who is harmed, and limits
Misses lose retention opportunities; false alarms waste staff time and may annoy members. Synthetic data, assumed feature timing, modeled rather than causal savings; repeated members and temporal dependence limit generalisation. No IDs or age used as model features.
## 10. Reproduce
`python -m pip install -r requirements-lock.txt` then `jupyter nbconvert --to notebook --execute Retaj_Alghubyni_ML.ipynb --output Retaj_Alghubyni_ML_executed.ipynb` from the repository directory. Seed 42. See results/run_log.json for environment and data hash.
