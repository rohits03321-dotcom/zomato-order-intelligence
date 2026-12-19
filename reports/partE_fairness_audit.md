# Part E - Fairness Audit

## Evaluation setup

- Evaluation dataset: held-out test set (2392 orders).
- Model: saved Logistic Regression cancellation pipeline.
- Classification threshold: 0.10.
- Grouping attribute: city.
- Positive outcome: actual order cancellation.
- Selection: model flags an order for cancellation-risk review.

## City-wise metrics

     city  orders  actual_cancellations  flagged_orders  selection_rate      TPR      FPR  precision  TP  FP  TN  FN
Bengaluru     518                    33              97        0.187259 0.575758 0.160825   0.195876  19  78 407  14
    Delhi     450                    25              68        0.151111 0.560000 0.127059   0.205882  14  54 371  11
Hyderabad     426                    29              76        0.178404 0.689655 0.141058   0.263158  20  56 341   9
   Mumbai     525                    29             115        0.219048 0.655172 0.193548   0.165217  19  96 400  10
     Pune     473                    41              78        0.164905 0.536585 0.129630   0.282051  22  56 376  19

## Group fairness comparisons

- Demographic parity difference (max - min selection rate): 0.067937
- Equal opportunity difference (max - min TPR): 0.153070
- Selection ratio (minimum / maximum selection rate): 0.689855

## Interpretation and limitations

Selection rate measures the share of orders flagged for review. TPR measures the share of actual cancellations correctly flagged. FPR measures the share of non-cancelled orders incorrectly flagged. Precision measures how many flagged orders actually cancel.

Demographic parity difference compares selection rates across cities. Equal opportunity difference compares true positive rates. These are descriptive group-level diagnostics, not proof of unfairness or fairness.

City groups may differ in sample size and number of actual cancellations. TPR and precision can therefore be unstable for groups with few positive or flagged cases. NaN values indicate a metric whose denominator is zero.

City is used for auditing only. This audit does not change model predictions, thresholds, or customer treatment.

## Recommended safeguards

Review group metrics periodically, investigate material and persistent gaps, and examine data quality and operational causes before taking corrective action. Do not automatically deny, cancel, or penalize an order based only on a model flag. Keep a human review path available.
