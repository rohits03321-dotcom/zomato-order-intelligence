# Model Card — Cancellation Risk Prediction

## 1. Model Overview

- Model name: Zomato Cancellation Risk Predictor
- Model type: Logistic Regression
- Saved artifact: `models/cancel_pipeline.joblib`
- Threshold configuration: `models/cancel_threshold.json`
- Additional artifact: `models/cancel_mlp.pt`
- Framework: scikit-learn for the saved Logistic Regression pipeline
- Task: Binary classification
- Positive class: Order cancellation

## 2. Intended Use

Estimate the probability that an order will be cancelled.
The prediction is intended to help support teams prioritize
potentially at-risk orders.

The model is advisory and must not automatically cancel orders,
deny service or issue refunds.

## 3. Training and Evaluation Data

- Dataset: Synthetic Zomato-style order data.
- Training rows: 9,568
- Held-out test rows: 2,392
- Selected operating threshold: 0.10
- Evaluation target: `cancelled`

## 4. Model Pipeline

The saved pipeline contains:
1. Feature engineering using a FunctionTransformer.
2. Preprocessing using a ColumnTransformer.
3. Logistic Regression classifier.

The pipeline uses order, timing, restaurant and operational
information with engineered features.

The saved pipeline must be used for inference so that training-time
feature engineering and preprocessing are reproduced consistently.

## 5. Test Performance

| Metric | Test result |
|---|---:|
| PR-AUC | 0.335988 |
| Precision | 0.216590 |
| Recall | 0.598726 |
| Threshold | 0.10 |
| True negatives | 1,895 |
| False positives | 340 |
| False negatives | 63 |
| True positives | 94 |

## 6. Business Cost Assumptions

- False Negative cost: INR 120
- False Positive cost: INR 15
- Total test cost: INR 12,660
- Cost per 1,000 test orders: INR 5,292.64

The selected threshold reflects a cost-sensitive trade-off.
It prioritizes cancellation detection recall at the expense of
more false-positive alerts.

## 7. Important Prediction-Time Limitation

The inspected pipeline's original input feature names include
`delivery_time_min` and `refund_issued`.

These fields may not be available when an order is first placed.
Their availability and timing must be checked before production use.
If either field contains information recorded after the prediction
point, it can create target leakage.

A production version must use only information available at the
actual prediction time and must be re-evaluated after any feature change.

## 8. Fairness

A city-wise test audit was performed.

- Demographic parity difference: 0.067937
- Equal opportunity difference: 0.153070
- Selection ratio: 0.689855

Observed differences require continued investigation.
The audit covers city only and does not prove or disprove all forms
of discrimination.

## 9. Limitations

- Synthetic training data may not represent real cancellation behaviour.
- Precision is relatively low, so many flagged orders will not cancel.
- Small high-risk groups can have unstable observed rates.
- Model probabilities are estimates, not guarantees.
- Performance and fairness can change with business conditions.

## 10. Human Oversight

Use the documented low, medium and high risk bands to prioritize
support review.

A human reviewer must consider operational context before action.
No customer should be penalized solely because of a model prediction.

## 11. Monitoring

Monitor:
- PR-AUC, precision and recall.
- False-positive and false-negative rates.
- City-wise fairness metrics.
- Prediction drift and data quality.
- Threshold performance and business costs.

## 12. Artifacts

- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`
- `models/cancel_mlp.pt`
