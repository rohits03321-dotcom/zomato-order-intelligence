# Model Card — Delivery ETA Prediction

## 1. Model Overview

- Model name: Zomato Delivery ETA Predictor
- Model type: Lasso Regression
- Saved artifact: `models/eta_pipeline.joblib`
- Framework: scikit-learn
- Task: Regression
- Target: `delivery_time_min`

## 2. Intended Use

Estimate delivery time in minutes to support order tracking,
customer communication and delivery operations.

This model provides an estimate, not a guaranteed delivery time.

## 3. Training and Evaluation Data

- Dataset: Synthetic Zomato-style order data.
- Training rows: 9,568
- Held-out test rows: 2,392
- Train/test split: Stratified split using random_state=42.
- Target variable: Delivery time in minutes.

## 4. Model Pipeline

The saved pipeline contains:
1. Feature engineering using a FunctionTransformer.
2. Preprocessing using a ColumnTransformer.
3. Lasso regression.

Engineered features include order timing, peak-hour indicators,
cyclical hour features, restaurant frequency, rain indicators,
distance-rain interaction and distance bands.

Numerical and categorical features are processed through the
saved preprocessing pipeline.

## 5. Test Performance

| Metric | Test result |
|---|---:|
| RMSE | 4.917569 minutes |
| MAE | 3.531708 minutes |
| R-squared | 0.888834 |

The test RMSE indicates an average squared-error-based deviation
of approximately 4.92 minutes. MAE is approximately 3.53 minutes.

## 6. Important Feature Availability Assumptions

Features such as preparation time and rider load are retained
under the assumption that they are available when the ETA is
generated. Production deployment must verify their availability
at prediction time.

## 7. Limitations

- Training data is synthetic and may not represent real-world traffic,
  restaurant operations or customer behaviour.
- Performance may change across cities, weather conditions and
  peak-hour periods.
- Unexpected disruptions may produce large ETA errors.
- Predictions should be updated when reliable operational information
  becomes available.

## 8. Monitoring

Monitor:
- ETA RMSE and MAE over time.
- Error distribution by city and distance band.
- Feature drift using the Part E drift detection report.
- Missing input features and prediction latency.

## 9. Ethical Use

- Use estimates to inform customers, not to penalize delivery partners.
- Avoid presenting estimates as guaranteed delivery times.
- Investigate systematic prediction errors across locations.
- Keep a human support channel available for delayed orders.

## 10. Artifact

`models/eta_pipeline.joblib`
