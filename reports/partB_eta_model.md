# Part B — Predictive Modelling

## Stage 1 — Delivery-Time (ETA) Regression Model

### Task 1: Problem Framing and Baseline

**Business objective:** Show customers a delivery-time estimate they can trust.

**ML problem:** Predict the delivery time for each order using order and restaurant information.

- **Target variable:** `delivery_time_min`
- **Problem type:** Supervised Regression
- **Success metric:** Root Mean Squared Error (RMSE), measured in minutes.
- **Baseline model:** Predict the mean delivery time from the training set for every test order.

#### Dataset split

| Dataset | Rows | Columns |
|---|---:|---:|
| Training | 9,568 | 17 |
| Test | 2,392 | 17 |

#### Baseline results

| Metric | Value |
|---|---:|
| Training-set mean delivery time | 53.9166 minutes |
| Baseline test RMSE | 14.7496 minutes |
| Required improvement | 30% |
| Maximum target test RMSE | 10.3247 minutes |

The baseline predicts 53.9166 minutes for every test order. Its test RMSE is 14.7496 minutes.

**Success criterion:** The final selected model must achieve a test RMSE of 10.3247 minutes or lower, representing at least a 30% reduction relative to the baseline.

The baseline test RMSE is reported only for comparison. It is not used for model selection or tuning. The test set will be reserved for final evaluation after model choices have been made.

### Task 2: Feature Engineering and Leakage Control

#### Feature Engineering

The `build_features()` function performs the following operations:

1. Joins restaurant information from `restaurants.csv`.
2. Extracts the order hour from `order_ts`.
3. Creates `is_peak_hour` for orders between 7 PM and 9 PM, inclusive.
4. Encodes the hour using sine and cosine transformations.
5. Frequency-encodes `restaurant_id` using counts calculated from the training set.
6. Creates a rain indicator and a `distance_rain_interaction` feature.
7. Creates distance bands: short (up to 3 km), medium (3–7 km), and long (above 7 km).

The frequency dictionary contains 240 restaurants. It is stored inside the pipeline's `FunctionTransformer`, so the same training-derived counts are reused during prediction.

#### Preprocessing

| Feature type | Processing |
|---|---|
| Numeric | Median imputation followed by StandardScaler |
| Categorical | Most-frequent imputation followed by OneHotEncoder |
| Linear models | OneHotEncoder with `drop="first"` |
| Unknown categories | `handle_unknown="ignore"` |

All preprocessing transformations are fitted within the model pipeline using training data.

#### Linear Design Matrix Rank Check

| Check | Result |
|---|---:|
| Preprocessed feature columns | 31 |
| Columns including intercept | 32 |
| Calculated matrix rank | 32 |
| Full column rank | Yes |

The linear design matrix has full column rank, so the intercept and encoded features are linearly independent in this training-data diagnostic.

#### Leakage Register

| Original column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier |
| customer_id | Excluded | Customer identifier; no historical customer features are constructed |
| restaurant_id | Transformed | Used for training-set frequency encoding |
| order_ts | Transformed | Used to derive hour and cyclical time features |
| city | Included | Order location |
| items | Included | Number of items |
| order_value_inr | Included | Order value |
| distance_km | Included | Delivery distance |
| prep_time_min | Included | Assumed to be an order-time preparation estimate |
| rider_load | Included | Assumed to represent current rider workload at order time |
| weather | Included | Weather conditions |
| payment_mode | Included | Payment information |
| promo_used | Included | Promotion indicator |
| delivery_time_min | Excluded | Prediction target |
| cancelled | Excluded | Post-order outcome |
| refund_issued | Excluded | Post-order outcome |

**Availability assumptions:** `prep_time_min` and `rider_load` are retained under the assumption that their values are available when the ETA is displayed. Actual production deployment must verify that these are order-time values, not measurements recorded after delivery operations have progressed.

The `is_value_outlier` column was added during Part A auditing. It is not an original column of `orders.csv` and is not used as a model feature.


### Task 2: Feature Engineering and Leakage Control

#### Feature Engineering

The `build_features()` function performs the following operations:

1. Joins restaurant information from `restaurants.csv`.
2. Extracts the order hour from `order_ts`.
3. Creates `is_peak_hour` for orders between 7 PM and 9 PM, inclusive.
4. Encodes the hour using sine and cosine transformations.
5. Frequency-encodes `restaurant_id` using counts calculated from the training set.
6. Creates a rain indicator and a `distance_rain_interaction` feature.
7. Creates distance bands: short (up to 3 km), medium (3–7 km), and long (above 7 km).

The frequency dictionary contains 240 restaurants. It is stored inside the pipeline's `FunctionTransformer`, so the same training-derived counts are reused during prediction.

#### Preprocessing

| Feature type | Processing |
|---|---|
| Numeric | Median imputation followed by StandardScaler |
| Categorical | Most-frequent imputation followed by OneHotEncoder |
| Linear models | OneHotEncoder with `drop="first"` |
| Unknown categories | `handle_unknown="ignore"` |

All preprocessing transformations are fitted within the model pipeline using training data.

#### Linear Design Matrix Rank Check

| Check | Result |
|---|---:|
| Preprocessed feature columns | 31 |
| Columns including intercept | 32 |
| Calculated matrix rank | 32 |
| Full column rank | Yes |

The linear design matrix has full column rank, so the intercept and encoded features are linearly independent in this training-data diagnostic.

#### Leakage Register

| Original column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier |
| customer_id | Excluded | Customer identifier; no historical customer features are constructed |
| restaurant_id | Transformed | Used for training-set frequency encoding |
| order_ts | Transformed | Used to derive hour and cyclical time features |
| city | Included | Order location |
| items | Included | Number of items |
| order_value_inr | Included | Order value |
| distance_km | Included | Delivery distance |
| prep_time_min | Included | Assumed to be an order-time preparation estimate |
| rider_load | Included | Assumed to represent current rider workload at order time |
| weather | Included | Weather conditions |
| payment_mode | Included | Payment information |
| promo_used | Included | Promotion indicator |
| delivery_time_min | Excluded | Prediction target |
| cancelled | Excluded | Post-order outcome |
| refund_issued | Excluded | Post-order outcome |

**Availability assumptions:** `prep_time_min` and `rider_load` are retained under the assumption that their values are available when the ETA is displayed. Actual production deployment must verify that these are order-time values, not measurements recorded after delivery operations have progressed.

The `is_value_outlier` column was added during Part A auditing. It is not an original column of `orders.csv` and is not used as a model feature.


### Task 3: Linear Regression and KNN Regression

#### Cross-Validation Setup

Both models were evaluated using 5-fold cross-validation on the ETA training portion (7,654 rows).

- Cross-validation: 5 folds
- Shuffling: Enabled
- Random state: 42
- Scoring metric: Negative Root Mean Squared Error (converted to positive RMSE)
- KNN candidates: Odd values from 3 to 31

#### Linear Regression Results

| Fold | RMSE (minutes) |
|---|---:|
| 1 | 4.9476 |
| 2 | 4.7525 |
| 3 | 4.7937 |
| 4 | 4.5964 |
| 5 | 4.9462 |
| **Mean** | **4.8073** |
| **Standard deviation** | **0.1316** |

#### KNN Regression Results

| k | Mean CV RMSE | Std CV RMSE |
|---:|---:|---:|
| 3 | 7.7195 | 0.1798 |
| 5 | 7.2816 | 0.1617 |
| 7 | 7.1458 | 0.1826 |
| 9 | 7.0848 | 0.1691 |
| 11 | 7.0435 | 0.2007 |
| 13 | 7.0460 | 0.1966 |
| 15 | 7.0687 | 0.1800 |
| 17 | 7.0929 | 0.1892 |
| 19 | 7.0976 | 0.1986 |
| 21 | 7.1135 | 0.1914 |
| 23 | 7.1360 | 0.1867 |
| 25 | 7.1538 | 0.1839 |
| 27 | 7.1682 | 0.1873 |
| 29 | 7.1978 | 0.1908 |
| 31 | 7.2178 | 0.1883 |

The best KNN configuration was k = 11, with a mean CV RMSE of 7.0435 minutes.

#### Model Comparison

| Model | Mean CV RMSE | Std CV RMSE |
|---|---:|---:|
| Linear Regression | 4.8073 | 0.1316 |
| KNN (k=11) | 7.0435 | 0.2007 |

Linear Regression achieved approximately 31.7% lower mean CV RMSE than the best KNN configuration. Therefore, Linear Regression performed better in this comparison.

#### Top 3 Linear Regression Coefficients

The Linear Regression pipeline was fitted on the ETA training portion only. Coefficients were ranked by absolute magnitude.

| Feature | Coefficient |
|---|---:|
| Heavy rain | +14.2445 |
| Distance (standardized) | +11.0706 |
| Rain | +6.0961 |

Interpretation:

1. Heavy rain: Compared with the baseline clear-weather category, heavy rain is associated with approximately 14.24 additional predicted minutes.
2. Distance: A one-standard-deviation increase in standardized distance is associated with approximately 11.07 additional predicted minutes.
3. Rain: Compared with clear weather, rain is associated with approximately 6.10 additional predicted minutes.

These are model associations, not proof of causal effects. Numeric coefficients are interpreted on the standardized feature scale, while one-hot coefficients represent differences from their omitted baseline category.

**Task 3 conclusion:** Linear Regression is the better-performing model among the two evaluated models based on training cross-validation RMSE. Final model selection will also consider the remaining model families and validation results.


## Task 4 — Ridge, Lasso and ElasticNet

### Regularization setup

Three linear regularization models were evaluated using 5-fold cross-validation on the ETA training portion.

- Ridge Regression
- Lasso Regression
- ElasticNet Regression (`l1_ratio=0.5`)

The alpha grid contained nine logarithmically spaced values from `0.0001` to `10000`.

### Cross-validation results

| Model | Best alpha | Mean CV RMSE | Std CV RMSE |
|---|---:|---:|---:|
| Ridge | 1.000 | 4.807223 | 0.131839 |
| Lasso | 0.010 | 4.803542 | 0.130733 |
| ElasticNet | 0.001 | 4.806779 | 0.132191 |

Lasso achieved the lowest mean CV RMSE of 4.803542 minutes. However, the differences between all three models were very small, indicating similar predictive performance.

### Lasso coefficient analysis

Lasso produced exactly zero coefficients for 7 out of 31 features:

1. `num__hour`
2. `cat__city_Mumbai`
3. `cat__city_Pune`
4. `cat__payment_mode_cod`
5. `cat__cuisine_Desserts`
6. `cat__cuisine_North Indian`
7. `cat__cuisine_Pizza`

### Why Lasso produces zero coefficients

Lasso uses L1 regularization, which can shrink some coefficients exactly to zero. This creates a sparse model and performs a form of feature selection.

Ridge uses L2 regularization. It shrinks coefficients toward zero but generally does not make them exactly zero.

### Task 4 conclusion

Lasso was the best regularized model according to mean cross-validation RMSE, with a selected alpha of 0.01. It also removed 7 features by assigning them zero coefficients. The final model selection will consider the remaining validation and experiment results before evaluating the test set.


## Task 5 — Random Forest and XGBoost

### Random Forest with Out-of-Bag evaluation

A Random Forest Regressor was trained using 200 trees, bootstrap sampling, and OOB evaluation.

| Metric | Result |
|---|---:|
| OOB R² | 0.8691 |
| Validation R² | 0.8667 |
| Validation RMSE | 5.2234 minutes |

The OOB R² and validation R² are close, with a difference of 0.0024. This indicates consistent performance between the OOB estimate and the separate validation set.

### XGBoost with Early Stopping

XGBoost was trained with a maximum of 1,000 boosting rounds and early stopping after 30 rounds without validation improvement.

| Metric | Result |
|---|---:|
| Best iteration | 240 |
| Best validation RMSE | 4.9270 minutes |
| Validation R² | 0.8814 |
| Validation RMSE | 4.9270 minutes |

Early stopping identified iteration 240 as the best boosting iteration based on validation RMSE.

### Random Forest Feature Importance

#### Top 5 impurity-based importance

| Feature | Importance |
|---|---:|
| num__distance_km | 0.510590 |
| num__prep_time_min | 0.134767 |
| cat__distance_band_long | 0.069428 |
| num__distance_rain_interaction | 0.056812 |
| cat__distance_band_short | 0.033450 |

#### Top 5 permutation importance

Permutation importance was calculated on the validation data using 10 repeats. Values represent the mean increase in RMSE after shuffling each feature.

| Feature | Mean RMSE Increase | Std |
|---|---:|---:|
| num__distance_km | 8.134487 | 0.112305 |
| num__prep_time_min | 2.918651 | 0.102423 |
| num__distance_rain_interaction | 1.344809 | 0.052083 |
| num__rider_load | 0.751084 | 0.044586 |
| num__is_peak_hour | 0.629213 | 0.043643 |

### Why the two importance methods differ

Impurity importance measures how much features contribute to tree-split improvements during training. Permutation importance measures how much validation RMSE increases when a feature is shuffled.

The rankings can differ because of correlated features and differences in how the two methods measure importance. Both methods identify distance and preparation time as important ETA prediction features.

### Random Forest vs XGBoost comparison

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| OOB R² | 0.8691 | Not applicable |
| Validation R² | 0.8667 | 0.8814 |
| Validation RMSE | 5.2234 | 4.9270 |

XGBoost achieved a lower validation RMSE than Random Forest by approximately 0.2964 minutes, or 5.67%.

### Task 5 conclusion

XGBoost performed better than Random Forest on the current validation split. Distance and preparation time were the strongest features across both Random Forest importance methods. Final model selection will consider the remaining experiments and validation results before the final test evaluation.

## Task 6 — Model Search and Experiment Tracking

### Search Protocol

Two model families were tuned using cross-validation on the training data:

1. **Ridge Regression:** Exhaustive GridSearchCV with 6 alpha configurations.
2. **Random Forest Regression:** RandomizedSearchCV with 20 sampled hyperparameter configurations.

Both searches used 5-fold cross-validation. The fixed ETA validation split was used to calculate validation RMSE for each experiment. The test set was not used during model search or hyperparameter selection.

### Best Configurations

| Model | Best Run | Best Parameters | Mean CV RMSE | CV Std | Validation RMSE |
|---|---|---|---:|---:|---:|
| Ridge | Ridge_04 | alpha = 1 | 4.807223 | 0.131839 | 4.786741 |
| Random Forest | RandomForest_19 | max_depth=16, max_features=0.8856, min_samples_leaf=2, min_samples_split=8, n_estimators=19 | 5.441391 | 0.108991 | 5.356718 |

Ridge achieved the lowest cross-validation RMSE among the searched configurations. Ridge_05 (alpha = 10) had a slightly lower validation RMSE of 4.784408, but Ridge_04 was retained as the best Ridge configuration based on cross-validation RMSE.

### Experiment Log

All 26 experiment records were saved to:

`experiments/experiment_log.csv`

| Model | Number of Experiments |
|---|---:|
| Ridge | 6 |
| Random Forest | 20 |
| **Total** | **26** |

The experiment log contains the following columns:

`run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes`

The SHA256 hash of `data/train.csv` was recorded as the data version:

`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

Validation checks confirmed:
- Exactly 26 experiment records.
- 6 Ridge and 20 Random Forest experiments.
- One consistent 64-character SHA256 hash.
- No missing validation RMSE values.
- Test RMSE, MAE and R² remain blank during model search.

Final test metrics will be recorded only after selecting the final model, in a single `FINAL` experiment-log row.

## Task 7 — Final Test Evaluation and Residual Analysis

### 7.1 Final Model Selection

Lasso Regression with `alpha = 0.01` was selected based on its lowest mean cross-validation RMSE among the evaluated regularized linear models.

The selected model was refitted on the complete training dataset before performing the final evaluation on the untouched test dataset.

### 7.2 Final Test Performance

| Metric | Value |
|---|---:|
| Final Model | Lasso Regression |
| Selected Alpha | 0.01 |
| Training CV RMSE | 4.803542 |
| Training CV RMSE Std | 0.130733 |
| Validation RMSE | 4.7789 minutes |
| Baseline Test RMSE | 14.7496 minutes |
| Final Test RMSE | 4.9176 minutes |
| Final Test MAE | 3.5317 minutes |
| Final Test R² | 0.8888 |
| RMSE Improvement | 66.66% |

**Success Criterion:**

The required improvement was 30% over the baseline RMSE.

- Baseline RMSE = 14.7496 minutes
- Maximum allowed final RMSE = 10.3247 minutes
- Achieved final RMSE = 4.9176 minutes
- Actual improvement = 66.66%

The final model successfully exceeds the required 30% improvement criterion.

### 7.3 Residual Analysis

Residuals were calculated as:

`Residual = Actual Delivery Time - Predicted Delivery Time`

| Metric | Value |
|---|---:|
| Residual Mean | -0.0450 minutes |
| Residual Standard Deviation | 4.9174 minutes |

The residual mean is very close to zero, indicating that the model has very little overall systematic prediction bias.

### 7.4 City-wise Test RMSE

| City | Number of Orders | RMSE (Minutes) | Residual Std |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.6188 | 4.6186 |
| Delhi | 450 | 4.7394 | 4.7382 |
| Hyderabad | 426 | 4.9281 | 4.9279 |
| Mumbai | 525 | 4.8216 | 4.8215 |
| Pune | 473 | 5.4666 | 5.4540 |

**Observation:**

- Bengaluru has the lowest city-wise RMSE of 4.6188 minutes.
- Pune has the highest city-wise RMSE of 5.4666 minutes.
- The model performs reasonably consistently across all five cities, although Pune has comparatively higher prediction error.

### 7.5 Distance-band-wise Test RMSE

Distance bands were defined using the following thresholds:

- Short: Distance <= 3 km
- Medium: 3 km < Distance <= 7 km
- Long: Distance > 7 km
- Distance Missing: Orders with missing distance values.

| Distance Band | Number of Orders | RMSE (Minutes) | Residual Std |
|---|---:|---:|---:|
| Short | 950 | 3.5893 | 3.5893 |
| Medium | 1021 | 4.1990 | 4.1910 |
| Long | 330 | 5.5860 | 5.5794 |
| Distance Missing | 91 | 13.7905 | 13.7618 |

**Observations:**

- Short-distance orders have the lowest RMSE of 3.5893 minutes.
- Medium-distance orders have an RMSE of 4.1990 minutes.
- Long-distance orders have a higher RMSE of 5.5860 minutes.
- Orders with missing distance information have the highest RMSE of 13.7905 minutes.

The results indicate that prediction error generally increases as delivery distance increases. Missing-distance orders are the least reliable segment.

### 7.6 Business Interpretation

The final model achieves a test MAE of approximately 3.53 minutes, meaning its predictions differ from actual delivery times by about 3.53 minutes on average.

The test R² of 0.8888 indicates that the model explains approximately 88.88% of the variation in delivery times in the test dataset.

From a business perspective, reliable ETA predictions can help customers plan their orders and improve delivery-time communication.

However, orders with missing distance information require special attention because their prediction errors are substantially higher.

### 7.7 Model Limitations

1. **Missing Distance Information:** The 91 orders with missing distance values have a high RMSE of 13.7905 minutes. Improving distance data collection could help reduce prediction errors for this segment.

2. **City-level Variation:** Pune has the highest city-wise RMSE of 5.4666 minutes, suggesting that certain city-specific delivery conditions may not be fully captured by the current features.

The overall model performance is strong, but these segment-level limitations should be considered before production deployment.

### 7.8 Saved Error Analysis Files

The following CSV files were generated successfully:

- `reports/partB_eta_city_rmse.csv`
- `reports/partB_eta_distance_rmse.csv`

These files contain city-wise and distance-band-wise test error analysis.

**Task 7 Status: Completed.**

## Task 8 — Save and Verify Final ETA Pipeline

### 8.1 Model Saving

The final selected ETA model, Lasso Regression with `alpha = 0.01`, was saved as a complete Scikit-learn pipeline using Joblib.

**Saved Model Path:**

`models/eta_pipeline.joblib`

### 8.2 Model File Details

| Property | Value |
|---|---|
| Model File | `eta_pipeline.joblib` |
| File Size | 0.0036 MB |
| Maximum Allowed Size | 25 MB |
| SHA256 Hash | `2307b72b2263f7fd02127f11e17031e2073ff97b4c23fb46abe3ae6decbf96ba` |

The saved model is well below the required 25 MB file-size limit.

### 8.3 Pipeline Loading and Prediction Verification

The saved pipeline was successfully loaded again using `joblib.load()`.

Five sample orders from `data/test.csv` were passed through the loaded pipeline.

| Test Order | Predicted Delivery Time |
|---|---:|
| 1 | 49.6975 minutes |
| 2 | 57.1108 minutes |
| 3 | 58.9497 minutes |
| 4 | 35.2900 minutes |
| 5 | 58.5068 minutes |

The predictions from the reloaded pipeline were compared with predictions from the original fitted pipeline.

`np.allclose()` verification passed with a tolerance of `1e-10`.

### 8.4 Verification Results

| Verification | Result |
|---|---|
| Pipeline saved successfully | PASS |
| Saved pipeline loaded successfully | PASS |
| Five sample predictions generated | PASS |
| Loaded predictions match original predictions | PASS |
| Model file below 25 MB | PASS |

**Security Note:** Joblib model files can execute arbitrary code during loading. Therefore, only load model files from trusted sources.

**Task 8 Status: Completed.**