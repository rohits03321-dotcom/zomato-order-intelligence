# Part B — Stage 2: Cancellation Risk Classification

## Task 9 — Framing and Imbalance Diagnostics

### 9.1 Problem Definition

The objective is to predict whether an order will be cancelled at order time.

- **Positive class (1):** Cancelled order.
- **Negative class (0):** Not cancelled order.

Cancellation is a rare event, occurring in approximately one out of every fifteen orders. Therefore, class imbalance must be considered while evaluating the classifier.

### 9.2 Training and Test Class Distribution

| Class | Training Orders | Test Orders |
|---|---:|---:|
| Not Cancelled (0) | 8,942 | 2,235 |
| Cancelled (1) | 626 | 157 |
| **Total** | **9,568** | **2,392** |

| Dataset | Cancellation Rate |
|---|---:|
| Training | 6.54% |
| Test | 6.56% |

The training and test sets have very similar cancellation rates, indicating that the class distribution is reasonably consistent across both splits.

### 9.3 Never-Cancelled Dummy Classifier

A dummy classifier was trained using the strategy of always predicting class 0 (not cancelled).

| Metric | Value |
|---|---:|
| Dummy Test Accuracy | 0.9344 |
| Dummy Test Accuracy (%) | 93.44% |

Although the dummy classifier achieves 93.44% accuracy, it fails to identify any cancelled orders.

### 9.4 No-Skill Precision-Recall AUC

The no-skill PR AUC is equal to the positive class rate.

| Metric | Value |
|---|---:|
| Test Positive Class Rate | 0.0656 |
| No-Skill Test PR AUC | 0.0656 |

This value represents the baseline PR AUC that a classifier without useful ranking ability would achieve.

### 9.5 Why Accuracy and ROC-AUC Are Not Preferred Headline Metrics

Accuracy can appear very high when a classifier predicts only the majority class, even if it completely misses cancelled orders.

ROC-AUC can hide poor performance on a rare positive class, whereas PR AUC focuses directly on precision and recall for cancelled orders and is therefore more informative for this problem.

### 9.6 Verification

The following checks passed:

- Dummy accuracy matched the proportion of non-cancelled test orders.
- No-skill PR AUC matched the positive class rate.
- Both baseline calculations were verified programmatically.

**Task 9 Status: Completed.**

## Task 10 — Leakage Audit with Evidence

### 10.1 Intentionally Leaky Logistic Regression

An intentionally leaky Logistic Regression model was trained using two features:

- `refund_issued`
- `delivery_time_min`

The model was evaluated on the test set using ROC-AUC.

| Metric | Value |
|---|---:|
| Model | Logistic Regression |
| Features | `refund_issued`, `delivery_time_min` |
| Test ROC-AUC | **0.997499** |

The extremely high ROC-AUC demonstrates how information from after the order event can make a model appear unusually effective.

### 10.2 Why These Features Cause Leakage

- **`delivery_time_min`:** The actual delivery time is only known after the delivery process. It cannot be used to predict cancellation when an order is first placed.
- **`refund_issued`:** Refund information is generated as a consequence of an order outcome and is not available at initial order time.

Therefore, both columns are excluded from all subsequent cancellation models.

### 10.3 Updated Leakage Register

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Excluded | Unique order identifier; no useful generalizable predictive information. |
| `customer_id` | Excluded | Identifier; no customer-history features are being constructed. |
| `restaurant_id` | Used for derived feature only | Used to calculate training-set restaurant frequency; raw identifier is not directly included. |
| `order_ts` | Used for derived features only | Used to extract hour and cyclical time features. |
| `delivery_time_min` | Excluded | Actual outcome information unavailable at order time; target for ETA regression and leakage for cancellation prediction. |
| `cancelled` | Excluded from features | This is the prediction target. |
| `refund_issued` | Excluded | Post-order outcome information unavailable at order time. |
| `is_value_outlier` | Excluded | Part A audit flag; not an order-time predictive feature. |

### 10.4 Order-Time Availability Assumptions

The following two features are retained under the same assumptions used in Stage 1:

- `prep_time_min`: Assumed to represent an estimated preparation-time value available when the ETA is displayed.
- `rider_load`: Assumed to represent the rider workload available at prediction time.

Their actual availability in a production ordering system must be verified before deployment.

### 10.5 Leak-Free Feature Configuration

The subsequent cancellation models use:

- 15 numeric features.
- 5 categorical features.
- 20 selected features in total.

Logistic Regression uses one-hot encoding with `drop="first"`, while tree-based models use full one-hot encoding.

The intentionally leaky model is used only as a demonstration and is not used for subsequent model selection or evaluation.

**Task 10 Status: Completed.**

## Task 11 — Logistic Regression

### 11.1 Default Logistic Regression

A Logistic Regression model with default class weights was trained using the leak-free feature set. Predictions were evaluated on the test set using the default probability threshold of 0.5.

**Confusion Matrix:**

| Actual / Predicted | Not Cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Not Cancelled (0) | 2,229 | 6 |
| Cancelled (1) | 144 | 13 |

| Metric | Value |
|---|---:|
| True Negatives (TN) | 2,229 |
| False Positives (FP) | 6 |
| False Negatives (FN) | 144 |
| True Positives (TP) | 13 |
| Precision | 0.684211 |
| Recall | 0.082803 |
| F1 Score | 0.147727 |

The default model has high precision but very low recall. It identifies only a small fraction of cancelled orders.

### 11.2 Class-Weighted Logistic Regression

A second Logistic Regression model was trained using `class_weight="balanced"` to give greater importance to the minority cancellation class.

**Confusion Matrix:**

| Actual / Predicted | Not Cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Not Cancelled (0) | 1,654 | 581 |
| Cancelled (1) | 41 | 116 |

| Metric | Value |
|---|---:|
| True Negatives (TN) | 1,654 |
| False Positives (FP) | 581 |
| False Negatives (FN) | 41 |
| True Positives (TP) | 116 |
| Precision | 0.166428 |
| Recall

## Task 12 — Five-Approach Cross-Validation Comparison

### 12.1 Cross-Validation Protocol

Five classification approaches were compared using stratified 5-fold cross-validation on the training dataset.

The same folds were used for all five approaches.

| Configuration | Value |
|---|---|
| Cross-validation | StratifiedKFold |
| Number of folds | 5 |
| Shuffle | True |
| Random state | 42 |
| Training samples | 9,568 |
| Negative samples | 8,942 |
| Positive samples | 626 |

The XGBoost class imbalance parameter was calculated as:

`scale_pos_weight = 8942 / 626 = 14.284345`

### 12.2 Approaches Evaluated

The following five approaches were compared:

1. Default Logistic Regression.
2. Logistic Regression with `class_weight="balanced"`.
3. Logistic Regression with SMOTE oversampling.
4. Random Forest with balanced class weights.
5. XGBoost with `scale_pos_weight=14.284345`.

SMOTE was implemented using `imblearn.pipeline.Pipeline`. Therefore, oversampling was performed only inside each training fold. Validation folds and the test set were never oversampled.

### 12.3 Cross-Validation Results

| Approach | Precision | Recall | F1 | Mean PR AUC | PR AUC Std | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.505207 | 0.049486 | 0.089602 | **0.262533** | 0.038457 | 0.779721 |
| XGBoost | 0.184052 | 0.567162 | 0.277787 | 0.251884 | 0.024039 | 0.770061 |
| Logistic Regression + SMOTE | 0.155631 | 0.691810 | 0.254030 | 0.250323 | 0.032541 | 0.775377 |
| Balanced Logistic Regression | 0.152526 | 0.682159 | 0.249220 | 0.249559 | 0.032785 | 0.777249 |
| Balanced Random Forest | 0.443195 | 0.089473 | 0.147885 | 0.227929 | 0.023188 | 0.757576 |

### 12.4 Best Model Selection

Default Logistic Regression achieved the highest mean cross-validated PR AUC of **0.262533**.

Therefore, it was selected as the best approach according to the assignment's specified selection criterion: highest mean cross-validated PR AUC.

### 12.5 Near-Tie Analysis

The difference between the top two approaches was:

`0.262533 - 0.251884 = 0.010649`

The best model's fold standard deviation was 0.038457.

Since the difference of 0.010649 is smaller than the fold standard deviation of 0.038457, the top two approaches are considered a near-tie.

Although XGBoost achieved a higher F1 score of 0.277787, Default Logistic Regression was retained because the required selection criterion is mean cross-validated PR AUC.

### 12.6 Interpretation

Default Logistic Regression provides the highest mean PR AUC and precision among the evaluated approaches, but its recall is very low at 0.049486.

XGBoost and SMOTE-based Logistic Regression identify more cancelled orders, although their mean PR AUC values are slightly lower.

This comparison demonstrates the trade-off between identifying cancelled orders and avoiding unnecessary false-positive alerts.

### 12.7 Saved Results

The complete five-approach comparison was saved to:

`reports/partB_cancel_cv_comparison.csv`

**Task 12 Status: Completed.**

## Task 13 — Interpretable Decision Tree and Pruning

### 1. Objective

The objective was to compare an unrestricted Decision Tree with a pruned Decision Tree for cancellation-risk prediction.

Both models used the Gini impurity criterion. Average Precision (PR AUC) was used to evaluate performance because the cancellation dataset is highly imbalanced.

### 2. Unpruned Decision Tree

Configuration:
- Criterion: Gini
- Maximum depth: Unlimited
- Random state: 42

| Metric | Result |
|---|---:|
| Training PR AUC | 1.000000 |
| Test PR AUC | 0.078916 |
| Train-Test Gap | 0.921084 |

The unpruned tree achieved perfect training PR AUC but performed poorly on the test set. The large train-test gap indicates severe overfitting.

### 3. Manual Root Gini Impurity Verification

Training class counts:

- Negative orders: 8,942
- Positive orders: 626

The manual Gini impurity was calculated using:

\[
Gini = 1-\sum_i p_i^2
\]

| Verification | Value |
|---|---:|
| Manual Root Gini | 0.122291609574 |
| Library Root Gini | 0.122291609574 |
| Absolute Difference | 0.000000000000 |

**Verification Status: PASS**

The manually calculated root Gini impurity matched the Scikit-learn tree's root impurity within the required tolerance of \(10^{-9}\).

### 4. Pruned Decision Tree

Configuration:
- Criterion: Gini
- Maximum depth: 4
- Minimum samples per leaf: 30
- Random state: 42

| Metric | Result |
|---|---:|
| Training PR AUC | 0.213571 |
| Test PR AUC | 0.210186 |
| Train-Test Gap | 0.003386 |

Pruning substantially reduced the train-test gap from 0.921084 to 0.003386.

The pruned tree achieved a much lower training PR AUC but improved generalization compared with the unrestricted tree.

### 5. Model Comparison

| Tree | Training PR AUC | Test PR AUC | Train-Test Gap |
|---|---:|---:|---:|
| Unpruned | 1.000000 | 0.078916 | 0.921084

## Task 14 — Cost-Sensitive Threshold Optimization

### 1. Objective

The objective was to select a classification threshold that minimizes business cost rather than relying on the default probability threshold of 0.50.

The business costs were defined as:

- False Negative (FN): ₹120 per order.
- False Positive (FP): ₹15 per order.

Expected cost per order:

\[
Cost = \frac{120 \times FN + 15 \times FP}{N}
\]

Cost per 1,000 orders:

\[
Cost_{1000} = Cost \times 1000
\]

### 2. Out-of-Fold Probability Generation

A 5-fold StratifiedKFold cross-validation strategy was used with:

- Number of folds: 5
- Shuffle: True
- Random state: 42
- Model: Logistic Regression
- Training observations: 9,568

Each training observation received a probability prediction from a model that had not been trained on that observation.

Restaurant frequency features were calculated separately within each fold's training portion to avoid validation-fold information leakage.

| Metric | Result |
|---|---:|
| OOF PR AUC | 0.252168 |
| Completed folds | 5 |
| OOF predictions generated | 9,568 |

OOF probability generation completed successfully.

### 3. Threshold Optimization

Thresholds from 0.05 to 0.95 were evaluated using a step size of 0.01.

The threshold was selected exclusively using training-set OOF predictions.

| Metric | Result |
|---|---:|
| Selected threshold | 0.10 |
| Minimum OOF cost per 1,000 orders | ₹5,632.84 |

The threshold of 0.10 produced the lowest estimated business cost among the evaluated thresholds.

### 4. Test Evaluation at Optimized Threshold

The final Logistic Regression pipeline was fitted on the complete training dataset.

The selected threshold of 0.10 was then applied to test probabilities.

Confusion Matrix:

| Actual / Predicted | No Cancellation | Cancellation |
|---|---:|---:|
| No Cancellation | 1,895 | 340 |
| Cancellation | 63 | 94 |

| Metric | Result |
|---|---:|
| Threshold | 0.10 |
| True Negatives | 1,895 |
| False Positives | 340 |
| False Negatives | 63 |
| True Positives | 94 |
| Precision | 0.216590 |
| Recall | 0.598726 |
| Cost per 1,000 orders | ₹5,292.64 |

### 5. Comparison with Default Threshold

The default threshold of 0.50 was evaluated on the same test probabilities.

Confusion Matrix:

| Actual / Predicted | No Cancellation | Cancellation |
|---|---:|---:|
| No Cancellation | 2,229 | 6 |
| Cancellation | 144 | 13 |

| Metric | Optimized Threshold 0.10 | Default Threshold 0.50 |
|---|---:|---:|
| Precision | 0.216590 | 0.684211 |
| Recall | 0.598726 | 0.082803 |
| False Positives | 340 | 6 |
| False Negatives | 63 | 144 |
| Cost per 1,000 orders | ₹5,292.64 | ₹7,261.71 |

### 6. Business Cost Improvement

The optimized threshold reduced test business cost by approximately 27.12% compared with the default threshold.

\[
Cost\ Reduction =
\frac{7261.71-5292.64}{7261.71}\times100
\]

\[
Cost\ Reduction \approx 27.12\%
\]

The optimized threshold increased recall from 8.28% to 59.87%, identifying substantially more cancellation-risk orders.

However, precision decreased because more non-cancelled orders were flagged as potential cancellations.

This trade-off is reasonable under the defined business costs because missing a cancellation costs ₹120, while a false alarm costs ₹15.

### 7. Saved Threshold Configuration

The selected threshold was saved to:

`models/cancel_threshold.json`

Configuration includes:
- Model: Logistic Regression
- Selected threshold: 0.10
- Selection method: 5-fold stratified out-of-fold predictions
- Random state: 42
- False Negative cost: ₹120
- False Positive cost: ₹15

### 8. Conclusion

Cost-sensitive threshold optimization demonstrated that the default 0.50 threshold was not suitable for the defined business-cost structure.

The optimized threshold of 0.10 reduced test cost per 1,000 orders from ₹7,261.71 to ₹5,292.64 while substantially improving cancellation recall.

The threshold was selected using training-only OOF predictions, and the test set was used only for final evaluation.

**Output file:** `models/cancel_threshold.json`

## Task 15 — SHAP Explainability

### 1. Objective

The objective was to interpret the cancellation-risk model using SHAP (SHapley Additive exPlanations).

Since Logistic Regression achieved the highest mean cross-validation PR AUC in Task 12, it remains the selected final model candidate.

XGBoost was fitted separately for this task to use TreeExplainer and obtain interpretable feature contributions.

### 2. SHAP Model Configuration

- Model: XGBoost Classifier
- Number of estimators: 200
- Maximum depth: 4
- Learning rate: 0.05
- Subsample: 0.8
- Column sampling: 0.8
- Scale positive class weight: Training negative-to-positive ratio
- Random state: 42

The transformed test dataset contained 2,392 observations and 36 features.

SHAP TreeExplainer successfully calculated SHAP values.

### 3. Global Feature Importance

Global feature importance was calculated using the mean absolute SHAP value across test observations.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | Rider load | 0.481923 |
| 2 | Order value | 0.449215 |
| 3 | Distance | 0.423894 |
| 4 | COD payment | 0.393837 |
| 5 | Promo used | 0.239754 |

Rider load was the most influential feature among the evaluated test observations, followed by order value and delivery distance.

These values measure the magnitude of feature contributions, not their direction.

### 4. Individual Order Explanations

Three test observations were selected using their predicted cancellation probabilities:

- Highest-risk observation
- Median-risk observation
- Lowest-risk observation

#### A. Highest-Risk Order

- Test row index: 2138
- Cancellation probability: 0.937244
- SHAP base value: 0.140969
- Raw model output: 2.703682

Top three SHAP contributions:

| Feature | SHAP Contribution | Impact |
|---|---:|---|
| Distance | +0.873794 | Increased risk |
| COD payment | +0.673223 | Increased risk |
| Rider load | +0.463761 | Increased risk |

**Operational interpretation:** The combination of longer delivery distance, COD payment and higher rider load increased the predicted cancellation risk. Operations teams should review these orders for potential delivery delays and rider allocation issues.

#### B. Median-Risk Order

- Test row index: 223
- Cancellation probability: 0.247435
- SHAP base value: 0.140969
- Raw model output: -1.112339

Top three SHAP contributions:

| Feature | SHAP Contribution | Impact |
|---|---:|---|
| Order value | -0.435514 | Reduced risk |
| COD payment | -0.371849 | Reduced risk |
| Distance | -0.283726 | Reduced risk |

**Operational interpretation:** The three largest contributions reduced the predicted cancellation risk for this observation. It can be treated as a comparatively lower-priority case for cancellation intervention.

#### C. Lowest-Risk Order

- Test row index: 2088
- Cancellation probability: 0.011816
- SHAP base value: 0.140969
- Raw model output: -4.426373

Top three SHAP contributions:

| Feature | SHAP Contribution | Impact |
|---|---:|---|
| Order value | -1.531284 | Reduced risk |
| Rating | -0.685493 | Reduced risk |
| Distance | -0.448176 | Reduced risk |

**Operational interpretation:** Order value, rating and distance contributed negatively to the raw cancellation-risk score. This observation has a very low predicted cancellation probability and does not require priority intervention based on this model.

### 5. SHAP Additivity Verification

For each selected observation, the following relationship was verified:

\[
Raw\ Output = Base\ Value + \sum SHAP\ Values
\]

| Observation | Reconstructed Output | Raw Model Output | Verification |
|---|---:|---:|---|
| Highest Risk | 2.703682 | 2.703682 | PASS |
| Median Risk | -1.112339 | -1.112339 | PASS |
| Lowest Risk | -4.426373 | -4.426373 | PASS |

All three observations passed the SHAP additivity assertion within the tolerance of \(10^{-4}\).

The raw output represents XGBoost log-odds, not the predicted probability.

### 6. Output Files

The following files were generated:

- `reports/partB_cancel_shap_importance.csv`
- `reports/partB_cancel_shap_individual.csv`

### 7. Conclusion

SHAP explainability identified rider load, order value, delivery distance, COD payment and promo usage as the five most influential features in the XGBoost cancellation-risk model.

Individual explanations demonstrated how different feature contributions increase or decrease cancellation risk.

All three SHAP additivity checks passed, confirming that the calculated feature contributions correctly reconstruct the model's raw output.

This experiment provides both global feature importance and local explanations that can help operations teams understand cancellation-risk predictions.

## Task 16 — Final Cancellation Pipeline and Model Saving

### 1. Objective

The objective was to save the selected cancellation-risk model as a reusable production pipeline, including feature engineering, preprocessing and classification.

Based on Task 12 cross-validation results, Logistic Regression was selected because it achieved the highest mean PR AUC.

### 2. Final Model Configuration

- Model: Logistic Regression
- Maximum iterations: 2,000
- Training observations: 9,568
- Positive cancellation cases: 626
- Classification threshold: 0.10

The complete training dataset was used to fit the final pipeline.

### 3. Saved Pipeline

The final pipeline was saved using Joblib.

**Output file:**

`models/cancel_pipeline.joblib`

| Metric | Result |
|---|---:|
| File size | 3,844 bytes |
| File size in MB | 0.003666 MB |
| Maximum allowed size | 25 MB |
| Size requirement | PASS |

### 4. SHA256 Checksum

The SHA256 checksum of the saved pipeline is:

`04b03d55fd27735ee1c134a9652c1cc3b393fc376cbb899fdb5d41c21f1afe40`

This checksum can be used to verify the integrity of the saved model artifact.

### 5. Reload Verification

The saved pipeline was loaded again using Joblib and evaluated on the test dataset.

| Verification | Result |
|---|---|
| Pipeline loaded successfully | PASS |
| Probability predictions match | True |
| Class predictions match | True |
| Reload verification | PASS |

The original and reloaded pipelines produced identical probability and class predictions.

### 6. Threshold Configuration Verification

The optimized classification threshold was loaded from:

`models/cancel_threshold.json`

| Metric | Result |
|---|---:|
| Saved threshold | 0.10 |
| Expected threshold | 0.10 |
| Threshold verification | PASS |

### 7. Conclusion

The final Logistic Regression cancellation-risk pipeline was successfully trained, serialized and reloaded.

The saved pipeline occupies only 0.003666 MB, comfortably below the 25 MB requirement.

Probability predictions and class predictions matched exactly after reloading. The optimized threshold of 0.10 was also successfully verified.

The final model artifacts are:

- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`

**Task 16 Status: COMPLETED**