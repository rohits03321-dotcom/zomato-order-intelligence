# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## 1. Customer Segmentation Using K-Means

### 1.1 Objective

The objective of customer segmentation is to group customers according to their purchasing behaviour so that the business can develop targeted marketing and operational strategies.

The following four behavioural features from `customers.csv` were selected:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

Customer IDs and city names were excluded from the clustering features.

All four features were standardised using StandardScaler before applying K-Means.

### 1.2 K-Means Configuration

- Algorithm: K-Means
- Tested cluster values: K = 2 to 7
- Initialisations: `n_init=10`
- Random state: 42
- Distance metric for Dunn Index: Euclidean distance

The Dunn Index was calculated using its definition:

**Dunn Index = Minimum inter-cluster distance / Maximum intra-cluster distance**

A higher Dunn Index indicates better separation between clusters relative to their internal spread.

### 1.3 WCSS and Dunn Index Results

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.0425 | 0.174048 |
| 3 | 900.6426 | 0.334182 |
| 4 | 811.7905 | 0.010842 |
| 5 | 741.7513 | 0.013770 |
| 6 | 702.1487 | 0.028165 |
| 7 | 667.2131 | 0.028165 |

### 1.4 Selection of Optimal K

K = 3 was selected.

The WCSS decreases substantially from K = 2 to K = 3, while subsequent reductions are comparatively smaller. The Dunn Index is also highest at K = 3, indicating the strongest relative cluster separation among the tested configurations.

Therefore, K = 3 provides a reasonable balance between compactness and separation.

---

## 2. Customer Segment Profiles and PCA

### 2.1 Segment Profiles

The final K-Means model was fitted with K = 3 using the standardised behavioural features.

The following table presents customer counts and original, unscaled feature means.

| Segment | Customers | Monthly Orders | Average Order Value (₹) | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|---:|
| 0 | 338 | 5.076 | 647.27 | 0.1501 | 0.4016 |
| 1 | 842 | 3.063 | 280.62 | 0.1008 | 0.0545 |
| 2 | 620 | 9.008 | 421.31 | 0.4508 | 0.0974 |

### 2.2 Business Interpretation and Actions

**Segment 0 — Late-Night Premium Customers**

- Customer count: 338 (18.78%)
- Highest average order value: ₹647.27
- Late-night share: 40.16%

Business actions:
- Promote premium restaurants and high-value meal options.
- Provide targeted late-night offers.
- Prioritise delivery operations during late-night demand.

**Segment 1 — Budget-Conscious Occasional Customers**

- Customer count: 842 (46.78%)
- Lowest monthly orders: 3.063
- Lowest average order value: ₹280.62

Business actions:
- Offer affordable meal combos.
- Provide repeat-order coupons.
- Encourage customers to increase their ordering frequency.

**Segment 2 — Frequent Promo-Driven Customers**

- Customer count: 620 (34.44%)
- Highest monthly orders: 9.008
- Highest promo share: 0.4508

Business actions:
- Introduce minimum-order-value loyalty rewards.
- Provide personalised promotional coupons.
- Use targeted offers to encourage customer retention without excessive discounting.

### 2.3 Principal Component Analysis

PCA was applied to the four standardised customer behaviour features.

| Component | Explained Variance Ratio | Cumulative Variance |
|---|---:|---:|
| PC1 | 0.53410529 | 0.53410529 |
| PC2 | 0.40457350 | 0.93867879 |
| PC3 | 0.03369914 | 0.97237793 |
| PC4 | 0.02762207 | 1.00000000 |

Three principal components are required to explain at least 95% of the total variance.

The first two components explain approximately 93.87% of the total variance.

### 2.4 Cluster Centroids in 2D PCA Space

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

### 2.5 PCA Limitations

PCA is a linear dimensionality-reduction technique, so it may not capture complex non-linear relationships among customer behaviours.

Reducing the data to two dimensions loses some information because the first two components explain only 93.87% of the total variance.

---

## 3. Anomaly Detection

### 3.1 Objective and Dataset Preparation

The objective was to identify unusual orders using statistical methods and Isolation Forest.

The cleaned training and testing datasets were combined for anomaly detection.

- Combined cleaned orders: 11,960
- Ground-truth anomalies: 120
- Ground truth source: `anomaly_truth.csv`

The five numerical features used for Isolation Forest were:

1. `items`
2. `order_value_inr`
3. `distance_km`
4. `prep_time_min`
5. `rider_load`

Missing numerical values were imputed using the median.

The existing `is_value_outlier` column was not used as a model feature.

### 3.2 Detection Methods

**Method A — Z-Score**

An order was flagged when the absolute Z-score of `order_value_inr` was greater than 3.

**Method B — IQR Rule**

An order was flagged when its order value was below:

Q1 − 1.5 × IQR

or above:

Q3 + 1.5 × IQR

**Method C — Isolation Forest**

Isolation Forest was applied to the five numerical features with:

- Contamination: 0.01
- Random state: 42
- Number of estimators: 100

### 3.3 Anomaly Detection Results

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-Score | 120 | 120 | 1.000 | 1.000 | 1.000 |
| IQR | 156 | 120 | 0.769231 | 1.000 | 0.869565 |
| Isolation Forest | 120 | 117 | 0.975 | 0.975 | 0.975 |

### 3.4 Interpretation

Z-Score identified all 120 ground-truth anomalies in this dataset. IQR also detected all 120 anomalies but flagged 36 additional observations.

Isolation Forest detected 117 of the 120 ground-truth anomalies and achieved a precision and recall of 0.975.

Although Z-Score performed best on this particular labelled dataset, the result should not be assumed to generalise to every dataset. The comparison highlights the importance of considering data distribution and validation results when selecting an anomaly detection method.

---

## 4. Isolation Forest Sensitivity Analysis

### 4.1 Objective

Isolation Forest was evaluated with three contamination values to understand how the expected proportion of anomalies affects detection performance.

The following values were tested:

- 0.005
- 0.01
- 0.02

All other model settings and input features were kept consistent.

### 4.2 Sensitivity Results

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.666667 |
| 0.010 | 120 | 117 | 0.975 | 0.975 | 0.975000 |
| 0.020 | 240 | 120 | 0.500 | 1.000 | 0.666667 |

### 4.3 Deployment Decision and Statistical Limitations

An Isolation Forest contamination of 0.01 was selected because it achieved the best F1-score (0.975), with 0.975 precision and recall. At 0.005, the model detected only 60 of 120 anomalies, while at 0.02 it detected all 120 but produced 120 false positives. Z-score detection can fail when a feature distribution is strongly skewed because extreme values distort the mean and standard deviation. Extreme observations can also mask other anomalies by making them appear less unusual. In Part A, order-value skewness decreased from 10.5778 to 0.6741 after log transformation, demonstrating the original distribution's substantial right-skewness.

---

## 5. Item-Based Collaborative Filtering

### 5.1 Objective

The objective was to build an item-based collaborative filtering system that recommends restaurants based on similarities between restaurant rating patterns.

The input dataset was `interactions.csv`.

### 5.2 Dataset Summary

| Metric | Value |
|---|---:|
| Total interactions | 19,694 |
| Unique users | 2,996 |
| Unique restaurants | 80 |
| Rating range | 1–5 |
| Duplicate user-restaurant pairs | 0 |

### 5.3 Matrix Sparsity

Matrix sparsity was calculated as:

Sparsity = 1 − (Number of observed interactions / Total possible interactions)

Total possible interactions:

2,996 × 80 = 239,680

Matrix sparsity:

1 − (19,694 / 239,680) = 0.917832

Therefore, the user-restaurant matrix has approximately **91.78% sparsity**.

### 5.4 Training and Testing Split

The interactions were split into training and testing sets using:

- Test size: 20%
- Random state: 42

| Dataset | Interactions |
|---|---:|
| Training | 15,755 |
| Testing | 3,939 |

All user means and restaurant similarities used for test evaluation were calculated using training data only.

### 5.5 Collaborative Filtering Method

The training user-restaurant rating matrix was constructed using users as rows and restaurants as columns.

Each user's observed ratings were mean-centred by subtracting that user's training mean rating.

Unrated entries were represented as zero after centring.

Cosine similarity was calculated between the mean-centred restaurant columns.

For a user and target restaurant, the prediction used the user's rated restaurants with positive similarity to the target restaurant.

The ten most similar eligible restaurants were selected. Ties were resolved using the smaller restaurant ID.

The prediction formula was:

Prediction(u, i) = Mean(u) + [Σ(sim(i, j) × (rating(u, j) − Mean(u))) / Σ|sim(i, j)|]

Here:

- u represents the user.
- i represents the target restaurant.
- j represents a restaurant already rated by the user.
- sim(i, j) represents cosine similarity between restaurants.
- Mean(u) represents the user's mean training rating.

If no eligible neighbours were available, the user's mean rating was used. If a user had no training ratings, the global training mean was used.

### 5.6 RMSE Evaluation

Two approaches were evaluated on the same held-out test set.

**Global Mean Baseline:** Every test interaction was predicted using the global mean rating from training data.

**Item-Based Collaborative Filtering:** Predictions were generated using the item-based similarity method.

| Method | RMSE |
|---|---:|
| Global Mean | 1.175105 |
| Item-Based Collaborative Filtering | 1.005450 |

RMSE improvement:

1.175105 − 1.005450 = 0.169655

Item-based collaborative filtering achieved a lower RMSE than the global mean baseline.

This indicates that restaurant similarity and user rating patterns provide useful information for predicting ratings.

### 5.7 Final Recommendations

After evaluation, the recommendation model was refitted using all available interactions.

The top five unrated restaurants were selected for each requested user. Predicted ratings were rounded to six decimal places for sorting, with ties resolved by smaller restaurant ID.

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

The recommendations follow the specified ranking and tie-breaking rules.

---

## 6. Overall Conclusion

Part C implemented three major customer intelligence capabilities:

1. Customer segmentation using K-Means and PCA.
2. Anomaly detection using Z-Score, IQR and Isolation Forest, including contamination sensitivity analysis.
3. Item-based collaborative filtering for restaurant rating prediction and personalised recommendations.

The segmentation analysis identified three distinct customer groups with different purchasing behaviours and business opportunities.

The anomaly detection experiments demonstrated how different statistical and machine-learning methods behave under different settings. Isolation Forest with contamination 0.01 achieved the best F1-score in the sensitivity experiment.

The collaborative filtering model achieved an RMSE of 1.005450, improving upon the global mean baseline RMSE of 1.175105.

Overall, these techniques provide useful insights for customer targeting, unusual-order monitoring and personalised restaurant recommendations.
