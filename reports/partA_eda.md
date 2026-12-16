# Part A — Exploratory Data Analysis

## 1. Dataset Overview

| Metric | Value |
|---|---:|
| Original dataset rows | 12,400 |
| Rows after cleaning | 11,960 |
| Training dataset rows | 9,568 |
| Testing dataset rows | 2,392 |

EDA was performed using the training dataset only (`data/train.csv`).

## 2. Skewness Analysis

Log transformation was applied using `np.log1p()`.

| Feature | Before log1p | After log1p |
|---|---:|---:|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

### Interpretation

- `delivery_time_min`: Skewness decreased from 0.7173 to -0.0730. The distribution became approximately symmetric.
- `order_value_inr`: Skewness decreased from 10.5778 to 0.6741. The transformation substantially reduced right-skewness.

## 3. Top 3 Features Correlated with Delivery Time

| Feature | Correlation |
|---|---:|
| distance_km | 0.7975 |
| prep_time_min | 0.3759 |
| rider_load | 0.1939 |

### Interpretation

- `distance_km` has the strongest positive correlation with delivery time.
- `prep_time_min` has a moderate positive correlation.
- `rider_load` has a weaker positive correlation.

Correlation indicates association, not necessarily causation.

## 4. Data Quality Audit

The following four dimensions were audited using the original dataset of 12,400 rows.

| Dimension | Concrete defects found | Affected rows | Cleaning step |
|---|---|---:|---|
| Accuracy | 400 duplicate rows, 25 zero-item rows and 15 negative-distance rows; 440 distinct affected rows in total | 440 | Step 1: Remove duplicates; Step 4: Remove impossible values |
| Completeness | Blank distance (493 cells), prep time (376 cells), rider load (376 cells), and literal NA weather values (246 cells); 1,432 distinct affected rows | 1,432 | Step 2: Convert literal NA to missing; imputation using training median/mode |
| Consistency | 1,481 rows with non-standard city spelling/case; two valid timestamp formats; order values stored as text | 12,400 rows for text data type; 1,481 city rows | Step 2: Standardise strings; Step 3: Correct data types |
| Timeliness | No timestamps outside the stated date window and no future timestamps | 0 | Step 3: Parse dates and validate |

### Data Quality Notes

- Accuracy affected rows are counted distinctly; the 440 total includes duplicate, zero-item and negative-distance defects.
- Completeness includes 1,432 distinct rows affected across the four tracked columns.
- Both timestamp formats were valid and successfully parsed into datetime values.
- All timestamps were within the stated window: 1 January 2026 to 30 April 2026.
- No future timestamps were found.
- Order values were numeric values represented as text, rather than invalid numeric values.
- Missing numerical values were imputed using training-set medians. Missing weather values were imputed using the training-set mode.

## 5. Conclusion

The exploratory analysis identified substantial right-skewness in order values and a strong positive association between delivery distance and delivery time.

Log transformation reduced skewness in both analysed features. Data cleaning addressed duplicate records, impossible values, missing data, inconsistent text formats, and data types.

The training and testing datasets were prepared separately, and imputation values were learned from the training set to avoid data leakage.
