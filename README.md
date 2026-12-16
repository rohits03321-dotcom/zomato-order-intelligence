# Zomato Order Intelligence



## Project Overview



This project analyzes synthetic food-delivery order data to understand delivery performance, data quality, customer and restaurant information, weather impact, and order cancellations.



The project includes data cleaning, validation, train-test splitting, outlier detection, imputation, data merging, NumPy analysis, exploratory data analysis (EDA), and statistical hypothesis testing.



zomato-order-intelligence/
|
|-- data/
|   |-- generate_data.py
|   |-- orders.csv
|   |-- restaurants.csv
|   |-- customers.csv
|   |-- interactions.csv
|   |-- tickets.csv
|   |-- anomaly_truth.csv
|   |-- help_center.json
|   |-- golden_set.json
|   |-- train.csv
|   |-- test.csv
|   |-- train_imputed.csv
|   |-- test_imputed.csv
|   |-- train_merged.csv
|
|-- src/
|   |-- cleaning.py
|
|-- scripts/
|   |-- partA_clean_and_audit.py
|   |-- partA_merge_and_analyze.py
|   |-- partA_numpy_exercise.py
|   |-- partA_statistical_tests.py
|
|-- reports/
|   |-- partA_data_audit.md
|   |-- partA_eda.md
|   |-- partA_hypothesis_tests.md
|   |-- city_weather_analysis.csv
|   |-- city_eta_analysis.csv
|
|-- README.md


## Data Dictionary: orders.csv



The original `orders.csv` dataset contains \*\*12,400 rows and 16 columns\*\*.



| Column | Data Type | Description |

|---|---|---|

| order_id | Integer | Unique identifier for each order. |

| customer_id | Integer | Identifier of the customer who placed the order. |

| restaurant_id | Integer | Identifier of the restaurant receiving the order. |

| order_ts | String | Date and time when the order was placed. |

| city | String | City where the order was placed. |

| items | Integer | Number of food items in the order. |

| order_value_inr | String | Order value in Indian Rupees, stored as text in the raw dataset. |

| distance_km | Float | Delivery distance in kilometers. |

| prep_time_min | Float | Restaurant food preparation time in minutes. |

| rider_load | Float | Rider workload indicator. |

| weather | String | Weather condition during delivery. |

| payment_mode | String | Payment method used for the order. |

| promo_used | Integer | Indicates whether a promotional offer was used. |

| delivery_time_min | Float | Actual delivery time in minutes. |

| cancelled | Integer | Indicates whether the order was cancelled. |

| refund_issued | Integer | Indicates whether a refund was issued. |



\*\*Note:\*\* Missing values are present in `distance_km`, `prep_time_min`, and `rider_load`. The raw weather field also contains the literal value `NA`, which is converted to a proper missing value during cleaning.



## Data Files Description



| File | Description |

|---|---|

| `generate_data.py` | Python script that generates the synthetic project datasets using NumPy and Pandas. |

| `orders.csv` | Raw food-delivery order records containing 12,400 rows and 16 columns. |

| `restaurants.csv` | Restaurant information including cuisine, rating, average preparation time, and price tier. |

| `customers.csv` | Customer information including city, monthly orders, average order value, promotional usage, and late-night ordering behavior. |

| `interactions.csv` | Synthetic user-item interaction records for recommendation-related analysis. |

| `tickets.csv` | 600 synthetic customer support tickets with text and category labels. |

| `anomaly_truth.csv` | Ground-truth labels for identifying anomalous records. |

| `help_center.json` | Help-center policy documents used for retrieval and support-related tasks. |

| `golden_set.json` | Set of 16 evaluation questions with their expected help-center document IDs. |

| `train.csv` | Cleaned training dataset with outlier flags, created after stratified splitting. |

| `test.csv` | Cleaned testing dataset with outlier flags, created after stratified splitting. |

| `train_imputed.csv` | Training dataset after missing-value imputation using training-set statistics. |

| `test_imputed.csv` | Testing dataset after imputation using training-set statistics. |

| `train_merged.csv` | Imputed training dataset merged with restaurant and customer information. |



## Data Generation



The synthetic datasets are generated using NumPy and Pandas.



The generator uses random seed `2026` to ensure reproducible data generation.



Run the generator from the repository root:



```powershell

python data/generate_data.py

```



This generates the original synthetic datasets inside the `data/` directory.



## Part A: Data Processing and Analysis



The Part A workflow includes:



1\. Data cleaning and data-quality auditing.

2\. Data validation and assertions.

3\. Stratified train-test splitting using `random_state=42`.

4\. Outlier detection using training-set IQR fences.

5\. Missing-value imputation using training-set statistics.

6\. Merging training data with restaurant and customer datasets.

7\. NumPy-based analysis and comparison with Pandas results.

8\. Exploratory data analysis and visualization-related statistics.

9\. Statistical hypothesis testing and confidence intervals.



\*\*Important:\*\* Statistical analysis, outlier thresholds, and imputation values are learned from the training dataset only to avoid data leakage.



## Technologies Used



\- Python

\- NumPy

\- Pandas

\- SciPy

\- Matplotlib

\- Seaborn

\- Scikit-learn

\- Git and GitHub
