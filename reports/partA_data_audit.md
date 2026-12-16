# Part A — Data Audit

| Stage | Rows | Missing cells (distance, prep, rider, weather) |
|---|---:|---:|
| Raw dataset | 12,400 | 1,245 |
| Cleaning step 1 — Remove duplicates | 12,000 | 1,200 |
| Cleaning step 2 — Standardise strings | 12,000 | 1,440 |
| Cleaning step 3 — Correct data types | 12,000 | 1,440 |
| Cleaning step 4 — Remove impossible values | 11,960 | 1,437 |
| Outlier flags — Training set | 9,568 | 1,148 |
| Outlier flags — Test set | 2,392 | 289 |
| Imputation — Training set | 9,568 | 0 |
| Imputation — Test set | 2,392 | 0 |
