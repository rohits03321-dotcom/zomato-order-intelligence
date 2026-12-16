
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test
)


# ==========================================
# STEP 1: LOAD RAW DATA
# ==========================================

df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("RAW DATA SHAPE:", df.shape)


# ==========================================
# STEP 2: CLEAN DATA
# ==========================================

df = clean_orders(df)


# ==========================================
# STEP 3: ASSERTION CHECKS
# ==========================================

assert not df.duplicated().any()

expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

assert set(df["city"].dropna().unique()) == expected_cities

assert (df["items"] >= 1).all()

assert (
    df.loc[df["distance_km"].notna(), "distance_km"] > 0
).all()

assert df["order_ts"].notna().all()

assert df["order_ts"].between(
    pd.Timestamp("2026-01-01 00:00"),
    pd.Timestamp("2026-04-30 23:59")
).all()

assert pd.api.types.is_numeric_dtype(
    df["order_value_inr"]
)

assert len(df) == 11960

print("\nAll basic data quality checks passed!")
print("CLEANED ROW COUNT:", len(df))


# ==========================================
# STEP 4: STRATIFIED TRAIN-TEST SPLIT
# ==========================================

train, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["cancelled"]
)

assert len(train) == 9568
assert len(test) == 2392

print("\nTRAINING SHAPE:", train.shape)
print("TESTING SHAPE:", test.shape)


# ==========================================
# STEP 5: SAVE ORIGINAL SPLIT
# ==========================================

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\nOriginal train and test files saved!")


# ==========================================
# STEP 6: FLAG OUTLIERS
# ==========================================

train, test = flag_outliers(train, test)

assert "is_value_outlier" in train.columns
assert "is_value_outlier" in test.columns

assert set(train["is_value_outlier"].unique()).issubset({0, 1})
assert set(test["is_value_outlier"].unique()).issubset({0, 1})

# Save split files with outlier flags.
# Missing values remain untouched.

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\nOutlier flags saved!")


# ==========================================
# STEP 7: IMPUTATION
# ==========================================

train_imputed, test_imputed = impute_train_test(
    train,
    test
)


# ==========================================
# STEP 8: VERIFY IMPUTATION
# ==========================================

assert train_imputed.isna().sum().sum() == 0
assert test_imputed.isna().sum().sum() == 0

print("\nTRAIN IMPUTED MISSING:",
      train_imputed.isna().sum().sum())

print("TEST IMPUTED MISSING:",
      test_imputed.isna().sum().sum())


# ==========================================
# STEP 9: SAVE IMPUTED DATASETS
# ==========================================

train_imputed.to_csv(
    "data/train_imputed.csv",
    index=False
)

test_imputed.to_csv(
    "data/test_imputed.csv",
    index=False
)

print("\nImputed datasets saved successfully!")


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========== PART A TASK 4 SUMMARY ==========")

print("Cleaned rows:", len(df))
print("Training rows:", len(train))
print("Testing rows:", len(test))

print("Training outliers:",
      train["is_value_outlier"].sum())

print("Testing outliers:",
      test["is_value_outlier"].sum())

print("Training missing after imputation:",
      train_imputed.isna().sum().sum())

print("Testing missing after imputation:",
      test_imputed.isna().sum().sum())

print("\nTASK 4 EXECUTION COMPLETED!")
