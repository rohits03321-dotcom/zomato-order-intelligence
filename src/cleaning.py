
"""Data cleaning and preprocessing functions for the order intelligence capstone."""

from pathlib import Path

import pandas as pd


AUDIT_PATH = Path("reports/partA_data_audit.md")

# Assignment specifically tracks missing cells in these four columns.
MISSING_CHECK_COLS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]

# Numeric columns expected to have missing values after cleaning.
NUMERIC_IMPUTE_COLS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def _missing_count(df):
    """Count missing cells in the four assignment-specified columns."""
    return int(df[MISSING_CHECK_COLS].isna().sum().sum())


def _write_audit(rows, overwrite=False):
    """Write or append rows to the Part A Markdown audit table."""
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if overwrite:
        with AUDIT_PATH.open("w", encoding="utf-8") as file:
            file.write("# Part A — Data Audit\n\n")
            file.write(
                "| Stage | Rows | Missing cells "
                "(distance, prep, rider, weather) |\n"
            )
            file.write("|---|---:|---:|\n")

    with AUDIT_PATH.open("a", encoding="utf-8") as file:
        for stage, row_count, missing_count in rows:
            file.write(
                f"| {stage} | {row_count:,} | {missing_count:,} |\n"
            )


def clean_orders(df):
    """Apply the four required cleaning steps in assignment order."""

    df = df.copy()
    audit_rows = []
    audit_rows.append(
    ("Raw dataset", len(df), _missing_count(df))
)

    # STEP 1: Remove exact duplicate rows.
    before = len(df)
    df = df.drop_duplicates(keep="first")

    print(f"Exact duplicate rows removed: {before - len(df)}")

    audit_rows.append(
        ("Cleaning step 1 — Remove duplicates", len(df), _missing_count(df))
    )

    # STEP 2: Standardise strings.
    text_cols = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()

    if "city" in df.columns:
        df["city"] = df["city"].str.title()
        df["city"] = df["city"].replace({
            "Bangalore": "Bengaluru"
        })

    if "weather" in df.columns:
        df["weather"] = df["weather"].replace("NA", pd.NA)

    audit_rows.append(
        ("Cleaning step 2 — Standardise strings", len(df), _missing_count(df))
    )

    # STEP 3: Correct data types.
    if "order_value_inr" in df.columns:
        values = (
            df["order_value_inr"]
            .astype("string")
            .str.strip()
            .str.replace(r"(?i)^INR\s*", "", regex=True)
            .str.replace(",", "", regex=False)
        )

        df["order_value_inr"] = pd.to_numeric(
            values,
            errors="coerce"
        )

    if "order_ts" in df.columns:
        timestamps = df["order_ts"].astype("string").str.strip()

        parsed = pd.Series(
            pd.NaT,
            index=df.index,
            dtype="datetime64[ns]"
        )

        # Year-first format: YYYY-MM-DD HH:MM
        year_first = timestamps.str.match(
            r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$",
            na=False
        )

        parsed.loc[year_first] = pd.to_datetime(
            timestamps.loc[year_first],
            format="%Y-%m-%d %H:%M",
            errors="coerce"
        )

        # Day-first format: DD/MM/YYYY HH:MM
        day_first = timestamps.str.match(
            r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$",
            na=False
        )

        parsed.loc[day_first] = pd.to_datetime(
            timestamps.loc[day_first],
            format="%d/%m/%Y %H:%M",
            errors="coerce"
        )

        df["order_ts"] = parsed

    audit_rows.append(
        ("Cleaning step 3 — Correct data types", len(df), _missing_count(df))
    )

    # STEP 4: Remove impossible values.
    before = len(df)

    df = df[df["items"] != 0].copy()

    print(f"Zero-item rows removed: {before - len(df)}")

    before = len(df)

    df = df[
        df["distance_km"].isna() | (df["distance_km"] >= 0)
    ].copy()

    print(f"Negative-distance rows removed: {before - len(df)}")

    audit_rows.append(
        ("Cleaning step 4 — Remove impossible values",
         len(df), _missing_count(df))
    )

    # Create the audit report with all four cleaning steps.
    _write_audit(audit_rows, overwrite=True)

    print(f"Rows after cleaning: {len(df)}")

    return df


def flag_outliers(train, test):
    """Flag order-value outliers using training-set IQR fences only."""

    train = train.copy()
    test = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    def apply_flags(data):
        outside = (
            (data["order_value_inr"] < lower_fence)
            | (data["order_value_inr"] > upper_fence)
        )

        data["is_value_outlier"] = (
            outside.fillna(False).astype("int64")
        )

        return data

    train = apply_flags(train)
    test = apply_flags(test)

    train_count = int(train["is_value_outlier"].sum())
    test_count = int(test["is_value_outlier"].sum())

    print(f"Training outliers flagged: {train_count}")
    print(f"Testing outliers flagged: {test_count}")

    _write_audit([
        (
            "Outlier flags — Training set",
            len(train),
            _missing_count(train)
        ),
        (
            "Outlier flags — Test set",
            len(test),
            _missing_count(test)
        ),
    ])

    print(f"IQR lower fence: {lower_fence:.2f}")
    print(f"IQR upper fence: {upper_fence:.2f}")

    return train, test


def impute_train_test(train, test):
    """Impute missing values using training-set medians and mode."""

    train = train.copy()
    test = test.copy()

    # Numerical imputation: learn medians from training data only.
    for col in NUMERIC_IMPUTE_COLS:
        median_value = train[col].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Cannot calculate training median for {col}"
            )

        train[col] = train[col].fillna(median_value)
        test[col] = test[col].fillna(median_value)

        print(f"{col} training median: {median_value:.4f}")

    # Categorical imputation: learn mode from training data only.
    weather_mode = train["weather"].mode(dropna=True)

    if weather_mode.empty:
        raise ValueError("Cannot calculate training mode for weather")

    weather_mode = weather_mode.iloc[0]

    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    print(f"Weather training mode: {weather_mode}")

    # Verify all columns, not just the four tracked columns.
    train_missing = int(train.isna().sum().sum())
    test_missing = int(test.isna().sum().sum())

    print(f"Training missing cells after imputation: {train_missing}")
    print(f"Testing missing cells after imputation: {test_missing}")

    assert train_missing == 0, "Training data still has missing values!"
    assert test_missing == 0, "Testing data still has missing values!"

    _write_audit([
        (
            "Imputation — Training set",
            len(train),
            _missing_count(train)
        ),
        (
            "Imputation — Test set",
            len(test),
            _missing_count(test)
        ),
    ])

    return train, test
