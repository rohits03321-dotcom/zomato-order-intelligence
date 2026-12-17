
"""Feature engineering for Part B predictive models."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = PROJECT_ROOT / "data" / "restaurants.csv"


def build_features(df, freq_counts):
    """
    Build leakage-aware ETA and cancellation model features.

    Restaurant frequency counts must be calculated from training data only.
    """

    df = df.copy()

    # 1. Join restaurant information
    restaurants = pd.read_csv(RESTAURANTS_PATH)

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # 2. Extract order hour
    order_time = pd.to_datetime(df["order_ts"], errors="coerce")
    df["hour"] = order_time.dt.hour

    # 3. Peak hour: 7 PM to 9 PM inclusive
    df["is_peak_hour"] = (
        df["hour"].between(19, 21).astype(int)
    )

    # 4. Cyclical hour encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # 5. Restaurant frequency encoding
    df["restaurant_frequency"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )

    # 6. Rain indicator
    rain_weather = df["weather"].astype("string").str.lower()

    df["is_rain"] = (
        rain_weather.isin(["rain", "heavy_rain"]).astype(int)
    )

    # 7. Interaction feature
    df["distance_rain_interaction"] = (
        df["distance_km"] * df["is_rain"]
    )

    # 8. Distance bands
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    )

    return df
