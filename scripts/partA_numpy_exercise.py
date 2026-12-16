

import numpy as np
import pandas as pd

# ==========================================
# STEP 1: LOAD SAME IMPUTED TRAINING DATA
# ==========================================

df = pd.read_csv("data/train_imputed.csv")

# Convert required columns into NumPy arrays
delivery = df["delivery_time_min"].to_numpy(dtype=float)
city = df["city"].to_numpy()
weather = df["weather"].to_numpy()

print("ARRAY SHAPES:")
print("Delivery:", delivery.shape)
print("City:", city.shape)
print("Weather:", weather.shape)

# Categories in consistent order
cities = np.sort(np.unique(city))
weathers = np.sort(np.unique(weather))

print("\nCITIES:", cities)
print("WEATHERS:", weathers)


# ==========================================
# STEP 2: BOOLEAN MASKING
# ==========================================

above_60 = delivery > 60

city_mask = city[:, None] == cities[None, :]

# Percentage of orders above 60 minutes
total_orders = city_mask.sum(axis=0)

orders_above_60 = (
    city_mask & above_60[:, None]
).sum(axis=0)

percentage_above_60 = (
    orders_above_60 / total_orders
) * 100

print("\nNUMPY CITY ETA PERCENTAGES:")

print(pd.DataFrame({
    "city": cities,
    "percentage_above_60": percentage_above_60
}).to_string(index=False))


# ==========================================
# STEP 3: 5 x 3 MEAN DELIVERY TIME MATRIX
# ==========================================

weather_mask = (
    weather[:, None] == weathers[None, :]
)

# Broadcast city and weather masks
combined_mask = (
    city_mask[:, :, None]
    & weather_mask[:, None, :]
)

# Sum delivery times for each city-weather group
delivery_3d = np.where(
    combined_mask,
    delivery[:, None, None],
    0.0
)

group_sums = delivery_3d.sum(axis=0)

# Count orders in each group
group_counts = combined_mask.sum(axis=0)

# Calculate mean
assert np.all(group_counts > 0), "Empty city-weather group found!"

mean_matrix = group_sums / group_counts

print("\nNUMPY MEAN DELIVERY MATRIX (5 x 3):")

print(pd.DataFrame(
    mean_matrix,
    index=cities,
    columns=weathers
))


# ==========================================
# STEP 4: LOAD PANDAS REFERENCE RESULTS
# ==========================================

pandas_eta = pd.read_csv(
    "reports/city_eta_analysis.csv",
    index_col="city"
)

pandas_weather = pd.read_csv(
    "reports/city_weather_analysis.csv"
)

# Match city order
pandas_eta = pandas_eta.reindex(cities)

pandas_matrix = (
    pandas_weather
    .pivot(
        index="city",
        columns="weather",
        values="average_delivery_time"
    )
    .reindex(index=cities, columns=weathers)
)


# ==========================================
# STEP 5: CALCULATE MAXIMUM DIFFERENCES
# ==========================================

pandas_eta_values = pandas_eta[
    "percentage_above_60"
].to_numpy()

pandas_matrix_values = pandas_matrix.to_numpy()

eta_max_diff = np.max(
    np.abs(percentage_above_60 - pandas_eta_values)
)

matrix_max_diff = np.max(
    np.abs(mean_matrix - pandas_matrix_values)
)


# ==========================================
# STEP 6: ASSERTIONS
# ==========================================

assert np.allclose(
    percentage_above_60,
    pandas_eta_values,
    atol=1e-6,
    rtol=0
)

assert np.allclose(
    mean_matrix,
    pandas_matrix_values,
    atol=1e-6,
    rtol=0
)

assert mean_matrix.shape == (5, 3)

print("\nMAXIMUM ABSOLUTE DIFFERENCES:")
print("ETA percentage:", eta_max_diff)
print("Mean delivery matrix:", matrix_max_diff)

print("\nALL ASSERTIONS PASSED!")
print("ETA percentages match Pandas.")
print("Mean delivery matrix matches Pandas.")
print("Matrix shape:", mean_matrix.shape)

print("\nTASK 6 NUMPY EXERCISE 1 COMPLETED!")
