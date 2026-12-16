import pandas as pd
from pathlib import Path

# Project paths
DATA = Path("data")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

# 1. Load datasets
orders = pd.read_csv(DATA / "train_imputed.csv")
restaurants = pd.read_csv(DATA / "restaurants.csv")
customers = pd.read_csv(DATA / "customers.csv")

print("ORDERS:", orders.shape)
print("RESTAURANTS:", restaurants.shape)
print("CUSTOMERS:", customers.shape)

# 2. Verify primary keys
assert restaurants["restaurant_id"].is_unique
assert customers["customer_id"].is_unique

# 3. Rename customer city to avoid column conflict
customers = customers.rename(
    columns={"city": "customer_city"}
)

# 4. Merge orders with restaurants
merged = orders.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant",
    validate="many_to_one"
)

print("\nRESTAURANT MERGE:")
print(merged["_merge_restaurant"].value_counts())

restaurant_unmatched = (
    merged["_merge_restaurant"] == "left_only"
).sum()

assert restaurant_unmatched == 0, "Unmatched restaurants found!"

# 5. Merge with customers
merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer",
    validate="many_to_one"
)

print("\nCUSTOMER MERGE:")
print(merged["_merge_customer"].value_counts())

customer_unmatched = (
    merged["_merge_customer"] == "left_only"
).sum()

assert customer_unmatched == 0, "Unmatched customers found!"

print("\nUNMATCHED RESTAURANTS:", restaurant_unmatched)
print("UNMATCHED CUSTOMERS:", customer_unmatched)
# 7. Business analysis by city and weather
city_weather = (
    merged.groupby(["city", "weather"])
    .agg(
        average_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )
    .reset_index()
)

city_weather["cancellation_rate"] *= 100

# 8. Percentage of orders with ETA above 60 minutes
long_eta = (
    merged.assign(
        above_60=merged["delivery_time_min"] > 60
    )
    .groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        orders_above_60=("above_60", "sum")
    )
)

long_eta["percentage_above_60"] = (
    long_eta["orders_above_60"]
    / long_eta["total_orders"] * 100
)

# 9. Save outputs
merged.to_csv(
    DATA / "train_merged.csv",
    index=False
)

city_weather.to_csv(
    REPORTS / "city_weather_analysis.csv",
    index=False
)

long_eta.to_csv(
    REPORTS / "city_eta_analysis.csv"
)

# 10. Final summary
print("\nCITY-WEATHER ANALYSIS:")
print(city_weather.to_string(index=False))

print("\nCITY ETA ANALYSIS:")
print(long_eta.to_string())

print("\nMERGED SHAPE:", merged.shape)
print("\nTASK 5 MERGE AND ANALYSIS COMPLETED!")
