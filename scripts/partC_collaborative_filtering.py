
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity


# ================================================================
# PART C - TASK 5: ITEM-BASED COLLABORATIVE FILTERING
# ================================================================

DATA_PATH = "data/interactions.csv"
REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 65)
print("PART C - TASK 5: ITEM-BASED COLLABORATIVE FILTERING")
print("=" * 65)


# ------------------------------------------------
# 1. LOAD AND VALIDATE DATA
# ------------------------------------------------

df = pd.read_csv(DATA_PATH)

required_columns = {"user_id", "restaurant_id", "rating"}

if not required_columns.issubset(df.columns):
    raise ValueError(f"Missing columns: {required_columns - set(df.columns)}")

if df.duplicated(["user_id", "restaurant_id"]).any():
    raise ValueError("Duplicate user-restaurant interactions found.")

users = sorted(df["user_id"].unique())
restaurants = sorted(df["restaurant_id"].unique())

n_users = len(users)
n_restaurants = len(restaurants)
n_interactions = len(df)

sparsity = 1 - (n_interactions / (n_users * n_restaurants))

print("\nDATASET SUMMARY")
print("Total interactions:", n_interactions)
print("Unique users:", n_users)
print("Unique restaurants:", n_restaurants)
print(f"Matrix sparsity: {sparsity:.6f}")
print(f"Matrix sparsity (%): {sparsity * 100:.2f}%")


# ------------------------------------------------
# 2. TRAIN-TEST SPLIT
# ------------------------------------------------

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

print("\nTRAIN-TEST SPLIT")
print("Training interactions:", len(train_df))
print("Testing interactions:", len(test_df))


# ------------------------------------------------
# 3. BUILD USER-RESTAURANT MATRIX
# ------------------------------------------------

def build_model(interactions):

    rating_matrix = interactions.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    )

    rating_matrix = rating_matrix.reindex(
        index=users,
        columns=restaurants
    )

    user_means = rating_matrix.mean(axis=1)

    # Mean-center observed ratings.
    # Missing ratings remain zero.
    centered_matrix = rating_matrix.sub(
        user_means,
        axis=0
    ).where(rating_matrix.notna(), 0.0)

    # Cosine similarity between restaurant columns.
    similarity_array = cosine_similarity(
        centered_matrix.T
    )

    similarity_matrix = pd.DataFrame(
        similarity_array,
        index=restaurants,
        columns=restaurants
    )

    global_mean = interactions["rating"].mean()

    return rating_matrix, user_means, similarity_matrix, global_mean


# ------------------------------------------------
# 4. PREDICTION FUNCTION
# ------------------------------------------------

def predict_rating(
    user_id,
    target_restaurant,
    rating_matrix,
    user_means,
    similarity_matrix,
    global_mean
):

    # If user has no training ratings, use global mean.
    if user_id not in rating_matrix.index:
        return global_mean

    user_ratings = rating_matrix.loc[user_id].dropna()

    if user_ratings.empty:
        return global_mean

    user_mean = user_means.loc[user_id]

    # Find positive similarities with restaurants
    # already rated by this user.
    neighbors = []

    for restaurant_id, rating in user_ratings.items():

        if restaurant_id == target_restaurant:
            continue

        similarity = similarity_matrix.loc[
            target_restaurant, restaurant_id
        ]

        if similarity > 0:
            neighbors.append(
                (restaurant_id, rating, similarity)
            )

    # Sort by descending similarity.
    # Ties are resolved by smaller restaurant_id.
    neighbors.sort(
        key=lambda x: (-x[2], x[0])
    )

    neighbors = neighbors[:10]

    if not neighbors:
        return user_mean

    numerator = sum(
        similarity * (rating - user_mean)
        for _, rating, similarity in neighbors
    )

    denominator = sum(
        abs(similarity)
        for _, _, similarity in neighbors
    )

    if denominator == 0:
        return user_mean

    prediction = user_mean + numerator / denominator

    return prediction


# ------------------------------------------------
# 5. FIT MODEL ON TRAINING DATA
# ------------------------------------------------

train_matrix, train_user_means, train_similarity, train_global_mean = (
    build_model(train_df)
)

print("\nMODEL TRAINING")
print("Mean-centered user-restaurant matrix created.")
print("Restaurant cosine similarity matrix created.")
print(f"Training global mean: {train_global_mean:.6f}")


# ------------------------------------------------
# 6. EVALUATE GLOBAL MEAN BASELINE
# ------------------------------------------------

y_true = test_df["rating"].to_numpy()

global_predictions = np.full(
    len(test_df),
    train_global_mean
)

global_rmse = np.sqrt(
    mean_squared_error(y_true, global_predictions)
)


# ------------------------------------------------
# 7. EVALUATE ITEM-BASED COLLABORATIVE FILTERING
# ------------------------------------------------

item_predictions = []

for row in test_df.itertuples(index=False):

    prediction = predict_rating(
        user_id=row.user_id,
        target_restaurant=row.restaurant_id,
        rating_matrix=train_matrix,
        user_means=train_user_means,
        similarity_matrix=train_similarity,
        global_mean=train_global_mean
    )

    item_predictions.append(prediction)


item_predictions = np.array(item_predictions)

item_rmse = np.sqrt(
    mean_squared_error(y_true, item_predictions)
)


print("\nTEST RMSE COMPARISON")
print("-" * 50)
print(f"Global Mean RMSE: {global_rmse:.6f}")
print(f"Item-Based CF RMSE: {item_rmse:.6f}")
print(f"RMSE Improvement: {global_rmse - item_rmse:.6f}")


# ------------------------------------------------
# 8. REFIT ON ALL INTERACTIONS
# ------------------------------------------------

full_matrix, full_user_means, full_similarity, full_global_mean = (
    build_model(df)
)

print("\nFINAL MODEL")
print("Model refitted using all interactions.")


# ------------------------------------------------
# 9. TOP 5 RECOMMENDATIONS FOR USERS 1, 2, 3
# ------------------------------------------------

recommendation_rows = []

for user_id in [1, 2, 3]:

    if user_id not in full_matrix.index:
        print(f"\nUser {user_id} not found. Skipping.")
        continue

    rated_restaurants = set(
        full_matrix.loc[user_id].dropna().index
    )

    unrated_restaurants = [
        restaurant_id
        for restaurant_id in restaurants
        if restaurant_id not in rated_restaurants
    ]

    predictions = []

    for restaurant_id in unrated_restaurants:

        predicted_rating = predict_rating(
            user_id=user_id,
            target_restaurant=restaurant_id,
            rating_matrix=full_matrix,
            user_means=full_user_means,
            similarity_matrix=full_similarity,
            global_mean=full_global_mean
        )

        predictions.append(
            (restaurant_id, predicted_rating)
        )

    # Sort by rounded predicted rating (descending).
    # Ties are resolved by smaller restaurant_id.
    predictions.sort(
        key=lambda x: (-round(x[1], 6), x[0])
    )

    top_5 = predictions[:5]

    print(f"\nTOP 5 RECOMMENDATIONS - USER {user_id}")
    print("-" * 50)

    for rank, (restaurant_id, predicted_rating) in enumerate(
        top_5, start=1
    ):

        rounded_rating = round(predicted_rating, 6)

        print(
            f"{rank}. Restaurant {restaurant_id} "
            f"| Predicted Rating: {rounded_rating:.6f}"
        )

        recommendation_rows.append({
            "user_id": user_id,
            "rank": rank,
            "restaurant_id": restaurant_id,
            "predicted_rating": rounded_rating
        })


# ------------------------------------------------
# 10. SAVE RESULTS
# ------------------------------------------------

metrics_df = pd.DataFrame([
    {
        "Method": "Global Mean",
        "RMSE": global_rmse
    },
    {
        "Method": "Item-Based Collaborative Filtering",
        "RMSE": item_rmse
    }
])

metrics_path = os.path.join(
    REPORT_DIR,
    "partC_collaborative_filtering_metrics.csv"
)

recommendations_path = os.path.join(
    REPORT_DIR,
    "partC_recommendations.csv"
)

metrics_df.to_csv(metrics_path, index=False)

recommendations_df = pd.DataFrame(recommendation_rows)

recommendations_df.to_csv(
    recommendations_path,
    index=False
)

print("\n" + "=" * 65)
print("COLLABORATIVE FILTERING SUMMARY")
print("=" * 65)

print(metrics_df.to_string(index=False))

print("\nSaved metrics:", os.path.abspath(metrics_path))
print("Saved recommendations:", os.path.abspath(recommendations_path))

print("\nTask 5 execution completed successfully.")
