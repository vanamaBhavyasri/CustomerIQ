
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# =================================
# 1. PROJECT PATHS
# =================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "kmeans_model.npz"
RESULT_PATH = BASE_DIR / "data" / "customer_segments.csv"
ELBOW_PATH = MODEL_DIR / "elbow_method.png"

FEATURES = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


# =================================
# 2. LOAD DATASET
# =================================

def load_data():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip()

    print("Dataset loaded!")
    print("Shape:", df.shape)

    return df


# =================================
# 3. PREPROCESS DATA
# =================================

def preprocess_data(df):

    df = df.drop_duplicates().copy()

    for column in FEATURES:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(subset=FEATURES).copy()

    X = df[FEATURES].to_numpy(dtype=float)

    mean = X.mean(axis=0)
    std = X.std(axis=0)

    std[std == 0] = 1

    X_scaled = (X - mean) / std

    print("Preprocessing completed!")

    return df, X_scaled, mean, std


# =================================
# 4. K-MEANS IMPLEMENTATION
# =================================

def kmeans_clustering(X, k=5, max_iterations=100):

    if len(X) < k:
        raise ValueError("Number of clusters cannot exceed data points.")

    np.random.seed(42)

    random_indices = np.random.choice(
        len(X), k, replace=False
    )

    centroids = X[random_indices].copy()

    for iteration in range(max_iterations):

        distances = np.sqrt(
            ((X[:, np.newaxis, :] -
              centroids[np.newaxis, :, :]) ** 2).sum(axis=2)
        )

        labels = np.argmin(distances, axis=1)

        new_centroids = []

        for cluster in range(k):

            points = X[labels == cluster]

            if len(points) > 0:
                new_centroids.append(points.mean(axis=0))
            else:
                new_centroids.append(
                    X[np.random.choice(len(X))]
                )

        new_centroids = np.array(new_centroids)

        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break

        centroids = new_centroids

    distances = np.sqrt(
        ((X[:, np.newaxis, :] -
          centroids[np.newaxis, :, :]) ** 2).sum(axis=2)
    )

    labels = np.argmin(distances, axis=1)

    return labels, centroids


# =================================
# 5. CALCULATE INERTIA
# =================================

def calculate_inertia(X, labels, centroids):

    inertia = 0

    for i in range(len(X)):

        difference = X[i] - centroids[labels[i]]

        inertia += np.sum(difference ** 2)

    return inertia


# =================================
# 6. ELBOW METHOD
# =================================

def elbow_method(X):

    print("Calculating Elbow Method...")

    inertia_values = []

    for k in range(1, min(10, len(X)) + 1):

        labels, centroids = kmeans_clustering(X, k)

        inertia = calculate_inertia(
            X, labels, centroids
        )

        inertia_values.append(inertia)

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(inertia_values) + 1),
        inertia_values,
        marker="o"
    )

    plt.title("Elbow Method - CustomerIQ")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.grid(True)

    plt.savefig(ELBOW_PATH)
    plt.close()

    print("Elbow graph saved!")

    return inertia_values


# =================================
# 7. TRAIN MODEL
# =================================

def train_model(k=5):

    print("\nCustomerIQ Model Training Started")

    df = load_data()

    df, X_scaled, mean, std = preprocess_data(df)

    if not 2 <= k <= min(10, len(X_scaled)):
        raise ValueError("Invalid number of clusters")

    elbow_method(X_scaled)

    labels, centroids = kmeans_clustering(
        X_scaled, k
    )

    df["Cluster"] = labels

    np.savez(
        MODEL_PATH,
        centroids=centroids,
        mean=mean,
        std=std,
        k=k
    )

    df.to_csv(RESULT_PATH, index=False)

    print("\nModel trained successfully!")

    print("\nCluster distribution:")
    print(df["Cluster"].value_counts().sort_index())

    print("\nSaved model:", MODEL_PATH)
    print("Saved results:", RESULT_PATH)

    return df


# =================================
# 8. PREDICT NEW CUSTOMER
# =================================

def predict_customer(annual_income, spending_score):

    if annual_income <= 0:
        raise ValueError("Income must be positive")

    if not 1 <= spending_score <= 100:
        raise ValueError("Spending score must be between 1 and 100")

    # Check if trained model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Please train the model first."
        )

    saved = np.load(MODEL_PATH)

    centroids = saved["centroids"]
    mean = saved["mean"]
    std = saved["std"]

    customer = np.array(
        [[annual_income, spending_score]],
        dtype=float
    )

    customer_scaled = (customer - mean) / std

    distances = np.sqrt(
        ((centroids - customer_scaled) ** 2).sum(axis=1)
    )

    return int(np.argmin(distances))


# =================================
# 9. MAIN PROGRAM
# =================================

if __name__ == "__main__":

    results = train_model(k=5)

    print("\nFirst 10 Customer Results:")

    print(
        results[
            [
                "CustomerID",
                "Annual Income (k$)",
                "Spending Score (1-100)",
                "Cluster"
            ]
        ].head(10)
    )

    print("\nCustomerIQ is ready!")
