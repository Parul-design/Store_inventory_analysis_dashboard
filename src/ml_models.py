# src/ml_models.py

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score

# ---------- Linear Regression Model ----------
def train_sales_model(df):
    if 'Quantity Sold' not in df.columns or 'Sales' not in df.columns:
        raise ValueError("CSV must have 'Quantity Sold' and 'Sales' columns")

    X = df[['Quantity Sold']]
    y = df['Sales']

    model = LinearRegression()
    model.fit(X, y)
    predictions = model.predict(X)
    mse = mean_squared_error(y, predictions)
    r2 = r2_score(y, predictions)

    return model, mse, r2, predictions


# ---------- K-Means Model ----------
def cluster_products(df, n_clusters=3):
    if 'Sales' not in df.columns or 'Profit' not in df.columns:
        raise ValueError("CSV must have 'Sales' and 'Profit' columns")

    X = df[['Sales', 'Profit']]
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X)

    return df, kmeans
