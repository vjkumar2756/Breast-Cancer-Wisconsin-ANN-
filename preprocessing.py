import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(filepath="data/breast_cancer.csv", scaler_dir="model", random_state=42):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at {filepath}")

    print(f"Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)

    if df.empty:
        raise ValueError("Dataset is empty.")

    cols_to_drop = [col for col in ["id", "Unnamed: 32"] if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"Dropped columns: {cols_to_drop}")

    if df.isnull().sum().sum() > 0:
        print("Missing values detected. Cleaning missing data...")
        df = df.dropna()

    if "diagnosis" not in df.columns:
        raise ValueError("Target column 'diagnosis' is missing from the dataset.")

    print(f"Unique values in diagnosis: {df['diagnosis'].unique()}")
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

    if df["diagnosis"].isnull().any():
        raise ValueError("Target mapping failed. Ensure 'diagnosis' values are 'M' and 'B'.")

    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]

    X = X.apply(pd.to_numeric, errors='coerce')
    if X.isnull().any().any():
        print("Non-numeric values found in features. Dropping affected rows...")
        valid_rows = X.dropna().index
        X = X.loc[valid_rows]
        y = y.loc[valid_rows]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    print(f"Split data: Train={X_train.shape[0]} rows, Test={X_test.shape[0]} rows")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if not os.path.exists(scaler_dir):
        os.makedirs(scaler_dir)
        print(f"Created model directory: {scaler_dir}")

    scaler_path = os.path.join(scaler_dir, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Fitted StandardScaler saved successfully to: {scaler_path}")

    return X_train_scaled, X_test_scaled, y_train.values, y_test.values


if __name__ == "__main__":
    preprocess_data()
