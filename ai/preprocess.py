"""
EcoVision AI
Data Preprocessing Module

This module:
1. Loads the sustainability dataset
2. Splits features and target
3. Performs train-test split
4. Scales numerical features
5. Saves the trained scaler
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------
# Project Paths
# ---------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "sustainability_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

SCALER_PATH = MODEL_DIR / "scaler.pkl"


# ---------------------------------------------------
# Dataset Loader
# ---------------------------------------------------

def load_dataset():
    """
    Load sustainability dataset.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_PATH}\n"
            "Run generate_dataset.py first."
        )

    df = pd.read_csv(DATA_PATH)

    return df


# ---------------------------------------------------
# Feature & Target Separation
# ---------------------------------------------------

def split_features_target(df):
    """
    Split dataframe into X and y.
    """

    X = df.drop(columns=["Sustainability_Score"])

    y = df["Sustainability_Score"]

    return X, y


# ---------------------------------------------------
# Train Test Split
# ---------------------------------------------------

def train_test_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        shuffle=True
    )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------
# Feature Scaling
# ---------------------------------------------------

def scale_data(X_train, X_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, SCALER_PATH)

    return (
        X_train_scaled,
        X_test_scaled,
        scaler
    )


# ---------------------------------------------------
# Complete Preprocessing Pipeline
# ---------------------------------------------------

def preprocess_data():

    df = load_dataset()

    X, y = split_features_target(df)

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_data(X, y)

    (
        X_train_scaled,
        X_test_scaled,
        scaler
    ) = scale_data(
        X_train,
        X_test
    )

    return (
        X_train_scaled,
        X_test_scaled,
        y_train.values,
        y_test.values,
        scaler,
        X.columns.tolist()
    )


# ---------------------------------------------------
# Standalone Test
# ---------------------------------------------------

if __name__ == "__main__":

    (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        feature_names
    ) = preprocess_data()

    print("=" * 60)
    print("EcoVision AI - Preprocessing Successful")
    print("=" * 60)

    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")
    print(f"Features         : {len(feature_names)}")

    print("\nFeature Names")

    for feature in feature_names:
        print("-", feature)

    print("\nScaler saved at:")
    print(SCALER_PATH)