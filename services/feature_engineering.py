import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def preprocess_data(df, target):

    df = df.copy()

    # ================= CLEAN TARGET =================
    df = df[df[target].notna()]
    df = df.dropna(subset=[target])

    y = df[target]
    X = df.drop(columns=[target])

    # ================= FORCE TARGET CLEAN =================
    if y.dtype == "object":
        y = y.astype(str)

    if y.nunique() < 1:
        raise ValueError("Target column is empty or invalid")

    # ================= REMOVE BAD COLUMNS =================
    X = X.loc[:, X.nunique() > 1]   # remove constant columns

    # ================= HANDLE OBJECT COLUMNS =================
    cat_cols = X.select_dtypes(include=["object"]).columns

    for col in cat_cols:
        X[col] = X[col].fillna("Unknown")

    # ================= HANDLE NUMERIC =================
    num_cols = X.select_dtypes(include=[np.number]).columns

    for col in num_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].fillna(X[col].median() if X[col].notna().any() else 0)

    # ================= ENCODE =================
    X = pd.get_dummies(X, drop_first=True)

    # ================= FINAL CLEAN =================
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    if X.shape[0] < 2:
        raise ValueError("Not enough valid data after preprocessing")

    feature_names = X.columns

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X = pd.DataFrame(X, columns=feature_names)

    return X, y, scaler, feature_names