import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_pipeline(df):

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']):
        df[col] = le.fit_transform(df[col].astype(str))

    scaler = StandardScaler()
    num_cols = df.select_dtypes(include=['int64','float64']).columns
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df