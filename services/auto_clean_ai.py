# =====================================================
# FILE: services/auto_clean_ai.py
# =====================================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)


class SmartDataPreprocessor:

    # =====================================================
    # INIT
    # =====================================================

    def __init__(self, verbose=True):

        self.verbose = verbose

        self.report = {}

    # =====================================================
    # ANALYZE DATASET
    # =====================================================

    def analyze_dataset(self, df):

        recommendations = []

        # =================================================
        # BASIC REPORT
        # =================================================

        self.report["original_shape"] = df.shape

        self.report["cleaned_shape"] = df.shape

        self.report["numeric_columns"] = (
            df.select_dtypes(include=np.number)
            .columns
            .tolist()
        )

        self.report["categorical_columns"] = (
            df.select_dtypes(include="object")
            .columns
            .tolist()
        )

        self.report["date_columns_detected"] = []

        self.report["numeric_converted_columns"] = []

        self.report["duplicates_removed"] = (
            int(df.duplicated().sum())
        )

        self.report["low_variance_removed"] = []

        self.report["scaling"] = "Not Applied Yet"

        # =================================================
        # COLUMN ANALYSIS
        # =================================================

        for col in df.columns:

            dtype = str(df[col].dtype)

            missing = round(
                df[col].isna().mean() * 100,
                2
            )

            recommendation = "No Action"

            reason = "Column already looks clean"

            # =============================================
            # OBJECT COLUMNS
            # =============================================

            if dtype == "object":

                # =========================================
                # CHECK PERCENTAGE VALUES
                # =========================================

                is_percent = (
                    df[col]
                    .astype(str)
                    .str.contains("%")
                    .mean() > 0.5
                )

                # =========================================
                # CHECK NUMERIC CONVERSION
                # =========================================

                converted_numeric = pd.to_numeric(
                    df[col],
                    errors="coerce"
                )

                numeric_ratio = (
                    converted_numeric.notna().mean()
                )

                # =========================================
                # SMART DATE DETECTION
                # =========================================

                if not is_percent:

                    converted_date = pd.to_datetime(
                        df[col],
                        errors="coerce"
                    )

                    date_ratio = (
                        converted_date.notna().mean()
                    )

                    if date_ratio > 0.7:

                        recommendation = (
                            "Extract Date Features"
                        )

                        reason = (
                            "Date-like column detected"
                        )

                        self.report[
                            "date_columns_detected"
                        ].append(col)

                # =========================================
                # NUMERIC DETECTION
                # =========================================

                if numeric_ratio > 0.8:

                    recommendation = (
                        "Convert To Numeric"
                    )

                    reason = (
                        "Column appears numeric"
                    )

                    self.report[
                        "numeric_converted_columns"
                    ].append(col)

                else:

                    unique_count = (
                        df[col].nunique()
                    )

                    # =====================================
                    # BINARY
                    # =====================================

                    if unique_count <= 2:

                        recommendation = (
                            "Label Encoding"
                        )

                        reason = (
                            "Binary categorical column"
                        )

                    # =====================================
                    # LOW CARDINALITY
                    # =====================================

                    elif unique_count <= 10:

                        recommendation = (
                            "OneHot Encoding"
                        )

                        reason = (
                            "Low cardinality categorical"
                        )

                    # =====================================
                    # HIGH CARDINALITY
                    # =====================================

                    else:

                        recommendation = (
                            "Frequency Encoding"
                        )

                        reason = (
                            "High cardinality categorical"
                        )

            # =============================================
            # MISSING VALUES
            # =============================================

            if missing > 0:

                if pd.api.types.is_numeric_dtype(
                    df[col]
                ):

                    skew = df[col].skew()

                    if abs(skew) > 1:

                        recommendation = (
                            "Median Fill"
                        )

                        reason = (
                            "Skewed numeric distribution"
                        )

                    else:

                        recommendation = (
                            "Mean Fill"
                        )

                        reason = (
                            "Normal numeric distribution"
                        )

                else:

                    recommendation = (
                        "Mode Fill"
                    )

                    reason = (
                        "Categorical missing values"
                    )

            recommendations.append({

                "column": col,

                "dtype": dtype,

                "missing": f"{missing}%",

                "recommendation": recommendation,

                "reason": reason
            })

        return recommendations

    # =====================================================
    # APPLY CLEANING
    # =====================================================

    def apply_cleaning(self, df, actions):

        df = df.copy()

        steps = []

        # =================================================
        # REMOVE DUPLICATES
        # =================================================

        before = len(df)

        df = df.drop_duplicates()

        removed = before - len(df)

        steps.append(
            f"Removed {removed} duplicate rows"
        )

        # =================================================
        # APPLY USER ACTIONS
        # =================================================

        for col, action in actions.items():

            if col not in df.columns:
                continue

            try:

                # =========================================
                # MEAN FILL
                # =========================================

                if action == "mean":

                    df[col] = df[col].fillna(
                        df[col].mean()
                    )

                    steps.append(
                        f"{col}: Mean Fill Applied"
                    )

                # =========================================
                # MEDIAN FILL
                # =========================================

                elif action == "median":

                    df[col] = df[col].fillna(
                        df[col].median()
                    )

                    steps.append(
                        f"{col}: Median Fill Applied"
                    )

                # =========================================
                # MODE FILL
                # =========================================

                elif action == "mode":

                    df[col] = df[col].fillna(
                        df[col].mode()[0]
                    )

                    steps.append(
                        f"{col}: Mode Fill Applied"
                    )

                # =========================================
                # FORWARD FILL
                # =========================================

                elif action == "ffill":

                    df[col] = df[col].ffill()

                    steps.append(
                        f"{col}: Forward Fill Applied"
                    )

                # =========================================
                # BACKWARD FILL
                # =========================================

                elif action == "bfill":

                    df[col] = df[col].bfill()

                    steps.append(
                        f"{col}: Backward Fill Applied"
                    )

                # =========================================
                # LABEL ENCODING
                # =========================================

                elif action == "label_encode":

                    le = LabelEncoder()

                    df[col] = le.fit_transform(
                        df[col].astype(str)
                    )

                    steps.append(
                        f"{col}: Label Encoded"
                    )

                # =========================================
                # ONE HOT ENCODING
                # =========================================

                elif action == "onehot_encode":

                    dummies = pd.get_dummies(
                        df[col],
                        prefix=col
                    )

                    df = pd.concat(
                        [
                            df.drop(columns=[col]),
                            dummies
                        ],
                        axis=1
                    )

                    steps.append(
                        f"{col}: OneHot Encoded"
                    )

                # =========================================
                # FREQUENCY ENCODING
                # =========================================

                elif action == "frequency_encode":

                    freq = (
                        df[col]
                        .value_counts(normalize=True)
                    )

                    df[col] = df[col].map(freq)

                    steps.append(
                        f"{col}: Frequency Encoded"
                    )

                # =========================================
                # CONVERT NUMERIC
                # =========================================

                elif action == "convert_numeric":

                    df[col] = pd.to_numeric(
                        df[col],
                        errors="coerce"
                    )

                    steps.append(
                        f"{col}: Converted To Numeric"
                    )

                # =========================================
                # CONVERT STRING
                # =========================================

                elif action == "convert_string":

                    df[col] = df[col].astype(str)

                    steps.append(
                        f"{col}: Converted To String"
                    )

                # =========================================
                # CONVERT DATETIME
                # =========================================

                elif action == "convert_datetime":

                    df[col] = pd.to_datetime(
                        df[col],
                        errors="coerce"
                    )

                    steps.append(
                        f"{col}: Converted To Datetime"
                    )

                # =========================================
                # DATE FEATURE EXTRACTION
                # =========================================

                elif action == "extract_date":

                    temp = pd.to_datetime(
                        df[col],
                        errors="coerce"
                    )

                    df[col + "_year"] = (
                        temp.dt.year
                    )

                    df[col + "_month"] = (
                        temp.dt.month
                    )

                    df[col + "_day"] = (
                        temp.dt.day
                    )

                    df[col + "_weekday"] = (
                        temp.dt.weekday
                    )

                    steps.append(
                        f"{col}: Date Features Extracted"
                    )

                # =========================================
                # STANDARD SCALER
                # =========================================

                elif action == "standard_scaler":

                    scaler = StandardScaler()

                    df[[col]] = scaler.fit_transform(
                        df[[col]]
                    )

                    self.report["scaling"] = (
                        "StandardScaler"
                    )

                    steps.append(
                        f"{col}: StandardScaler Applied"
                    )

                # =========================================
                # MINMAX SCALER
                # =========================================

                elif action == "minmax_scaler":

                    scaler = MinMaxScaler()

                    df[[col]] = scaler.fit_transform(
                        df[[col]]
                    )

                    self.report["scaling"] = (
                        "MinMaxScaler"
                    )

                    steps.append(
                        f"{col}: MinMaxScaler Applied"
                    )

                # =========================================
                # ROBUST SCALER
                # =========================================

                elif action == "robust_scaler":

                    scaler = RobustScaler()

                    df[[col]] = scaler.fit_transform(
                        df[[col]]
                    )

                    self.report["scaling"] = (
                        "RobustScaler"
                    )

                    steps.append(
                        f"{col}: RobustScaler Applied"
                    )

                # =========================================
                # DROP COLUMN
                # =========================================

                elif action == "drop_column":

                    df = df.drop(
                        columns=[col]
                    )

                    steps.append(
                        f"{col}: Column Dropped"
                    )

            except Exception as e:

                steps.append(
                    f"{col}: ERROR -> {str(e)}"
                )

        # =================================================
        # FINAL CLEANING
        # =================================================

        df = df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        df = df.fillna(0)

        self.report["cleaned_shape"] = (
            df.shape
        )

        return df, steps