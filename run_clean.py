# =========================================================
# FILE: run_clean.py
# =========================================================

import pandas as pd

from tkinter import Tk
from tkinter.filedialog import askopenfilename

from services.auto_clean_ai import (
    SmartDataPreprocessor
)

# ==========================================
# FILE PICKER
# ==========================================

Tk().withdraw()

file_path = askopenfilename(

    title="Select Dataset",

    filetypes=[

        ("CSV Files", "*.csv"),

        ("Excel Files", "*.xlsx"),

        ("JSON Files", "*.json")
    ]
)

if not file_path:

    print("No file selected")

    exit()

# ==========================================
# LOAD DATASET
# ==========================================

try:

    if file_path.endswith(".csv"):

        df = pd.read_csv(file_path)

    elif file_path.endswith(".xlsx"):

        df = pd.read_excel(file_path)

    elif file_path.endswith(".json"):

        df = pd.read_json(file_path)

    else:

        raise Exception(
            "Unsupported file format"
        )

except Exception as e:

    print("Dataset Loading Error")

    print(e)

    exit()

# ==========================================
# ANALYZE
# ==========================================

processor = SmartDataPreprocessor()

recommendations = (
    processor.analyze_dataset(df)
)

print("\n================ AI RECOMMENDATIONS ================")

actions = {}

for rec in recommendations:

    print("\n--------------------------------")

    print("Column:", rec["column"])

    print("Type:", rec["dtype"])

    print("Missing:", rec["missing"])

    print("Recommendation:",
          rec["recommendation"])

    print("Reason:", rec["reason"])

    print("\nChoose Action")

    print("1 Mean Fill")

    print("2 Median Fill")

    print("3 Mode Fill")

    print("4 Forward Fill")

    print("5 Backward Fill")

    print("6 Label Encoding")

    print("7 OneHot Encoding")

    print("8 Frequency Encoding")

    print("9 Convert Numeric")

    print("10 Extract Date")

    print("11 StandardScaler")

    print("12 MinMaxScaler")

    print("13 RobustScaler")

    print("14 Drop Column")

    print("15 Ignore")

    choice = input("Enter Choice: ")

    mapping = {

        "1": "mean",

        "2": "median",

        "3": "mode",

        "4": "ffill",

        "5": "bfill",

        "6": "label_encode",

        "7": "onehot_encode",

        "8": "frequency_encode",

        "9": "convert_numeric",

        "10": "extract_date",

        "11": "standard_scaler",

        "12": "minmax_scaler",

        "13": "robust_scaler",

        "14": "drop_column",

        "15": "ignore"
    }

    actions[
        rec["column"]
    ] = mapping.get(
        choice,
        "ignore"
    )

# ==========================================
# CLEANING
# ==========================================

cleaned_df, steps = (
    processor.apply_cleaning(
        df,
        actions
    )
)

# ==========================================
# SAVE OUTPUT
# ==========================================

output_file = "cleaned_data.csv"

cleaned_df.to_csv(
    output_file,
    index=False
)

# ==========================================
# REPORT
# ==========================================

print("\n================ CLEANING REPORT ================")

for step in steps:

    print("✅", step)

print(
    "\nCleaned Dataset Saved As:",
    output_file
)

print("\n================ CLEANED DATA PREVIEW ================")

print(cleaned_df.head())