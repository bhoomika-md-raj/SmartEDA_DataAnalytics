import pandas as pd
import smarteda as se

# Load dataset
df = pd.read_csv(r"C:\Users\Dell\Downloads\hr_dashboard_data.csv")

print(se.basic_eda(df))


