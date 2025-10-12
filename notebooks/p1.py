# 🔹 UNIVERSAL AUTO DATA CLEANER 🔹
# Works for any dataset automatically — built for ML preprocessing

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from ydata_profiling import ProfileReport

# === STEP 1: Load Dataset ===
file_path = r"C:\Users\Harsha S R\OneDrive\Desktop\Datathon Data\healthcare-dataset-stroke-data.csv"  # <-- change to your dataset file path (.csv, .xlsx)
if file_path.endswith(".xlsx"):
    df = pd.read_excel(file_path)
else:
    df = pd.read_csv(file_path)

print(f"✅ Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")

# === STEP 2: Basic Info ===
print("\n📊 Basic Info:")
print(df.info())

# === STEP 3: Drop fully empty columns ===
df.dropna(axis=1, how='all', inplace=True)

# === STEP 4: Drop columns with >40% missing values ===
threshold = 0.4
df = df.loc[:, df.isnull().mean() < threshold]

# === STEP 5: Handle missing values ===
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# === STEP 6: Drop duplicates ===
df.drop_duplicates(inplace=True)

# === STEP 7: Remove irrelevant columns ===
irrelevant_cols = [col for col in df.columns if 'id' in col.lower() or 'unnamed' in col.lower()]
df.drop(columns=irrelevant_cols, inplace=True, errors='ignore')

# === STEP 8: Encode categorical features ===
df = pd.get_dummies(df, drop_first=True)

# === STEP 9: Detect and remove outliers ===
# Only apply outlier detection to numeric columns
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
if len(numeric_cols) > 0:
    Q1 = df[numeric_cols].quantile(0.25)
    Q3 = df[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    outlier_mask = ((df[numeric_cols] < (Q1 - 1.5 * IQR)) | (df[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
    df = df[~outlier_mask]

# === STEP 10: Scale the data ===
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df.select_dtypes(include=['float64', 'int64']))
df_scaled = pd.DataFrame(scaled_data, columns=df.select_dtypes(include=['float64', 'int64']).columns)

# === STEP 11: Save Cleaned Data ===
output_path = "cleaned_dataset.csv"
df_scaled.to_csv(output_path, index=False)
print(f"\n💾 Cleaned dataset saved as: {output_path}")
print(f"✅ Final shape: {df_scaled.shape}")

# === STEP 12: (Optional) Generate Profiling Report ===
report = ProfileReport(df, title="Data Profiling Report", explorative=True)
report.to_file("data_profile_report.html")
print("\n📑 Profiling report saved as data_profile_report.html")
