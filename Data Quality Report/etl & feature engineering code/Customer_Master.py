# ============================================================
# GLOBAL RETAIL INTELLIGENCE PLATFORM (GRIP)
# ETL + FEATURE ENGINEERING
# Dataset: Customer Master
# ============================================================

import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. FILE CONFIGURATION
# ------------------------------------------------------------

INPUT_FILE = "customer_master.csv"
OUTPUT_FILE = "customer_master_cleaned.csv"


# ------------------------------------------------------------
# 2. DATA EXTRACTION
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Customer Master dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# ------------------------------------------------------------
# 3. RAW DATA BACKUP
# ------------------------------------------------------------

raw_df = df.copy()


# ------------------------------------------------------------
# 4. DATA PROFILING
# ------------------------------------------------------------

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nFirst 5 Records:")
print(df.head())


# ------------------------------------------------------------
# 5. MISSING VALUE REPORT
# ------------------------------------------------------------

missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage":
        (df.isnull().sum() / len(df) * 100).round(2)
})

print("\nMissing Value Report:")
print(missing_report)


# ------------------------------------------------------------
# 6. REMOVE DUPLICATES
# ------------------------------------------------------------

print("\nDuplicate Records:",
      df.duplicated().sum())

df = df.drop_duplicates()

print("Rows after duplicate removal:", len(df))


# ------------------------------------------------------------
# 7. STANDARDIZE COLUMN NAMES
# ------------------------------------------------------------

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("\nStandardized Columns:")
print(df.columns.tolist())


# ------------------------------------------------------------
# 8. TEXT CLEANING
# ------------------------------------------------------------

text_columns = [
    "customer_id",
    "customer_name",
    "gender",
    "customer_segment",
    "customer_city",
    "customer_state",
    "customer_country",
    "region"
]

for col in text_columns:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
        )


# ------------------------------------------------------------
# 9. CUSTOMER ID STANDARDIZATION
# ------------------------------------------------------------

df["customer_id"] = (
    df["customer_id"]
    .str.upper()
    .str.strip()
)

print("\nUnique Customers:",
      df["customer_id"].nunique())

print(
    "Duplicate Customer IDs:",
    df["customer_id"].duplicated().sum()
)


# ------------------------------------------------------------
# 10. GENDER STANDARDIZATION
# ------------------------------------------------------------

gender_mapping = {
    "m": "Male",
    "male": "Male",
    "man": "Male",
    "f": "Female",
    "female": "Female",
    "woman": "Female"
}

df["gender"] = (
    df["gender"]
    .str.lower()
    .map(gender_mapping)
    .fillna("Unknown")
)


# ------------------------------------------------------------
# 11. STANDARDIZE CUSTOMER SEGMENT
# ------------------------------------------------------------

df["customer_segment"] = (
    df["customer_segment"]
    .str.strip()
    .str.title()
)


# ------------------------------------------------------------
# 12. STANDARDIZE LOCATION FIELDS
# ------------------------------------------------------------

location_columns = [
    "customer_city",
    "customer_state",
    "customer_country",
    "region"
]

for col in location_columns:
    df[col] = (
        df[col]
        .str.strip()
        .str.title()
    )


# ------------------------------------------------------------
# 13. NUMERICAL CONVERSION
# ------------------------------------------------------------

df["customer_age"] = pd.to_numeric(
    df["customer_age"],
    errors="coerce"
)

df["customer_acquisition_cost"] = pd.to_numeric(
    df["customer_acquisition_cost"],
    errors="coerce"
)


# ------------------------------------------------------------
# 14. AGE VALIDATION
# ------------------------------------------------------------

invalid_age = (
    (df["customer_age"] < 18) |
    (df["customer_age"] > 100)
)

print(
    "\nInvalid Age Records:",
    invalid_age.sum()
)

df.loc[invalid_age, "customer_age"] = np.nan


# ------------------------------------------------------------
# 15. AGE GROUP FEATURE
# ------------------------------------------------------------

df["age_group"] = pd.cut(
    df["customer_age"],
    bins=[0, 25, 35, 45, 55, 65, 100],
    labels=[
        "18-25",
        "26-35",
        "36-45",
        "46-55",
        "56-65",
        "65+"
    ],
    include_lowest=True
)


# ------------------------------------------------------------
# 16. ACQUISITION COST VALIDATION
# ------------------------------------------------------------

df.loc[
    df["customer_acquisition_cost"] < 0,
    "customer_acquisition_cost"
] = np.nan


# ------------------------------------------------------------
# 17. POSTAL CODE STANDARDIZATION
# ------------------------------------------------------------

df["customer_postal_code"] = (
    df["customer_postal_code"]
    .astype(str)
    .str.replace(".0", "", regex=False)
    .str.strip()
)


# ------------------------------------------------------------
# 18. FINAL VALIDATION
# ------------------------------------------------------------

print("\n========== FINAL QUALITY CHECK ==========")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:",
      df.duplicated().sum())

print("\nDuplicate Customer IDs:",
      df["customer_id"].duplicated().sum())


# ------------------------------------------------------------
# 19. EXPORT
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nETL completed successfully!")
print("Output file:", OUTPUT_FILE)