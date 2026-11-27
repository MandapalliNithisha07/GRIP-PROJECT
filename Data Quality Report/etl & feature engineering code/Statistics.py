# ============================================================
# GLOBAL RETAIL INTELLIGENCE PLATFORM (GRIP)
# ETL + FEATURE ENGINEERING
# Dataset: Dataset Statistics
# ============================================================

import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. FILE CONFIGURATION
# ------------------------------------------------------------

INPUT_FILE = "dataset_statistics.csv"
OUTPUT_FILE = "dataset_statistics_cleaned.csv"


# ------------------------------------------------------------
# 2. DATA EXTRACTION
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Dataset Statistics loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# ------------------------------------------------------------
# 3. RAW BACKUP
# ------------------------------------------------------------

raw_df = df.copy()


# ------------------------------------------------------------
# 4. DATA PROFILING
# ------------------------------------------------------------

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nData:")
print(df.head())


# ------------------------------------------------------------
# 5. MISSING VALUES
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
# 6. DUPLICATE CHECK
# ------------------------------------------------------------

print(
    "\nDuplicate Records:",
    df.duplicated().sum()
)

df = df.drop_duplicates()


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
# 8. NUMERICAL COUNT CONVERSION
# ------------------------------------------------------------

count_columns = [
    "total_transactions",
    "total_columns",
    "total_customers",
    "total_products_used"
]

for col in count_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ------------------------------------------------------------
# 9. COUNT VALIDATION
# ------------------------------------------------------------

for col in count_columns:

    invalid = (df[col] < 0).sum()

    print(
        col,
        "Invalid Values:",
        invalid
    )


# ------------------------------------------------------------
# 10. CURRENCY TRANSFORMATION
# ------------------------------------------------------------

currency_columns = [
    "total_revenue",
    "total_profit",
    "average_order_value"
]

for col in currency_columns:

    df[col] = (
        df[col]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
    )

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ------------------------------------------------------------
# 11. PERCENTAGE TRANSFORMATION
# ------------------------------------------------------------

percentage_columns = [
    "return_rate",
    "cancellation_rate"
]

for col in percentage_columns:

    df[col] = (
        df[col]
        .astype(str)
        .str.replace("%", "", regex=False)
    )

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ------------------------------------------------------------
# 12. DATE RANGE TRANSFORMATION
# ------------------------------------------------------------

date_split = df["date_range"].str.split(
    " to ",
    expand=True
)

df["start_date"] = pd.to_datetime(
    date_split[0],
    errors="coerce"
)

df["end_date"] = pd.to_datetime(
    date_split[1],
    errors="coerce"
)


# ------------------------------------------------------------
# 13. ANALYSIS PERIOD
# ------------------------------------------------------------

df["analysis_period_days"] = (
    df["end_date"] -
    df["start_date"]
).dt.days + 1


# ------------------------------------------------------------
# 14. PROFIT MARGIN FEATURE
# ------------------------------------------------------------

df["profit_margin_percentage"] = np.where(
    df["total_revenue"] > 0,
    (
        df["total_profit"] /
        df["total_revenue"]
    ) * 100,
    0
)

df["profit_margin_percentage"] = (
    df["profit_margin_percentage"].round(2)
)


# ------------------------------------------------------------
# 15. TRANSACTIONS PER CUSTOMER
# ------------------------------------------------------------

df["transactions_per_customer"] = np.where(
    df["total_customers"] > 0,
    (
        df["total_transactions"] /
        df["total_customers"]
    ),
    0
)

df["transactions_per_customer"] = (
    df["transactions_per_customer"].round(2)
)


# ------------------------------------------------------------
# 16. CALCULATED AOV
# ------------------------------------------------------------

df["calculated_average_order_value"] = np.where(
    df["total_transactions"] > 0,
    (
        df["total_revenue"] /
        df["total_transactions"]
    ),
    0
)

df["calculated_average_order_value"] = (
    df["calculated_average_order_value"].round(2)
)


# ------------------------------------------------------------
# 17. REVENUE / PROFIT VALIDATION
# ------------------------------------------------------------

if df["total_profit"].iloc[0] <= \
        df["total_revenue"].iloc[0]:

    print(
        "\nProfit validation: PASS"
    )

else:

    print(
        "\nProfit validation: CHECK"
    )


# ------------------------------------------------------------
# 18. ROUND FINANCIAL VALUES
# ------------------------------------------------------------

for col in currency_columns:
    df[col] = df[col].round(2)


# ------------------------------------------------------------
# 19. FINAL QUALITY CHECK
# ------------------------------------------------------------

print("\n========== FINAL QUALITY CHECK ==========")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nMissing Values:")
print(df.isnull().sum())

print(
    "\nDuplicate Rows:",
    df.duplicated().sum()
)


# ------------------------------------------------------------
# 20. EXPORT
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nETL completed successfully!")
print("Output file:", OUTPUT_FILE)