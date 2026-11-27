# ============================================================
# GLOBAL RETAIL INTELLIGENCE PLATFORM (GRIP)
# ETL + FEATURE ENGINEERING
# Dataset: Sales / E-commerce Sales
# ============================================================

import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. FILE CONFIGURATION
# ------------------------------------------------------------

INPUT_FILE = "sales.csv"
OUTPUT_FILE = "sales_cleaned.csv"


# ------------------------------------------------------------
# 2. DATA EXTRACTION
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Sales dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# ------------------------------------------------------------
# 3. RAW DATA BACKUP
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
# 6. REMOVE COMPLETE DUPLICATES
# ------------------------------------------------------------

print(
    "\nDuplicate Records:",
    df.duplicated().sum()
)

df = df.drop_duplicates()

print(
    "Rows after duplicate removal:",
    len(df)
)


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
    "order_id",
    "customer_name",
    "gender",
    "customer_segment",
    "customer_city",
    "customer_state",
    "customer_country",
    "region",
    "payment_method",
    "shipping_method",
    "order_status",
    "review_status",
    "return_status",
    "campaign",
    "coupon"
]

for col in text_columns:

    if col in df.columns:

        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
        )


# ------------------------------------------------------------
# 9. DATE CONVERSION
# ------------------------------------------------------------

if "order_date" in df.columns:

    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce"
    )


# ------------------------------------------------------------
# 10. TIME CONVERSION
# ------------------------------------------------------------

if "order_time" in df.columns:

    df["order_time"] = pd.to_datetime(
        df["order_time"],
        format="%H:%M:%S",
        errors="coerce"
    ).dt.time


# ------------------------------------------------------------
# 11. MISSING VALUE HANDLING
# ------------------------------------------------------------

if "delivery_days" in df.columns:

    df["delivery_days"] = pd.to_numeric(
        df["delivery_days"],
        errors="coerce"
    )

    df["delivery_days"] = (
        df["delivery_days"]
        .fillna(df["delivery_days"].median())
    )


if "estimated_delivery_days" in df.columns:

    df["estimated_delivery_days"] = pd.to_numeric(
        df["estimated_delivery_days"],
        errors="coerce"
    )

    df["estimated_delivery_days"] = (
        df["estimated_delivery_days"]
        .fillna(
            df["estimated_delivery_days"].median()
        )
    )


if "customer_rating" in df.columns:

    df["customer_rating"] = pd.to_numeric(
        df["customer_rating"],
        errors="coerce"
    )

    df["customer_rating"] = (
        df["customer_rating"]
        .fillna(df["customer_rating"].median())
    )


# ------------------------------------------------------------
# 12. REVIEW STATUS
# ------------------------------------------------------------

if "review_status" in df.columns:

    df["review_status"] = (
        df["review_status"]
        .replace(
            ["nan", "NaN", ""],
            np.nan
        )
        .fillna("No Review")
    )


# ------------------------------------------------------------
# 13. RETURN STATUS
# ------------------------------------------------------------

if "return_status" in df.columns:

    df["return_status"] = (
        df["return_status"]
        .replace(
            ["nan", "NaN", ""],
            np.nan
        )
        .fillna("No Return")
    )


# ------------------------------------------------------------
# 14. CAMPAIGN
# ------------------------------------------------------------

if "campaign" in df.columns:

    df["campaign"] = (
        df["campaign"]
        .replace(
            ["nan", "NaN", ""],
            np.nan
        )
        .fillna("No Campaign")
    )


# ------------------------------------------------------------
# 15. COUPON
# ------------------------------------------------------------

if "coupon" in df.columns:

    df["coupon"] = (
        df["coupon"]
        .replace(
            ["nan", "NaN", ""],
            np.nan
        )
        .fillna("No Coupon")
    )


# ------------------------------------------------------------
# 16. GENDER STANDARDIZATION
# ------------------------------------------------------------

if "gender" in df.columns:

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
# 17. CUSTOMER AGE VALIDATION
# ------------------------------------------------------------

if "customer_age" in df.columns:

    df["customer_age"] = pd.to_numeric(
        df["customer_age"],
        errors="coerce"
    )

    invalid_age = (
        (df["customer_age"] < 18) |
        (df["customer_age"] > 100)
    )

    df.loc[
        invalid_age,
        "customer_age"
    ] = np.nan


# ------------------------------------------------------------
# 18. AGE GROUP FEATURE
# ------------------------------------------------------------

if "customer_age" in df.columns:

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
# 19. QUANTITY VALIDATION
# ------------------------------------------------------------

if "quantity" in df.columns:

    df["quantity"] = pd.to_numeric(
        df["quantity"],
        errors="coerce"
    )

    df.loc[
        df["quantity"] <= 0,
        "quantity"
    ] = np.nan


# ------------------------------------------------------------
# 20. FINANCIAL COLUMN CONVERSION
# ------------------------------------------------------------

financial_columns = [
    "gross_sales",
    "discount_amount",
    "tax_amount",
    "shipping_cost",
    "net_sales",
    "product_cost",
    "profit"
]

for col in financial_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# ------------------------------------------------------------
# 21. DELIVERY VARIANCE
# ------------------------------------------------------------

if (
    "delivery_days" in df.columns and
    "estimated_delivery_days" in df.columns
):

    df["delivery_variance"] = (
        df["delivery_days"] -
        df["estimated_delivery_days"]
    )


# ------------------------------------------------------------
# 22. DELIVERY PERFORMANCE
# ------------------------------------------------------------

if "delivery_variance" in df.columns:

    df["delivery_performance"] = np.select(
        [
            df["delivery_variance"] < 0,
            df["delivery_variance"] == 0,
            df["delivery_variance"] > 0
        ],
        [
            "Early",
            "On Time",
            "Delayed"
        ],
        default="Unknown"
    )


# ------------------------------------------------------------
# 23. DISCOUNT PERCENTAGE
# ------------------------------------------------------------

if (
    "discount_amount" in df.columns and
    "gross_sales" in df.columns
):

    df["discount_percentage"] = np.where(
        df["gross_sales"] > 0,
        (
            df["discount_amount"] /
            df["gross_sales"]
        ) * 100,
        0
    )

    df["discount_percentage"] = (
        df["discount_percentage"]
        .round(2)
    )


# ------------------------------------------------------------
# 24. PROFIT CATEGORY
# ------------------------------------------------------------

if "profit" in df.columns:

    df["profit_category"] = np.select(
        [
            df["profit"] < 0,
            df["profit"] == 0,
            df["profit"] > 0
        ],
        [
            "Loss",
            "Break-even",
            "Profit"
        ],
        default="Unknown"
    )


# ------------------------------------------------------------
# 25. ORDER VALUE CATEGORY
# ------------------------------------------------------------

if "net_sales" in df.columns:

    df["order_value_category"] = np.select(
        [
            df["net_sales"] < 500,
            df["net_sales"].between(500, 999.99),
            df["net_sales"] >= 1000
        ],
        [
            "Low Value",
            "Medium Value",
            "High Value"
        ],
        default="Unknown"
    )


# ------------------------------------------------------------
# 26. ORDER YEAR
# ------------------------------------------------------------

if "order_date" in df.columns:

    df["order_year"] = (
        df["order_date"].dt.year
    )


# ------------------------------------------------------------
# 27. ORDER MONTH
# ------------------------------------------------------------

if "order_date" in df.columns:

    df["order_month"] = (
        df["order_date"].dt.month
    )


# ------------------------------------------------------------
# 28. ORDER MONTH NAME
# ------------------------------------------------------------

if "order_date" in df.columns:

    df["order_month_name"] = (
        df["order_date"]
        .dt.month_name()
    )


# ------------------------------------------------------------
# 29. CUSTOMER VALUE CATEGORY
# ------------------------------------------------------------

if "customer_lifetime_value" in df.columns:

    df["customer_lifetime_value"] = pd.to_numeric(
        df["customer_lifetime_value"],
        errors="coerce"
    )

    df["customer_value_category"] = pd.qcut(
        df["customer_lifetime_value"],
        q=4,
        labels=[
            "Low Value",
            "Medium Value",
            "High Value",
            "Very High Value"
        ],
        duplicates="drop"
    )


# ------------------------------------------------------------
# 30. FINAL DATA QUALITY CHECK
# ------------------------------------------------------------

print("\n========== FINAL QUALITY CHECK ==========")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nMissing Values:")
print(df.isnull().sum())

print(
    "\nDuplicate Records:",
    df.duplicated().sum()
)


# ------------------------------------------------------------
# 31. EXPORT
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nETL completed successfully!")
print("Output file:", OUTPUT_FILE)