# ============================================================
# GLOBAL RETAIL INTELLIGENCE PLATFORM (GRIP)
# ETL + FEATURE ENGINEERING
# Dataset: Order Items
# ============================================================

import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. FILE CONFIGURATION
# ------------------------------------------------------------

INPUT_FILE = "order_items.csv"
OUTPUT_FILE = "order_items_cleaned.csv"


# ------------------------------------------------------------
# 2. DATA EXTRACTION
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Order Items dataset loaded successfully!")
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

print("\nFirst 5 Records:")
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
# 6. DUPLICATE REMOVAL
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


# ------------------------------------------------------------
# 8. ID CLEANING
# ------------------------------------------------------------

df["order_id"] = (
    df["order_id"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df["product_id"] = (
    df["product_id"]
    .astype(str)
    .str.strip()
    .str.upper()
)


# ------------------------------------------------------------
# 9. ID VALIDATION
# ------------------------------------------------------------

print("\nMissing Order IDs:",
      df["order_id"].isnull().sum())

print(
    "Missing Product IDs:",
    df["product_id"].isnull().sum()
)

print(
    "Unique Orders:",
    df["order_id"].nunique()
)

print(
    "Unique Products:",
    df["product_id"].nunique()
)


# ------------------------------------------------------------
# 10. NUMERICAL CONVERSION
# ------------------------------------------------------------

numeric_columns = [
    "quantity",
    "unit_price",
    "discount_percentage",
    "discount_amount",
    "gross_sales",
    "tax_amount",
    "shipping_cost",
    "net_sales",
    "product_cost",
    "profit"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ------------------------------------------------------------
# 11. QUANTITY VALIDATION
# ------------------------------------------------------------

invalid_quantity = (
    df["quantity"] <= 0
).sum()

print(
    "\nInvalid Quantity Records:",
    invalid_quantity
)

df.loc[
    df["quantity"] <= 0,
    "quantity"
] = np.nan

df["quantity"] = (
    df["quantity"]
    .fillna(1)
    .astype(int)
)


# ------------------------------------------------------------
# 12. FINANCIAL VALIDATION
# ------------------------------------------------------------

financial_columns = [
    "unit_price",
    "discount_amount",
    "gross_sales",
    "tax_amount",
    "shipping_cost",
    "net_sales",
    "product_cost"
]

for col in financial_columns:

    print(
        col,
        "Negative Values:",
        (df[col] < 0).sum()
    )


# ------------------------------------------------------------
# 13. DISCOUNT VALIDATION
# ------------------------------------------------------------

invalid_discount = (
    (df["discount_percentage"] < 0) |
    (df["discount_percentage"] > 1)
).sum()

print(
    "\nInvalid Discount Records:",
    invalid_discount
)


# ------------------------------------------------------------
# 14. DISCOUNT DISPLAY FEATURE
# ------------------------------------------------------------

df["discount_percentage_display"] = (
    df["discount_percentage"] * 100
).round(2)


# ------------------------------------------------------------
# 15. GROSS SALES VALIDATION
# ------------------------------------------------------------

df["calculated_gross_sales"] = (
    df["quantity"] *
    df["unit_price"]
).round(2)

df["gross_sales_difference"] = (
    df["gross_sales"] -
    df["calculated_gross_sales"]
).round(2)

print(
    "\nGross Sales Mismatches:",
    (
        df["gross_sales_difference"]
        .abs() > 0.01
    ).sum()
)


# ------------------------------------------------------------
# 16. DISCOUNT AMOUNT VALIDATION
# ------------------------------------------------------------

df["calculated_discount_amount"] = (
    df["gross_sales"] *
    df["discount_percentage"]
).round(2)

df["discount_difference"] = (
    df["discount_amount"] -
    df["calculated_discount_amount"]
).round(2)

print(
    "Discount Mismatches:",
    (
        df["discount_difference"]
        .abs() > 0.02
    ).sum()
)


# ------------------------------------------------------------
# 17. NET SALES VALIDATION
# ------------------------------------------------------------

df["calculated_net_sales"] = (
    df["gross_sales"]
    - df["discount_amount"]
    + df["tax_amount"]
    - df["shipping_cost"]
).round(2)

df["net_sales_difference"] = (
    df["net_sales"] -
    df["calculated_net_sales"]
).round(2)

print(
    "Net Sales Mismatches:",
    (
        df["net_sales_difference"]
        .abs() > 0.02
    ).sum()
)


# ------------------------------------------------------------
# 18. PROFIT VALIDATION
# ------------------------------------------------------------

df["calculated_profit"] = (
    df["net_sales"]
    - df["product_cost"]
    - df["shipping_cost"]
).round(2)

df["profit_difference"] = (
    df["profit"] -
    df["calculated_profit"]
).round(2)

print(
    "Profit Mismatches:",
    (
        df["profit_difference"]
        .abs() > 0.02
    ).sum()
)


# ------------------------------------------------------------
# 19. PROFIT MARGIN
# ------------------------------------------------------------

df["profit_margin_percentage"] = np.where(
    df["net_sales"] > 0,
    (
        df["profit"] /
        df["net_sales"]
    ) * 100,
    0
)

df["profit_margin_percentage"] = (
    df["profit_margin_percentage"]
    .round(2)
)


# ------------------------------------------------------------
# 20. DISCOUNT AMOUNT PERCENTAGE
# ------------------------------------------------------------

df["discount_amount_percentage"] = np.where(
    df["gross_sales"] > 0,
    (
        df["discount_amount"] /
        df["gross_sales"]
    ) * 100,
    0
)

df["discount_amount_percentage"] = (
    df["discount_amount_percentage"]
    .round(2)
)


# ------------------------------------------------------------
# 21. PROFIT CATEGORY
# ------------------------------------------------------------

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
# 22. SALES CATEGORY
# ------------------------------------------------------------

df["sales_category"] = np.select(
    [
        df["net_sales"] <= 0,
        df["net_sales"] < 500,
        df["net_sales"] < 1000,
        df["net_sales"] >= 1000
    ],
    [
        "No Sales",
        "Low Value",
        "Medium Value",
        "High Value"
    ],
    default="Unknown"
)


# ------------------------------------------------------------
# 23. QUANTITY CATEGORY
# ------------------------------------------------------------

df["quantity_category"] = np.select(
    [
        df["quantity"] == 1,
        df["quantity"].between(2, 3),
        df["quantity"].between(4, 5),
        df["quantity"] > 5
    ],
    [
        "Single Item",
        "Small Quantity",
        "Medium Quantity",
        "Large Quantity"
    ],
    default="Unknown"
)


# ------------------------------------------------------------
# 24. ROUND FINANCIAL COLUMNS
# ------------------------------------------------------------

money_columns = [
    "unit_price",
    "discount_amount",
    "gross_sales",
    "tax_amount",
    "shipping_cost",
    "net_sales",
    "product_cost",
    "profit"
]

for col in money_columns:

    df[col] = df[col].round(2)


# ------------------------------------------------------------
# 25. REMOVE VALIDATION-ONLY COLUMNS
# ------------------------------------------------------------

validation_columns = [
    "calculated_gross_sales",
    "gross_sales_difference",
    "calculated_discount_amount",
    "discount_difference",
    "calculated_net_sales",
    "net_sales_difference",
    "calculated_profit",
    "profit_difference"
]

df = df.drop(
    columns=validation_columns
)


# ------------------------------------------------------------
# 26. FINAL QUALITY CHECK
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

print("\nProfit Categories:")
print(df["profit_category"].value_counts())

print("\nQuantity Categories:")
print(df["quantity_category"].value_counts())


# ------------------------------------------------------------
# 27. EXPORT
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nETL completed successfully!")
print("Output file:", OUTPUT_FILE)