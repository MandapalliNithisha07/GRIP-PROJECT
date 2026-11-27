# ============================================================
# GLOBAL RETAIL INTELLIGENCE PLATFORM (GRIP)
# ETL + FEATURE ENGINEERING
# Dataset: Product Catalog
# ============================================================

import pandas as pd
import numpy as np


# ------------------------------------------------------------
# 1. FILE CONFIGURATION
# ------------------------------------------------------------

INPUT_FILE = "product_catalog.csv"
OUTPUT_FILE = "product_catalog_cleaned.csv"


# ------------------------------------------------------------
# 2. DATA EXTRACTION
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Product Catalog loaded successfully!")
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
# 8. TEXT CLEANING
# ------------------------------------------------------------

text_columns = [
    "product_id",
    "product_name",
    "product_category",
    "product_subcategory",
    "brand",
    "supplier"
]

for col in text_columns:

    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
    )


# ------------------------------------------------------------
# 9. PRODUCT ID STANDARDIZATION
# ------------------------------------------------------------

df["product_id"] = (
    df["product_id"]
    .str.upper()
    .str.strip()
)

print(
    "\nUnique Product IDs:",
    df["product_id"].nunique()
)

print(
    "Duplicate Product IDs:",
    df["product_id"].duplicated().sum()
)


# ------------------------------------------------------------
# 10. NUMERICAL CONVERSION
# ------------------------------------------------------------

numeric_columns = [
    "unit_price",
    "product_cost",
    "product_rating"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ------------------------------------------------------------
# 11. UNIT PRICE VALIDATION
# ------------------------------------------------------------

print(
    "\nMinimum Unit Price:",
    df["unit_price"].min()
)

print(
    "Maximum Unit Price:",
    df["unit_price"].max()
)

print(
    "Invalid Unit Prices:",
    (df["unit_price"] <= 0).sum()
)


# ------------------------------------------------------------
# 12. PRODUCT COST VALIDATION
# ------------------------------------------------------------

print(
    "\nMinimum Product Cost:",
    df["product_cost"].min()
)

print(
    "Maximum Product Cost:",
    df["product_cost"].max()
)

print(
    "Invalid Product Costs:",
    (df["product_cost"] <= 0).sum()
)


# ------------------------------------------------------------
# 13. PRODUCT RATING VALIDATION
# ------------------------------------------------------------

invalid_rating = (
    (df["product_rating"] < 0) |
    (df["product_rating"] > 5)
).sum()

print(
    "\nInvalid Rating Records:",
    invalid_rating
)


# ------------------------------------------------------------
# 14. COST VS PRICE VALIDATION
# ------------------------------------------------------------

cost_greater_than_price = (
    df["product_cost"] >
    df["unit_price"]
).sum()

print(
    "\nProduct Cost > Unit Price:",
    cost_greater_than_price
)


# ------------------------------------------------------------
# 15. PRODUCT MARGIN
# ------------------------------------------------------------

df["product_margin"] = (
    df["unit_price"] -
    df["product_cost"]
).round(2)


# ------------------------------------------------------------
# 16. PRODUCT MARGIN PERCENTAGE
# ------------------------------------------------------------

df["product_margin_percentage"] = np.where(
    df["unit_price"] > 0,
    (
        df["product_margin"] /
        df["unit_price"]
    ) * 100,
    0
)

df["product_margin_percentage"] = (
    df["product_margin_percentage"]
    .round(2)
)


# ------------------------------------------------------------
# 17. PROFITABILITY CATEGORY
# ------------------------------------------------------------

df["profitability_category"] = np.select(
    [
        df["product_margin"] < 0,
        df["product_margin"] == 0,
        df["product_margin"] > 0
    ],
    [
        "Loss",
        "Break-even",
        "Profitable"
    ],
    default="Unknown"
)


# ------------------------------------------------------------
# 18. PRICE CATEGORY
# ------------------------------------------------------------

df["price_category"] = np.select(
    [
        df["unit_price"] < 100,
        df["unit_price"].between(
            100, 499.99
        ),
        df["unit_price"].between(
            500, 999.99
        ),
        df["unit_price"] >= 1000
    ],
    [
        "Low Price",
        "Medium Price",
        "High Price",
        "Premium Price"
    ],
    default="Unknown"
)


# ------------------------------------------------------------
# 19. RATING CATEGORY
# ------------------------------------------------------------

df["rating_category"] = np.select(
    [
        df["product_rating"] < 3,
        df["product_rating"].between(
            3, 3.99
        ),
        df["product_rating"] >= 4
    ],
    [
        "Low Rated",
        "Average Rated",
        "Highly Rated"
    ],
    default="Unknown"
)


# ------------------------------------------------------------
# 20. COST PERCENTAGE
# ------------------------------------------------------------

df["cost_percentage"] = np.where(
    df["unit_price"] > 0,
    (
        df["product_cost"] /
        df["unit_price"]
    ) * 100,
    0
)

df["cost_percentage"] = (
    df["cost_percentage"]
    .round(2)
)


# ------------------------------------------------------------
# 21. ROUND VALUES
# ------------------------------------------------------------

df["unit_price"] = (
    df["unit_price"].round(2)
)

df["product_cost"] = (
    df["product_cost"].round(2)
)

df["product_rating"] = (
    df["product_rating"].round(1)
)


# ------------------------------------------------------------
# 22. FINAL QUALITY CHECK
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

print(
    "\nDuplicate Product IDs:",
    df["product_id"].duplicated().sum()
)

print("\nProfitability Categories:")
print(
    df["profitability_category"]
    .value_counts()
)

print("\nPrice Categories:")
print(
    df["price_category"]
    .value_counts()
)

print("\nRating Categories:")
print(
    df["rating_category"]
    .value_counts()
)


# ------------------------------------------------------------
# 23. EXPORT
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nETL completed successfully!")
print("Output file:", OUTPUT_FILE)