import pandas as pd
import numpy as np
import os

# 1. Load CSV dataset
df = pd.read_csv("data/raw/swiggy_delivery_test.csv")

print("Original dataset shape:", df.shape)

# 2. Display missing values before cleaning
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# 3. Remove whitespace from column names
df.columns = df.columns.str.strip()

# 4. Remove whitespace from string values
for col in df.select_dtypes(include=["object", "string"]):
    df[col] = df[col].str.strip()

# 5. Replace missing values
df.replace(["NaN", "nan", "NULL", ""], np.nan, inplace=True)

# 6. Remove duplicate records
df.drop_duplicates(subset=["ID"], inplace=True)

# 7. Clean weather conditions
df["Weatherconditions"] = (
    df["Weatherconditions"]
    .str.replace("conditions ", "", regex=False)
    .str.strip()
)

df.replace("NaN", np.nan, inplace=True)

# 8. Correct spelling mistakes
df["City"] = df["City"].replace(
    "Metropolitian", "Metropolitan"
)

# 9. Convert numerical columns
numeric_columns = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
    "Vehicle_condition",
    "multiple_deliveries"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 10. Validate age
df.loc[
    ~df["Delivery_person_Age"].between(18, 65),
    "Delivery_person_Age"
] = np.nan

# 11. Validate ratings
df.loc[
    ~df["Delivery_person_Ratings"].between(0, 5),
    "Delivery_person_Ratings"
] = np.nan

# 12. Validate geographical coordinates
# Assuming deliveries are within India

for col in ["Restaurant_latitude",
            "Delivery_location_latitude"]:
    df.loc[~df[col].between(6, 38), col] = np.nan

for col in ["Restaurant_longitude",
            "Delivery_location_longitude"]:
    df.loc[~df[col].between(68, 98), col] = np.nan

# 13. Standardize date format
df["Order_Date"] = pd.to_datetime(
    df["Order_Date"],
    format="%d-%m-%Y",
    errors="coerce"
)

# 14. Standardize time format
for col in ["Time_Orderd", "Time_Order_picked"]:
    df[col] = pd.to_datetime(
        df[col],
        format="%H:%M:%S",
        errors="coerce"
    ).dt.strftime("%H:%M:%S")

# 15. Standardize categorical values
categorical_columns = [
    "Weatherconditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City"
]

for col in categorical_columns:
    df[col] = df[col].str.lower()

# 16. Remove records without an ID
df.dropna(subset=["ID"], inplace=True)

# 17. Reset index
df.reset_index(drop=True, inplace=True)

# 18. Create output directory
os.makedirs("data/processed", exist_ok=True)

# 19. Save cleaned CSV
df.to_csv("data/processed/cleaned_data.csv", index=False)

# 20. Display cleaning summary
print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nCleaned dataset shape:", df.shape)
print("Data cleaning completed successfully!")
print("Output: data/processed/cleaned_data.csv")