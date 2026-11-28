
import pandas as pd
import glob
import os

print("FINGUARD AI - DATA CLEANING")

files = glob.glob("data/raw/*.csv")

if not files:
    raise FileNotFoundError("No CSV file found in data/raw")

df = pd.read_csv(files[0])

print("\nOriginal dataset shape:", df.shape)

# 1. Remove duplicate records
df = df.drop_duplicates()

# 2. Remove unnecessary customer ID column
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

# 3. Remove extra spaces from text columns
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# 4. Convert TotalCharges into numeric values
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Fill missing charges with zero for new customers
    if "tenure" in df.columns:
        new_customer = df["tenure"] == 0
        df.loc[new_customer, "TotalCharges"] = (
            df.loc[new_customer, "TotalCharges"].fillna(0)
        )

    # Fill any remaining missing values with median
    median_value = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(median_value)

# 5. Handle remaining missing values
for column in df.columns:
    if df[column].isnull().sum() > 0:
        if df[column].dtype == "object":
            df[column] = df[column].fillna(
                df[column].mode()[0]
            )
        else:
            df[column] = df[column].fillna(
                df[column].median()
            )

# 6. Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/cleaned_churn.csv"
df.to_csv(output_path, index=False)

print("\nCLEANING COMPLETED!")
print("Cleaned dataset shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nDuplicate records after cleaning:")
print(df.duplicated().sum())

print("\nChurn distribution:")
print(df["Churn"].value_counts())

print("\nCleaned dataset saved at:", output_path)
