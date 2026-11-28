
import pandas as pd
import os
import glob

print("FIN GUARD AI - DATASET INSPECTION")

files = glob.glob("data/raw/*.csv")

if not files:
    print("Error: No CSV file found inside data/raw folder.")
    exit()

file_path = files[0]

df = pd.read_csv(file_path)

print("\n1. DATASET SHAPE")
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. FIRST FIVE RECORDS")
print(df.head())

print("\n4. DATASET INFORMATION")
df.info()

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\n6. DUPLICATE RECORDS")
print("Total duplicates:", df.duplicated().sum())

print("\n7. CHURN DISTRIBUTION")
if "Churn" in df.columns:
    print(df["Churn"].value_counts())
else:
    print("Churn column not found.")

print("\n8. BASIC STATISTICS")
print(df.describe(include="all"))

print("\nDATASET INSPECTION COMPLETED!")
