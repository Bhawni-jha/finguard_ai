
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("FINGUARD AI - EXPLORATORY DATA ANALYSIS")

df = pd.read_csv("data/processed/cleaned_churn.csv")

os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Churn Distribution
print("\n1. Churn Distribution")
print(df["Churn"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig("outputs/churn_distribution.png")
plt.show()

# 2. Churn Percentage
print("\n2. Churn Percentage")
print(df["Churn"].value_counts(normalize=True) * 100)

# 3. Churn by Contract Type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)
plt.savefig("outputs/churn_by_contract.png")
plt.show()

# 4. Monthly Charges vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.savefig("outputs/monthly_charges.png")
plt.show()

# 5. Tenure vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Customer Tenure vs Churn")
plt.savefig("outputs/tenure_vs_churn.png")
plt.show()

# 6. Internet Service vs Churn
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="InternetService", hue="Churn")
plt.title("Internet Service vs Churn")
plt.savefig("outputs/internet_service_churn.png")
plt.show()

print("\nAll EDA graphs saved inside outputs folder.")
print("\nEDA COMPLETED!")
