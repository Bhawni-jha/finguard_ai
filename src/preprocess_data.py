
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("FINGUARD AI - FEATURE ENGINEERING")

# 1. Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_churn.csv")

print("Original shape:", df.shape)

# 2. Convert target column into numbers
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# 3. Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# 4. Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nEncoded dataset shape:", X.shape)

# 5. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Scale numerical columns only
numerical_columns = [
    column for column in X_train.columns
    if column in ["tenure", "MonthlyCharges", "TotalCharges"]
]

scaler = StandardScaler()

X_train[numerical_columns] = scaler.fit_transform(
    X_train[numerical_columns]
)

X_test[numerical_columns] = scaler.transform(
    X_test[numerical_columns]
)

# 7. Create output folders
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 8. Save processed datasets
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

# 9. Save scaler and feature column names
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(numerical_columns, "models/numerical_columns.pkl")
joblib.dump(X_train.columns.tolist(), "models/feature_columns.pkl")

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nChurn target distribution:")
print(y.value_counts())

print("\nFeature engineering completed!")
