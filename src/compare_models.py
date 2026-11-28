
import pandas as pd
import matplotlib.pyplot as plt
import os
import shutil

print("FINGUARD AI - MODEL COMPARISON")

# 1. Load results of all three models
logistic = pd.read_csv("outputs/logistic_results.csv")
decision_tree = pd.read_csv("outputs/decision_tree_results.csv")
gradient_boosting = pd.read_csv("outputs/gradient_boosting_results.csv")

# 2. Add model names
logistic["Model"] = "Logistic Regression"
decision_tree["Model"] = "Decision Tree"
gradient_boosting["Model"] = "Gradient Boosting"

# 3. Combine results
comparison = pd.concat(
    [logistic, decision_tree, gradient_boosting],
    ignore_index=True
)

comparison = comparison.pivot(
    index="Model",
    columns="Metric",
    values="Score"
)

comparison = comparison[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
]

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison.round(4))

# 4. Select best model using F1 Score
best_model = comparison["F1 Score"].idxmax()

print("\nBEST MODEL:", best_model)

# 5. Save comparison results
os.makedirs("outputs", exist_ok=True)

comparison.to_csv("outputs/model_comparison.csv")

# 6. Create comparison chart
comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Performance Score")
plt.xlabel("Models")
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("outputs/model_comparison.png")
plt.close()

# 7. Copy the selected model
model_files = {
    "Logistic Regression": "models/logistic_model.pkl",
    "Decision Tree": "models/decision_tree_model.pkl",
    "Gradient Boosting": "models/gradient_boosting_model.pkl"
}

shutil.copy2(
    model_files[best_model],
    "models/best_model.pkl"
)

print("\nBest model copied to models/best_model.pkl")
print("Comparison saved successfully!")
print("\nMODEL COMPARISON COMPLETED!")
