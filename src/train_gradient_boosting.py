
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

print("FINGUARD AI - GRADIENT BOOSTING")

# 1. Load training and testing data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# 2. Create Gradient Boosting model
model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

# 3. Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 4. Make predictions
y_pred = model.predict(X_test)

# 5. Calculate churn probabilities
y_probability = model.predict_proba(X_test)[:, 1]

# 6. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_probability)

print("\nMODEL EVALUATION RESULTS")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")
print("ROC-AUC:", round(roc_auc, 4))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

# 7. Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 8. Save trained model
joblib.dump(model, "models/gradient_boosting_model.pkl")

# 9. Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Stayed", "Churned"]
)

display.plot(cmap="Oranges")
plt.title("Gradient Boosting - Confusion Matrix")
plt.savefig("outputs/gradient_boosting_confusion_matrix.png")
plt.close()

# 10. Generate ROC curve
RocCurveDisplay.from_predictions(y_test, y_probability)
plt.title("Gradient Boosting - ROC Curve")
plt.savefig("outputs/gradient_boosting_roc_curve.png")
plt.close()

# 11. Feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
).head(10)

plt.figure(figsize=(10, 6))
plt.barh(importance["Feature"], importance["Importance"])
plt.gca().invert_yaxis()
plt.title("Top 10 Important Features - Gradient Boosting")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/gradient_boosting_feature_importance.png")
plt.close()

# 12. Save evaluation results
results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    "Score": [accuracy, precision, recall, f1, roc_auc]
})

results.to_csv("outputs/gradient_boosting_results.csv", index=False)

print("\nModel saved: models/gradient_boosting_model.pkl")
print("Graphs and results saved inside outputs folder.")
print("\nGRADIENT BOOSTING COMPLETED!")
