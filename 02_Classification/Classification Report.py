"""
38_Classification_Metrics

Dataset:
y_actual = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
y_pred   = [0, 0, 1, 0, 1, 0, 1, 1, 0, 0]


Requirements:
1. Calculate the confusion matrix.
2. Extract TP, TN, FP and FN.
3. Calculate Accuracy manually.
4. Calculate Precision manually.
5. Calculate Recall manually.
6. Calculate F1-score manually.
7. Calculate all four using Scikit-learn.
8. Compare manual and Scikit-learn results.
9. Generate classification_report().
"""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

y_actual = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
y_pred = [0, 0, 1, 0, 1, 0, 1, 1, 0, 0]

cm = confusion_matrix(y_actual, y_pred)
print("Confusion Matrix:")
print(cm)

TN, FP, FN, TP = cm.ravel()

print(f"\nTN: {TN}")
print(f"FP: {FP}")
print(f"FN: {FN}")
print(f"TP: {TP}")

accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP)
recall = TP / (TP + FN)
F1 = (2 * precision * recall) / (precision + recall)

print("\nManual Calculations:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {F1:.4f}")

sklearn_accuracy = accuracy_score(y_actual, y_pred)
sklearn_precision = precision_score(y_actual, y_pred)
sklearn_recall = recall_score(y_actual, y_pred)
sklearn_f1 = f1_score(y_actual, y_pred)

data = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
    "Manual": [accuracy, precision, recall, F1],
    "Sklearn": [
        sklearn_accuracy,
        sklearn_precision,
        sklearn_recall,
        sklearn_f1
    ]
})

data["Match"] = (
    data["Manual"].round(10) == data["Sklearn"].round(10)
)

print("\nManual vs Sklearn Comparison:")
print(data)

print("\nClassification Report:")
print(classification_report(y_actual, y_pred))
