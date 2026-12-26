"""
37_Confusion_Matrix

Objective: Calculate and visualize a confusion matrix for a student Pass/Fail classification model.
Dataset
y_actual = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]

y_pred = [0, 0, 1, 0, 1, 0, 1, 1, 0, 0]


0 = Fail, 1 = Pass
Requirements
1. Import confusion_matrix and accuracy_score.
2. Calculate and print the confusion matrix.
3. Identify TP, TN, FP and FN.
4. Calculate accuracy manually using the formula.
5. Compare manual accuracy with accuracy_score().
6. Visualize the confusion matrix using sns.heatmap().
7. Add annotations, integer formatting, axis labels and title.
"""

from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

y_actual = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
y_pred = [0, 0, 1, 0, 1, 0, 1, 1, 0, 0]

cm = confusion_matrix(y_actual, y_pred)
print(cm)

tn, fp, fn, tp = cm.ravel()

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

manual_accuracy = (tp + tn) / (tp + tn + fp + fn)
sklearn_accuracy = accuracy_score(y_actual, y_pred)

print("Manual Accuracy:", manual_accuracy)
print("Sklearn Accuracy:", sklearn_accuracy)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Predicted Fail", "Predicted Pass"],
    yticklabels=["Actual Fail", "Actual Pass"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()
