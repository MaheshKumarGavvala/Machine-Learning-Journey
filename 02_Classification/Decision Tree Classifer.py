"""
34_Decision_Tree_Classification
Objective
Build a Decision Tree model to predict whether a student will Pass or Fail based on study habits.
Dataset
data = {
    "study_hours": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "attendance": [35,40,45,50,55,60,65,70,72,75,78,80,82,85,88,90,92,94,96,98],
    "assignment_score": [20,25,30,35,40,45,50,55,58,60,65,68,72,75,80,82,85,90,94,98],
    "result": [0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1]
}


0 = Fail, 1 = Pass
Requirements
1. Create a Pandas DataFrame and explore the dataset.
2. Separate features (X) and target (y).
3. Split data into training and testing sets (80:20).
4. Train a DecisionTreeClassifier using Gini.
5. Predict test results.
6. Display actual vs predicted values.
7. Calculate accuracy.
8. Train another model using Entropy and compare results.
9. Experiment with max_depth = 2, 3, 5, None.
10. Visualize the Decision Tree using plot_tree().
11. Predict the result for a new student:
    - Study hours = 8
    - Attendance = 72
    - Assignment score = 65
"""


import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

data = {
    "study_hours": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "attendance": [35,40,45,50,55,60,65,70,72,75,78,80,82,85,88,90,92,94,96,98],
    "assignment_score": [20,25,30,35,40,45,50,55,58,60,65,68,72,75,80,82,85,90,94,98],
    "result": [0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1]
}

df = pd.DataFrame(data)

print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())

X = df.drop(columns=["result"])
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

result = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nActual vs Predicted:")
print(result)

print(f"\nGini Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nPrediction Probabilities:")
print(y_prob)

best_accuracy = 0
best_model = None
best_criterion = None
best_depth = None

for depth in [2, 3, 5, None]:
    for cri in ["gini", "entropy"]:
        model = DecisionTreeClassifier(
            criterion=cri,
            max_depth=depth,
            random_state=42
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        print(f"Criterion: {cri} | Depth: {depth} | Accuracy: {accuracy:.2f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_criterion = cri
            best_depth = depth

print("\nBest Model:")
print("Criterion:", best_criterion)
print("Max Depth:", best_depth)
print("Best Accuracy:", best_accuracy)

plt.figure(figsize=(10, 5))

plot_tree(
    best_model,
    feature_names=X.columns,
    class_names=["Fail", "Pass"],
    filled=True,
    rounded=True
)

plt.title("Best Decision Tree Classifier")
plt.show()

new_student = pd.DataFrame({
    "study_hours": [8],
    "attendance": [72],
    "assignment_score": [65]
})

prediction = best_model.predict(new_student)
probability = best_model.predict_proba(new_student)

print("\nNew Student Prediction:")
print("Result:", "Pass" if prediction[0] == 1 else "Fail")
print("Probabilities:", probability)
