"""
Objective
Build a Gaussian Naive Bayes model to predict whether a student will Pass or Fail based on study habits.
Dataset
data = {
    "study_hours": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "attendance": [35,40,45,50,55,60,65,70,72,75,78,80,82,85,88,90,92,94,96,98],
    "assignment_score": [20,25,30,35,40,45,50,55,58,60,65,68,72,75,80,82,85,90,94,98],
    "result": [0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1]
}


0 = Fail, 1 = Pass
Requirements
1. Create a DataFrame and explore the dataset.
2. Separate features (X) and target (y).
3. Split into training and testing sets (80:20).
4. Train a GaussianNB model.
5. Predict test results.
6. Display actual vs predicted values.
7. Calculate accuracy.
8. Display prediction probabilities using predict_proba().
9. Experiment with var_smoothing = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5].
10. Identify the best-performing var_smoothing value based on test accuracy.
11. Predict the result for a new student:
    - Study hours = 8
    - Attendance = 72
    - Assignment score = 65
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

data = {
    "study_hours": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "attendance": [35,40,45,50,55,60,65,70,72,75,78,80,82,85,88,90,92,94,96,98],
    "assignment_score": [20,25,30,35,40,45,50,55,58,60,65,68,72,75,80,82,85,90,94,98],
    "result": [0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1]
}

df = pd.DataFrame(data)

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.describe())

X = df.drop(columns=["result"])
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

result = pd.DataFrame({
    "Actual Values": y_test,
    "Predicted Values": y_pred,
    "Probability Values": y_proba.tolist()
})

print(result)

initial_accuracy = accuracy_score(y_test, y_pred)
print(f"Initial Accuracy: {initial_accuracy:.2f}")

best_accuracy = -1
best_value = None
best_model = None

for value in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:

    test_model = GaussianNB(var_smoothing=value)
    test_model.fit(X_train, y_train)

    y_pred = test_model.predict(X_test)
    temp = accuracy_score(y_test, y_pred)

    print(f"Var Smoothing: {value} | Accuracy: {temp:.2f}")

    if temp > best_accuracy:
        best_accuracy = temp
        best_value = value
        best_model = test_model

print(f"Best Var Smoothing: {best_value}")
print(f"Best Accuracy: {best_accuracy:.2f}")

test_data = pd.DataFrame({
    "study_hours": [8],
    "attendance": [72],
    "assignment_score": [65]
})

prediction = best_model.predict(test_data)
probability = best_model.predict_proba(test_data)

print(f"Predicted Result: {'Pass' if prediction[0] == 1 else 'Fail'}")
print(f"Prediction Probabilities: {probability}")
