
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    "result": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

print(df.head())
print(df.info())
print(df.describe())
print(df["result"].value_counts())

X = df[["study_hours"]]
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])

pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
y_proba = pipe.predict_proba(X_test)

print("Predictions:", y_pred)
print("Probabilities:", y_proba)
print("Accuracy:", accuracy_score(y_test, y_pred))

comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print(comparison)

new_students = pd.DataFrame({
    "study_hours": [4, 12]
})

new_predictions = pipe.predict(new_students)
new_probabilities = pipe.predict_proba(new_students)

print("New student predictions:", new_predictions)
print("New student probabilities:", new_probabilities)
