
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import log_loss

data = {
    "study_hours": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "attendance": [35,40,45,50,55,60,65,70,72,75,78,80,82,85,88,90,92,94,96,98],
    "assignment_score": [20,25,30,35,40,45,50,55,58,60,65,68,72,75,80,82,85,90,94,98],
    "result": [0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1]
}

df = pd.DataFrame(data)

print(df.head())
print(df.tail())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df["result"].value_counts())
print(df.describe())

X = df.drop(columns=["result"])
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=42, test_size=0.2
)

pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, C=1.0))
    ]
)

pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
prob = pipe.predict_proba(X_test)

print("Actual vs Predicted:")
print(pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
}))

print("Predicted Probabilities:")
print(prob)

loss = log_loss(y_test, prob)
print("Log Loss:", loss)

model = pipe.named_steps["model"]

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

probabilities = pipe.predict_proba(X_test)[:, 1]

y_pred_05 = (probabilities >= 0.5).astype(int)
y_pred_07 = (probabilities >= 0.7).astype(int)

print("Threshold 0.5:", y_pred_05)
print("Threshold 0.7:", y_pred_07)

print("Threshold Comparison:")
print(pd.DataFrame({
    "Actual": y_test,
    "Threshold_0.5": y_pred_05,
    "Threshold_0.7": y_pred_07
}))

test_data = pd.DataFrame({
    "study_hours": [8],
    "attendance": [72],
    "assignment_score": [65]
})

print("New Student Prediction:", pipe.predict(test_data))
print("New Student Probabilities:", pipe.predict_proba(test_data))
