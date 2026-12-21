"""
## **Task 2 — KNN Classifier: Fruit Classification**



Beginner–Intermediate

Classification



**Folder:** `32_KNN_Fruit_Classification`

**Objective:** Build a KNN Classifier to predict whether a fruit is an Apple or Orange based on its weight, size, and color score.

### **Dataset**

```
import pandas as pddata = {    "weight": [120,130,140,150,160,170,180,190,200,210,220,230,240,250,260,270,280,290,300,310],    "size": [6,6.2,6.5,6.8,7,7.2,7.4,7.6,7.8,8,8.2,8.4,8.6,8.8,9,9.2,9.4,9.6,9.8,10],    "color_score": [2,2.2,2.5,2.7,3,3.2,3.5,3.7,4,4.2,7,7.2,7.5,7.7,8,8.2,8.5,8.7,9,9.2],    "fruit": [0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1]}df = pd.DataFrame(data)
```

`0 = Apple` | `1 = Orange`

### **Requirements**

1. Explore the dataset (head, shape, info, missing values, statistics).
2. Separate features (`X`) and target (`y`).
3. Split into training and testing sets (80:20) using `stratify=y`, `random_state=42`.
4. Build a Pipeline using `StandardScaler` and `KNeighborsClassifier`.
5. Start with `n_neighbors=3` and train the model.
6. Predict fruit classes and probabilities using `predict()` and `predict_proba()`.
7. Display actual vs predicted results.
8. Compare different K values: `1, 3, 5, 7, 9` using cross-validation or validation data.
9. Compare `weights="uniform"` and `weights="distance"`.
10. Predict the class and probabilities of a new fruit:

| Feature     | Value |
| ----------- | ----- |
| Weight      | 205   |
| Size        | 8.1   |
| Color score | 5.5   |

"""


import pandas as pd
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

data = {
    "weight": [120,130,140,150,160,170,180,190,200,210,220,230,240,250,260,270,280,290,300,310],
    "size": [6,6.2,6.5,6.8,7,7.2,7.4,7.6,7.8,8,8.2,8.4,8.6,8.8,9,9.2,9.4,9.6,9.8,10],
    "color_score": [2,2.2,2.5,2.7,3,3.2,3.5,3.7,4,4.2,7,7.2,7.5,7.7,8,8.2,8.5,8.7,9,9.2],
    "fruit": [0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1]
}

df = pd.DataFrame(data)

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.describe())
print(df["fruit"].value_counts())

X = df.drop(columns=["fruit"])
y = df["fruit"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=42, test_size=0.2
)

pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=3, weights="uniform"))
    ]
)

pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
y_proba = pipe.predict_proba(X_test)

print("Actual vs Predicted:")
print(pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
}))

print("Predicted Probabilities:")
print(y_proba)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("K Value Comparison:")

for k in [1, 3, 5, 7, 9]:
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k, weights="uniform"))
        ]
    )

    scores = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring="accuracy"
    )

    print(f"K={k}, Mean Accuracy={scores['test_score'].mean():.4f}")

print("Weight Comparison:")

for weight in ["uniform", "distance"]:
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=3, weights=weight))
        ]
    )

    scores = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring="accuracy"
    )

    print(f"Weights={weight}, Mean Accuracy={scores['test_score'].mean():.4f}")

test_data = pd.DataFrame({
    "weight": [205],
    "size": [8.1],
    "color_score": [5.5]
})

print("New Fruit Prediction:", pipe.predict(test_data))
print("New Fruit Probabilities:", pipe.predict_proba(test_data))
