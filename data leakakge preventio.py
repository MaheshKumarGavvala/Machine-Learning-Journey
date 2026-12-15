"""
## **Task 6 — Data Leakage Prevention**

Intermediate

**Folder:** `24_Data_Leakage`

Dataset:

```
data = {    "Age": [22, 25, 28, 32, 35, 40, 45, 30, 26, 38,            29, 42, 24, 33, 37, 41, 27, 36, 31, 44],    "Experience": [1, 2, 4, 7, 10, 15, 20, 5, 3, 12,                   6, 18, 2, 8, 11, 16, 4, 13, 9, 19],    "Salary": [25000, 30000, 40000, 50000, 60000,               80000, 100000, 45000, 35000, 75000,               48000, 95000, 28000, 55000, 65000,               85000, 38000, 72000, 58000, 98000]}
```

Requirements:

1. Split data into training and testing first.
2. Demonstrate incorrect scaling before splitting (for learning purposes).
3. Explain why it causes leakage.
4. Implement correct scaling.
5. Build a Pipeline with StandardScaler and LinearRegression.
6. Evaluate on test data.
7. Perform 5-fold Cross-Validation using the Pipeline.
8. Explain target leakage and temporal leakage.
"""

import pandas as pd
from sklearn.model_selection import train_test_split,KFold,cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

data = {"Age": [22, 25, 28, 32, 35, 40, 45, 30, 26, 38,29, 42, 24, 33, 37, 41, 27, 36, 31, 44],
        "Experience": [1, 2, 4, 7, 10, 15, 20, 5, 3, 12,6, 18, 2, 8, 11, 16, 4, 13, 9, 19],
        "Salary": [25000, 30000, 40000, 50000, 60000,80000, 100000, 45000, 35000, 75000,48000, 95000, 28000, 55000, 65000,85000, 38000, 72000, 58000, 98000]}
df = pd.DataFrame(data)
x = df.drop(columns=["Salary"])
y = df["Salary"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,shuffle=True)
pipe = Pipeline(
    steps=[
        ("scaler",StandardScaler()),
        ("model",LinearRegression())
    ]
)
kf = KFold(
    n_splits=5,
    random_state=43,
    shuffle=True
)
scores = cross_val_score(
    estimator=pipe,
    cv=kf,
    X=x_train,
    y=y_train,
    scoring="r2"
)
pipe.fit(x_train,y_train)
print(pipe.score(x_test,y_test))
print(scores)
print(scores.mean())


new_person = pd.DataFrame({
    "Age": [30],
    "Experience": [5]
})
pre = pipe.predict(new_person)
print(pre)
