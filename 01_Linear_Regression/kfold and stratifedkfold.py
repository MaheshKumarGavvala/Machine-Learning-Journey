"""
 **Task 4 — KFold and StratifiedKFold**

Intermediate

**Folder:** `22_KFold_StratifiedKFold`

Complete two exercises.

**Part A — Regression**

Use the Task 3 dataset.

Requirements:

1. Create KFold with 5 splits.
2. Enable shuffling.
3. Set `random_state=42`.
4. Use `cross_val_score()`.
5. Use R² scoring.
6. Print all scores and their average.

**Part B — Classification**

Dataset:

```
data = {    "Age": [21, 22, 23, 24, 25, 26, 27, 28, 29, 30,            31, 32, 33, 34, 35, 36, 37, 38, 39, 40],    "Salary": [20000, 22000, 25000, 28000, 30000,               32000, 35000, 38000, 40000, 42000,               45000, 48000, 50000, 52000, 55000,               58000, 60000, 62000, 65000, 70000],    "Purchased": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,                  0, 0, 0, 0, 0, 1, 1, 1, 1, 1]}
```

Requirements:

1. Create StratifiedKFold with 5 splits.
2. Enable shuffling and `random_state=42`.
3. Create LogisticRegression.
4. Perform cross-validation using accuracy.
5. Print individual scores and average.
6. Print class distribution in each validation fold.
7. Explain why StratifiedKFold is useful for imbalanced datasets.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.model_selection import KFold,StratifiedKFold,cross_val_score

#dataset 
data = {"Age": [21, 22, 23, 24, 25, 26, 27, 28, 29, 30,31, 32, 33, 34, 35, 36, 37, 38, 39, 40],
        "Salary": [20000, 22000, 25000, 28000, 30000,32000, 35000, 38000, 40000, 42000,45000, 48000, 50000, 52000, 55000,58000, 60000, 62000, 65000, 70000],
        "Purchased": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,0, 0, 0, 0, 0, 1, 1, 1, 1, 1]}
df = pd.DataFrame(data)
x = df.drop(columns=["Purchased"])
y = df["Purchased"]
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
cross = cross_val_score(
    estimator=LinearRegression(),
    cv = kf,
    X=x,
    y= y,
    scoring="r2"
)
print(cross)
print(cross.mean())

#classification ==================
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
c_score = cross_val_score(
    estimator=LogisticRegression(),
    cv=skf,
    scoring="accuracy",
    X=x,
    y=y
)
print(c_score)
print(c_score.mean())
for fold, (train_index, val_index) in enumerate(skf.split(x, y), start=1):
    print(f"Fold {fold}")
    print(y.iloc[val_index].value_counts())
