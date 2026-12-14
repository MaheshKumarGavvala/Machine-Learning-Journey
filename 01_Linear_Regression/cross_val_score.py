"""
## **Task 3 — Cross-Validation**

Model Evaluation

**Folder:** `21_Cross_Validation`

Dataset:

```
data = {    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,                    11, 12, 13, 14, 15],    "Attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 82,                   85, 88, 90, 95, 98],    "Final_Marks": [15, 20, 28, 32, 40, 45, 52, 58, 65, 70,                    76, 80, 86, 92, 98]}
```

Requirements:

1. Create a DataFrame.
2. Separate X and y.
3. Create a LinearRegression model.
4. Perform 5-fold Cross-Validation.
5. Use R² scoring.
6. Print individual scores.
7. Calculate average score.
8. Calculate standard deviation.
9. Repeat using negative MSE.
10. Convert negative MSE to positive MSE.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score

data = {    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,11, 12, 13, 14, 15],
        "Attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 82,85, 88, 90, 95, 98],
        "Final_Marks": [15, 20, 28, 32, 40, 45, 52, 58, 65, 70,76, 80, 86, 92, 98]}
df = pd.DataFrame(data)
x = df.drop(columns=["Final_Marks"])
y = df["Final_Marks"]
cross_scores = cross_val_score(
    estimator=LinearRegression(),
    X=x,
    y=y,
    cv=5,
    scoring="r2"
)
print(cross_scores)
print(cross_scores.mean())
print(cross_scores.std())

MSE_scores = cross_val_score(
    estimator=LinearRegression(),
    X=x,
    y=y,
    cv=5,
    scoring="neg_mean_squared_error"
)
print(MSE_scores)
print(MSE_scores.mean())
print(MSE_scores.std())
print("positive MSE",-(MSE_scores))
