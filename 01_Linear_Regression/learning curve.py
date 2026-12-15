"""
## **Task 5 — Learning Curves**

Intermediate

**Folder:** `23_Learning_Curves`

Dataset:

```
data = {    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,                    11, 12, 13, 14, 15, 16, 17, 18, 19, 20],    "Attendance": [40, 42, 45, 48, 50, 53, 55, 58, 60, 63,                   65, 68, 70, 73, 75, 78, 80, 85, 90, 95],    "Previous_Marks": [20, 22, 25, 28, 30, 32, 35, 38, 40, 43,                       45, 48, 50, 53, 55, 58, 60, 65, 70, 75],    "Final_Marks": [15, 18, 22, 25, 30, 33, 38, 42, 45, 50,                    54, 58, 62, 67, 70, 74, 80, 85, 90, 95]}
```

Requirements:

1. Create a DataFrame.
2. Separate X and y.
3. Create LinearRegression.
4. Use `learning_curve()`.
5. Use 5-fold CV.
6. Use R² scoring.
7. Use five training sizes between 0.2 and 1.0.
8. Print training sizes.
9. Print training and validation scores.
10. Calculate their means.
11. Plot both curves.
12. Explain whether the model is underfitting, overfitting or performing well.
"""
import pandas as pd
from sklearn.model_selection import learning_curve,KFold
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt


data = {"Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,11, 12, 13, 14, 15],
        "Attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 82,85, 88, 90, 95, 98],
        "Final_Marks": [15, 20, 28, 32, 40, 45, 52, 58, 65, 70,76, 80, 86, 92, 98]}
df = pd.DataFrame(data)
x = df.drop(columns=["Final_Marks"])
y = df["Final_Marks"]
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
train_size,train_score,validaiton_score = learning_curve(
    estimator=LinearRegression(),
    cv=kf,
    X=x,
    y=y,
    scoring="r2",
    train_sizes=np.linspace(0.2,1.0,5)
)
print(train_size.mean())
print(train_score.mean(axis=1))
print(validaiton_score.mean(axis=1))
print(train_size)
print(train_score)
print(validaiton_score)
x = train_size
plt.plot(x,train_score.mean(axis=1),label="train scores")
plt.plot(x,validaiton_score.mean(axis=1),label="validation scores")
plt.xlabel("Training Size")
plt.ylabel("R2 Score")
plt.title("Learning Curves")
plt.legend()
plt.show()
