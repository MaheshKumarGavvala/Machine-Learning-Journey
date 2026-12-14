"""
## **Task 2 — Validation Set**

Fundamentals

**Folder:** `20_Validation_Set`

Use the Task 1 dataset.

Requirements:

1. Divide the dataset into training, validation and testing.
2. Use 70%, 15%, 15%.
3. Print all six resulting datasets.
4. Print record counts.
5. Check index overlap.
6. Train a Linear Regression model using training data.
7. Evaluate the model on validation data using R².
8. Explain why we need a separate validation set.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 90],
    "Previous_Marks": [20, 25, 35, 40, 50, 60, 65, 75, 85, 95],
    "Final_Marks": [15, 25, 30, 40, 50, 60, 70, 78, 88, 98]
}

df = pd.DataFrame(data)
x = df.drop(columns=["Final_Marks"])
y = df["Final_Marks"]
x_temp,x_test,y_temp,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
#validnation 
x_train, x_val, y_train, y_val = train_test_split(
    x_temp, y_temp, test_size=(20/80), random_state=42
)

print(f"x_train\n{x_train}\nx_val\n{x_val}\nx_test\n{x_test}")
print(f"y_train\n{y_train}\ny_val\n{y_val}\ny_test\n{y_test}")

print(x_train.shape, x_val.shape, x_test.shape)
print(y_train.shape, y_val.shape, y_test.shape)

model = LinearRegression()
model.fit(x_train,y_train)
val_predict = model.predict(x_val)
test_predict = model.predict(x_test)
val_r2_score = r2_score(y_val,val_predict)
test_r2_score = r2_score(y_test,test_predict)
print(val_predict,val_r2_score,test_predict,test_r2_score,sep="\n")

print(set(x_train.index) & set(x_val.index))
print(set(x_train.index) & set(x_test.index))
print(set(x_val.index) & set(x_test.index))
