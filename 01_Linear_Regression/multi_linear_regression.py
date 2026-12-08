"""Task 3: Multiple Linear Regression
Next challenge
 Beginner → Intermediate


Goal: Predict a student's marks using multiple features instead of just study hours.
1. Dataset
Create a Pandas DataFrame using this dataset:
Study Hours	Sleep Hours	Attendance (%)	Marks
2	6	70	40
3	7	75	50
4	6	80	60
5	8	85	70
6	7	90	80
7	8	95	90
8	7	98	95

2. Requirements
1. Import Pandas and LinearRegression.
2. Create a DataFrame.
3. Separate input features (X) and target (y).
4. Train a Multiple Linear Regression model.
5. Print the model's coefficients and intercept.
6. Predict marks for a student with:
   - Study hours: 6
   - Sleep hours: 8
   - Attendance: 92%
7. Print predictions.
3. Expected output
Your program should display:
- Model coefficients
- Model intercept
- Predicted marks for the new student"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error
)

#dataset
data = {
    "Study_Hours": [2, 3, 4, 5, 6, 7, 8],
    "Sleep_Hours": [6, 7, 6, 8, 7, 8, 7],
    "Attendance": [70, 75, 80, 85, 90, 95, 98],
    "Marks": [40, 50, 60, 70, 80, 90, 95]
}
df= pd.DataFrame(data)
x = df[["Study_Hours", "Sleep_Hours", "Attendance"]]
y = df["Marks"]

#model 
model = LinearRegression()
model.fit(x,y)

temp = pd.DataFrame({"Study_Hours": [6], "Sleep_Hours": [8], "Attendance": [92]})
y_predict = model.predict(temp)
print(f"{temp}\nmarks = {y_predict}")
y_predict = model.predict(x)
print(f"""
mean_squared_error: {mean_squared_error(y, y_predict)}
root_mean_squared_error: {root_mean_squared_error(y, y_predict)}
r2_score: {r2_score(y, y_predict)} 
mean_absolute_error: {mean_absolute_error(y, y_predict)}""")
