#question 
"""Problem statement
You are given data about students' study hours and their corresponding exam marks.

Your task is to build a Linear Regression model that predicts marks based on study hours.
Dataset
Study hours	Marks
1	25
2	35
3	50
4	60
5	75
6	85
7	95

Requirements
Complete the following steps:
- [ ] Import Pandas and LinearRegression.
- [ ] Create a DataFrame using the dataset.
- [ ] Separate independent variable X and dependent variable y.
- [ ] Create a Linear Regression model.
- [ ] Train the model using fit().
- [ ] Display the model's weight and bias.
- [ ] Predict marks for a student who studies 8 hours.
- [ ] Calculate Mean Squared Error (MSE).
- [ ] Print all results."""

#Libraries 
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score
)

#Data set 
data = {
    "Study_Hours": [1, 2, 3, 4, 5],
    "Marks": [20, 40, 60, 80, 100]
}

df = pd.DataFrame(data)
x = df["Study_Hours"].values.reshape(-1,1)
y = df["Marks"]

model = LinearRegression()
#train model 
model.fit(x,y)
#prediction on unknown data
temp = pd.DataFrame({"Study_Hours": [1,2,6,7]})
y_predict = model.predict(temp)
print(f"x = {temp['Study_Hours'].tolist()}  \npredictions y = {y_predict}")

#metrics 
y_predict = model.predict(x)
print(f"""Mean Squared Error: {mean_squared_error(y, y_predict)}
Root Mean Squared Error: {root_mean_squared_error(y, y_predict)}
Mean Absolute Error: {mean_absolute_error(y, y_predict)}
R2 Score: {r2_score(y, y_predict)}""")
