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
