"""Goal: Learn how to divide a dataset into training and testing sets and understand how unseen data is used for model evaluation.
1. Dataset
data = {    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],    "Marks": [20, 25, 35, 45, 50, 60, 70, 75, 85, 95]}



2. Requirements
1. Import Pandas and LinearRegression.
2. Import train_test_split.
3. Create a DataFrame.
4. Separate input features (X) and target (y).
5. Split the dataset using:
   - test_size=0.2
   - random_state=42
6. Print X_train, X_test, y_train, and y_test.
7. Print the number of training and testing records.
8. Train the model using only training data.
9. Predict marks using X_test.
10. Display actual marks alongside predicted marks."""

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
#dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [20, 25, 35, 45, 50, 60, 70, 75, 85, 95]
}

df = pd.DataFrame(data)
x = df["Study_Hours"].values.reshape(-1, 1)
y = df["Marks"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

print(f"""
X_train: {x_train} - {len(x_train)}\n
X_test: {x_test} - {len(x_test)}\n
y_train: {y_train} - {len(y_train)}\n
y_test: {y_test} - {len(y_test)}\n""")

#model 
model = LinearRegression()
model.fit(x_train, y_train)
model_predict = model.predict(x_test)
print(f"Actual Marks: {y_test}\nPredicted Marks: {model_predict}")
