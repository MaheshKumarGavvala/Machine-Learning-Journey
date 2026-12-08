"""Task 4: Polynomial Regression
Next challenge
 Intermediate


Goal: Understand how to fit a nonlinear relationship between study hours and marks.
1. Dataset
Create a DataFrame using this dataset:
Study Hours	Marks
1	17
2	34
3	61
4	98
5	145
6	202
7	269

2. Requirements
1. Import Pandas, LinearRegression, and PolynomialFeatures.
2. Create a DataFrame.
3. Separate X and y.
4. Create polynomial features with degree 2.
5. Transform the original input features.
6. Train a Linear Regression model using the transformed features.
7. Predict marks for a student who studies for 8 hours.
8. Print:
   - Polynomial features.
   - Model coefficients.
   - Model intercept.
   - Predicted marks.
   - MSE and R² score.
3. Additional challenge
Train a normal Linear Regression model using the original X and compare its MSE with the Polynomial Regression model's MSE.

Question: Which model fits this dataset better, and why?"""




import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error
)

#dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7],
    "Marks": [17, 34, 61, 98, 145, 202, 269]
}

df = pd.DataFrame(data)
x = df[["Study_Hours"]]
y = df["Marks"]

def polynomial(x, y, deg):
    #data transormer
    poly = PolynomialFeatures(degree=deg)
    x_poly = poly.fit_transform(x)

    #model train
    model = LinearRegression()
    model.fit(x_poly, y)

    temp = pd.DataFrame({"Study_Hours": [8]})
    temp_poly = poly.transform(temp)
    y_predict = model.predict(temp_poly)

    print(f"\nDegree: {deg}")
    print(f"Polynomial Features:\n{x_poly}")
    print(f"Coefficients: {model.coef_}")
    print(f"Intercept: {model.intercept_}")
    print(f"Hours 8\nMarks: {y_predict[0]}")

    y_predict = model.predict(x_poly)

    print(f"""
mean_squared_error: {mean_squared_error(y, y_predict)}
root_mean_squared_error: {root_mean_squared_error(y, y_predict)}
r2_score: {r2_score(y, y_predict)}
mean_absolute_error: {mean_absolute_error(y, y_predict)}
""")

    return mean_squared_error(y, y_predict)


linear_mse = polynomial(x, y, 1)
poly_mse = polynomial(x, y, 2)

print(f"Linear Regression MSE: {linear_mse}")
print(f"Polynomial Regression MSE: {poly_mse}")

if poly_mse < linear_mse:
    print("Polynomial Regression fits better.")
else:
    print("Linear Regression fits better.")
