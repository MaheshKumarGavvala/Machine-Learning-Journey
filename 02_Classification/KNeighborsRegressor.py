"""
Objective: Build a KNN Regressor to predict house prices based on area, number of bedrooms, and house age.
Dataset
import pandas as pddata = {    "area": [500,600,650,700,750,800,850,900,950,1000,1050,1100,1150,1200,1250,1300,1350,1400,1450,1500],    "bedrooms": [1,1,1,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4],    "age": [15,12,10,12,9,8,7,10,6,5,8,6,5,4,7,3,5,2,4,1],    "price": [20,23,25,28,30,32,35,36,39,42,45,48,50,54,56,60,62,65,70,75]}df = pd.DataFrame(data)


price is in lakhs of rupees.
Requirements
1. Explore the dataset (head, shape, info, missing values, describe).
2. Separate features (X) and target (y).
3. Split into training and testing sets (80:20), using random_state=42.
4. Build a Pipeline using StandardScaler and KNeighborsRegressor.
5. Start with n_neighbors=3 and train the model.
6. Predict house prices for test data.
7. Display actual vs predicted prices.
8. Calculate MAE, MSE and R² score.
9. Compare K values: 1, 3, 5, 7, 9 using cross-validation.
10. Compare weights="uniform" and weights="distance" using cross-validation.
11. Predict the price of a new house:
Feature	Value
Area	1000 sq. ft.
Bedrooms	2
Age	5 years
"""


import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

data = {
    "area": [500,600,650,700,750,800,850,900,950,1000,1050,1100,1150,1200,1250,1300,1350,1400,1450,1500],
    "bedrooms": [1,1,1,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4],
    "age": [15,12,10,12,9,8,7,10,6,5,8,6,5,4,7,3,5,2,4,1],
    "price": [20,23,25,28,30,32,35,36,39,42,45,48,50,54,56,60,62,65,70,75]
}

df = pd.DataFrame(data)

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.describe())

X = df.drop(columns="price")
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, test_size=0.2
)

pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(weights="uniform", n_neighbors=3))
    ]
)

pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)

print("Actual vs Predicted:")
print(pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
}))

print(f"MAE: {mean_absolute_error(y_test, y_pred)}")
print(f"MSE: {mean_squared_error(y_test, y_pred)}")
print(f"R2 Score: {r2_score(y_test, y_pred)}")

kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("\nK Value and Weight Comparison:")

for weight in ["uniform", "distance"]:
    print(f"\nWeight: {weight}")

    for k in [1, 3, 5, 7, 9]:
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(
                    weights=weight,
                    n_neighbors=k
                ))
            ]
        )

        scores = cross_validate(
            estimator=model,
            X=X_train,
            y=y_train,
            cv=kf,
            scoring=[
                "neg_mean_absolute_error",
                "neg_mean_squared_error",
                "r2"
            ]
        )

        mae = -scores["test_neg_mean_absolute_error"].mean()
        mse = -scores["test_neg_mean_squared_error"].mean()
        r2 = scores["test_r2"].mean()

        print(
            f"K={k} | MAE={mae:.4f} | MSE={mse:.4f} | R2={r2:.4f}"
        )

test_data = pd.DataFrame({
    "area": [1000],
    "bedrooms": [2],
    "age": [5]
})

print("\nNew House Prediction:")
print(f"Predicted Price: ₹{pipe.predict(test_data)[0]:.2f} lakhs")
