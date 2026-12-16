
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    cross_validate,
    KFold,
    train_test_split,
    learning_curve
)
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error


housing = fetch_california_housing(as_frame=True)
df = housing.frame

print(df.head())
print(df.shape)
print(df.info())
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

x = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

print("\nFeatures:")
print(x.head())

print("\nTarget:")
print(y.head())

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

num_data = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_data, make_column_selector(dtype_include="number"))
    ]
)

pipe = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

kf = KFold(
    n_splits=5,
    random_state=42,
    shuffle=True
)

scores = cross_validate(
    estimator=pipe,
    X=x_train,
    y=y_train,
    cv=kf,
    scoring=[
        "r2",
        "neg_mean_absolute_error",
        "neg_root_mean_squared_error"
    ],
    return_train_score=True
)

print("\nCross Validation Results:")
print("R2:", scores["test_r2"].mean())
print("MAE:", -scores["test_neg_mean_absolute_error"].mean())
print("RMSE:", -scores["test_neg_root_mean_squared_error"].mean())

pipe.fit(x_train, y_train)

pred = pipe.predict(x_test)

print("\nTest Set Evaluation:")
print("R2 Score:", r2_score(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", root_mean_squared_error(y_test, pred))

print("\nActual Values:")
print(y_test.head())

print("\nPredicted Values:")
print(pred[:5])

print("\nFeature Names:")
print(pipe.named_steps["preprocessor"].get_feature_names_out())

train_sizes, train_scores, validation_scores = learning_curve(
    estimator=pipe,
    X=x_train,
    y=y_train,
    cv=kf,
    scoring="r2",
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
validation_mean = validation_scores.mean(axis=1)

plt.figure(figsize=(10, 6))

plt.plot(train_sizes, train_mean, label="Training Score")
plt.plot(train_sizes, validation_mean, label="Validation Score")

plt.xlabel("Training Set Size")
plt.ylabel("R2 Score")
plt.title("Learning Curve - Linear Regression")

plt.legend()
plt.grid()
plt.show()
