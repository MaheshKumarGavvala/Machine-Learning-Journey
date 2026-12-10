"""
Handling Missing Values — SimpleImputer
In real-world datasets, some values are missing (NaN, None, empty cells). Most ML models cannot directly work with missing values.

You'll learn how to handle missing numerical and categorical values using SimpleImputer.
1. Dataset
data = {    "Experience": [1, 2, None, 4, 5, None, 7, 8, 9, 10],    "Education": ["Bachelors", "Masters", "Bachelors", None, "Masters",                  "Bachelors", None, "Masters", "Bachelors", "PhD"],    "Department": ["IT", "HR", "IT", "Finance", None,                   "Finance", "IT", "HR", "Finance", "IT"],    "Salary": [25000, 30000, 35000, 45000, 50000,               55000, 65000, 70000, 75000, 90000]}



2. Requirements
Part A — Numerical imputation
1. Select numerical columns.
2. Use SimpleImputer(strategy="median").
3. Fit and transform the numerical data.
4. Display the original and imputed values.
Part B — Categorical imputation
1. Select categorical columns.
2. Use SimpleImputer(strategy="most_frequent").
3. Fit and transform the categorical data.
4. Display the original and imputed values.
Part C — Complete preprocessing workflow

Combine everything you have learned:
- SimpleImputer
- StandardScaler
- OneHotEncoder
- ColumnTransformer
- make_column_selector
- Pipeline
- LinearRegression
- train_test_split
Build a complete Pipeline that:
1. Fills missing numerical values using median.
2. Scales numerical features using StandardScaler.
3. Fills missing categorical values using most frequent.
4. Encodes categorical features using OneHotEncoder.
5. Trains LinearRegression.
6. Predicts salaries for test data.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import (StandardScaler,OneHotEncoder)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer,make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

#data set
data = {
    "Experience": [1, 2, None, 4, 5, None, 7, 8, 9, 10],
    "Education": [
        "Bachelors",
        "Masters",
        "Bachelors",
        None,
        "Masters",
        "Bachelors",
        None,
        "Masters",
        "Bachelors",
        "PhD",
    ],
    "Department": [
        "IT",
        "HR",
        "IT",
        "Finance",
        None,
        "Finance",
        "IT",
        "HR",
        "Finance",
        "IT",
    ],
    "Salary": [
        25000,
        30000,
        35000,
        45000,
        50000,
        55000,
        65000,
        70000,
        75000,
        90000,
    ],
}


df = pd.DataFrame(data)
num_pipeline = Pipeline(
    steps=[
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ]
)

cat_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

column_transformer = ColumnTransformer(
    transformers=[
        ("num_data",num_pipeline,make_column_selector(dtype_include="number")),
        ("cat_data",cat_pipeline,make_column_selector(dtype_include=["object","category"]))
    ]
)
pipeline = Pipeline(
    steps=[
        ("encoder",column_transformer),
        ("model",LinearRegression())
    ]
)
x_train,x_test,y_train,y_test = train_test_split(df.drop(columns="Salary"),df[["Salary"]],test_size=0.2,random_state=42)
pipeline.fit(x_train,y_train)
y_pred = pipeline.predict(x_test)
print(y_pred)
print(pipeline.named_steps["encoder"].named_transformers_["cat_data"].get_feature_names_out())
