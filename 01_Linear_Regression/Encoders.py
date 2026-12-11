
import pandas as pd
from sklearn.preprocessing import (
    OrdinalEncoder, OneHotEncoder,
    StandardScaler, MinMaxScaler
)
from sklearn.compose import ColumnTransformer

data = {
    "Age": [22, 25, 28, 32, 35, 40, 45, 30, 26, 38, 29, 42],
    "Experience": [1, 2, 4, 7, 10, 15, 20, 5, 3, 12, 6, 18],
    "Salary": [25000, 30000, 40000, 50000, 60000, 80000,
               100000, 45000, 35000, 75000, 48000, 95000],
    "City": ["Hyderabad", "Chennai", "Bangalore", "Mumbai",
             "Hyderabad", "Chennai", "Bangalore", "Mumbai",
             "Hyderabad", "Bangalore", "Chennai", "Mumbai"],
    "Department": ["IT", "HR", "Sales", "IT", "Finance", "HR",
                   "Sales", "Finance", "IT", "Sales", "HR", "Finance"],
    "Education": ["Bachelors", "Masters", "PhD", "Bachelors",
                  "Masters", "PhD", "Masters", "Bachelors",
                  "Masters", "PhD", "Bachelors", "Masters"],
    "Work_Mode": ["Remote", "Office", "Hybrid", "Remote",
                  "Office", "Hybrid", "Remote", "Office",
                  "Hybrid", "Remote", "Office", "Hybrid"],
    "Gender": ["Male", "Female", "Male", "Female", "Male", "Female",
               "Male", "Female", "Male", "Female", "Male", "Female"],
    "Purchased": [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

column_transformer = ColumnTransformer(
    transformers=[
        ("scaler", StandardScaler(), ["Age", "Salary"]),
        ("minmax", MinMaxScaler(), ["Experience"]),
        ("order", OrdinalEncoder(
            categories=[["Bachelors", "Masters", "PhD"]]
        ), ["Education"]),
        ("encoder", OneHotEncoder(sparse_output=False),
         ["City", "Department", "Work_Mode", "Gender"])
    ],
    remainder="drop"
)

X_transformed = column_transformer.fit_transform(X)

print(X_transformed)
print(column_transformer.get_feature_names_out())
