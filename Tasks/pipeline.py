
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer, make_column_selector

#data set
data = {
    "Age": [22, 25, None, 32, 35, 40, 45, 30, 26, 38, 29, 42, 24, 33, 37, 41, 27, 36, 31, 44],
    "Experience": [1, 2, 4, 7, 10, 15, 20, 5, 3, 12, 6, 18, 2, 8, 11, 16, 4, 13, 9, 19],
    "Education": [
        "Bachelors", "Masters", "PhD", "Bachelors", "Masters",
        "PhD", "Masters", "Bachelors", None, "PhD",
        "Bachelors", "Masters", "Bachelors", "PhD", "Masters",
        "PhD", "Bachelors", "Masters", "PhD", "Masters"
    ],
    "Department": [
        "IT", "HR", "Sales", "IT", "Finance",
        "HR", "Sales", "Finance", "IT", "Sales",
        "HR", "Finance", "IT", "Sales", "HR",
        "Finance", "IT", "HR", "Sales", "Finance"
    ],
    "Salary": [
        25000, 30000, 40000, 50000, 60000,
        80000, 100000, 45000, 35000, 75000,
        48000, 95000, 28000, 55000, 65000,
        85000, 38000, 72000, 58000, 98000
    ]
}

df = pd.DataFrame(data)

x = df.drop(columns=["Salary"])
y = df["Salary"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

num_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

cat_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

transformer = ColumnTransformer(
    transformers=[
        ("nums", num_pipeline, make_column_selector(dtype_include="number")),
        ("cat", cat_pipeline, make_column_selector(dtype_include="object"))
    ]
)

pipeline = Pipeline(
    steps=[
        ("processor", transformer),
        ("model", LinearRegression())
    ]
)

kf = KFold(
    n_splits=5,
    random_state=42,
    shuffle=True
)

scores = cross_val_score(
    estimator=pipeline,
    cv=kf,
    X=x_train,
    y=y_train,
    scoring="r2"
)

pipeline.fit(x_train, y_train)

y_pred = pipeline.predict(x_test)

print("Actual values:", y_test.values)
print("Predicted values:", y_pred)
print("R2 Score:", pipeline.score(x_test, y_test))
print("Cross Validation Scores:", scores)
print("Mean CV Score:", scores.mean())

feature_names = pipeline.named_steps["processor"].get_feature_names_out()
print("Feature Names:", feature_names)
