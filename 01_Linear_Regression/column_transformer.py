"""
Categorical Feature Encoding — OneHotEncoder + ColumnTransformer
So far, your datasets contained only numerical values. Real-world datasets also contain categorical values such as city, department, gender, education, and product type.

Machine learning models generally need numerical inputs. In this task, you'll learn how to convert categorical data into numerical features.
1. Dataset
data = {    "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],    "Education": ["Bachelors", "Masters", "Bachelors", "PhD", "Masters",                  "Bachelors", "PhD", "Masters", "Bachelors", "PhD"],    "Department": ["IT", "HR", "IT", "Finance", "HR",                   "Finance", "IT", "HR", "Finance", "IT"],    "Salary": [25000, 30000, 35000, 45000, 50000,               55000, 65000, 70000, 75000, 90000]}



2. Requirements
1. Import Pandas and the following Scikit-learn classes:
   - OneHotEncoder
   - ColumnTransformer
   - Pipeline
   - StandardScaler
   - LinearRegression
   - train_test_split
2. Create a DataFrame.
3. Separate:
   - Numerical features: Experience
   - Categorical features: Education, Department
   - Target: Salary
4. Split the data using test_size=0.2 and random_state=42.
5. Create a ColumnTransformer:
   - Apply StandardScaler to numerical features.
   - Apply OneHotEncoder to categorical features.
6. Create a Pipeline containing:
   - Your ColumnTransformer
   - LinearRegression
7. Train the Pipeline and predict salaries for test data.
8. Print:
   - Actual salaries
   - Predicted salaries
   - Encoded feature names using get_feature_names_out()
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer,make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

#dataset
data = {
    "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Education": ["Bachelors", "Masters", "Bachelors", "PhD", "Masters",
                  "Bachelors", "PhD", "Masters", "Bachelors", "PhD"],
    "Department": ["IT", "HR", "IT", "Finance", "HR",
                   "Finance", "IT", "HR", "Finance", "IT"],
    "Salary": [25000, 30000, 35000, 45000, 50000,
               55000, 65000, 70000, 75000, 90000]
}
df = pd.DataFrame(data)

#categorize features
processor = ColumnTransformer(
      transformers=[
         ('num', StandardScaler(), make_column_selector(dtype_include='number')),
         ('cat', OneHotEncoder(handle_unknown="ignore",drop=None), make_column_selector(dtype_include='object'))
      ]
)
pipeline = Pipeline(
    steps=[
        ("preprocessor",processor),
        ("model",LinearRegression())
    ]
)
x_tran,x_test,y_tran,y_test = train_test_split(df.drop(columns="Salary"),df["Salary"],test_size=0.2,random_state=42)
pipeline.fit(x_tran,y_tran)
y_pred = pipeline.predict(x_test)
print("Actual salaries:",y_test.values)
print("Predicted salaries:",y_pred)
print(pipeline.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out())
