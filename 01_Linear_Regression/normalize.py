"""
Normalization using Scikit-learn
Intermediate
Goal: Understand how normalization scales individual samples based on their vector magnitude.
1. Dataset
data = {    "Study_Hours": [2, 4, 6, 8, 10],    "Sleep_Hours": [5, 6, 7, 8, 9],    "Attendance": [40, 60, 75, 90, 100]}



2. Requirements
1. Import Pandas and Normalizer from sklearn.preprocessing.
2. Create a DataFrame.
3. Apply normalization using Normalizer(norm="l2").
4. Display the original DataFrame.
5. Display the normalized values.
6. Convert normalized values into a DataFrame with the original column names.
7. Calculate the L2 norm of each normalized row and display it.
3. Additional challenges
- Apply Normalizer(norm="l1") and compare the results.
- Apply Normalizer(norm="max") and compare the results.
- Identify the difference between normalization and standardization.
"""

from  sklearn.preprocessing import Normalizer,MinMaxScaler
import pandas as pd
data = {
    "Study_Hours": [2, 4, 6, 8, 10],
    "Sleep_Hours": [5, 6, 7, 8, 9],
    "Attendance": [40, 60, 75, 90, 100] }
df = pd.DataFrame(data)
normalizer = Normalizer(norm="l2").fit_transform(df)
temp = pd.DataFrame(normalizer, columns=df.columns)
min = MinMaxScaler().fit_transform(df)
print(f"Original DataFrame:\n{df}\nNormalized values:\n{temp}")
print(f"MinMax Scaled values:\n{min}")
