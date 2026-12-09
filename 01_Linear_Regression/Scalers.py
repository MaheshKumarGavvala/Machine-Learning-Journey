"""
Feature Scaling — Standardization
Intermediate
Goal: Understand how to bring features with different scales into a comparable range.
Dataset
data = {    "Study_Hours": [2, 4, 6, 8, 10],    "Attendance": [40, 60, 75, 90, 100],    "Previous_Marks": [200, 400, 600, 800, 1000]}



Requirements
1. Import Pandas and StandardScaler.
2. Create a DataFrame.
3. Apply StandardScaler to all three features.
4. Display the original DataFrame.
5. Display the scaled values.
6. Convert the scaled values back into a DataFrame with the original column names.
7. Print the mean and standard deviation of each scaled feature.
"""

import pandas as pd
from sklearn.preprocessing import (StandardScaler,MinMaxScaler,RobustScaler)

#dataset
data = {
    "Study_Hours": [2, 4, 6, 8, 10],
    "Attendance": [40, 60, 75, 90, 100],
    "Previous_Marks": [200, 400, 600, 800, 1000]
}
df = pd.DataFrame(data)
scaler = StandardScaler().fit_transform(df) #[0 as average, 1 as standard deviation so values lies betweeen -1 and 1]
print(f"Original DataFrame:\n{df}\nscaled values:\n{scaler}")
minmax_scaler = MinMaxScaler().fit_transform(df) # [ 0 as minimum, 1 as maximum so values lies betweeen 0 and 1]
print(f"MinMax Scaled values:\n{minmax_scaler}")
robust_scaler = RobustScaler().fit_transform(df) #[ignore outliers and scale the data between -1 and 1]
print(f"Robust Scaled values:\n{robust_scaler}")
