"""
Folder: 19_Train_Test_Split

Dataset:
data = {    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],    "Attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 90],    "Previous_Marks": [20, 25, 35, 40, 50, 60, 65, 75, 85, 95],    "Final_Marks": [15, 25, 30, 40, 50, 60, 70, 78, 88, 98]}



Requirements:
1. Create a DataFrame.
2. Separate X and y.
3. Split into 80% training and 20% testing.
4. Use random_state=42.
5. Print all four datasets.
6. Print their shapes.
7. Verify that training and testing indices don't overlap.
8. Explain why we split before preprocessing.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 90],
    "Previous_Marks": [20, 25, 35, 40, 50, 60, 65, 75, 85, 95],
    "Final_Marks": [15, 25, 30, 40, 50, 60, 70, 78, 88, 98]
}

df = pd.DataFrame(data)
x = df.drop(columns=["Final_Marks"])
y = df["Final_Marks"]
x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.8,random_state=42)
print(f"x_train\n{x_test}\nx_test\n{x_test}\ny_train\n{y_train}\ny_test\n{y_test}")
print(f"x_train\n{x_train.shape}\nx_test\n{x_test.shape}\ny_train\n{y_train.shape}\ny_test\n{y_test.shape}")
print("Common indices:", set(x_train.index) & set(x_test.index))
