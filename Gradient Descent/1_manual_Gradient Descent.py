import numpy as np

# Data (true relationship: y = 5x + 25)
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([30, 35, 40, 45, 50, 55, 60, 65, 70, 75])

alpha = 0.01  # learning rate
n = len(x)

# --- Batch Gradient Descent ---
w = b = 0
for i in range(5000):
    y_pred = x * w + b
    dw = (-2 / n) * np.sum(x * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)

    w = w - alpha * dw
    b = b - alpha * db

print("Batch:", w, b)
print("Prediction for x=3:", 3 * w + b) 


# --- Stochastic Gradient Descent ---
w = b = 0
epochs = 1000
for epoch in range(epochs):
    for xi, yi in zip(x, y):
        y_pred = xi * w + b
        dw = -2 * xi * (yi - y_pred) 
        db = -2 * (yi - y_pred)   

        w = w - alpha * dw
        b = b - alpha * db

print("SGD:", w, b)
print("Prediction for x=3:", 3 * w + b)  # Should be ~40
