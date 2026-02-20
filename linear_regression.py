import numpy as np
import matplotlib.pyplot as plt

# Sample dataset
X = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])

# Initialize parameters
w = 0
b = 0
learning_rate = 0.01
epochs = 1000
n = len(X)

for _ in range(epochs):
    y_pred = w * X + b

    dw = (-2/n) * np.sum(X * (y - y_pred))
    db = (-2/n) * np.sum(y - y_pred)

    w -= learning_rate * dw
    b -= learning_rate * db

print("Weight:", w)
print("Bias:", b)

# Plot
plt.scatter(X, y)
plt.plot(X, w*X + b, color='red')
plt.show()
