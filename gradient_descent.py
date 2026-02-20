def gradient_descent(x, y, lr=0.01, epochs=1000):
    w = 0
    b = 0
    n = len(x)

    for _ in range(epochs):
        y_pred = w*x + b
        dw = (-2/n) * sum(x*(y - y_pred))
        db = (-2/n) * sum(y - y_pred)

        w -= lr * dw
        b -= lr * db

    return w, b
