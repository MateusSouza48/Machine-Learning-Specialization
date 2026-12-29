import copy
import math
import numpy as np


# ---------------------------------------------------------
# 1. Sigmoid Activation Function: g(z) = 1 / (1 + e^(-z))
# ---------------------------------------------------------
def sigmoid(z):
    """Computes the sigmoid of a scalar or NumPy array z."""
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------
# 2. Regularized Logistic Cost Function: J(w, b)
# ---------------------------------------------------------
def compute_cost_logistic_reg(X, y, w, b, lambda_=0.0):
    """Computes the logistic regression cost over all examples with L2 regularization."""
    m, n = X.shape
    cost = 0.0

    for i in range(m):
        z_i = np.dot(X[i], w) + b
        f_wb_i = sigmoid(z_i)
        cost += -y[i] * np.log(f_wb_i) - (1.0 - y[i]) * np.log(1.0 - f_wb_i)
    cost /= m

    reg_cost = 0.0
    for j in range(n):
        reg_cost += w[j] ** 2
    reg_cost = (lambda_ / (2.0 * m)) * reg_cost

    return cost + reg_cost


# ---------------------------------------------------------
# 3. Regularized Logistic Gradient: dj_db and dj_dw
# ---------------------------------------------------------
def compute_gradient_logistic_reg(X, y, w, b, lambda_=0.0):
    """Computes partial derivatives of regularized logistic cost w.r.t. w and b."""
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.0

    for i in range(m):
        f_wb_i = sigmoid(np.dot(X[i], w) + b)
        err_i = f_wb_i - y[i]
        for j in range(n):
            dj_dw[j] += err_i * X[i, j]
        dj_db += err_i

    dj_dw /= m
    dj_db /= m

    # Regularize w_j only (parameter b is not regularized)
    for j in range(n):
        dj_dw[j] += (lambda_ / m) * w[j]

    return dj_db, dj_dw


# ---------------------------------------------------------
# 4. Batch Gradient Descent Loop
# ---------------------------------------------------------
def gradient_descent(X, y, w_in, b_in, alpha, num_iters, lambda_=0.0):
    """Performs batch gradient descent to learn parameters w and b."""
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_db, dj_dw = compute_gradient_logistic_reg(X, y, w, b, lambda_)

        # Simultaneous parameter update
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        if i < 100000:
            J_history.append(compute_cost_logistic_reg(X, y, w, b, lambda_))

        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:5d}: Cost {J_history[-1]:0.4f}")

    return w, b, J_history


# ---------------------------------------------------------
# 5. Binary Prediction Using 0.5 Threshold
# ---------------------------------------------------------
def predict(X, w, b, threshold=0.5):
    """Predicts binary labels (0 or 1) using learned parameters w and b."""
    m = X.shape[0]
    p = np.zeros(m, dtype=int)
    for i in range(m):
        f_wb = sigmoid(np.dot(X[i], w) + b)
        p[i] = 1 if f_wb >= threshold else 0
    return p


if __name__ == "__main__":
    # Toy 2-feature classification dataset from Week 3 Optional Labs
    X_train = np.array([
        [0.5, 1.5],
        [1.0, 1.0],
        [1.5, 0.5],
        [3.0, 0.5],
        [2.0, 2.0],
        [1.0, 2.5],
    ])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    w_init = np.zeros(X_train.shape[1])
    b_init = 0.0
    alpha = 0.1
    iterations = 10000
    lambda_reg = 0.0  # Try increasing lambda_reg (e.g., 0.1 or 1.0) to observe weight shrinkage

    w_final, b_final, J_hist = gradient_descent(
        X_train, y_train, w_init, b_init, alpha, iterations, lambda_=lambda_reg
    )

    preds = predict(X_train, w_final, b_final)
    accuracy = np.mean(preds == y_train) * 100

    print(f"\nLearned parameters -> w: {w_final}, b: {b_final:.4f}")
    print(f"Predictions: {preds} | True labels: {y_train}")
    print(f"Training Accuracy: {accuracy:.1f}%")