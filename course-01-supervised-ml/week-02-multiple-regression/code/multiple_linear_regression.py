import copy
import math
import numpy as np

# ---------------------------------------------------------
# 1. Multi-Feature Housing Dataset
#    Features: [Size (sqft), Bedrooms, Floors, Age (years)]
#    Target:   Price ($1000s)
# ---------------------------------------------------------
X_train = np.array([
    [2104, 5, 1, 45],
    [1416, 3, 2, 40],
    [ 852, 2, 1, 35],
], dtype=float)
y_train = np.array([460.0, 232.0, 178.0])


# ---------------------------------------------------------
# 2. Z-Score Normalization (by feature column)
# ---------------------------------------------------------
def zscore_normalize_features(X):
    """Normalizes each feature column of X to mean 0 and std 1."""
    mu = np.mean(X, axis=0)      # shape (n,)
    sigma = np.std(X, axis=0)    # shape (n,)
    X_norm = (X - mu) / sigma    # NumPy broadcasting across rows
    return X_norm, mu, sigma


# ---------------------------------------------------------
# 3. Vectorized Cost Function: J(w, b)
# ---------------------------------------------------------
def compute_cost(X, y, w, b):
    """Computes squared error cost for multiple linear regression."""
    m = X.shape[0]
    cost = 0.0
    for i in range(m):
        f_wb_i = np.dot(X[i], w) + b
        cost += (f_wb_i - y[i]) ** 2
    return cost / (2 * m)


# ---------------------------------------------------------
# 4. Gradient Computation for Multiple Features
# ---------------------------------------------------------
def compute_gradient(X, y, w, b):
    """Computes partial derivatives dj_dw (shape (n,)) and dj_db (scalar)."""
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.0

    for i in range(m):
        err = (np.dot(X[i], w) + b) - y[i]
        for j in range(n):
            dj_dw[j] += err * X[i, j]
        dj_db += err

    dj_dw /= m
    dj_db /= m
    return dj_db, dj_dw


# ---------------------------------------------------------
# 5. Batch Gradient Descent Loop
# ---------------------------------------------------------
def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):
    """Performs batch gradient descent to learn vector w and scalar b."""
    J_history = []
    w = copy.deepcopy(w_in)  # Avoid mutating the caller's array
    b = b_in

    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b)

        # Simultaneous vectorized update
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        if i < 100000:
            J_history.append(cost_function(X, y, w, b))

        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.4f}")

    return w, b, J_history


# ---------------------------------------------------------
# 6. Normalize, Train, and Predict on an Unseen House
# ---------------------------------------------------------
X_norm, X_mu, X_sigma = zscore_normalize_features(X_train)

w_init = np.zeros(X_train.shape[1])
b_init = 0.0
w_norm, b_norm, J_hist = gradient_descent(
    X_norm, y_train, w_init, b_init, compute_cost, compute_gradient, alpha=0.1, num_iters=1000
)

# Predict price for a 1200 sqft, 3-bedroom, 1-floor, 40-year-old house
x_house = np.array([1200.0, 3.0, 1.0, 40.0])
x_house_norm = (x_house - X_mu) / X_sigma  # Reuse training mu and sigma!
pred = np.dot(x_house_norm, w_norm) + b_norm
print(f"Predicted price: ${pred * 1000:,.0f}")
