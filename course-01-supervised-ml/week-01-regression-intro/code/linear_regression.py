import math
import numpy as np

# ---------------------------------------------------------
# 1. Toy Training Dataset (2 houses)
#    Size in 1000 sqft -> Price in $1000s
# ---------------------------------------------------------
x_train = np.array([1.0, 2.0])     # Features
y_train = np.array([300.0, 500.0]) # Targets (optimal fit: w = 200, b = 100)


# ---------------------------------------------------------
# 2. Model Prediction: f_{w,b}(x^(i)) = w * x^(i) + b
# ---------------------------------------------------------
def compute_model_output(x, w, b):
    """Computes the prediction of a univariate linear model."""
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b
    return f_wb


# ---------------------------------------------------------
# 3. Squared Error Cost Function: J(w, b)
# ---------------------------------------------------------
def compute_cost(x, y, w, b):
    """Computes the squared error cost function for linear regression."""
    m = x.shape[0]
    cost_sum = 0.0
    for i in range(m):
        f_wb = w * x[i] + b
        cost_sum += (f_wb - y[i]) ** 2
    total_cost = (1 / (2 * m)) * cost_sum
    return total_cost


# ---------------------------------------------------------
# 4. Gradient Computation: dj_dw and dj_db
# ---------------------------------------------------------
def compute_gradient(x, y, w, b):
    """Computes partial derivatives of J(w,b) w.r.t. w and b."""
    m = x.shape[0]
    dj_dw = 0.0
    dj_db = 0.0

    for i in range(m):
        f_wb = w * x[i] + b
        dj_dw_i = (f_wb - y[i]) * x[i]
        dj_db_i = f_wb - y[i]
        dj_dw += dj_dw_i
        dj_db += dj_db_i

    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db


# ---------------------------------------------------------
# 5. Batch Gradient Descent Loop (Simultaneous Update)
# ---------------------------------------------------------
def gradient_descent(x, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function):
    """Performs batch gradient descent to learn parameters w and b."""
    J_history = []
    p_history = []
    w = w_in
    b = b_in

    for i in range(num_iters):
        # Compute both gradients BEFORE updating either parameter
        dj_dw, dj_db = gradient_function(x, y, w, b)

        # Simultaneous parameter update
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        # Save history for plotting (capped to prevent memory exhaustion)
        if i < 100000:
            J_history.append(cost_function(x, y, w, b))
            p_history.append([w, b])

        # Print progress at 10 intervals
        if i % math.ceil(num_iters / 10) == 0:
            print(
                f"Iteration {i:4}: Cost {J_history[-1]:0.2e} | "
                f"dj_dw: {dj_dw:0.3e}, dj_db: {dj_db:0.3e} | "
                f"w: {w:0.3e}, b: {b:0.5e}"
            )

    return w, b, J_history, p_history


# ---------------------------------------------------------
# 6. Running Gradient Descent & Making Predictions
# ---------------------------------------------------------
w_init = 0
b_init = 0
iterations = 10000
tmp_alpha = 1.0e-2  # Try 8.0e-1 with 10 iterations to observe divergence!

w_final, b_final, J_hist, p_hist = gradient_descent(
    x_train, y_train, w_init, b_init, tmp_alpha, iterations, compute_cost, compute_gradient
)

print(f"(w, b) found by gradient descent: ({w_final:8.4f}, {b_final:8.4f})")
print(f"1000 sqft house prediction: {w_final * 1.0 + b_final:0.1f} Thousand dollars")
print(f"1200 sqft house prediction: {w_final * 1.2 + b_final:0.1f} Thousand dollars")
print(f"2000 sqft house prediction: {w_final * 2.0 + b_final:0.1f} Thousand dollars")
