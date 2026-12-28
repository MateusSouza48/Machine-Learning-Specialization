# Machine Learning Specialization — Course 1, Week 2

> **Comprehensive Study Notes:** Multiple Linear Regression, Vectorization & NumPy, Feature Scaling, Convergence Diagnostics, Feature Engineering, Polynomial Regression, and Scikit-Learn.

## Table of Contents
1. [Multiple Linear Regression (Multiple Features)](#1-multiple-linear-regression-multiple-features)
2. [Vectorization & NumPy Under the Hood](#2-vectorization--numpy-under-the-hood)
3. [Gradient Descent for Multiple Variables](#3-gradient-descent-for-multiple-variables)
4. [Feature Scaling: Making Gradient Descent Fast](#4-feature-scaling-making-gradient-descent-fast)
5. [Checking Convergence & Choosing the Learning Rate](#5-checking-convergence--choosing-the-learning-rate)
6. [Feature Engineering & Polynomial Regression](#6-feature-engineering--polynomial-regression)
7. [Production Workflow with Scikit-Learn](#7-production-workflow-with-scikit-learn)
8. [Complete Python Implementations](#8-complete-python-implementations)
9. [Formula Cheat Sheet](#9-formula-cheat-sheet)
10. [Practice Lab Recap & Week 3 Preview](#10-practice-lab-recap--week-3-preview)

---

## 1. Multiple Linear Regression (Multiple Features)

In Week 1, we predicted house prices using only a single clue: house size ($`x`$). In real life, a buyer would never price a home from square footage alone—they also care about the number of bedrooms, the number of floors, and how old the house is.

Extending linear regression to handle multiple input features at once makes the model dramatically more powerful. This model is called **Multiple Linear Regression** *(not "multivariate regression," which refers to a different concept in statistics)*.

### Running Example: Multi-Feature Housing Dataset
Instead of a single column of inputs, our training dataset becomes a matrix $`\mathbf{X}`$ with $`m`$ rows (training examples) and $`n`$ columns (features):

| Example $`i`$ | Size in sqft ($`x_1`$) | Bedrooms ($`x_2`$) | Floors ($`x_3`$) | Age in years ($`x_4`$) | Price in $1000s ($`y`$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $`1`$ | 2104 | 5 | 1 | 45 | 460 |
| $`2`$ | 1416 | 3 | 2 | 40 | 232 |
| $`3`$ | 852 | 2 | 1 | 35 | 178 |

### Updated Notation for Multiple Features
| Symbol | Meaning | Concrete Example / Python Equivalent |
| :--- | :--- | :--- |
| $`n`$ | Total number of features | $`n = 4`$ (`X_train.shape[1]`) |
| $`m`$ | Total number of training examples | `X_train.shape[0]` |
| $`\mathbf{X}`$ | Training example **matrix** of shape $`(m, n)`$ | `X_train` (bold uppercase = matrix) |
| $`x_j`$ | The $`j`$-th feature | $`x_1 = \text{size}`$, $`x_2 = \text{bedrooms}`$ |
| $`\mathbf{x}^{(i)}`$ | Feature **vector** of the $`i`$-th training example (row $`i`$) | $`\mathbf{x}^{(2)} = [1416,\; 3,\; 2,\; 40]`$ (`X_train[1]`) |
| $`x_j^{(i)}`$ | Value of feature $`j`$ in training example $`i`$ | $`x_3^{(2)} = 2`$ (floors in the 2nd house) (`X_train[1, 2]`) |
| $`\mathbf{w}`$ | Parameter (weight) **vector** of shape $`(n,)`$ | $`\mathbf{w} = [w_1, w_2, \dots, w_n]`$ (`w`) |
| $`b`$ | Bias parameter (**scalar**, still a single number) | `b` |

### The Model and Its Intuitive Interpretation
With $`n`$ features, the model assigns one weight $`w_j`$ to each feature $`x_j`$ and adds a single base offset $`b`$:

```math
f_{\mathbf{w}, b}(\mathbf{x}) = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b
```

Using linear algebra's **dot product**, we can write this far more cleanly:

```math
f_{\mathbf{w}, b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b
```

#### What Do These Weights Actually Mean?
Suppose a trained housing model predicts price (in thousands of dollars) as:

```math
f_{\mathbf{w}, b}(\mathbf{x}) = 0.1 x_1 + 4 x_2 + 10 x_3 - 2 x_4 + 80
```

You can read this equation like a real estate appraisal:
- **Base price ($`b = 80`$):** Starting baseline of **$80,000**.
- **Size ($`w_1 = 0.1`$):** Every extra square foot adds $`0.1 \times \$1{,}000 = \$100`$.
- **Bedrooms ($`w_2 = 4`$):** Each additional bedroom adds **$4,000**.
- **Floors ($`w_3 = 10`$):** Each additional floor adds **$10,000**.
- **Age ($`w_4 = -2`$):** Each extra year of age *reduces* the price by **$2,000**.

---

## 2. Vectorization & NumPy Under the Hood

Writing out `w[0]*x[0] + w[1]*x[1] + ...` works when $`n = 4`$, but what happens when a real ML problem has **100,000 features**? Even a Python `for` loop becomes slow because Python executes each step sequentially—one index at a time ($`t_0, t_1, t_2, \dots`$).

**Vectorization** replaces explicit loops with array operations like `np.dot(w, x)`. It gives you two huge wins at once:
1. **Shorter, cleaner code:** An entire summation collapses into a single readable line (`f = np.dot(w, x) + b`).
2. **Dramatically faster execution:** Behind the scenes, NumPy uses **SIMD (Single Instruction, Multiple Data)** pipelines on modern CPUs and GPUs to multiply all corresponding pairs $`w_j x_j`$ **in parallel** and sum them using specialized hardware.

### Real Speedup: `for` Loop vs. `np.dot()`
In the Week 2 NumPy lab, computing the dot product of two 10-million-element vectors showed:
- **Python `for` loop:** `~9,410.75 ms` (~9.4 seconds)
- **Vectorized `np.dot(a, b)`:** `~161.65 ms` (~0.16 seconds — roughly **58× faster**!)

On large datasets, vectorization is the difference between a model training in **2 minutes** versus taking **several hours**.

#### Benchmark: Loop vs. Vectorized Dot Product
![Vectorization Speedup Benchmark](../images/05_vectorization_speedup.png)

### Essential NumPy Patterns for Course 1
- **Shapes matter:** In Course 1, `X_train` is a 2D array of shape `(m, n)`, `y_train` is a 1D array of shape `(m,)`, and `w` is a 1D array of shape `(n,)`.
- **Row extraction:** Indexing `X_train[i]` (or `X_train[i, :]`) returns a 1D vector of shape `(n,)` representing example $`i`$.
- **Reshaping:** `a.reshape(-1, 2)` lets NumPy automatically calculate the number of rows (`-1`) given 2 columns.
- **Slicing:** `a[start:stop:step]` grabs subsets cleanly (e.g., `a[:, 2:7:1]` slices columns 2–6 across all rows).
- **Vectorized parameter update:** Updating all $`n`$ weights simultaneously takes one line: `w = w - alpha * dj_dw`.

---

## 3. Gradient Descent for Multiple Variables

The cost function keeps the exact same Squared Error structure—the only difference is that $`\mathbf{w}`$ and $`\mathbf{x}^{(i)}`$ are now vectors:

```math
J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right)^2
```

### Simultaneous Update Rule ($`j = 1, \dots, n`$)
On every iteration, compute all partial derivatives using the current parameters before updating:

```math
\begin{aligned}
w_j &= w_j - \alpha \frac{\partial J(\mathbf{w}, b)}{\partial w_j} \quad \text{for } j = 1, \dots, n \\
b   &= b - \alpha \frac{\partial J(\mathbf{w}, b)}{\partial b}
\end{aligned}
```

where the partial derivatives are:

```math
\begin{aligned}
\frac{\partial J(\mathbf{w}, b)}{\partial w_j} &= \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right) x_j^{(i)} \\
\frac{\partial J(\mathbf{w}, b)}{\partial b}   &= \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right)
\end{aligned}
```

> **Note on the Normal Equation (Alternative to Gradient Descent):**
> Linear regression also has a closed-form mathematical formula called the **Normal Equation** that solves for optimal $`\mathbf{w}, b`$ directly without iterations. However, it only works for linear regression (not neural networks or logistic regression) and becomes **very slow when $`n`$ is large** (e.g., $`n > 10{,}000`$). That is why Gradient Descent is the standard method across machine learning.

---

## 4. Feature Scaling: Making Gradient Descent Fast

If you run Gradient Descent directly on raw housing data—where `size` is in the thousands (`300–2000 sqft`) while `bedrooms` is tiny (`0–5`)—you immediately hit a wall: you are forced to use a microscopic learning rate (like $`\alpha = 5 \times 10^{-7}`$), and cost crawls downward painfully slowly.

### Why Feature Scale Breaks Unscaled Gradient Descent
Consider a 2,000 sqft, 5-bedroom house worth **$500k**:
- If we try $`w_1 = 50, w_2 = 0.1, b = 50`$: predicted price = $`50(2000) + 0.1(5) + 50 \approx \$100\text{M}`$ (completely wrong!).
- If we flip them to $`w_1 = 0.1, w_2 = 50, b = 50`$: predicted price = $`0.1(2000) + 50(5) + 50 = \$500\text{k}`$ (spot on!).

**The Core Insight:**
- Features with **large numerical ranges** (size) naturally require **small weights** ($`w_1`$). A tiny nudge to $`w_1`$ swings predictions—and the cost $`J`$—wildly.
- Features with **small numerical ranges** (bedrooms) require **large weights** ($`w_2`$). Small nudges to $`w_2`$ barely move the cost.

On a contour plot of $`J(w_1, w_2)`$, this mismatch stretches the bowl into **tall, skinny ellipses**. Because Gradient Descent steps perpendicular to the contours, it ends up **bouncing back and forth** across the narrow canyon instead of walking straight to the minimum.

When we rescale all features to comparable ranges, the contours become **round and symmetric**, letting Gradient Descent march directly toward the global minimum with much larger learning rates!

#### Effect of Feature Scaling on Cost Contours & Descent Path
![Feature Scaling Contour Comparison](../images/06_feature_scaling_contours.png)

### Three Standard Feature Scaling Methods

| Method | Formula | Resulting Range / Properties | Best Used When |
| :--- | :--- | :--- | :--- |
| **Max Scaling** | $`x_j \leftarrow \frac{x_j}{\max(x_j)}`$ | Roughly $`[0, 1]`$ (for positive features) | Quick, simple scaling for positive-only features |
| **Mean Normalization** | $`x_j \leftarrow \frac{x_j - \mu_j}{\max(x_j) - \min(x_j)}`$ | Centered around $`0`$, roughly $`[-1, 1]`$ | You want zero-centered data bounded tightly |
| **Z-Score Normalization** *(Standardization)* | $`x_j \leftarrow \frac{x_j - \mu_j}{\sigma_j}`$ | **Mean $`= 0`$**, **Std Dev $`= 1`$** (most values in $`[-3, 3]`$) | Default industry choice (used in NumPy & Scikit-Learn) |

Where for each feature column $`j`$:

```math
\mu_j = \frac{1}{m} \sum_{i=1}^{m} x_j^{(i)}, \qquad \sigma_j = \sqrt{\frac{1}{m} \sum_{i=1}^{m} \left(x_j^{(i)} - \mu_j\right)^2}
```

### Practical Rules of Thumb
- **Target range:** Aim for each feature to sit roughly around $`[-1, 1]`$ (anything loose like $`[-3, 3]`$ or $`[-0.3, 0.3]`$ is totally fine).
- **When to rescale:** Definitely rescale features with very large values (e.g., $`[-100, 100]`$, or body temperature $`98.6\text{–}105^\circ\text{F}`$) or very tiny values (e.g., $`[-0.001, 0.001]`$). **There is almost never any harm in scaling—when in doubt, scale!**
- **Critical Prediction Rule:** Always save $`\mu`$ and $`\sigma`$ from the **training set**. When predicting on a brand-new house (e.g., `[1200, 3, 1, 40]`), you **must** normalize it with the exact same training $`\mu`$ and $`\sigma`$ before passing it to the model!

---

## 5. Checking Convergence & Choosing the Learning Rate

How do you know if Gradient Descent is actually working—and when it is done?

### 1. Plot the Learning Curve ($`J(\mathbf{w}, b)`$ vs. Iterations)
- In a healthy run, **cost $`J`$ must decrease after every single iteration**.
- When the curve flattens out (levels off), Gradient Descent has converged.
- **Automatic Convergence Test:** Declare convergence when $`J`$ decreases by less than a small threshold $`\epsilon`$ (e.g., $`\epsilon = 10^{-3}`$) in one iteration. In practice, **inspecting the learning curve plot is more reliable** because picking the right $`\epsilon`$ is tricky, and a graph immediately exposes oscillations or bugs.

### 2. Debugging with a Tiny Learning Rate
If your learning curve **zigzags up and down** or **steadily climbs upward**, there are two possible culprits:
1. $`\alpha`$ is too large (overshooting the minimum), **or**
2. There is a **bug in your code** (for example, writing `w = w + alpha * dj_dw` instead of `-`).

> **Pro Debugging Trick:** Temporarily set $`\alpha`$ to a very tiny number (e.g., `1e-7`) and run a few iterations. If cost *still* fails to decrease on every iteration, you have a **code bug**, not just a bad learning rate. *(Remember: tiny $`\alpha`$ is only for debugging—it is too slow for real training.)*

### 3. Systematic Search for $`\alpha`$ (The $`3\times`$ Rule)
Instead of guessing randomly, test a progression of learning rates increasing by roughly **3× each step** for a small handful of iterations:

```text
0.001  →  0.003  →  0.01  →  0.03  →  0.1  →  0.3  →  1.0
```

Find the value that is clearly **too small** (barely drops) and the value that is clearly **too large** (diverges/oscillates), then choose the **largest $`\alpha`$ that decreases cost rapidly and consistently** (or slightly below the divergence threshold).

#### Diagnosing Learning Rates via Learning Curves
![Learning Rate Diagnostics](../images/07_learning_rate_diagnostics.png)

---

## 6. Feature Engineering & Polynomial Regression

So far, our model $`f_{\mathbf{w}, b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b`$ only fits flat lines (or hyperplanes). What if the real-world relationship is **curved**—for instance, housing prices that don't grow forever linearly with size?

### Feature Engineering
**Feature Engineering** is using intuition and domain knowledge to design **new features** by transforming or combining original ones.
- *Classic example:* If a real estate dataset gives a lot's `frontage` ($`x_1`$) and `depth` ($`x_2`$), neither alone tells the whole story—but creating a new feature **`area`** ($`x_3 = x_1 \times x_2`$) unlocks a much better linear model.

### Polynomial Regression
By engineering powers or roots of an original feature—such as $`x, x^2, x^3`$ or $`\sqrt{x}`$—we can use the **exact same linear regression machinery** to fit complex non-linear curves!

```math
f_{\mathbf{w}, b}(x) = w_1 x + w_2 x^2 + w_3 x^3 + b
```

- **Why choose $`\sqrt{x}`$ vs. $`x^2`$?** A quadratic curve $`w_1 x + w_2 x^2 + b`$ eventually bends back downward (which makes no sense if bigger houses shouldn't suddenly lose value), whereas a **cubic** ($`x^3`$) or **square root** ($`\sqrt{x}`$) curve can level off gently without turning back down.
- **Automatic Feature Selection via Gradient Descent:** When given $`[x, x^2, x^3]`$ to fit true data $`y = x^2`$, Gradient Descent automatically increases the weight on the useful term ($`x^2`$) while shrinking the weights of irrelevant terms ($`x, x^3`$) toward zero!
- **Feature Scaling Is Mandatory Here:** If $`x`$ ranges from $`0`$ to $`19`$, then $`x^2`$ reaches $`361`$ and $`x^3`$ explodes to $`6{,}859`$. Applying **Z-score normalization** brings all polynomial columns into the same ~3.2 peak-to-peak range, letting Gradient Descent even approximate intricate functions like $`y = \cos(x/2)`$ using high-degree polynomials!

#### Fitting Non-Linear Curves with Polynomial Features + Z-Score Scaling
![Polynomial Regression Fit](../images/08_polynomial_regression_fit.png)

---

## 7. Production Workflow with Scikit-Learn

Understanding the math from scratch gives you complete control—and in real-world projects, you can implement the exact same workflow in just a few lines using **Scikit-Learn**, the industry-standard open-source ML library:

- `sklearn.preprocessing.StandardScaler` performs **Z-score normalization** (`fit_transform` on training data, `transform` on unseen test data).
- `sklearn.linear_model.SGDRegressor` fits linear regression via **Stochastic Gradient Descent**.

```python
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

# 1. Z-score normalize features (mean = 0, std = 1)
scaler = StandardScaler()
X_norm = scaler.fit_transform(X_train)

# 2. Create and train the Gradient Descent regression model
sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, y_train)

# 3. Inspect learned parameters (associated with normalized inputs)
b_norm = sgdr.intercept_
w_norm = sgdr.coef_
print(f"Learned parameters -> w: {w_norm}, b: {b_norm}")

# 4. Predict on new unseen data (MUST scale with the same scaler!)
x_house = np.array([[1200, 3, 1, 40]])
x_house_norm = scaler.transform(x_house)
predicted_price = sgdr.predict(x_house_norm)
print(f"Predicted house price: ${predicted_price[0] * 1000:,.0f}")
```

---

## 8. Complete Python Implementations

Below is the complete, vectorized NumPy implementation of Multiple Linear Regression with Z-Score Normalization (matching the Week 2 Optional Labs):

```python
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
```

---

## 9. Formula Cheat Sheet

| Concept | Formula |
| :--- | :--- |
| **Multiple Linear Model** | $`f_{\mathbf{w}, b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b = \sum_{j=1}^{n} w_j x_j + b`$ |
| **Cost Function (MSE)** | $`J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(\mathbf{w} \cdot \mathbf{x}^{(i)} + b - y^{(i)}\right)^2`$ |
| **Gradient w.r.t. $`w_j`$** | $`\frac{\partial J(\mathbf{w}, b)}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right) x_j^{(i)}`$ |
| **Gradient w.r.t. $`b`$** | $`\frac{\partial J(\mathbf{w}, b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right)`$ |
| **Vectorized Weight Update** | $`\mathbf{w} \leftarrow \mathbf{w} - \alpha \nabla_{\mathbf{w}} J(\mathbf{w}, b), \quad b \leftarrow b - \alpha \frac{\partial J}{\partial b}`$ |
| **Max Scaling** | $`x_j \leftarrow \frac{x_j}{\max(x_j)}`$ |
| **Mean Normalization** | $`x_j \leftarrow \frac{x_j - \mu_j}{\max(x_j) - \min(x_j)}`$ |
| **Z-Score Normalization** | $`x_j \leftarrow \frac{x_j - \mu_j}{\sigma_j}`$ |
| **Polynomial Model Example** | $`f_{\mathbf{w}, b}(x) = w_1 x + w_2 x^2 + w_3 x^3 + b`$ |

---

## 10. Practice Lab Recap & Week 3 Preview

### Week 2 Practice Lab Concept (Restaurant Franchise Expansion)
Week 2 introduced the first hands-on graded **Practice Lab**, applying Batch Gradient Descent end-to-end on a 97-city dataset ($`m = 97`$) mapping **city population** (in 10,000s) to **average monthly restaurant profits** (in $10,000s) to evaluate candidate cities for opening a new franchise outlet. *(Per academic integrity guidelines, graded lab solutions are not published in this repository.)*

### Coming Up in Week 3
- **Classification Problems:** Why linear regression falls short when predicting discrete categories (0 or 1).
- **Logistic Regression:** Introducing the sigmoid function, probability interpretation, and decision boundaries.
- **Overfitting & Regularization:** Diagnosing high bias vs. high variance and keeping complex polynomial/linear models from memorizing noise.
