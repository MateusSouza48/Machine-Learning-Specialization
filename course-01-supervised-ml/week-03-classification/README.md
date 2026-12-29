# Machine Learning Specialization — Course 1, Week 3

> **Comprehensive Study Notes:** Classification, Logistic Regression, the Sigmoid Function, Decision Boundaries, Logistic Loss, Gradient Descent for Classification, Overfitting & Underfitting, and Regularization.

## Table of Contents
1. [Classification & Why Linear Regression Falls Short](#1-classification--why-linear-regression-falls-short)
2. [Logistic Regression & the Sigmoid Function](#2-logistic-regression--the-sigmoid-function)
3. [Decision Boundaries](#3-decision-boundaries)
4. [Cost Function & Logistic Loss](#4-cost-function--logistic-loss)
5. [Gradient Descent for Logistic Regression](#5-gradient-descent-for-logistic-regression)
6. [Scikit-Learn Workflow for Classification](#6-scikit-learn-workflow-for-classification)
7. [Overfitting, Underfitting, and Generalization](#7-overfitting-underfitting-and-generalization)
8. [Regularization (Linear & Logistic Regression)](#8-regularization-linear--logistic-regression)
9. [Complete Python Implementation](#9-complete-python-implementation)
10. [Formula Cheat Sheet](#10-formula-cheat-sheet)
11. [Practice Lab Recap & Course 1 Wrap-Up](#11-practice-lab-recap--course-1-wrap-up)

---

## 1. Classification & Why Linear Regression Falls Short

In Weeks 1 and 2, linear regression predicted continuous numbers across an infinite range (like house prices). In **Classification**, the output target $`y`$ can only take on a **small, finite set of discrete categories (classes)**.

Week 3 focuses on **Binary Classification**, where there are exactly two possible outcomes:
- **Negative class ($`y = 0`$):** "No" / "False" / Absence of what we are looking for (e.g., *not spam*, *legitimate transaction*, *benign tumor*).
- **Positive class ($`y = 1`$):** "Yes" / "True" / Presence of what we are looking for (e.g., *spam email*, *fraudulent credit card transaction*, *malignant tumor*).

### Why Not Just Use Linear Regression with a 0.5 Threshold?
Suppose we try to classify tumors as benign ($`y = 0`$) or malignant ($`y = 1`$) based on tumor size using a straight line and a threshold at $`0.5`$:
1. **Unbounded outputs:** A straight line outputs values far below $`0`$ or far above $`1`$, which makes no sense when targets are strictly $`0`$ or $`1`$.
2. **Extreme sensitivity to outliers:** If we add just **one** new training example of a very large malignant tumor far to the right, linear regression tilts the entire best-fit line rightward to minimize squared distance. That shifts the $`0.5`$ decision threshold to the right—suddenly misclassifying clearly malignant tumors as benign!

We need a model whose output stays strictly between $`0`$ and $`1`$ and does not break when clear-cut extreme examples are added. That model is **Logistic Regression**.

> **Naming Note:** Even though the name contains the word *"regression"* (for historical reasons), **Logistic Regression is a classification algorithm**—in fact, one of the most widely used classification algorithms in the world.

#### Linear Regression vs. Logistic Regression Under an Extreme Outlier
![Linear vs Logistic Regression Classification](../images/09_linear_vs_logistic_classification.png)

---

## 2. Logistic Regression & the Sigmoid Function

To force predictions to stay cleanly between $`0`$ and $`1`$, logistic regression wraps our familiar linear equation inside an S-shaped curve called the **Sigmoid Function** (also called the **Logistic Function**):

```math
g(z) = \frac{1}{1 + e^{-z}}
```

where $`e \approx 2.718`$ is Euler's number.

### Intuitive Behavior of $`g(z)`$
- **When $`z`$ is a large positive number** (e.g., $`z = 100`$): $`e^{-z}`$ becomes tiny, so $`g(z) = \frac{1}{1 + \text{tiny}} \approx 1`$.
- **When $`z`$ is a large negative number** (e.g., $`z = -100`$): $`e^{-z}`$ becomes huge, so $`g(z) = \frac{1}{1 + \text{huge}} \approx 0`$.
- **When $`z = 0`$:** $`e^{0} = 1`$, so $`g(0) = \frac{1}{1 + 1} = 0.5`$ (crosses the vertical axis right in the middle).

### The Two-Step Logistic Regression Model
1. Compute the linear combination: $`z = \mathbf{w} \cdot \mathbf{x} + b`$
2. Pass $`z`$ through the sigmoid function:

```math
f_{\mathbf{w}, b}(\mathbf{x}) = g(\mathbf{w} \cdot \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w} \cdot \mathbf{x} + b)}}
```

### Interpreting the Output as Probability
Think of $`f_{\mathbf{w}, b}(\mathbf{x})`$ as the **estimated probability that $`y = 1`$** given the input features $`\mathbf{x}`$ and parameters $`\mathbf{w}, b`$:

```math
f_{\mathbf{w}, b}(\mathbf{x}) = P(y = 1 \mid \mathbf{x}; \mathbf{w}, b)
```

- **Example:** If a patient comes in with tumor size $`x`$ and the model outputs $`f_{\mathbf{w}, b}(x) = 0.7`$, the model estimates a **70% chance** that the tumor is malignant ($`y = 1`$).
- Because $`y`$ can only be $`0`$ or $`1`$, the probabilities must sum to $`1`$ (100%):

```math
P(y = 0 \mid \mathbf{x}; \mathbf{w}, b) + P(y = 1 \mid \mathbf{x}; \mathbf{w}, b) = 1
```

So a 70% chance of $`y = 1`$ automatically implies a **30% chance** of $`y = 0`$.

---

## 3. Decision Boundaries

To turn a probability (like $`0.7`$ or $`0.3`$) into a final binary prediction ($`\hat{y} = 1`$ or $`\hat{y} = 0`$), we pick a **threshold**—most commonly $`0.5`$:

- If $`f_{\mathbf{w}, b}(\mathbf{x}) \ge 0.5 \;\Longrightarrow\;`$ predict $`\hat{y} = 1`$
- If $`f_{\mathbf{w}, b}(\mathbf{x}) < 0.5 \;\Longrightarrow\;`$ predict $`\hat{y} = 0`$

Looking at the sigmoid curve, notice when $`g(z) \ge 0.5`$: it happens **precisely when $`z \ge 0`$**!
- Predict $`\hat{y} = 1`$ whenever $`\mathbf{w} \cdot \mathbf{x} + b \ge 0`$
- Predict $`\hat{y} = 0`$ whenever $`\mathbf{w} \cdot \mathbf{x} + b < 0`$

The line or curve where $`z = \mathbf{w} \cdot \mathbf{x} + b = 0`$ (probability $`= 0.5`$, neutral between both classes) is called the **Decision Boundary**.

### Linear vs. Non-Linear Decision Boundaries
- **Linear boundary (original features only):** Suppose $`z = w_1 x_1 + w_2 x_2 + b`$ with $`w_1 = 1,\; w_2 = 1,\; b = -3`$. Setting $`z = 0`$ gives the straight line $`x_1 + x_2 = 3`$. Points above/right of the line are classified as $`1`$; points below/left are classified as $`0`$.
- **Non-linear boundary (polynomial features):** Just like in Week 2, we can feed polynomial features into $`z`$! For example, if $`z = w_1 x_1^2 + w_2 x_2^2 + b`$ with $`w_1 = 1,\; w_2 = 1,\; b = -1`$, then $`z = 0`$ gives $`x_1^2 + x_2^2 = 1`$—a **circle of radius 1** (outside predicts $`1`$, inside predicts $`0`$). Higher-order polynomials can form ellipses and even more intricate shapes.

> Without polynomial features, logistic regression always produces a **linear** decision boundary.

#### Linear vs. Non-Linear (Polynomial) Decision Boundaries
![Linear and Non-Linear Decision Boundaries](../images/10_decision_boundaries.png)

---

## 4. Cost Function & Logistic Loss

### Why Squared Error Fails for Logistic Regression
In linear regression, the Squared Error cost function produced a smooth, bowl-shaped **convex** surface with a single global minimum. If you plug the non-linear sigmoid function $`f_{\mathbf{w}, b}(\mathbf{x}) = g(\mathbf{w} \cdot \mathbf{x} + b)`$ into Squared Error, however, the cost surface becomes **non-convex**—full of flat plateaus and wiggly **local minima** where Gradient Descent can easily get stuck.

### Loss vs. Cost (Course Terminology)
- **Loss $`L(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}), y^{(i)})`$:** Measures how wrong the model is on a **single training example**.
- **Cost $`J(\mathbf{w}, b)`$:** The **average of the losses** across the entire training set of $`m`$ examples.

### The Logistic Loss Function
Instead of squaring errors, logistic regression uses two logarithmic curves—one for each possible true label (where $`\log`$ denotes the **natural logarithm**, `np.log`):

```math
L\left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}), y^{(i)}\right) = \begin{cases}
-\log\left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right) & \text{if } y^{(i)} = 1 \\[6pt]
-\log\left(1 - f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right) & \text{if } y^{(i)} = 0
\end{cases}
```

#### Why This Loss Function Works So Well
- **When $`y^{(i)} = 1`$ (truly malignant):**
  - If the model predicts $`f \to 1`$, loss approaches **$0$** (great prediction!).
  - If the model predicts $`f = 0.5`$, loss is moderate.
  - If the model confidently predicts $`f \to 0`$, loss shoots toward **$+\infty$** (massive penalty for a dangerous false negative!).
- **When $`y^{(i)} = 0`$ (truly benign):**
  - If the model predicts $`f \to 0`$, loss approaches **$0$**.
  - If the model predicts a 99.9% chance of malignancy ($`f \to 1`$) when $`y = 0`$, loss shoots toward **$+\infty$**.

### Simplified Single-Equation Loss & Convex Cost Function
Because $`y^{(i)}`$ can **only** be $`0`$ or $`1`$, both cases collapse cleanly into one equivalent line:

```math
L\left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}), y^{(i)}\right) = -y^{(i)}\log\left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right) - \left(1 - y^{(i)}\right)\log\left(1 - f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right)
```

- When $`y^{(i)} = 1`$, the second term multiplies by $`(1 - 1) = 0`$ and vanishes, leaving $`-\log(f)`$.
- When $`y^{(i)} = 0`$, the first term multiplies by $`0`$ and vanishes, leaving $`-\log(1 - f)`$.

Averaging over all $`m`$ training examples gives the **Logistic Regression Cost Function**:

```math
J(\mathbf{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)}\log\left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right) + \left(1 - y^{(i)}\right)\log\left(1 - f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right) \right]
```

With this choice of loss, $`J(\mathbf{w}, b)`$ is **convex**—smooth, with no plateaus or local minima—so Gradient Descent is once again guaranteed to head straight for the global minimum!

#### Logistic Loss Curves & Why Squared Error Is Non-Convex
![Logistic Loss and Convexity Comparison](../images/11_logistic_loss_and_convexity.png)

---

## 5. Gradient Descent for Logistic Regression

To minimize $`J(\mathbf{w}, b)`$, we run the exact same **simultaneous update loop** from Weeks 1 and 2:

```math
\begin{aligned}
w_j &= w_j - \alpha \frac{\partial J(\mathbf{w}, b)}{\partial w_j} \quad \text{for } j = 1, \dots, n \\
b   &= b - \alpha \frac{\partial J(\mathbf{w}, b)}{\partial b}
\end{aligned}
```

When we take the partial derivatives of the logistic cost function using calculus, something remarkable happens—the derivative formulas look **identical in form** to linear regression:

```math
\begin{aligned}
\frac{\partial J(\mathbf{w}, b)}{\partial w_j} &= \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right) x_j^{(i)} \\
\frac{\partial J(\mathbf{w}, b)}{\partial b}   &= \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right)
\end{aligned}
```

> **Crucial Difference:** Even though the equations *look* identical to linear regression, the algorithm is **different** because the definition of $`f_{\mathbf{w}, b}(\mathbf{x})`$ changed:
> - **Linear Regression:** $`f_{\mathbf{w}, b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b`$
> - **Logistic Regression:** $`f_{\mathbf{w}, b}(\mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w} \cdot \mathbf{x} + b)}}`$

All the practical engineering tools from Week 2—**vectorization (`np.dot`)**, **feature scaling**, and **monitoring learning curves ($`J`$ vs. iterations)**—work the exact same way here!

---

## 6. Scikit-Learn Workflow for Classification

Just as with linear regression, Scikit-Learn provides a fast, production-ready implementation of logistic regression (`sklearn.linear_model.LogisticRegression`) that fits parameters, predicts classes, and computes accuracy in a few lines:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

X = np.array([[0.5, 1.5], [1, 1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])
y = np.array([0, 0, 0, 1, 1, 1])

# Create and train the model
lr_model = LogisticRegression()
lr_model.fit(X, y)

# Predict binary labels (0 or 1) and evaluate training accuracy
y_pred = lr_model.predict(X)
print("Predictions:", y_pred)
print("Accuracy on training set:", lr_model.score(X, y))
```

---

## 7. Overfitting, Underfitting, and Generalization

Both linear and logistic regression can run into two opposing failure modes when fitting training data—often compared to the story of **Goldilocks and the Three Bears** (too cold, too hot, or *just right*):

| Regime | Alternative Term | What Happens | Example (Regression / Classification) |
| :--- | :--- | :--- | :--- |
| **Underfitting** | **High Bias** | Model is too simple to capture the underlying trend; misses even the training data | Straight line on curving house prices; straight line on curved tumor classes |
| **Just Right** | **Good Generalization** | Captures the true pattern without chasing noise; predicts well on **unseen** examples | Smooth quadratic curve ($`x, x^2`$) or gentle elliptical boundary |
| **Overfitting** | **High Variance** | Model fits training points *too* well (often zero training error!), creating wild wiggles that fail on new data | 4th/6th-order polynomial weaving through every point; tiny changes to training data yield wildly different curves |

> **Note on the Term "Bias" in ML:** In this context, *high bias* is a technical term meaning the algorithm has a strong preconceived assumption about the shape of the data (e.g., insisting it must be a straight line even when it clearly curves)—distinct from social or demographic bias.

### Three Ways to Address Overfitting
1. **Collect more training data:** The #1 tool when available—more examples prevent a high-order model from wiggling wildly through isolated points. *(Not always possible if data is scarce.)*
2. **Feature selection (use fewer features):** Pick only the subset of most relevant features (e.g., size, bedrooms, age instead of 100 features). *Downside:* throwing away features may discard genuinely useful information.
3. **Regularization:** Keep **all** your features, but gently **shrink the parameter weights $`w_j`$** so no single feature (especially high-order polynomial terms) dominates and causes wild oscillations.

---

## 8. Regularization (Linear & Logistic Regression)

### Core Intuition
Suppose a 4th-order polynomial $`w_1 x + w_2 x^2 + w_3 x^3 + w_4 x^4 + b`$ overfits housing prices. If we add $`1000 w_3^2 + 1000 w_4^2`$ to the cost function, minimizing the cost forces $`w_3 \approx 0`$ and $`w_4 \approx 0`$—effectively turning the wiggly curve back into a clean quadratic without deleting features outright.

In real projects with 100 features, we don't know in advance which weights to penalize. So **regularization penalizes all weights $`w_1, w_2, \dots, w_n`$** simultaneously by adding a **regularization term** to the cost function:

#### Regularized Linear Regression Cost
```math
J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right)^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2
```

#### Regularized Logistic Regression Cost
```math
J(\mathbf{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)}\log\left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right) + \left(1 - y^{(i)}\right)\log\left(1 - f_{\mathbf{w}, b}(\mathbf{x}^{(i)})\right) \right] + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2
```

### Key Design Choices
- **Trade-off parameter $`\lambda \ge 0`$ (lambda):** Balances two competing goals—fitting the training data well (first term) vs. keeping the weights small to avoid overfitting (second term).
- **Why divide by $`2m`$?** Scaling the regularization term by $`\frac{1}{2m}`$ keeps both terms on the same scale, making a chosen $`\lambda`$ more stable even as $`m`$ grows, and letting the factor of $`2`$ cancel cleanly when taking derivatives.
- **Why not regularize $`b`$?** By standard convention we only penalize $`w_1, \dots, w_n`$ and leave $`b`$ unregularized (regularizing $`b`$ makes very little difference in practice).

### What Happens for Different Values of $`\lambda`$?
- **$`\lambda = 0`$:** Regularization is turned off completely $`\Longrightarrow`$ **Overfitting** (wild, wiggly curve).
- **$`\lambda`$ is enormous (e.g., $`10^{10}`$):** Huge penalty forces every $`w_j \approx 0`$, leaving $`f(\mathbf{x}) \approx b`$ (a flat horizontal line) $`\Longrightarrow`$ **Underfitting**.
- **Well-chosen $`\lambda`$:** Keeps all features while producing a smooth, well-generalizing curve or decision boundary.

#### Overfitting, Underfitting, and the Effect of Regularization ($`\lambda`$)
![Overfitting and Regularization Comparison](../images/12_overfitting_and_regularization.png)

### Regularized Gradient Descent (Linear & Logistic)
Adding $`\frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2`$ to the cost adds just **one clean term** ($`+\frac{\lambda}{m} w_j`$) to the derivative for $`w_j`$, while the derivative for $`b`$ does not change at all:

```math
\begin{aligned}
\frac{\partial J(\mathbf{w}, b)}{\partial w_j} &= \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right) x_j^{(i)} + \frac{\lambda}{m} w_j \\[6pt]
\frac{\partial J(\mathbf{w}, b)}{\partial b}   &= \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right)
\end{aligned}
```

#### Why Regularization Shrinks Weights on Every Step
Rewriting the update rule for $`w_j`$ reveals what regularization actually does on every iteration:

```math
w_j = w_j \left(1 - \alpha \frac{\lambda}{m}\right) - \alpha \frac{1}{m} \sum_{i=1}^{m} \left(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)}\right) x_j^{(i)}
```

With typical values (e.g., $`\alpha = 0.01,\; \lambda = 1,\; m = 50`$), the factor $`\left(1 - \alpha \frac{\lambda}{m}\right) = 0.9998`$ is **slightly less than $`1`$**. On every single iteration, Gradient Descent gently shrinks $`w_j`$ a tiny bit before applying the usual gradient update!

---

## 9. Complete Python Implementation

The complete from-scratch NumPy implementation of Regularized Logistic Regression (sigmoid activation, logistic cost with L2 regularization, regularized gradients, batch gradient descent, and 0.5-threshold prediction) is available in a standalone executable script:

- **Implementation:** [`code/logistic_regression.py`](./code/logistic_regression.py)
- **Key functions:** `sigmoid`, `compute_cost_logistic_reg`, `compute_gradient_logistic_reg`, `gradient_descent`, `predict`

```bash
python code/logistic_regression.py
```

---

## 10. Formula Cheat Sheet

| Concept | Formula |
| :--- | :--- |
| **Sigmoid Function** | $`g(z) = \frac{1}{1 + e^{-z}}`$ |
| **Logistic Regression Model** | $`f_{\mathbf{w}, b}(\mathbf{x}) = g(\mathbf{w} \cdot \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w} \cdot \mathbf{x} + b)}}`$ |
| **Decision Boundary ($`0.5`$ threshold)** | $`\mathbf{w} \cdot \mathbf{x} + b = 0`$ (predict $`1`$ if $`\ge 0`$, $`0`$ if $`< 0`$) |
| **Logistic Loss (single example)** | $`L(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}), y^{(i)}) = -y^{(i)}\log(f_{\mathbf{w}, b}(\mathbf{x}^{(i)})) - (1 - y^{(i)})\log(1 - f_{\mathbf{w}, b}(\mathbf{x}^{(i)}))`$ |
| **Logistic Cost Function** | $`J(\mathbf{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)}\log(f_{\mathbf{w}, b}(\mathbf{x}^{(i)})) + (1 - y^{(i)})\log(1 - f_{\mathbf{w}, b}(\mathbf{x}^{(i)})) \right]`$ |
| **Regularized Linear Cost** | $`J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} (f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)})^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2`$ |
| **Regularized Logistic Cost** | $`J(\mathbf{w}, b) = \frac{1}{m} \sum_{i=1}^{m} L(f_{\mathbf{w}, b}(\mathbf{x}^{(i)}), y^{(i)}) + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2`$ |
| **Regularized Gradient w.r.t. $`w_j`$** | $`\frac{\partial J(\mathbf{w}, b)}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} (f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)})x_j^{(i)} + \frac{\lambda}{m} w_j`$ |
| **Gradient w.r.t. $`b`$ (unregularized)** | $`\frac{\partial J(\mathbf{w}, b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (f_{\mathbf{w}, b}(\mathbf{x}^{(i)}) - y^{(i)})`$ |

---

## 11. Practice Lab Recap & Course 1 Wrap-Up

### Week 3 Practice Lab Concepts
The final graded assignment of Course 1 applied Logistic Regression end-to-end on two contrasting classification problems:
1. **University Admission Prediction (Linear Boundary):** Predicting student admission from two exam scores using standard logistic regression and a linear decision boundary.
2. **Microchip Quality Assurance (Non-Linear Boundary + Regularization):** Mapping two QA test scores into all polynomial terms up to the **6th degree** (27 engineered features) to learn a closed non-linear decision boundary while using **regularization ($`\lambda`$)** to prevent overfitting.

*(Per academic integrity guidelines, graded assignment solutions are not published in this repository.)*

### Course 1 Complete — What Comes Next in Course 2
With Linear Regression, Logistic Regression, Gradient Descent, Cost Functions, Sigmoid Activations, and Regularization under our belt, we now have the exact mathematical building blocks behind **Neural Networks**—the starting point of **Course 2: Advanced Learning Algorithms**!