# Machine Learning Specialization — Course 1, Week 1

> **Comprehensive Study Notes:** Introduction to Machine Learning, Supervised & Unsupervised Learning, Linear Regression with One Variable, Cost Functions, and Gradient Descent.

## Table of Contents
1. [Foundations of Machine Learning and Course Roadmap](#1-foundations-of-machine-learning-and-course-roadmap)
2. [Major Types of Machine Learning](#2-major-types-of-machine-learning)
3. [Linear Regression with One Variable](#3-linear-regression-with-one-variable)
4. [The Cost Function](#4-the-cost-function)
5. [Gradient Descent](#5-gradient-descent)
6. [Jupyter Notebooks and Python Implementations](#6-jupyter-notebooks-and-python-implementations)
7. [Formula Cheat Sheet](#7-formula-cheat-sheet)
8. [Study Workflow and Week 2 Preview](#8-study-workflow-and-week-2-preview)

---

## 1. Foundations of Machine Learning and Course Roadmap

### What Is Machine Learning?
Machine Learning (ML) is the science of getting computers to learn without being explicitly programmed. Formally attributed to **Arthur Samuel (1950s)**, it is defined as:

> *"The field of study that gives computers the ability to learn without being explicitly programmed."*

In the 1950s, Samuel wrote a checkers-playing program even though he was not a strong player himself. By having the computer play tens of thousands of games against itself, the algorithm learned which board positions tended to lead to wins versus losses and eventually became a better player than Samuel. This illustrates a core principle of ML: **in general, the more opportunities you give a learning algorithm to learn, the better it will perform**.

### Why Machine Learning Matters Today
ML grew out of Artificial Intelligence (AI) because while engineers can easily write explicit rules for simple tasks (such as finding the shortest path from point A to B in a GPS), we do not know how to write explicit step-by-step programs for complex real-world problems.

Common consumer and industrial applications highlighted in Week 1 include:
- **Consumer Tech:** Web search, speech recognition (e.g., voice queries like *"show me Indian restaurants near me"*), and email spam filtering (flagging messages like *"Congratulations! You've won a million dollars"*)
- **Climate & Energy:** Optimizing wind turbine power generation
- **Healthcare:** Assisting doctors with accurate diagnoses and analyzing medical X-rays
- **Manufacturing:** Computer vision systems inspecting products coming off assembly lines for scratches, dents, or defects (e.g., Landing AI visual inspection)

### Specialization Structure and Engineering Focus
The Machine Learning Specialization spans three courses and emphasizes both **state-of-the-art algorithms** and **practical engineering best practices**—knowing how to apply ML tools effectively rather than just owning the tools, avoiding the common pitfall of teams spending months pursuing the wrong approach.

| Course | Primary Focus |
| :--- | :--- |
| **Course 1** | Supervised Machine Learning: Regression and Classification |
| **Course 2** | Advanced Learning Algorithms (Supervised Learning) |
| **Course 3** | Unsupervised Learning, Recommender Systems, and Reinforcement Learning |

---

## 2. Major Types of Machine Learning

The most widely deployed ML paradigms today are **Supervised Learning**, **Unsupervised Learning**, and **Recommender Systems**. Week 1 introduces the two foundational pillars: Supervised and Unsupervised Learning.

### Supervised Learning
Supervised learning algorithms learn an input-to-output mapping ($`x \to y`$) from labeled training data that includes the **"right answers"** (true output labels $`y`$ for each input $`x`$). Once trained on correct $`(x, y)`$ pairs, the model takes a brand-new, unseen input $`x`$ and predicts the corresponding output $`y`$. Supervised learning currently drives roughly **99% of the economic value** created by ML and has seen the fastest real-world innovation.

#### Real-World Supervised Learning Examples
| Input ($`x`$) | Output ($`y`$) | Application |
| :--- | :--- | :--- |
| Email text | Spam (1) or Not Spam (0) | Spam filtering |
| Audio clip | Text transcript | Speech recognition |
| English sentence | Spanish, Arabic, Hindi, Chinese, Japanese, etc. | Machine translation |
| Ad info + User info | Click (1) or No Click (0) | Online advertising (most lucrative ML use case) |
| Image / Radar sensors | Position of nearby vehicles | Self-driving cars |
| Photo of manufactured phone | Scratch / dent / defect or No defect | Factory visual inspection |

#### Two Major Subtypes of Supervised Learning
1. **Regression:** Predicts a continuous number from **infinitely many possible outputs**.
   - *Examples:* Predicting house prices (e.g., 220,000 USD), or outputting arbitrary real values such as $`1.5`$ or $`-33.2`$.
   - Models can fit straight lines, curves, or more complex functions to the data.
2. **Classification:** Predicts a **category (class)** from a **small, finite, discrete set** of possible outputs.
   - *Examples:* Image recognition (cat vs. dog — 2 classes), breast cancer diagnosis (benign `O` vs. malignant `X` using features like tumor size, patient age, clump thickness, cell size uniformity, and cell shape uniformity), diagnosing 1 of 10 medical conditions, or diabetes detection.
   - Classification algorithms can take multiple input features and learn a **decision boundary** to separate categories.

---

### Unsupervised Learning
In unsupervised learning, the dataset contains **only inputs $`x`$ and NO output labels $`y`$**. Instead of supervising the algorithm with right answers, we ask it to automatically discover hidden structure, patterns, or interesting groupings in the data.

#### Three Major Subtypes of Unsupervised Learning
1. **Clustering:** Automatically groups similar unlabeled data points into clusters.
   - *Google News:* Scans hundreds of thousands of daily articles and groups related stories sharing key terms (e.g., `"panda"`, `"twin"`, `"zoo"`) without humans pre-defining daily topics.
   - *DNA Microarray / Genetic Data:* Rows represent genes and columns represent individuals; clustering discovers genetic groups automatically without predefined categories.
   - *Market / Customer Segmentation:* Automatically discovers distinct customer groups (e.g., DeepLearning.AI grouping learners by motivation—career growth, staying updated on AI, etc.).
2. **Anomaly Detection:** Identifies unusual events or outliers—widely used to detect fraudulent transactions in financial systems.
3. **Dimensionality Reduction:** Compresses a large dataset into a much smaller representation while losing as little information as possible.

---

### Side-by-Side Comparison

| Dimension | Supervised Learning | Unsupervised Learning |
| :--- | :--- | :--- |
| **Training Data** | Labeled pairs $`(x, y)`$ ("right answers") | Unlabeled inputs $`x`$ only (no $`y`$) |
| **Core Objective** | Learn mapping $`x \to y`$ to predict unseen inputs | Discover hidden structure, clusters, or patterns |
| **Primary Subtypes** | Regression, Classification | Clustering, Anomaly Detection, Dimensionality Reduction |
| **Example Tasks** | House price prediction, spam filter, cancer diagnosis | Google News grouping, fraud detection, market segmentation |

---

## 3. Linear Regression with One Variable

**Linear Regression** (specifically *univariate linear regression*, or linear regression with one input feature) fits a straight line to training data. It is one of the most widely used learning algorithms in the world, and its foundational concepts transfer directly to more advanced models later in the specialization.

### Running Example: Portland Housing Dataset
- **Input feature ($`x`$):** House size in square feet (horizontal axis)
- **Output target ($`y`$):** House price in thousands of dollars (vertical axis)
- **Training Set:** The historical dataset of sold houses used to train the model (47 examples in the lecture dataset; simplified 2-point dataset `[(1.0, 300), (2.0, 500)]` in the coding labs). A client's unsold house is **not** part of the training set because its true sale price is unknown.

### Standard Machine Learning Notation
| Symbol | Meaning | Notes / Python Equivalent |
| :--- | :--- | :--- |
| $`x`$ | Input variable / **feature** | `x_train` (vector $`\mathbf{x}`$ of all feature values) |
| $`y`$ | Output variable / **target** | `y_train` (vector $`\mathbf{y}`$ of all true targets) |
| $`m`$ | Number of training examples | `m = x_train.shape[0]` (e.g., $`m = 47`$) |
| $`(x, y)`$ | A single training example | Pair of feature and target |
| $`(x^{(i)}, y^{(i)})`$ | The $`i`$-th training example (row $`i`$) | Example: $`x^{(1)} = 2104,\; y^{(1)} = 400`$ |
| $`f_{w,b}(x)`$ or $`f(x)`$ | The **model** function | Maps input $`x`$ to a predicted value (`f_wb`) |
| $`\hat{y}`$ ("y-hat") | The **prediction** / estimated output | $`\hat{y}^{(i)} = f_{w,b}(x^{(i)})`$; distinct from true target $`y^{(i)}`$ |
| $`w, b`$ | **Parameters** (weights / coefficients) | Adjustable during training: $`w`$ = weight/slope, $`b`$ = bias/y-intercept |
| $`a`$ vs. $`\mathbf{a}`$ | Scalar vs. Vector | Non-bold = scalar; bold = vector |

> **Important Notation Warnings:**
> 1. The superscript $`(i)`$ in $`x^{(i)}`$ is an **index**, **NOT exponentiation**. $`x^{(2)}`$ means the 2nd training example, **not** $`x^2`$.
> 2. **Indexing convention:** Lectures typically index training examples from $`1`$ to $`m`$, whereas Python implementations use 0-based indexing from $`0`$ to $`m - 1`$.

### Model Representation
In linear regression with one variable, the model is a straight line:

$$f_{w,b}(x) = wx + b$$

- **$`w`$ (weight / slope):** Controls the steepness of the line.
- **$`b`$ (bias / y-intercept):** Controls where the line crosses the vertical axis. For example, if $`w = 0`$ and $`b = 1.5`$, then $`f(x) = 1.5`$ (a constant horizontal line).

### The Four Core Components of Linear Regression
1. **Model:** $`f_{w,b}(x) = wx + b`$
2. **Parameters:** $`w`$ and $`b`$
3. **Cost Function:** $`J(w,b)`$ — evaluates how well the line fits the training set
4. **Objective:** Find values of $`w`$ and $`b`$ that **minimize $`J(w,b)`$**

#### Visual Intuition: Best-Fit Line & Residuals
![Linear Regression Best-Fit Line](../images/01_linear_regression_fit.png)

---

## 4. The Cost Function

### Mathematical Definition (Squared Error Cost Function)
To systematically determine how well a given choice of $`(w, b)`$ fits the training data, we measure the error between each prediction $`\hat{y}^{(i)} = f_{w,b}(x^{(i)})`$ and true target $`y^{(i)}`$, square it, average across all $`m`$ examples, and divide by $`2`$:

$$J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2 = \frac{1}{2m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)^2$$

*(In 0-indexed Python code, the summation runs from $`i = 0`$ to $`m - 1`$.)*

- **Why square the errors?** It penalizes larger deviations heavily and ensures errors do not cancel out in sign; it also creates a smooth, bowl-shaped (convex) surface.
- **Why divide by $`m`$?** Dividing by $`m`$ computes the *average* squared error so the cost does not automatically blow up simply because the dataset has more training examples.
- **Why divide by $`2m`$ instead of $`m`$?** The factor of $`\frac{1}{2}`$ is a mathematical convention so that when taking derivatives for Gradient Descent, the exponent $`2`$ cancels out neatly. The optimal $`(w, b)`$ that minimizes $`J`$ is identical either way.
- This **Squared Error Cost Function** (Mean Squared Error) is by far the most widely used cost function for linear regression and regression problems in general.

---

### Building Intuition: Simplified 1-Parameter Model ($`b = 0`$)
Temporarily setting $`b = 0`$ simplifies the model to a line passing through the origin:

$$f_w(x) = wx \quad \Longrightarrow \quad J(w) = \frac{1}{2m} \sum_{i=1}^{m} \left(wx^{(i)} - y^{(i)}\right)^2$$

Crucial distinction:
- $`f_w(x)`$ is a function of the **input feature $`x`$** (for a fixed parameter $`w`$).
- $`J(w)`$ is a function of the **parameter $`w`$** (measuring total fit quality across the dataset).

#### Worked Example: Training Set $`\{(1,1),\; (2,2),\; (3,3)\}`$ with $`m = 3`$

| Parameter $`w`$ | Model $`f_w(x)`$ | Squared Errors $`\sum (wx^{(i)} - y^{(i)})^2`$ | Cost $`J(w) = \frac{1}{2(3)} \sum (\text{error})^2`$ | Fit Quality |
| :--- | :--- | :--- | :--- | :--- |
| $`w = 1`$ | $`f(x) = x`$ | $`(1-1)^2 + (2-2)^2 + (3-3)^2 = 0`$ | $`J(1) = \frac{0}{6} = 0`$ | Perfect fit (minimum) |
| $`w = 0.5`$ | $`f(x) = 0.5x`$ | $`(0.5-1)^2 + (1-2)^2 + (1.5-3)^2 = 3.5`$ | $`J(0.5) = \frac{3.5}{6} \approx 0.58`$ | Moderate error |
| $`w = 0`$ | $`f(x) = 0`$ | $`(0-1)^2 + (0-2)^2 + (0-3)^2 = 14`$ | $`J(0) = \frac{14}{6} \approx 2.33`$ | Poor fit |
| $`w = -0.5`$ | $`f(x) = -0.5x`$ | $`(-0.5-1)^2 + (-1-2)^2 + (-1.5-3)^2 = 31.5`$ | $`J(-0.5) = \frac{31.5}{6} = 5.25`$ | Very poor fit |

Plotting $`J(w)`$ against $`w`$ produces a smooth **U-shaped parabola** ("soup bowl") whose bottom sits at $`w = 1`$.

---

### Visualizing the Full 2-Parameter Cost Function $`J(w,b)`$
When both $`w`$ and $`b`$ vary simultaneously, $`J(w,b)`$ can be visualized in two equivalent ways:

1. **3D Surface Plot:**
   - Horizontal axes are $`w`$ and $`b`$; vertical height is $`J(w,b)`$.
   - Forms a 3D **soup bowl** (or hammock) shape. Every point $`(w,b)`$ on the surface corresponds to a specific straight line $`f_{w,b}(x)`$, and its height represents how poor that fit is.
   - When real-world training points do not all lie perfectly on a single straight line, the minimum cost at the bottom of the bowl is strictly greater than zero.

2. **2D Contour Plot:**
   - Represents the exact same 3D surface viewed from directly above, using horizontal "slices" of equal height (like a topographical map of Mount Fuji).
   - Each **concentric oval (ellipse)** represents the set of all $`(w, b)`$ combinations that yield the **exact same cost value $`J(w,b)`$**.
   - The **global minimum** lies at the center of the smallest innermost oval.

### Convexity Property (Why Linear Regression Never Gets Stuck)
Because the squared error cost function squares the residuals, $`J(w,b)`$ for linear regression is always a **convex function** (bowl-shaped). A convex function has **no separate local minima—only a single global minimum**. Consequently, Gradient Descent (with a proper learning rate) is guaranteed to converge to the global minimum regardless of where $`(w, b)`$ are initialized.

---

## 5. Gradient Descent

Manually reading contour plots does not scale to complex ML models. **Gradient Descent** is a general, automated optimization algorithm used to minimize **any** differentiable cost function $`J`$—not just the squared error cost of linear regression.

### The Algorithm and Simultaneous Updates
Start with initial guesses for $`w`$ and $`b`$ (commonly $`w = 0,\; b = 0`$), then **repeat until convergence**:

```math
\begin{aligned}
\text{tmp\_w} &= w - \alpha \frac{\partial}{\partial w} J(w,b) \\
\text{tmp\_b} &= b - \alpha \frac{\partial}{\partial b} J(w,b) \\
w &= \text{tmp\_w}, \quad b = \text{tmp\_b}
\end{aligned}
```
> **Simultaneous Update Rule:** Always compute **all** partial derivatives using the *current* values of $`w`$ and $`b`$ before overwriting either parameter. Updating $`w`$ first and then computing $`\frac{\partial J}{\partial b}`$ with the newly modified $`w`$ is an incorrect implementation.

### Partial Derivatives for Linear Regression
Applying calculus (chain rule) to $`J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} (wx^{(i)} + b - y^{(i)})^2`$, the factor of $`2`$ from differentiating the square cancels with the $`\frac{1}{2}`$ in $`\frac{1}{2m}`$:

$$
\frac{\partial J(w,b)}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right) x^{(i)}
$$

$$
\frac{\partial J(w,b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)
$$

Notice that $`\frac{\partial J}{\partial b}`$ is identical to $`\frac{\partial J}{\partial w}`$ except without the trailing $`x^{(i)}`$ multiplier.

### Intuition: How Derivatives Guide Parameters Downhill
- **Positive derivative** ($`\frac{\partial J}{\partial w} > 0`$, right side of the bowl): Subtracting $`\alpha \cdot (\text{positive})`$ **decreases $`w`$**, moving left toward the bottom.
- **Negative derivative** ($`\frac{\partial J}{\partial w} < 0`$, left side of the bowl): Subtracting $`\alpha \cdot (\text{negative})`$ **increases $`w`$**, moving right toward the bottom.
- **Quiver Plots:** Gradient arrows point *away* from the minimum (steepest ascent), with arrow length showing magnitude. Subtracting the scaled gradient moves $`(w, b)`$ downhill to reduce cost.
- **Already at a local minimum:** The tangent slope is $`0`$, so $`\frac{\partial J}{\partial w} = 0`$, giving $`w = w - \alpha \cdot 0 = w`$. Further iterations leave $`w`$ unchanged.

#### Gradient Descent Trajectory on the Contour Plot
![Gradient Descent Contour Trajectory](../images/03_contour_trajectory.png)

### The Learning Rate ($`\alpha`$)
The **learning rate** $`\alpha`$ (a positive scalar) controls step size and dramatically affects whether Gradient Descent works efficiently—or at all.

| Setting of $`\alpha`$ | Behavior | Diagnosis |
| :--- | :--- | :--- |
| **Too small** (e.g., $`\alpha = 0.0000001`$) | Takes tiny "baby steps" | Cost decreases, but convergence is extremely slow and requires massive iterations |
| **Well-chosen** (e.g., $`\alpha = 1.0 \times 10^{-2}`$) | Monotonic, steady descent | Cost drops rapidly at first, then slows smoothly near the minimum |
| **Too large** (e.g., $`\alpha = 8.0 \times 10^{-1}`$) | Overshoots the minimum | Parameters oscillate wildly between $`+`$ and $`-`$, derivative flips sign every step, cost **increases** (diverges) |

#### Learning Rate Behavior: Too Small vs. Well-Chosen vs. Diverging
![Learning Rate Comparison](../images/04_learning_rate_comparison.png)

#### Why a Fixed Learning Rate Still Converges
Even with $`\alpha`$ held constant, Gradient Descent **automatically takes smaller steps** as it nears the bottom of the bowl. Because the cost surface flattens near the minimum, the magnitude of the partial derivatives (`dj_dw`, `dj_db`) shrinks naturally toward zero, causing each update step $`\alpha \cdot \frac{\partial J}{\partial w}`$ to become progressively smaller.

### Batch Gradient Descent
The algorithm implemented in Week 1 is formally called **Batch Gradient Descent** because each single update step evaluates the **entire batch** of all $`m`$ training examples ($`\sum_{i=1}^{m}`$) rather than a smaller subset (this concept also inspired DeepLearning.AI's newsletter, *The Batch*). Other variants used in large-scale ML examine smaller subsets of data per step.

### Diagnosing Convergence with Cost vs. Iterations Plots
- Plotting **Cost $`J(w,b)`$ vs. Iterations** is the primary diagnostic tool during training.
- In a healthy run, cost should **decrease on every iteration** (rapidly at first, then tapering off).
- Because the initial drop is far steeper than the final fine-tuning phase, it is helpful to plot the **initial descent** and **final descent** on separate axis scales.

#### Cost Convergence Across Iterations
![Cost vs Iterations Convergence](../images/02_cost_convergence.png)

---

## 6. Jupyter Notebooks and Python Implementations

The course uses **Jupyter Notebook** in the browser—the industry-standard environment used daily by data scientists and ML engineers. Every notebook consists of two cell types:
- **Markdown Cells:** Editable documentation/formatted text explaining the workflow
- **Code Cells:** Executable Python code blocks

### Naming Conventions in Course Code
- `x_train`, `y_train`: 1D NumPy arrays (`ndarray` of shape `(m,)`) storing features and targets.
- `dj_dw`, `dj_db`: Partial derivatives $`\frac{\partial J(w,b)}{\partial w}`$ and $`\frac{\partial J(w,b)}{\partial b}`$ (where `w.r.t.` stands for *With Respect To*).

### Complete Week 1 Linear Regression Implementation (From Optional Labs)

```python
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
```

---

## 7. Formula Cheat Sheet

| Concept | Formula |
| :--- | :--- |
| **Linear Model** | $`f_{w,b}(x) = wx + b`$ |
| **Prediction for $`i`$-th example** | $`\hat{y}^{(i)} = f_{w,b}(x^{(i)}) = wx^{(i)} + b`$ |
| **Cost Function (MSE)** | $`J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)^2`$ |
| **Optimization Objective** | $`\min_{w,b} J(w,b)`$ |
| **Partial Derivative w.r.t. $`w`$** | $`\frac{\partial J(w,b)}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)x^{(i)}`$ |
| **Partial Derivative w.r.t. $`b`$** | $`\frac{\partial J(w,b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)`$ |
| **Simultaneous Update Rule** | $`w \leftarrow w - \alpha \frac{\partial J(w,b)}{\partial w}, \quad b \leftarrow b - \alpha \frac{\partial J(w,b)}{\partial b}`$ |

---

## 8. Study Workflow and Week 2 Preview

### Week 1 Study Checklist
- **Optional Labs:** Ungraded notebooks designed to be read and executed cell-by-cell from top to bottom to build intuition for model representation, cost function 3D/contour visualizations, and gradient descent mechanics
- **Practice Quizzes:** Concept checks that can be retaken as many times as needed to solidify understanding

### Coming Up in Week 2
- **Practice Labs:** Hands-on coding assignments where you write ML implementations yourself
- **Multiple Linear Regression:** Expanding linear regression from one feature to many features simultaneously
- **Nonlinear Curves:** Adapting linear regression to fit polynomial and nonlinear relationships
- **Practical Tips:** Real-world engineering techniques to make linear regression converge faster and perform reliably in practice
