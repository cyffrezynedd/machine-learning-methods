# Laboratory Work 3: Gradient Descent, Stochastic Gradient Descent, and L1 Regularization

**Variant:** 24 (Even — L1 Regularization)

## Objective

Implement Batch Gradient Descent and Stochastic Gradient Descent (SGD) from scratch for linear regression, investigate the impact of the learning rate on convergence, compare convergence dynamics between Batch GD and SGD, and analyze feature weight sparsity under L1 (Lasso) regularization across a wide range of regularization coefficients.

## Files Overview

- `main.py` — Full implementation of Batch GD, SGD, learning-rate experiments, convergence benchmarking, and L1 regularization path analysis.
- `requirements.txt` — Python dependencies required to run the script.
- `plots/` — Generated visualizations saved after execution:
  - `01_learning_rate_experiments.png`
  - `02_gd_vs_sgd_convergence.png`
  - `03_l1_regularization_weights.png`

---

## Implementation Details

### 1. Dataset Generation & Scaling
- Generated a synthetic regression dataset (`n_samples=500`, `n_features=5`, `n_informative=3`, `noise=15.0`) via `sklearn.datasets.make_regression`.
- Standardized input features using `StandardScaler` and prepended a bias column of ones, yielding 6 trainable parameters ($w_0, w_1, \dots, w_5$).
- Verified custom gradient descent results against `sklearn.linear_model.LinearRegression` (OLS reference).

### 2. Batch Gradient Descent (`gradient_descent`)
- Implemented iterative weight updates:
  $$w^k = w^{k-1} - \eta \nabla Q(w^{k-1}, X), \quad \nabla Q(w, X) = \frac{2}{n} X^T (Xw - y)$$
- Terminates early when $\|w^k - w^{k-1}\|_2 < \varepsilon$ (with $\varepsilon = 10^{-6}$).

### 3. Learning Rate Experiments
- Evaluated $\eta \in \{0.001, 0.01, 0.05, 0.2, 0.5, 1.05\}$:
  - **Too small ($\eta = 0.001$):** Slow convergence; fails to reach the minimum within 500 iterations.
  - **Balanced ($\eta = 0.05, 0.2, 0.5$):** Fast, monotonic MSE decrease and early convergence.
  - **Too large ($\eta = 1.05$):** Exceeds the stability threshold and diverges rapidly.

### 4. Stochastic Gradient Descent (`stochastic_gradient_descent`)
- Computes the gradient on a single randomly sampled observation $(x_i, y_i)$ per iteration: $\nabla Q_i(w) = 2 x_i (x_i^T w - y_i)$.
- **Convergence comparison (`02_gd_vs_sgd_convergence.png`):**
  - Batch GD decreases MSE smoothly and monotonically, converging cleanly to the global minimum, at the cost of scanning all $n$ samples per step.
  - SGD drops rapidly in early iterations at $O(d)$ cost per step, then exhibits bounded noisy oscillations around the optimum due to single-sample gradient variance.

### 5. L1 Regularization (Variant 24)
- Implemented L1 regularization across 20 logarithmically spaced coefficients $\lambda \in [0.001, 1000]$ (`np.logspace(-3, 3, 20)`).
- Used **Proximal Gradient Descent (ISTA / soft-thresholding)** on feature weights $w_1, \dots, w_5$ (leaving the bias $w_0$ unpenalized) to avoid subgradient oscillation at high $\lambda$ values and achieve exact sparsity.
- **Observation (`03_l1_regularization_weights.png`):** Non-informative feature weights shrink to exact zero first at moderate $\lambda$, and all feature weights collapse to zero as $\lambda \to 1000$.

---

## How to Run

```bash
cd lab3
pip install -r requirements.txt
python main.py
```