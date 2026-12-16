from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"


def compute_mse(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    preds = X @ w
    return float(np.mean((preds - y) ** 2))


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    eta: float = 0.05,
    max_iter: int = 1000,
    eps: float = 1e-6,
    l1_lambda: float = 0.0,
) -> tuple[np.ndarray, list[float], bool]:
    """
    Batch Gradient Descent for linear regression with optional L1 regularization
    via Proximal Gradient Descent (soft-thresholding on feature weights w[1:]).
    """
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    mse_history: list[float] = []
    diverged = False

    for _ in range(max_iter):
        mse = compute_mse(X, y, w)
        if not np.isfinite(mse) or mse > 1e12:
            diverged = True
            break
        mse_history.append(mse)

        # Gradient of MSE = (2 / n) * X^T * (X w - y)
        grad = (2.0 / n_samples) * (X.T @ (X @ w - y))
        w_next = w - eta * grad

        # Apply L1 proximal operator (soft-thresholding) excluding bias term w[0]
        if l1_lambda > 0.0:
            threshold = eta * l1_lambda
            w_features = w_next[1:]
            w_next[1:] = np.sign(w_features) * np.maximum(np.abs(w_features) - threshold, 0.0)

        if not np.all(np.isfinite(w_next)):
            diverged = True
            break

        step_diff = np.linalg.norm(w_next - w)
        w = w_next
        if step_diff < eps:
            mse_history.append(compute_mse(X, y, w))
            break

    return w, mse_history, diverged


def stochastic_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    eta: float = 0.01,
    max_iter: int = 1000,
    eps: float = 1e-6,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """
    Stochastic Gradient Descent (single random sample per iteration).
    Tracks full-dataset MSE per iteration for fair convergence comparison.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    mse_history: list[float] = []

    for _ in range(max_iter):
        mse_history.append(compute_mse(X, y, w))

        idx = int(rng.integers(0, n_samples))
        x_i = X[idx]
        y_i = y[idx]

        # Single-sample gradient: 2 * x_i * (x_i^T w - y_i)
        error_i = float(x_i @ w - y_i)
        grad_i = 2.0 * x_i * error_i
        w_next = w - eta * grad_i

        step_diff = np.linalg.norm(w_next - w)
        w = w_next
        if step_diff < eps:
            mse_history.append(compute_mse(X, y, w))
            break

    return w, mse_history


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # =========================================================================
    # STEP 1: Generate Regression Dataset & Scale Features
    # =========================================================================
    print("=" * 70)
    print("STEP 1: Generating Dataset (make_regression) and Scaling Features")
    print("=" * 70)

    X_raw, y, true_coef = make_regression(
        n_samples=500,
        n_features=5,
        n_informative=3,
        noise=15.0,
        bias=25.0,
        coef=True,
        random_state=42,
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Prepend column of ones for intercept/bias weight w_0 (total: 6 weights >= 3)
    X_design = np.column_stack([np.ones(X_scaled.shape[0]), X_scaled])

    print(f"Samples: {X_design.shape[0]}, Features: {X_raw.shape[1]}, Total weights (with bias): {X_design.shape[1]}")
    print(f"True underlying feature coefficients: {np.round(true_coef, 3)}")

    # Reference sklearn OLS solution for sanity check
    ols = LinearRegression().fit(X_scaled, y)
    ols_weights = np.concatenate([[ols.intercept_], ols.coef_])
    print(f"Sklearn OLS reference weights:        {np.round(ols_weights, 3)}")
    print(f"Sklearn OLS MSE:                      {compute_mse(X_design, y, ols_weights):.4f}")

    # =========================================================================
    # STEP 2 & 3: Batch Gradient Descent & Learning Rate Experiments
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2 & 3: Batch Gradient Descent & Learning Rate (eta) Experiments")
    print("=" * 70)

    learning_rates = [0.001, 0.01, 0.05, 0.2, 0.5, 1.05]
    fig, ax = plt.subplots(figsize=(10, 6))

    for eta in learning_rates:
        w_gd, hist_gd, diverged = gradient_descent(
            X_design, y, eta=eta, max_iter=500, eps=1e-6
        )
        status = "DIVERGED" if diverged else f"Converged in {len(hist_gd) - 1} iters"
        final_mse = hist_gd[-1] if hist_gd else float("nan")
        print(f"  eta = {eta:<5} | {status:<26} | Final MSE = {final_mse:.4f}")

        if not diverged:
            ax.plot(hist_gd, label=f"eta = {eta} ({len(hist_gd) - 1} iters)", linewidth=2)
        else:
            ax.plot(hist_gd[:15], linestyle="--", label=f"eta = {eta} (diverged)", linewidth=1.8)

    ax.set_title("Batch Gradient Descent: Effect of Learning Rate (eta)", fontsize=13)
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Mean Squared Error (MSE)", fontsize=11)
    ax.set_yscale("log")
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_learning_rate_experiments.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # STEP 4 & 5: Batch GD vs. Stochastic GD Convergence Comparison
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4 & 5: Batch GD vs. Stochastic GD Comparison")
    print("=" * 70)

    n_iters = 500
    w_gd, hist_gd, _ = gradient_descent(X_design, y, eta=0.05, max_iter=n_iters, eps=1e-6)
    w_sgd, hist_sgd = stochastic_gradient_descent(X_design, y, eta=0.01, max_iter=n_iters, eps=1e-6, seed=42)

    print(f"Batch GD (eta=0.05) -> iters: {len(hist_gd) - 1}, final MSE: {hist_gd[-1]:.4f}")
    print(f"  Weights: {np.round(w_gd, 3)}")
    print(f"SGD      (eta=0.01) -> iters: {len(hist_sgd) - 1}, final MSE: {hist_sgd[-1]:.4f}")
    print(f"  Weights: {np.round(w_sgd, 3)}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(hist_gd, label="Batch Gradient Descent (eta = 0.05)", linewidth=2.2, color="#1f77b4")
    ax.plot(hist_sgd, label="Stochastic Gradient Descent (eta = 0.01)", linewidth=1.6, alpha=0.85, color="#d62728")
    ax.set_title("Convergence Comparison: Batch GD vs. Stochastic GD", fontsize=13)
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Mean Squared Error (MSE)", fontsize=11)
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_gd_vs_sgd_convergence.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # STEP 6: L1 Regularization (Variant 24 - Even) Across 20 Lambda Values
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 6: L1 Regularization (Variant 24 - Even) Across 20 Lambdas")
    print("=" * 70)

    lambdas = np.logspace(-3, 3, 20)  # 20 values from 0.001 to 1000
    weights_matrix = np.zeros((len(lambdas), X_design.shape[1]))

    for i, lam in enumerate(lambdas):
        w_l1, _, _ = gradient_descent(
            X_design, y, eta=0.05, max_iter=1500, eps=1e-7, l1_lambda=float(lam)
        )
        weights_matrix[i] = w_l1
        zeroed = int(np.sum(np.abs(w_l1[1:]) < 1e-8))
        print(
            f"  lambda = {lam:9.4f} | zeroed features = {zeroed}/{X_raw.shape[1]} "
            f"| weights = {np.round(w_l1[1:], 3)}"
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    for j in range(1, X_design.shape[1]):
        ax.plot(
            lambdas,
            weights_matrix[:, j],
            marker="o",
            markersize=4,
            linewidth=2,
            label=f"w_{j} (feature {j})",
        )

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xscale("log")
    ax.set_title("L1 Regularization Path: Feature Weights vs. Regularization Coefficient", fontsize=13)
    ax.set_xlabel("L1 Regularization Coefficient (lambda, log scale)", fontsize=11)
    ax.set_ylabel("Weight Value", fontsize=11)
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_l1_regularization_weights.png", dpi=150)
    plt.close(fig)

    print(f"\nAll plots saved to: {PLOTS_DIR}")
    print("Lab 3 pipeline completed successfully.")


if __name__ == "__main__":
    main()