from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"


def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
    """
    2D anisotropic non-convex test surface:
    f(w1, w2) = 4 * w1^2 + 0.3 * w2^2 + 0.6 * sin(2 * w1)
    """
    w1, w2 = float(w[0]), float(w[1])
    loss = 4.0 * (w1 ** 2) + 0.3 * (w2 ** 2) + 0.6 * np.sin(2.0 * w1)
    grad_w1 = 8.0 * w1 + 1.2 * np.cos(2.0 * w1)
    grad_w2 = 0.6 * w2
    return loss, np.array([grad_w1, grad_w2], dtype=float)


def run_adam(
    w_init: np.ndarray, lr: float = 0.2, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, n_iters: int = 50
) -> tuple[np.ndarray, list[float]]:
    w = w_init.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    trajectory = [w.copy()]
    losses = [loss_and_grad(w)[0]]

    for t in range(1, n_iters + 1):
        _, g = loss_and_grad(w)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g ** 2)

        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)

        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        trajectory.append(w.copy())
        losses.append(loss_and_grad(w)[0])

    return np.array(trajectory), losses


def run_adamw(
    w_init: np.ndarray,
    lr: float = 0.2,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.08,
    n_iters: int = 50,
) -> tuple[np.ndarray, list[float]]:
    """AdamW: Decoupled Weight Decay applied directly to weights."""
    w = w_init.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    trajectory = [w.copy()]
    losses = [loss_and_grad(w)[0]]

    for t in range(1, n_iters + 1):
        _, g = loss_and_grad(w)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g ** 2)

        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)

        # Decoupled weight decay + adaptive gradient step
        w = w * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)
        trajectory.append(w.copy())
        losses.append(loss_and_grad(w)[0])

    return np.array(trajectory), losses


def run_amsgrad(
    w_init: np.ndarray, lr: float = 0.2, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, n_iters: int = 50
) -> tuple[np.ndarray, list[float]]:
    """AMSGrad: Uses max(v_hat_prev, v_t) to enforce non-increasing step scaling."""
    w = w_init.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    v_max = np.zeros_like(w)
    trajectory = [w.copy()]
    losses = [loss_and_grad(w)[0]]

    for t in range(1, n_iters + 1):
        _, g = loss_and_grad(w)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g ** 2)

        v_max = np.maximum(v_max, v)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat_max = v_max / (1.0 - beta2 ** t)

        w = w - lr * m_hat / (np.sqrt(v_hat_max) + eps)
        trajectory.append(w.copy())
        losses.append(loss_and_grad(w)[0])

    return np.array(trajectory), losses


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    w_init = np.array([3.5, 4.0], dtype=float)
    n_iters = 50

    traj_adam, loss_adam = run_adam(w_init, lr=0.2, n_iters=n_iters)
    traj_adamw, loss_adamw = run_adamw(w_init, lr=0.2, weight_decay=0.08, n_iters=n_iters)
    traj_ams, loss_ams = run_amsgrad(w_init, lr=0.2, n_iters=n_iters)

    print("=== Optimizer Weight Comparison After 50 Iterations ===")
    for name, traj, losses in [
        ("Adam", traj_adam, loss_adam),
        ("AdamW", traj_adamw, loss_adamw),
        ("AMSGrad", traj_ams, loss_ams),
    ]:
        print(f"  {name:8s} -> final w = [{traj[-1, 0]:7.4f}, {traj[-1, 1]:7.4f}] | final loss = {losses[-1]:.6f}")

    # Plot 1: 2D Contour Trajectories & Loss Curve
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    w1_grid = np.linspace(-4.0, 4.0, 200)
    w2_grid = np.linspace(-4.5, 4.5, 200)
    W1, W2 = np.meshgrid(w1_grid, w2_grid)
    Z = 4.0 * (W1 ** 2) + 0.3 * (W2 ** 2) + 0.6 * np.sin(2.0 * W1)

    axes[0].contour(W1, W2, Z, levels=25, cmap="Greys", alpha=0.6)
    axes[0].plot(traj_adam[:, 0], traj_adam[:, 1], "o-", markersize=3.5, linewidth=1.8, label="Adam", color="#1f77b4")
    axes[0].plot(traj_adamw[:, 0], traj_adamw[:, 1], "s-", markersize=3.5, linewidth=1.8, label="AdamW", color="#2ca02c")
    axes[0].plot(traj_ams[:, 0], traj_ams[:, 1], "^-", markersize=3.5, linewidth=1.8, label="AMSGrad", color="#d62728")
    axes[0].scatter([w_init[0]], [w_init[1]], c="black", s=80, zorder=5, label="Start")
    axes[0].set_title("Weight Trajectories on Loss Surface (50 Iterations)")
    axes[0].set_xlabel("w1")
    axes[0].set_ylabel("w2")
    axes[0].legend()

    iters = np.arange(0, n_iters + 1)
    axes[1].plot(iters, loss_adam, linewidth=2, label="Adam", color="#1f77b4")
    axes[1].plot(iters, loss_adamw, linewidth=2, label="AdamW", color="#2ca02c")
    axes[1].plot(iters, loss_ams, linewidth=2, label="AMSGrad", color="#d62728")
    axes[1].set_title("Objective Loss vs. Iteration (50 Iterations)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Loss")
    axes[1].set_yscale("log")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "05_optimizers_trajectories_and_loss.png", dpi=150)
    plt.close(fig)

    # Plot 2: Individual Weight Coordinates w1(t) and w2(t) over 50 iterations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, traj, color in [
        ("Adam", traj_adam, "#1f77b4"),
        ("AdamW", traj_adamw, "#2ca02c"),
        ("AMSGrad", traj_ams, "#d62728"),
    ]:
        axes[0].plot(iters, traj[:, 0], linewidth=2, label=name, color=color)
        axes[1].plot(iters, traj[:, 1], linewidth=2, label=name, color=color)

    axes[0].set_title("Weight w1 Trajectory Over 50 Iterations")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("w1")
    axes[0].legend()

    axes[1].set_title("Weight w2 Trajectory Over 50 Iterations")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("w2")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "06_optimizers_weights_over_time.png", dpi=150)
    plt.close(fig)

    print(f"Optimizer comparison plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()