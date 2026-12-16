from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from scipy.linalg import sqrtm


def load_mnist_dataset(
    batch_size: int = 128,
    buffer_size: int = 60000,
    max_samples: int | None = None,
) -> tuple[tf.data.Dataset, np.ndarray]:
    """Load MNIST, resize to 32x32, normalize to [-1, 1], and build tf.data.Dataset."""
    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    if max_samples is not None:
        x_train = x_train[:max_samples]

    # Add channel dimension -> (N, 28, 28, 1)
    x_train = np.expand_dims(x_train, axis=-1).astype("float32")

    # Resize to 32x32 and normalize pixel values to [-1, 1] for tanh output
    x_resized = tf.image.resize(x_train, [32, 32]).numpy()
    x_norm = (x_resized - 127.5) / 127.5

    dataset = (
        tf.data.Dataset.from_tensor_slices(x_norm)
        .shuffle(min(buffer_size, len(x_norm)))
        .batch(batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    return dataset, x_norm


def save_image_grid(images: np.ndarray, save_path: Path, title: str, grid_size: int = 4) -> None:
    """Save a grid_size x grid_size grid of images scaled from [-1, 1] to [0, 1]."""
    imgs = np.clip((images[: grid_size * grid_size] + 1.0) / 2.0, 0.0, 1.0)
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(6, 6))
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(imgs[i, :, :, 0], cmap="gray")
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_real_vs_generated(
    real_images: np.ndarray,
    gen_images: np.ndarray,
    save_path: Path,
    title: str = "Real vs. Generated Images",
) -> None:
    """Display 8 real images (top row) vs 8 generated images (bottom row)."""
    real_vis = np.clip((real_images[:8] + 1.0) / 2.0, 0.0, 1.0)
    gen_vis = np.clip((gen_images[:8] + 1.0) / 2.0, 0.0, 1.0)

    fig, axes = plt.subplots(2, 8, figsize=(14, 3.8))
    for i in range(8):
        axes[0, i].imshow(real_vis[i, :, :, 0], cmap="gray")
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Real", fontsize=10, loc="left")

        axes[1, i].imshow(gen_vis[i, :, :, 0], cmap="gray")
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Generated", fontsize=10, loc="left")

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_intensity_histograms(
    real_images: np.ndarray,
    gen_images: np.ndarray,
    save_path: Path,
    title: str = "Pixel Intensity & Mean Brightness Distributions",
) -> None:
    """Compare pixel intensity distributions and per-image mean brightness."""
    real_01 = np.clip((real_images + 1.0) / 2.0, 0.0, 1.0)
    gen_01 = np.clip((gen_images + 1.0) / 2.0, 0.0, 1.0)

    real_means = real_01.mean(axis=(1, 2, 3))
    gen_means = gen_01.mean(axis=(1, 2, 3))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].hist(real_01.ravel(), bins=40, density=True, alpha=0.55, label="Real", color="#1f77b4")
    axes[0].hist(gen_01.ravel(), bins=40, density=True, alpha=0.55, label="Generated", color="#ff7f0e")
    axes[0].set_title("Pixel Intensity Distribution ([0, 1])")
    axes[0].set_xlabel("Pixel Intensity")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].hist(real_means, bins=30, density=True, alpha=0.55, label="Real", color="#1f77b4")
    axes[1].hist(gen_means, bins=30, density=True, alpha=0.55, label="Generated", color="#ff7f0e")
    axes[1].set_title("Per-Image Mean Brightness Distribution")
    axes[1].set_xlabel("Mean Brightness")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _prepare_rgb_for_inception(images: np.ndarray, target_size: int) -> np.ndarray:
    imgs_01 = np.clip((images + 1.0) / 2.0, 0.0, 1.0)
    imgs_rgb = np.repeat(imgs_01, 3, axis=-1)
    resized = tf.image.resize(imgs_rgb, [target_size, target_size]).numpy()
    return tf.keras.applications.inception_v3.preprocess_input(resized * 255.0)


def compute_fid_and_is(
    real_images: np.ndarray,
    gen_images: np.ndarray,
    n_eval: int = 512,
) -> tuple[float, float]:
    """Compute Fréchet Inception Distance (FID) and Inception Score (IS)."""
    real_sub = real_images[:n_eval]
    gen_sub = gen_images[:n_eval]

    try:
        # 1. FID via InceptionV3 pooling='avg' (96x96 minimum >= 75)
        feat_model = tf.keras.applications.InceptionV3(
            include_top=False, pooling="avg", weights="imagenet", input_shape=(96, 96, 3)
        )
        real_in = _prepare_rgb_for_inception(real_sub, 96)
        gen_in = _prepare_rgb_for_inception(gen_sub, 96)

        act_real = feat_model.predict(real_in, batch_size=64, verbose=0)
        act_gen = feat_model.predict(gen_in, batch_size=64, verbose=0)

        mu1, sigma1 = act_real.mean(axis=0), np.cov(act_real, rowvar=False)
        mu2, sigma2 = act_gen.mean(axis=0), np.cov(act_gen, rowvar=False)

        ssdiff = np.sum((mu1 - mu2) ** 2)
        covmean = sqrtm(sigma1 @ sigma2)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fid = float(ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean))

        # 2. Inception Score via InceptionV3 classifier (299x299)
        cls_model = tf.keras.applications.InceptionV3(
            include_top=True, weights="imagenet"
        )
        gen_299 = _prepare_rgb_for_inception(gen_sub[:256], 299)
        preds = cls_model.predict(gen_299, batch_size=32, verbose=0)
        preds = np.clip(preds, 1e-12, 1.0)
        p_y = np.mean(preds, axis=0, keepdims=True)
        kl = preds * (np.log(preds) - np.log(p_y))
        is_score = float(np.exp(np.mean(np.sum(kl, axis=1))))

        return fid, is_score
    except Exception as exc:
        print(f"[Warning] Could not compute InceptionV3 metrics ({exc}).")
        return float("nan"), float("nan")