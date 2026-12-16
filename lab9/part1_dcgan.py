from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from gan_utils import (
    compute_fid_and_is,
    load_mnist_dataset,
    plot_intensity_histograms,
    plot_real_vs_generated,
    save_image_grid,
)

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"
EPOCHS_DIR = PLOTS_DIR / "dcgan_epochs"


def build_generator(latent_dim: int = 100) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(latent_dim,))
    x = tf.keras.layers.Dense(4 * 4 * 256, use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Reshape((4, 4, 256))(x)

    # 4x4 -> 8x8
    x = tf.keras.layers.Conv2DTranspose(128, kernel_size=4, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    # 8x8 -> 16x16
    x = tf.keras.layers.Conv2DTranspose(64, kernel_size=4, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    # 16x16 -> 32x32
    outputs = tf.keras.layers.Conv2DTranspose(
        1, kernel_size=4, strides=2, padding="same", use_bias=False, activation="tanh"
    )(x)
    return tf.keras.Model(inputs, outputs, name="DCGAN_Generator")


def build_discriminator() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(32, 32, 1))
    # 32x32 -> 16x16 (strides=2 downsampling instead of MaxPooling)
    x = tf.keras.layers.Conv2D(64, kernel_size=4, strides=2, padding="same")(inputs)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    # 16x16 -> 8x8
    x = tf.keras.layers.Conv2D(128, kernel_size=4, strides=2, padding="same")(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    # 8x8 -> 4x4
    x = tf.keras.layers.Conv2D(256, kernel_size=4, strides=2, padding="same")(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Flatten()(x)
    logits = tf.keras.layers.Dense(1)(x)
    return tf.keras.Model(inputs, logits, name="DCGAN_Discriminator")


def main() -> None:
    tf.random.set_seed(42)
    np.random.seed(42)
    PLOTS_DIR.mkdir(exist_ok=True)
    EPOCHS_DIR.mkdir(exist_ok=True)

    latent_dim = 100
    batch_size = 128
    epochs = 15

    # 1. Load & preprocess data into tf.data.Dataset
    dataset, x_real = load_mnist_dataset(batch_size=batch_size)
    print(f"Loaded MNIST dataset: {x_real.shape}, range: [{x_real.min():.1f}, {x_real.max():.1f}]")

    # 2. Build DCGAN Generator & Discriminator
    generator = build_generator(latent_dim)
    discriminator = build_discriminator()
    generator.summary()
    discriminator.summary()

    # 3. Loss & Optimizers
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    g_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999)
    d_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999)

    fixed_seed = tf.random.normal([16, latent_dim], seed=42)

    @tf.function
    def train_step(real_batch: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        cur_batch = tf.shape(real_batch)[0]
        noise = tf.random.normal([cur_batch, latent_dim])

        # Update Discriminator with separate GradientTape
        fake_for_d = tf.stop_gradient(generator(noise, training=True))
        with tf.GradientTape() as d_tape:
            real_logits = discriminator(real_batch, training=True)
            fake_logits = discriminator(fake_for_d, training=True)
            loss_real = bce(tf.ones_like(real_logits), real_logits)
            loss_fake = bce(tf.zeros_like(fake_logits), fake_logits)
            loss_d = loss_real + loss_fake

        d_grads = d_tape.gradient(loss_d, discriminator.trainable_variables)
        d_optimizer.apply_gradients(zip(d_grads, discriminator.trainable_variables))

        # Update Generator with separate GradientTape
        noise_g = tf.random.normal([cur_batch, latent_dim])
        with tf.GradientTape() as g_tape:
            generated_images = generator(noise_g, training=True)
            fake_logits_g = discriminator(generated_images, training=True)
            loss_g = bce(tf.ones_like(fake_logits_g), fake_logits_g)

        g_grads = g_tape.gradient(loss_g, generator.trainable_variables)
        g_optimizer.apply_gradients(zip(g_grads, generator.trainable_variables))

        return loss_d, loss_g

    loss_d_history = []
    loss_g_history = []

    print("\n=== Training Baseline DCGAN ===")
    for epoch in range(1, epochs + 1):
        d_losses = []
        g_losses = []
        for batch in dataset:
            l_d, l_g = train_step(batch)
            d_losses.append(float(l_d))
            g_losses.append(float(l_g))

        mean_d = float(np.mean(d_losses))
        mean_g = float(np.mean(g_losses))
        loss_d_history.append(mean_d)
        loss_g_history.append(mean_g)

        print(f"Epoch {epoch:2d}/{epochs} | loss_D = {mean_d:.4f} | loss_G = {mean_g:.4f}")

        # 4. Generate batch from fixed noise vector after each epoch
        sample_imgs = generator(fixed_seed, training=False).numpy()
        save_image_grid(
            sample_imgs,
            EPOCHS_DIR / f"epoch_{epoch:02d}.png",
            title=f"DCGAN Generated Samples — Epoch {epoch}",
        )

    # Save loss curves
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, epochs + 1), loss_d_history, marker="o", label="Discriminator Loss (loss_D)")
    ax.plot(range(1, epochs + 1), loss_g_history, marker="s", label="Generator Loss (loss_G)")
    ax.set_title("DCGAN Training Losses per Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_dcgan_losses.png", dpi=150)
    plt.close(fig)

    # 4. Evaluate FID & IS + Distribution Comparison
    eval_noise = tf.random.normal([512, latent_dim], seed=123)
    gen_eval = generator(eval_noise, training=False).numpy()

    fid, is_score = compute_fid_and_is(x_real, gen_eval, n_eval=512)
    print(f"\nDCGAN Evaluation -> FID: {fid:.2f} (lower is better) | Inception Score: {is_score:.3f} (higher is better)")

    plot_real_vs_generated(
        x_real,
        gen_eval,
        PLOTS_DIR / "02_dcgan_real_vs_generated.png",
        title="DCGAN: Real vs. Generated MNIST Digits",
    )
    plot_intensity_histograms(
        x_real[:512],
        gen_eval,
        PLOTS_DIR / "03_dcgan_intensity_histograms.png",
        title="DCGAN: Real vs. Generated Brightness Distributions",
    )
    print(f"All Part 1 plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()