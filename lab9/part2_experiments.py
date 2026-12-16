from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from gan_utils import (
    compute_fid_and_is,
    load_mnist_dataset,
    plot_real_vs_generated,
    save_image_grid,
)

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"


def build_experimental_generator(latent_dim: int, activation_name: str) -> tf.keras.Model:
    act_fn = tf.nn.silu if activation_name == "swish" else tf.nn.elu
    inputs = tf.keras.Input(shape=(latent_dim,))
    x = tf.keras.layers.Dense(4 * 4 * 256, use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation(act_fn)(x)
    x = tf.keras.layers.Reshape((4, 4, 256))(x)

    x = tf.keras.layers.Conv2DTranspose(128, 4, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation(act_fn)(x)

    x = tf.keras.layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation(act_fn)(x)

    outputs = tf.keras.layers.Conv2DTranspose(1, 4, strides=2, padding="same", use_bias=False, activation="tanh")(x)
    return tf.keras.Model(inputs, outputs, name=f"Gen_{activation_name}")


def build_experimental_discriminator(use_dropout: bool = True, use_layernorm: bool = False) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(32, 32, 1))
    x = tf.keras.layers.Conv2D(64, 4, strides=2, padding="same")(inputs)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    if use_dropout:
        x = tf.keras.layers.Dropout(0.35)(x)

    x = tf.keras.layers.Conv2D(128, 4, strides=2, padding="same")(x)
    if use_layernorm:
        x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    if use_dropout:
        x = tf.keras.layers.Dropout(0.35)(x)

    x = tf.keras.layers.Conv2D(256, 4, strides=2, padding="same")(x)
    if use_layernorm:
        x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)

    x = tf.keras.layers.Flatten()(x)
    logits = tf.keras.layers.Dense(1)(x)
    return tf.keras.Model(inputs, logits, name="Disc_Exp")


def run_lsgan(dataset: tf.data.Dataset, x_real: np.ndarray, epochs: int = 12) -> tuple[list[float], list[float], float, float]:
    """Experiment 1: LSGAN (MSE loss) + Swish activation + latent_dim=64 + 2:1 G:D step ratio."""
    print("\n=== Experiment 1: LSGAN (MSE + Swish + latent_dim=64 + G:D 2:1) ===")
    latent_dim = 64
    gen = build_experimental_generator(latent_dim, "swish")
    disc = build_experimental_discriminator(use_dropout=True, use_layernorm=False)

    mse = tf.keras.losses.MeanSquaredError()
    g_opt = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5, beta_2=0.999)
    d_opt = tf.keras.optimizers.Adam(learning_rate=0.00015, beta_1=0.5, beta_2=0.999)

    @tf.function
    def step_d(real_batch: tf.Tensor) -> tf.Tensor:
        bs = tf.shape(real_batch)[0]
        noise = tf.random.normal([bs, latent_dim])
        fake = tf.stop_gradient(gen(noise, training=True))
        with tf.GradientTape() as tape:
            r_out = disc(real_batch, training=True)
            f_out = disc(fake, training=True)
            loss_d = 0.5 * (mse(tf.ones_like(r_out), r_out) + mse(tf.zeros_like(f_out), f_out))
        grads = tape.gradient(loss_d, disc.trainable_variables)
        d_opt.apply_gradients(zip(grads, disc.trainable_variables))
        return loss_d

    @tf.function
    def step_g(bs: tf.Tensor) -> tf.Tensor:
        noise = tf.random.normal([bs, latent_dim])
        with tf.GradientTape() as tape:
            fake = gen(noise, training=True)
            f_out = disc(fake, training=True)
            loss_g = 0.5 * mse(tf.ones_like(f_out), f_out)
        grads = tape.gradient(loss_g, gen.trainable_variables)
        g_opt.apply_gradients(zip(grads, gen.trainable_variables))
        return loss_g

    d_hist, g_hist = [], []
    for epoch in range(1, epochs + 1):
        dl, gl = [], []
        for batch in dataset:
            dl.append(float(step_d(batch)))
            # 2 Generator steps per 1 Discriminator step
            gl.append(float(step_g(tf.shape(batch)[0])))
            gl.append(float(step_g(tf.shape(batch)[0])))
        d_hist.append(float(np.mean(dl)))
        g_hist.append(float(np.mean(gl)))
        print(f"[LSGAN] Epoch {epoch:2d}/{epochs} | loss_D = {d_hist[-1]:.4f} | loss_G = {g_hist[-1]:.4f}")

    gen_imgs = gen(tf.random.normal([512, latent_dim], seed=7), training=False).numpy()
    save_image_grid(gen_imgs, PLOTS_DIR / "04_lsgan_samples.png", "LSGAN Generated Samples (Swish, G:D 2:1)")
    plot_real_vs_generated(x_real, gen_imgs, PLOTS_DIR / "05_lsgan_real_vs_gen.png", "LSGAN: Real vs. Generated")
    fid, is_sc = compute_fid_and_is(x_real, gen_imgs, n_eval=512)
    print(f"LSGAN -> FID: {fid:.2f} | IS: {is_sc:.3f}")
    return d_hist, g_hist, fid, is_sc


def run_wgan_gp(dataset: tf.data.Dataset, x_real: np.ndarray, epochs: int = 12) -> tuple[list[float], list[float], float, float]:
    """Experiment 2: WGAN-GP (Gradient Penalty in separate GradientTape) + ELU + D:G 2:1."""
    print("\n=== Experiment 2: WGAN-GP (Gradient Penalty + ELU + D:G 2:1) ===")
    latent_dim = 100
    gp_weight = 10.0
    gen = build_experimental_generator(latent_dim, "elu")
    # No BatchNorm in WGAN-GP Critic; LayerNorm keeps samples independent
    critic = build_experimental_discriminator(use_dropout=False, use_layernorm=True)

    g_opt = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.0, beta_2=0.9)
    c_opt = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.0, beta_2=0.9)

    @tf.function
    def step_critic(real_batch: tf.Tensor) -> tf.Tensor:
        bs = tf.shape(real_batch)[0]
        noise = tf.random.normal([bs, latent_dim])
        fake = tf.stop_gradient(gen(noise, training=True))

        alpha = tf.random.uniform([bs, 1, 1, 1], 0.0, 1.0)
        interpolated = real_batch + alpha * (fake - real_batch)

        with tf.GradientTape() as c_tape:
            # Compute gradient penalty inside a separate GradientTape
            with tf.GradientTape() as gp_tape:
                gp_tape.watch(interpolated)
                interp_logits = critic(interpolated, training=True)
            gp_grads = gp_tape.gradient(interp_logits, interpolated)
            grad_norm = tf.sqrt(tf.reduce_sum(tf.square(gp_grads), axis=[1, 2, 3]) + 1e-12)
            gp = tf.reduce_mean((grad_norm - 1.0) ** 2)

            real_logits = critic(real_batch, training=True)
            fake_logits = critic(fake, training=True)
            loss_c = tf.reduce_mean(fake_logits) - tf.reduce_mean(real_logits) + gp_weight * gp

        grads = c_tape.gradient(loss_c, critic.trainable_variables)
        c_opt.apply_gradients(zip(grads, critic.trainable_variables))
        return loss_c

    @tf.function
    def step_gen(bs: tf.Tensor) -> tf.Tensor:
        noise = tf.random.normal([bs, latent_dim])
        with tf.GradientTape() as g_tape:
            fake = gen(noise, training=True)
            fake_logits = critic(fake, training=True)
            loss_g = -tf.reduce_mean(fake_logits)
        grads = g_tape.gradient(loss_g, gen.trainable_variables)
        g_opt.apply_gradients(zip(grads, gen.trainable_variables))
        return loss_g

    c_hist, g_hist = [], []
    for epoch in range(1, epochs + 1):
        cl, gl = [], []
        step_idx = 0
        for batch in dataset:
            cl.append(float(step_critic(batch)))
            step_idx += 1
            # 2 Critic steps per 1 Generator step
            if step_idx % 2 == 0:
                gl.append(float(step_gen(tf.shape(batch)[0])))
        c_hist.append(float(np.mean(cl)))
        g_hist.append(float(np.mean(gl)))
        print(f"[WGAN-GP] Epoch {epoch:2d}/{epochs} | loss_C = {c_hist[-1]:.4f} | loss_G = {g_hist[-1]:.4f}")

    gen_imgs = gen(tf.random.normal([512, latent_dim], seed=7), training=False).numpy()
    save_image_grid(gen_imgs, PLOTS_DIR / "06_wgangp_samples.png", "WGAN-GP Generated Samples (ELU, D:G 2:1)")
    plot_real_vs_generated(x_real, gen_imgs, PLOTS_DIR / "07_wgangp_real_vs_gen.png", "WGAN-GP: Real vs. Generated")
    fid, is_sc = compute_fid_and_is(x_real, gen_imgs, n_eval=512)
    print(f"WGAN-GP -> FID: {fid:.2f} | IS: {is_sc:.3f}")
    return c_hist, g_hist, fid, is_sc


def main() -> None:
    tf.random.set_seed(42)
    np.random.seed(42)
    PLOTS_DIR.mkdir(exist_ok=True)

    # Use 30k MNIST subset for crisp and fast comparison across architectures
    dataset, x_real = load_mnist_dataset(batch_size=128, max_samples=30000)

    ls_d, ls_g, ls_fid, ls_is = run_lsgan(dataset, x_real, epochs=12)
    wg_c, wg_g, wg_fid, wg_is = run_wgan_gp(dataset, x_real, epochs=12)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(ls_d, label="LSGAN loss_D")
    axes[0].plot(ls_g, label="LSGAN loss_G")
    axes[0].set_title(f"LSGAN Losses (FID={ls_fid:.1f}, IS={ls_is:.2f})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()

    axes[1].plot(wg_c, label="WGAN-GP Critic Loss")
    axes[1].plot(wg_g, label="WGAN-GP Generator Loss")
    axes[1].set_title(f"WGAN-GP Losses (FID={wg_fid:.1f}, IS={wg_is:.2f})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Wasserstein + GP Loss")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "08_experiments_loss_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nAll Part 2 experiment plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()