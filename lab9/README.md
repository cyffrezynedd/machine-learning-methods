# Laboratory Work 9: Generative Adversarial Networks (DCGAN, LSGAN, WGAN-GP)

**Variant:** 24

## Objective

Build and train a Deep Convolutional GAN (DCGAN) using `tf.keras` and `tf.data.Dataset`, implement alternating generator/discriminator updates via separate `tf.GradientTape` contexts, evaluate visual quality and quantitative generation metrics (FID and Inception Score), compare pixel intensity distributions against real data, and investigate alternative GAN losses, activations, and step ratios (LSGAN and WGAN-GP).

## Files Overview

- `gan_utils.py` — Shared utilities: MNIST `tf.data.Dataset` pipeline, `InceptionV3`-based FID and Inception Score calculators, real-vs-generated grids, and brightness distribution plots.
- `part1_dcgan.py` — Baseline DCGAN implementation (15 epochs, BCE logits loss, `Adam(lr=0.0002, beta_1=0.5)`), per-epoch fixed-noise sampling, and full distribution evaluation.
- `part2_experiments.py` — Comparative experiments:
  - **LSGAN:** Mean Squared Error objective, `Swish` generator activations, increased discriminator dropout, `latent_dim=64`, and a `2:1` G:D update ratio.
  - **WGAN-GP:** Wasserstein loss with gradient penalty computed in a dedicated `GradientTape`, `ELU` generator activations, `LayerNormalization` in the critic, and a `2:1` D:G update ratio.
- `requirements.txt` — Python dependencies.
- `plots/` — Generated training curves, sample grids, and histograms.

---

## Implementation Highlights

### 1. Data Pipeline (`gan_utils.py`)
- Resized MNIST images (`28x28`) to `32x32x1` via `tf.image.resize` and normalized pixel values to `[-1, 1]` to match the generator's `tanh` output range.
- Built an optimized `tf.data.Dataset` pipeline with `.shuffle()`, `.batch(drop_remainder=True)`, and `.prefetch(tf.data.AUTOTUNE)`.

### 2. Baseline DCGAN (`part1_dcgan.py`)
- **Generator:** `Dense` + `BatchNormalization` + `ReLU` followed by three `Conv2DTranspose` upsampling stages (`4x4 -> 8x8 -> 16x16 -> 32x32`) ending with `tanh`.
- **Discriminator:** Three strided `Conv2D(strides=2)` layers (replacing `MaxPooling` with learned downsampling), `LeakyReLU(0.2)`, `Dropout(0.3)`, and a linear `Dense(1)` head paired with `BinaryCrossentropy(from_logits=True)`.
- **Evaluation:** Tracked fixed-noise outputs every epoch (`plots/dcgan_epochs/`), plotted `loss_D`/`loss_G`, computed **FID** and **Inception Score**, and compared real vs. generated pixel intensity and per-image mean brightness histograms.

### 3. Loss, Architecture & Hyperparameter Experiments (`part2_experiments.py`)
- **LSGAN:** Replacing binary cross-entropy with MSE reduces vanishing gradients for samples far from the decision boundary; pairing `Swish` with a `2:1` G:D ratio keeps generator updates responsive.
- **WGAN-GP:** Enforces the 1-Lipschitz constraint via gradient penalty on interpolated real/fake pairs inside a nested `GradientTape`, replacing `BatchNormalization` in the critic with `LayerNormalization` to preserve independent per-sample gradients.

---

## How to Run

```bash
cd lab9
pip install -r requirements.txt
python part1_dcgan.py
python part2_experiments.py
```