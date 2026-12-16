# Laboratory Work 8: Convolutional Neural Networks (CIFAR-10) and Optimizer Comparison

**Variant:** 24

## Objective

Design, train, evaluate, and iteratively improve a Convolutional Neural Network (CNN) for multi-class image classification on CIFAR-10, visualize learned first-layer convolutional filters, analyze architectural adaptations for MNIST, CIFAR-100, and ImageNet, and implement two Adam-variant optimizers (`AdamW`, `AMSGrad`) from scratch to compare 50-iteration weight dynamics against `Adam`.

## Files Overview

- `part1_cnn.py` — Part 1: CIFAR-10 normalization, one-hot encoding, Baseline CNN vs. Improved CNN training, confusion matrices, sample predictions, and Conv1 filter visualization.
- `part2_optimizers.py` — Part 2: From-scratch NumPy implementation of `Adam`, `AdamW`, and `AMSGrad` comparing 50-iteration weight trajectories.
- `requirements.txt` — Python dependencies.
- `plots/` — Generated figures:
  - `01_training_curves.png`
  - `02_confusion_matrices.png`
  - `03_sample_predictions.png`
  - `04_conv1_filters_baseline.png` / `04_conv1_filters_improved.png`
  - `05_optimizers_trajectories_and_loss.png`
  - `06_optimizers_weights_over_time.png`

---

## Part 1: CNN on CIFAR-10

### 1. Data Preparation
- Loaded CIFAR-10 (`50,000` training / `10,000` test images, `32x32` RGB, 10 classes) and split training data into `45,000` train and `5,000` validation samples.
- Normalized pixel values from `[0, 255]` to `[0.0, 1.0]` and encoded class targets into 10-dimensional one-hot vectors.

### 2. Model Architectures & Improvements
- **Baseline CNN (12 epochs, Adam, lr=1e-3, batch_size=128):**
  - Two convolutional blocks (`32 -> 64` filters, `3x3`, `ReLU`, `MaxPool2d(2)`), `Dense(256)`, `Dropout(0.3)`, and a 10-unit `Softmax` output layer trained with `categorical_crossentropy`.
- **Improved CNN (15 epochs, Adam, CosineAnnealingLR, batch_size=64, RandomHorizontalFlip):**
  - Expanded to 5 convolutional layers (`32 -> 32 -> 64 -> 64 -> 128`), added `BatchNorm2d` / `BatchNorm1d`, spatial `Dropout2d` (`0.15`, `0.25`) + `Dropout(0.45)`, cosine learning rate annealing, and training-time horizontal flip augmentation.

### 3. Analysis of Improvements & Challenges
- **Impact of changes:** Adding `BatchNorm` stabilized internal covariate shift and accelerated convergence; deeper feature extractors (`128` channels) captured higher-level object parts; `Dropout` + `RandomHorizontalFlip` narrowed the train-validation generalization gap.
- **Challenges & solutions:**
  - *Overfitting:* The baseline model's training accuracy outpaced validation accuracy after ~6 epochs; mitigated via data augmentation, `BatchNorm`, and stronger dropout.
  - *Plateauing loss:* Fixed learning rate caused late-epoch oscillations; resolved with `CosineAnnealingLR` and smaller batch size (`64`).
- **Conv1 Filters (`04_conv1_filters_*.png`):** First-layer `3x3x3` kernels learn edge detectors, color blobs, and oriented texture gradients.

### 4. Architectural Adaptation Analysis (MNIST, CIFAR-100, ImageNet)
- **MNIST (`28x28x1`, 10 classes):**
  - Change input channels from `3` to `1` (grayscale).
  - Reduce network depth/capacity (1–2 conv blocks) since handwritten digits are structurally simpler and `28x28` spatial resolution shrinks rapidly under `2x2` pooling.
  - Remove `RandomHorizontalFlip` augmentation (horizontal mirroring alters digit semantics).
- **CIFAR-100 (`32x32x3`, 100 classes):**
  - Update output layer to `100` neurons (`Softmax(100)`).
  - Increase network capacity (`64 -> 128 -> 256 -> 512` filters) and introduce residual skip connections (ResNet-style) to train deeper representations without vanishing gradients.
  - Apply stronger regularization (weight decay, `LabelSmoothing`, CutMix/MixUp) due to having 10x fewer samples per class (`500` vs. `5,000`).
- **ImageNet (`224x224x3`, 1000 classes):**
  - Update output layer to `1000` neurons.
  - Replace the small-image `3x3` stem + `Flatten` head with aggressive initial downsampling (`7x7` stride-2 conv + max-pool), deep residual/bottleneck blocks, and **Global Average Pooling (`AdaptiveAvgPool2d(1)`)** prior to the classifier head to avoid parameter explosion from flattening large feature maps.
  - Use ImageNet channel-wise mean/std normalization, multi-scale cropping augmentation, and mixed-precision training.

---

## Part 2: Optimizers Comparison (`Adam` vs. `AdamW` & `AMSGrad`)

Evaluated 50 iterations on an anisotropic non-convex 2D surface $f(w_1, w_2) = 4 w_1^2 + 0.3 w_2^2 + 0.6 \sin(2 w_1)$ starting from $w^{(0)} = [3.5, 4.0]$:

- **Adam:** Adapts per-parameter learning rates via exponential moving averages of gradients ($m_t$) and squared gradients ($v_t$).
- **AdamW:** Decouples weight decay directly from the adaptive gradient update (`w = w * (1 - lr * wd) - lr * step`), shrinking parameters evenly along flat curvature directions (`w2`) without distorting second-moment estimates.
- **AMSGrad:** Maintains the historical maximum of squared gradient estimates ($\hat{v}_t^{\max} = \max(\hat{v}_{t-1}^{\max}, v_t)$), preventing sudden learning-rate increases and yielding more conservative, non-oscillatory late-stage convergence.

---

## How to Run

```bash
cd lab8
pip install -r requirements.txt
python part1_cnn.py
python part2_optimizers.py
```