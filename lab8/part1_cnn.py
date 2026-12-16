from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "plots"

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def categorical_crossentropy(probs: torch.Tensor, y_onehot: torch.Tensor) -> torch.Tensor:
    probs_clamped = torch.clamp(probs, min=1e-7, max=1.0 - 1e-7)
    return -(y_onehot * torch.log(probs_clamped)).sum(dim=1).mean()


class BaselineCNN(nn.Module):
    """Baseline CNN with Conv2d + ReLU, MaxPool, Dense, Dropout, and 10-class Softmax."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 10)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return self.softmax(x)


class ImprovedCNN(nn.Module):
    """Deeper CNN with BatchNorm, more filters, stronger Dropout, and 10-class Softmax."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)

        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.drop2d_1 = nn.Dropout2d(0.15)
        self.drop2d_2 = nn.Dropout2d(0.25)

        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.dropout_fc = nn.Dropout(0.45)
        self.fc2 = nn.Linear(256, 10)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.drop2d_1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.drop2d_2(x)

        x = self.pool(F.relu(self.bn5(self.conv5(x))))
        x = torch.flatten(x, 1)

        x = F.relu(self.bn_fc(self.fc1(x)))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        return self.softmax(x)


def train_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    use_scheduler: bool = False,
    model_name: str = "CNN",
) -> dict[str, list[float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if use_scheduler
        else None
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            labels_onehot = F.one_hot(labels, num_classes=10).float()

            optimizer.zero_grad()
            probs = model(images)
            loss = categorical_crossentropy(probs, labels_onehot)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = probs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                labels_onehot = F.one_hot(labels, num_classes=10).float()

                probs = model(images)
                loss = categorical_crossentropy(probs, labels_onehot)
                val_loss_sum += loss.item() * images.size(0)
                val_correct += (probs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"[{model_name}] Epoch {epoch:2d}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

    return history


def predict_on_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            probs = model(images)
            all_preds.append(probs.argmax(dim=1).cpu().numpy())
            all_targets.append(labels.numpy())
    return np.concatenate(all_targets), np.concatenate(all_preds)


def visualize_conv1_filters(model: nn.Module, save_path: Path, title: str) -> None:
    weights = model.conv1.weight.data.cpu().clone()
    n_filters = weights.shape[0]
    n_cols = 8
    n_rows = (n_filters + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 6))
    axes = axes.flatten()
    for i in range(n_filters):
        flt = weights[i]
        flt_min, flt_max = flt.min(), flt.max()
        flt_norm = (flt - flt_min) / (flt_max - flt_min + 1e-8)
        axes[i].imshow(flt_norm.permute(1, 2, 0).numpy())
        axes[i].set_title(f"F{i + 1}", fontsize=8)
        axes[i].axis("off")

    for i in range(n_filters, len(axes)):
        axes[i].axis("off")

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def visualize_sample_predictions(
    dataset: datasets.CIFAR10,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    axes = axes.flatten()
    indices = np.linspace(0, len(dataset) - 1, 16, dtype=int)

    for ax, idx in zip(axes, indices):
        img_tensor, _ = dataset[int(idx)]
        img = img_tensor.permute(1, 2, 0).numpy()
        true_lbl = CIFAR10_CLASSES[y_true[idx]]
        pred_lbl = CIFAR10_CLASSES[y_pred[idx]]
        color = "green" if y_true[idx] == y_pred[idx] else "red"

        ax.imshow(img)
        ax.set_title(f"T: {true_lbl}\nP: {pred_lbl}", color=color, fontsize=9)
        ax.axis("off")

    fig.suptitle("Sample CIFAR-10 Predictions (Improved CNN)", fontsize=13)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    DATA_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    # 1. Load & normalize CIFAR-10 to [0, 1] (ToTensor scales uint8 [0..255] -> [0.0..1.0])
    eval_transform = transforms.Compose([transforms.ToTensor()])
    aug_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])

    train_full_clean = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=eval_transform)
    train_full_aug = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=aug_transform)
    test_dataset = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=eval_transform)

    # Deterministic 45k train / 5k val split
    perm = torch.randperm(len(train_full_clean), generator=torch.Generator().manual_seed(42)).tolist()
    train_idx, val_idx = perm[:45000], perm[45000:]

    train_base_ds = Subset(train_full_clean, train_idx)
    train_aug_ds = Subset(train_full_aug, train_idx)
    val_ds = Subset(train_full_clean, val_idx)

    # Verify normalization & one-hot encoding
    sample_img, sample_lbl = train_base_ds[0]
    sample_onehot = F.one_hot(torch.tensor(sample_lbl), num_classes=10).float()
    print(f"Sample image shape: {tuple(sample_img.shape)}, range: [{sample_img.min():.2f}, {sample_img.max():.2f}]")
    print(f"Sample label: {sample_lbl} -> One-Hot: {sample_onehot.tolist()}")

    # 2 & 3. Train Baseline CNN (12 epochs)
    print("\n" + "=" * 75)
    print("Training Baseline CNN (12 epochs, batch_size=128, lr=1e-3)")
    print("=" * 75)
    train_loader_base = DataLoader(train_base_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    base_model = BaselineCNN().to(device)
    hist_base = train_and_evaluate(
        base_model, train_loader_base, val_loader, epochs=12, lr=1e-3, device=device, model_name="Baseline"
    )
    y_true_base, y_pred_base = predict_on_loader(base_model, test_loader, device)
    acc_base = accuracy_score(y_true_base, y_pred_base)
    print(f"\nBaseline CNN Test Accuracy: {acc_base:.4f} ({acc_base * 100:.2f}%)")

    # 5. Visualize first conv layer filters
    visualize_conv1_filters(
        base_model, PLOTS_DIR / "04_conv1_filters_baseline.png", "First Conv Layer Filters (Baseline CNN)"
    )

    # 6. Train Improved CNN (15 epochs, BatchNorm, deeper filters, stronger Dropout, LR schedule, aug)
    print("\n" + "=" * 75)
    print("Training Improved CNN (15 epochs, batch_size=64, BatchNorm + Aug + CosineLR)")
    print("=" * 75)
    train_loader_imp = DataLoader(train_aug_ds, batch_size=64, shuffle=True)
    imp_model = ImprovedCNN().to(device)
    hist_imp = train_and_evaluate(
        imp_model,
        train_loader_imp,
        val_loader,
        epochs=15,
        lr=1e-3,
        device=device,
        use_scheduler=True,
        model_name="Improved",
    )
    y_true_imp, y_pred_imp = predict_on_loader(imp_model, test_loader, device)
    acc_imp = accuracy_score(y_true_imp, y_pred_imp)
    print(f"\nImproved CNN Test Accuracy: {acc_imp:.4f} ({acc_imp * 100:.2f}%)")
    print(f"Improvement over Baseline: +{(acc_imp - acc_base) * 100:.2f}%")
    print("\nClassification Report (Improved CNN):")
    print(classification_report(y_true_imp, y_pred_imp, target_names=CIFAR10_CLASSES, digits=4))

    visualize_conv1_filters(
        imp_model, PLOTS_DIR / "04_conv1_filters_improved.png", "First Conv Layer Filters (Improved CNN)"
    )

    # Plot 1: Training & Validation Accuracy / Loss curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(hist_base["train_acc"], "--", label="Baseline Train Acc", color="#1f77b4")
    axes[0].plot(hist_base["val_acc"], "-", label="Baseline Val Acc", color="#1f77b4")
    axes[0].plot(hist_imp["train_acc"], "--", label="Improved Train Acc", color="#2ca02c")
    axes[0].plot(hist_imp["val_acc"], "-", label="Improved Val Acc", color="#2ca02c")
    axes[0].set_title("Training & Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(hist_base["train_loss"], "--", label="Baseline Train Loss", color="#1f77b4")
    axes[1].plot(hist_base["val_loss"], "-", label="Baseline Val Loss", color="#1f77b4")
    axes[1].plot(hist_imp["train_loss"], "--", label="Improved Train Loss", color="#2ca02c")
    axes[1].plot(hist_imp["val_loss"], "-", label="Improved Val Loss", color="#2ca02c")
    axes[1].set_title("Training & Validation Categorical Cross-Entropy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_training_curves.png", dpi=150)
    plt.close(fig)

    # Plot 2: Confusion Matrices (Baseline vs Improved)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    cm_base = confusion_matrix(y_true_base, y_pred_base)
    cm_imp = confusion_matrix(y_true_imp, y_pred_imp)

    sns.heatmap(cm_base, annot=True, fmt="d", cmap="Blues", xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=axes[0])
    axes[0].set_title(f"Baseline CNN Confusion Matrix (Acc = {acc_base:.4f})")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(cm_imp, annot=True, fmt="d", cmap="Greens", xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=axes[1])
    axes[1].set_title(f"Improved CNN Confusion Matrix (Acc = {acc_imp:.4f})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Plot 3: Sample predictions grid
    visualize_sample_predictions(
        test_dataset, y_true_imp, y_pred_imp, PLOTS_DIR / "03_sample_predictions.png"
    )

    print(f"\nAll Part 1 plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()