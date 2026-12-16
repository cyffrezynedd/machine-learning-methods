from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"


# Node class for internal decision splits
class Node:
    def __init__(self, index, t, true_branch, false_branch):
        self.index = index
        self.t = t
        self.true_branch = true_branch
        self.false_branch = false_branch


# Terminal node (leaf) class
class Leaf:
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
        self.prediction = self.predict()

    def predict(self):
        classes = {}
        for label in self.labels:
            if label not in classes:
                classes[label] = 0
            classes[label] += 1
        # Sort keys to break ties deterministically (matches sklearn behavior)
        prediction = max(sorted(classes), key=classes.get)
        return prediction


# 1) Gini impurity criterion
def gini(labels):
    n = len(labels)
    if n == 0:
        return 0.0

    classes = {}
    for label in labels:
        if label not in classes:
            classes[label] = 0
        classes[label] += 1

    impurity = 1.0
    for count in classes.values():
        p = count / n
        impurity -= p ** 2
    return impurity


# 2) Information gain criterion
def gain(left_labels, right_labels, root_gini):
    n_left = len(left_labels)
    n_right = len(right_labels)
    n_total = n_left + n_right
    if n_total == 0:
        return 0.0

    p_left = n_left / n_total
    p_right = 1.0 - p_left
    return root_gini - p_left * gini(left_labels) - p_right * gini(right_labels)


# Split dataset at a node by threshold t
def split(data, labels, column_index, t):
    left = np.where(data[:, column_index] <= t)
    right = np.where(data[:, column_index] > t)

    true_data = data[left]
    false_data = data[right]
    true_labels = labels[left]
    false_labels = labels[right]

    return true_data, false_data, true_labels, false_labels


# 3) Find best split with min_samples_leaf stopping criterion
def find_best_split(data, labels, min_samples_leaf=3):
    root_gini = gini(labels)

    best_gain = 0.0
    best_t = None
    best_index = None

    n_features = data.shape[1]

    for index in range(n_features):
        unique_vals = np.unique(data[:, index])
        if len(unique_vals) < 2:
            continue

        # Midpoint thresholds match sklearn DecisionTreeClassifier splits
        t_values = (unique_vals[:-1] + unique_vals[1:]) / 2.0

        for t in t_values:
            true_data, false_data, true_labels, false_labels = split(data, labels, index, t)

            # Stopping criterion: minimum samples in each resulting leaf
            if len(true_labels) < min_samples_leaf or len(false_labels) < min_samples_leaf:
                continue

            current_gain = gain(true_labels, false_labels, root_gini)

            if current_gain > best_gain:
                best_gain, best_t, best_index = current_gain, t, index

    return best_gain, best_t, best_index


# Build tree recursively with multiple stopping criteria:
# - max_depth
# - min_samples_split
# - min_samples_leaf (enforced in find_best_split)
# - zero information gain (gain <= 0)
def build_tree(data, labels, depth=0, max_depth=4, min_samples_split=6, min_samples_leaf=3):
    # Stopping criterion 1: maximum depth reached
    if max_depth is not None and depth >= max_depth:
        return Leaf(data, labels)

    # Stopping criterion 2: insufficient samples to split or pure node
    if len(labels) < min_samples_split or len(np.unique(labels)) == 1:
        return Leaf(data, labels)

    best_gain, t, index = find_best_split(data, labels, min_samples_leaf=min_samples_leaf)

    # Stopping criterion 3: no positive information gain
    if best_gain <= 1e-12 or t is None:
        return Leaf(data, labels)

    true_data, false_data, true_labels, false_labels = split(data, labels, index, t)

    true_branch = build_tree(
        true_data,
        true_labels,
        depth=depth + 1,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )
    false_branch = build_tree(
        false_data,
        false_labels,
        depth=depth + 1,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )

    return Node(index, t, true_branch, false_branch)


def classify_object(obj, node):
    if isinstance(node, Leaf):
        return node.prediction

    if obj[node.index] <= node.t:
        return classify_object(obj, node.true_branch)
    return classify_object(obj, node.false_branch)


def predict(data, tree):
    classes = []
    for obj in data:
        prediction = classify_object(obj, tree)
        classes.append(prediction)
    return np.array(classes)


def print_tree(node, spacing=""):
    if isinstance(node, Leaf):
        print(spacing + "Прогноз:", node.prediction)
        return

    print(spacing + "Индекс", str(node.index), "<=", f"{node.t:.4f}")
    print(spacing + "--> True:")
    print_tree(node.true_branch, spacing + "  ")
    print(spacing + "--> False:")
    print_tree(node.false_branch, spacing + "  ")


# 4) Accuracy metric
def accuracy_metric(actual, predicted):
    correct = 0
    for act, pred in zip(actual, predicted):
        if act == pred:
            correct += 1
    return correct / len(actual)


def main():
    PLOTS_DIR.mkdir(exist_ok=True)

    # 5) Generate classification dataset & compare custom tree vs sklearn
    X, y = make_classification(
        n_samples=300,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    max_depth = 4
    min_samples_split = 6
    min_samples_leaf = 3

    # Train custom Decision Tree
    my_tree = build_tree(
        X_train,
        y_train,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )

    print("=== Custom Decision Tree Structure ===")
    print_tree(my_tree)

    y_train_pred_custom = predict(X_train, my_tree)
    y_test_pred_custom = predict(X_test, my_tree)

    # Train sklearn DecisionTreeClassifier with identical hyperparameters
    sk_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    sk_tree.fit(X_train, y_train)

    y_train_pred_sk = sk_tree.predict(X_train)
    y_test_pred_sk = sk_tree.predict(X_test)

    acc_train_custom = accuracy_metric(y_train, y_train_pred_custom)
    acc_test_custom = accuracy_metric(y_test, y_test_pred_custom)
    acc_train_sk = accuracy_score(y_train, y_train_pred_sk)
    acc_test_sk = accuracy_score(y_test, y_test_pred_sk)

    print("\n=== Comparison: Custom CART vs. sklearn DecisionTreeClassifier ===")
    print(f"Train Accuracy (Custom):  {acc_train_custom:.4f} ({acc_train_custom * 100:.2f}%)")
    print(f"Train Accuracy (sklearn): {acc_train_sk:.4f} ({acc_train_sk * 100:.2f}%)")
    print(f"Test Accuracy  (Custom):  {acc_test_custom:.4f} ({acc_test_custom * 100:.2f}%)")
    print(f"Test Accuracy  (sklearn): {acc_test_sk:.4f} ({acc_test_sk * 100:.2f}%)")
    print(f"Train predictions identical: {np.array_equal(y_train_pred_custom, y_train_pred_sk)}")
    print(f"Test predictions identical:  {np.array_equal(y_test_pred_custom, y_test_pred_sk)}")

    print("\nClassification Report (Custom Tree on Test Set):")
    print(classification_report(y_test, y_test_pred_custom, digits=4))

    # Plot 1: Side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cm_custom = confusion_matrix(y_test, y_test_pred_custom)
    cm_sk = confusion_matrix(y_test, y_test_pred_sk)

    sns.heatmap(cm_custom, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0])
    axes[0].set_title(f"Custom CART (Acc = {acc_test_custom:.4f})")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(cm_sk, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[1])
    axes[1].set_title(f"sklearn DecisionTreeClassifier (Acc = {acc_test_sk:.4f})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_confusion_matrices_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Tree Structure Diagram
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(
        sk_tree,
        feature_names=[f"feature_{i}" for i in range(X.shape[1])],
        class_names=["Class 0", "Class 1"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Decision Tree Structure (Gini Criterion, max_depth=4)", fontsize=13)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_decision_tree_structure.png", dpi=150)
    plt.close(fig)

    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()