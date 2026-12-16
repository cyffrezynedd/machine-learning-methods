# Laboratory Work 5: Decision Tree (CART) Implementation from Scratch

**Variant:** 24

## Objective

Implement a CART decision tree classifier from scratch using Gini impurity and information gain, integrate multiple stopping criteria, implement model accuracy evaluation, and validate the custom implementation by matching its predictions and accuracy identically against `sklearn.tree.DecisionTreeClassifier`.

## Files Overview

- `main.py` — Complete custom CART implementation (`Node`, `Leaf`, `gini`, `gain`, `split`, `find_best_split`, `build_tree`, `predict`, `print_tree`, `accuracy_metric`) and benchmark comparison against `scikit-learn`.
- `requirements.txt` — Python dependencies.
- `plots/` — Generated comparison visualizations:
  - `01_confusion_matrices_comparison.png`
  - `02_decision_tree_structure.png`

---

## Implementation Details

### 1. Impurity & Information Gain
- **`gini(labels)`:** Computes Gini impurity $G = 1 - \sum_{c} p_c^2$.
- **`gain(left_labels, right_labels, root_gini)`:** Computes weighted impurity reduction $\Delta G = G_{\text{root}} - \frac{N_L}{N} G_L - \frac{N_R}{N} G_R$.

### 2. Stopping Criteria (4 Implemented)
1. **Maximum tree depth (`max_depth=4`):** Terminates recursion and returns a `Leaf` when `depth >= max_depth`.
2. **Minimum samples to split (`min_samples_split=6`):** Prevents splitting nodes with fewer than `min_samples_split` observations or already pure nodes.
3. **Minimum samples per leaf (`min_samples_leaf=3`):** Filters out candidate splits in `find_best_split` that would produce a child with fewer than `min_samples_leaf` samples.
4. **Zero information gain (`best_gain <= 1e-12`):** Stops recursion when no threshold improves node purity.

### 3. Parity with `scikit-learn`
- Candidate split thresholds are evaluated at feature midpoints `(u[:-1] + u[1:]) / 2`, matching `sklearn`'s split point selection.
- Leaf majority-vote tie-breaking deterministically selects the lowest class label.
- Verified on a synthetic dataset (`make_classification`, `n_samples=300`, `n_features=4`) with identical hyperparameters (`criterion="gini"`, `max_depth=4`, `min_samples_split=6`, `min_samples_leaf=3`): **both train and test predictions match `sklearn.tree.DecisionTreeClassifier` 100% identically**.

---

## How to Run

```bash
cd lab5
pip install -r requirements.txt
python main.py
```