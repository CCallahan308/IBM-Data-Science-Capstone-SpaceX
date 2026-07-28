"""Stage 8 — classification models for slides 19-20.

Four candidates tuned with GridSearchCV under 10-fold CV on a standardised feature
matrix, then evaluated once on a held-out test split. Emits an accuracy comparison
table, per-model confusion matrices, and feature importances.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import DATA, save

RANDOM_STATE = 42
TEST_SIZE = 0.2

GRIDS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=5000),
        {"C": [0.01, 0.1, 1, 10], "penalty": ["l2"], "solver": ["lbfgs"]},
    ),
    "Support Vector Machine": (
        SVC(),
        {"kernel": ["linear", "rbf", "poly", "sigmoid"],
         "C": np.logspace(-3, 3, 5), "gamma": np.logspace(-3, 3, 5)},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"criterion": ["gini", "entropy"], "splitter": ["best", "random"],
         "max_depth": [2, 4, 6, 8, 10, 12, 18], "max_features": ["sqrt", "log2", None],
         "min_samples_leaf": [1, 2, 4], "min_samples_split": [2, 5, 10]},
    ),
    "K-Nearest Neighbors": (
        KNeighborsClassifier(),
        {"n_neighbors": list(range(1, 11)), "algorithm": ["auto", "ball_tree", "kd_tree"],
         "p": [1, 2]},
    ),
}


def _scalar(v):
    """numpy scalar -> Python scalar, rounding floats so the slide table stays narrow.

    np.logspace grids yield values like 0.03162277660168379, which wrap the
    hyperparameter column and push slide 19 onto a second page.
    """
    v = v.item() if hasattr(v, "item") else v
    return round(v, 4) if isinstance(v, float) else v


def main() -> None:
    print("Stage 8 — predictive modeling")
    df = pd.read_csv(DATA / "dataset_part_3.csv")
    y = df.pop("Class").to_numpy()
    feature_names = df.columns.tolist()

    # Scale before splitting the *scaler* fit only on train to avoid leakage.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df.to_numpy(dtype=float), y, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y)
    scaler = StandardScaler().fit(X_train_raw)
    X_train, X_test = scaler.transform(X_train_raw), scaler.transform(X_test_raw)
    print(f"  train {X_train.shape}  test {X_test.shape}  features {len(feature_names)}")

    results, best_estimators = {}, {}
    for name, (estimator, grid) in GRIDS.items():
        search = GridSearchCV(estimator, grid, cv=10, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        best_estimators[name] = best

        pred = best.predict(X_test)
        results[name] = {
            "best_params": {k: _scalar(v) for k, v in search.best_params_.items()},
            "cv_accuracy": round(float(search.best_score_), 4),
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        }
        print(f"  {name:<24} CV {search.best_score_:.4f}  test {results[name]['test_accuracy']:.4f}")

    # Rank on CV accuracy, breaking ties with test accuracy, since the test split is
    # small enough that a single flipped prediction moves it several points.
    champion = max(results, key=lambda k: (results[k]["cv_accuracy"],
                                           results[k]["test_accuracy"]))
    print(f"  champion: {champion}")

    # --- Confusion matrices ---------------------------------------------------
    # Laid out 1x4 rather than 2x2: a wide, short strip keeps the cell labels legible
    # when the figure is scaled into a slide alongside body text.
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.6))
    for ax, (name, res) in zip(axes.ravel(), results.items()):
        ConfusionMatrixDisplay(
            np.array(res["confusion_matrix"]),
            display_labels=["Did not land", "Landed"],
        ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        crown = "  ★" if name == champion else ""
        ax.set_title(f"{name}{crown}\ntest accuracy {res['test_accuracy']:.1%}", fontsize=13)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices — Held-Out Test Set", fontsize=17, weight="bold")
    fig.tight_layout()
    save(fig, "model_confusion_matrices.png")

    # --- Accuracy comparison --------------------------------------------------
    names = list(results)
    cv = [results[n]["cv_accuracy"] for n in names]
    test = [results[n]["test_accuracy"] for n in names]
    idx = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.bar(idx - 0.2, cv, 0.4, label="CV accuracy (10-fold)", color="#94d2bd")
    ax.bar(idx + 0.2, test, 0.4, label="Test accuracy", color="#005f73")
    for i, (c, t) in enumerate(zip(cv, test)):
        ax.text(i - 0.2, c + 0.012, f"{c:.3f}", ha="center", fontsize=10)
        ax.text(i + 0.2, t + 0.012, f"{t:.3f}", ha="center", fontsize=10)
    ax.set(title="Model Accuracy Comparison", ylabel="Accuracy", ylim=(0, 1.12))
    ax.set_xticks(idx)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=11)
    ax.legend(loc="lower right")
    save(fig, "model_accuracy_comparison.png")

    # --- Feature importance ---------------------------------------------------
    tree = best_estimators["Decision Tree"]
    imp = (pd.Series(tree.feature_importances_, index=feature_names)
           .sort_values(ascending=False).head(12).sort_values())
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(imp.index, imp.values, color="#0a9396")
    ax.set(title="Top Feature Drivers (Decision Tree Gini Importance)",
           xlabel="Relative importance")
    save(fig, "model_feature_importance.png")

    (DATA / "model_scores.json").write_text(json.dumps(
        {"champion": champion, "test_size": TEST_SIZE, "random_state": RANDOM_STATE,
         "n_train": int(len(y_train)), "n_test": int(len(y_test)),
         "results": results,
         "top_features": imp.sort_values(ascending=False).round(4).to_dict()},
        indent=2))
    print("  wrote data/model_scores.json")


if __name__ == "__main__":
    main()
