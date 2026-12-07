"""Core data loading, preprocessing, Decision Tree pipeline, and Binary GWO algorithm.

Adapted directly from EDA_Preprocessing_GWO_Dermatology.ipynb for interactive use
in the Streamlit dashboard.
"""

from __future__ import annotations

import os
import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

CLASS_NAMES: dict[int, str] = {
    1: "Psoriasis",
    2: "Seboreic dermatitis",
    3: "Lichen planus",
    4: "Pityriasis rosea",
    5: "Chronic dermatitis",
    6: "Pityriasis rubra pilaris",
}

CLASS_SHORT: dict[int, str] = {
    1: "Pso",
    2: "SD",
    3: "LP",
    4: "PR",
    5: "CD",
    6: "PRP",
}

GROUPS: list[str] = ["Klinis"] * 11 + ["Histopatologi"] * 22 + ["Usia"]


def get_feature_groups(features: list[str]) -> list[str]:
    """Return group labels aligned with the feature list."""
    n = len(features)
    return (GROUPS + ["Lainnya"] * max(0, n - len(GROUPS)))[:n]


def load_data(path: str) -> tuple[pd.DataFrame, list[str]]:
    """Load and clean the Dermatology dataset CSV."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    df = pd.read_csv(path, na_values=["?", " ?"])
    df.columns = [str(col).strip().lower() for col in df.columns]

    if "class" not in df.columns:
        raise ValueError("Kolom target 'class' tidak ditemukan.")

    feature_cols = [col for col in df.columns if col != "class"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df["class"] = pd.to_numeric(df["class"], errors="coerce")
    df = df.dropna(subset=["class"]).copy()
    df["class"] = df["class"].astype(int)
    return df, feature_cols


def create_model(seed: int = 42) -> Pipeline:
    """Create median-imputer + Decision Tree pipeline (prevents data leakage)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(random_state=seed)),
    ])


def make_fitness(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    cv: int,
    seed: int,
) -> Callable[[np.ndarray], float]:
    """Build memoized wrapper fitness function minimizing error + feature ratio."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    n_features = X.shape[1]
    cache: dict[bytes, float] = {}

    def fitness(mask: np.ndarray) -> float:
        key = mask.tobytes()
        if key in cache:
            return cache[key]

        selected = int(mask.sum())
        if selected == 0:
            value = 2.0
        else:
            model = create_model(seed)
            scores = cross_val_score(
                model,
                X[:, mask],
                y,
                cv=skf,
                scoring="accuracy",
                n_jobs=1,
            )
            error = 1.0 - float(scores.mean())
            penalty = selected / n_features
            value = float(alpha * error + (1.0 - alpha) * penalty)

        cache[key] = value
        return value

    return fitness


def binary_gwo(
    fitness: Callable[[np.ndarray], float],
    dim: int,
    n_wolves: int,
    max_iter: int,
    rng: np.random.Generator,
    on_iter: Callable[[int, int, float], None] | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Run Binary Grey Wolf Optimizer with 0.5 thresholding and 3-leader elitism."""
    positions = rng.random((n_wolves, dim))
    fits = np.array([fitness(position > 0.5) for position in positions])

    order = np.argsort(fits)[:3]
    leaders = positions[order].copy()
    leader_fit = fits[order].copy()

    convergence: list[float] = []

    for t in range(max_iter):
        a = 2.0 - 2.0 * t / max_iter

        for i in range(n_wolves):
            new_position = np.zeros(dim)
            for leader in leaders:
                A = 2.0 * a * rng.random(dim) - a
                C = 2.0 * rng.random(dim)
                D = np.abs(C * leader - positions[i])
                new_position += leader - A * D
            positions[i] = np.clip(new_position / 3.0, 0.0, 1.0)

        fits = np.array([fitness(position > 0.5) for position in positions])
        pool = np.vstack([positions, leaders])
        pool_fit = np.concatenate([fits, leader_fit])

        order = np.argsort(pool_fit)[:3]
        leaders = pool[order].copy()
        leader_fit = pool_fit[order].copy()

        best_so_far = float(leader_fit[0])
        convergence.append(best_so_far)

        if on_iter is not None:
            on_iter(t + 1, max_iter, best_so_far)

    best_position = leaders[0] > 0.5
    if best_position.sum() == 0:
        best_position[np.argmax(leaders[0])] = True

    return best_position, float(leader_fit[0]), np.array(convergence)


def evaluate_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> tuple[float, float, float, np.ndarray]:
    """Fit pipeline on training data and evaluate accuracy, macro-F1, weighted-F1."""
    model = create_model(seed)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, predictions))
    macro_f1 = float(f1_score(y_test, predictions, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, predictions, average="weighted", zero_division=0))
    return accuracy, macro_f1, weighted_f1, predictions


def run_single_simulation(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    n_wolves: int = 20,
    n_iters: int = 50,
    alpha: float = 0.95,
    cv_folds: int = 5,
    test_size: float = 0.2,
    seed: int = 42,
    on_iter: Callable[[int, int, float], None] | None = None,
) -> dict:
    """Run one paired Baseline vs Binary GWO experiment for live simulation."""
    start_time = time.time()
    classes_local = np.sort(np.unique(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    Xtr = X_train.to_numpy(dtype=float)
    Xte = X_test.to_numpy(dtype=float)
    ytr = y_train.to_numpy()
    yte = y_test.to_numpy()

    b_acc, b_f1, b_wf1, b_pred = evaluate_model(Xtr, ytr, Xte, yte, seed)

    fitness = make_fitness(Xtr, ytr, alpha, cv_folds, seed)
    rng = np.random.default_rng(seed)
    mask, best_fit, curve = binary_gwo(
        fitness, X.shape[1], n_wolves, n_iters, rng, on_iter=on_iter
    )

    g_acc, g_f1, g_wf1, g_pred = evaluate_model(
        Xtr[:, mask], ytr, Xte[:, mask], yte, seed
    )

    selected_features = [feature_names[i] for i in np.where(mask)[0]]
    groups = get_feature_groups(feature_names)
    selected_groups = [groups[i] for i in np.where(mask)[0]]

    cv_acc = 1.0 - (best_fit - (1.0 - alpha) * (mask.sum() / len(feature_names))) / alpha

    return {
        "seed": seed,
        "elapsed_sec": round(time.time() - start_time, 2),
        "classes": classes_local,
        "base_acc": b_acc,
        "base_macro_f1": b_f1,
        "base_weighted_f1": b_wf1,
        "gwo_acc": g_acc,
        "gwo_macro_f1": g_f1,
        "gwo_weighted_f1": g_wf1,
        "best_fitness": best_fit,
        "cv_acc": cv_acc,
        "mask": mask,
        "selected_features": selected_features,
        "selected_groups": selected_groups,
        "n_selected": int(mask.sum()),
        "reduction_pct": (1.0 - mask.sum() / len(feature_names)) * 100.0,
        "curve": curve,
        "cm_baseline": confusion_matrix(yte, b_pred, labels=classes_local),
        "cm_gwo": confusion_matrix(yte, g_pred, labels=classes_local),
        "y_test": yte,
        "pred_baseline": b_pred,
        "pred_gwo": g_pred,
    }
