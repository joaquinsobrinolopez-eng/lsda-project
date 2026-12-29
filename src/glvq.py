"""Prototype generation with sklvq's GLVQ algorithm."""

from typing import Any

import numpy as np
from sklvq import GLVQ

DEFAULT_SOLVER_PARAMS = {"batch_size": 256, "max_runs": 10}


def fit_glvq(
    features: np.ndarray,
    labels: np.ndarray,
    prototype_n_per_class: int,
    solver_params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit GLVQ and return the prototypes and their labels.

    Parameters
    ----------
    features : np.ndarray
        Feature matrix with shape (n_samples, n_features).
    labels : np.ndarray
        Class labels with shape (n_samples,).
    prototype_n_per_class : int
        Number of prototypes generated for each class.
    solver_params : dict | None, optional
        Parameters passed to the GLVQ solver.
    random_state : int, optional
        Random seed for reproducibility.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Prototype feature matrix (float32) and prototype labels (int).
    """
    if solver_params is None:
        solver_params = dict(DEFAULT_SOLVER_PARAMS)

    model = GLVQ(
        prototype_n_per_class=prototype_n_per_class,
        solver_params=solver_params,
        random_state=random_state,
    )
    model.fit(
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=int),
    )

    prototypes = model.prototypes_.astype(np.float32)
    prototype_labels = model.classes_[model.prototypes_labels_].astype(int)
    return prototypes, prototype_labels
