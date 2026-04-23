"""Centroid model implementation using sklearn.neighbors.NearestCentroid."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from base_classifier import BaseClassifier


class CentroidClassifierModel(BaseClassifier):
    """NearestCentroid wrapper with standardized features."""

    PARAM_GRID = {
        "distance_metric": ["euclidean", "manhattan"],
    }

    def __init__(self) -> None:
        super().__init__()
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("centroid", NearestCentroid()),
            ]
        )
        self._fit_X: np.ndarray | None = None
        self._fit_y: np.ndarray | None = None

    def _set_model_params(self, config: Dict[str, object]) -> None:
        distance_metric = str(config["distance_metric"])
        centroid_model = NearestCentroid(metric=distance_metric)

        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("centroid", centroid_model),
            ]
        )

    def _train_and_score_fold(
        self, X_fold_train: np.ndarray, y_fold_train: np.ndarray, X_fold_val: np.ndarray, y_fold_val: np.ndarray
    ) -> float:
        self.model.fit(X_fold_train, y_fold_train)
        preds = self.model.predict(X_fold_val)
        return float(f1_score(y_fold_val, preds, average="macro", zero_division=0))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "CentroidClassifierModel":
        self.model.fit(X_train, y_train)
        self._fit_X = X_train
        self._fit_y = y_train
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Get centroids and compute distances
        centroid_model = self.model.named_steps["centroid"]
        scaler = self.model.named_steps["scaler"]

        if not hasattr(centroid_model, "centroids_"):
            raise ValueError("Model is not fitted yet.")

        X_scaled = scaler.transform(X)
        centroids = np.asarray(centroid_model.centroids_)

        # Compute distances based on metric
        metric = centroid_model.metric
        if metric == "manhattan":
            distances = np.sum(np.abs(X_scaled[:, None, :] - centroids[None, :, :]), axis=2)
        else:  # euclidean
            distances = np.sqrt(np.sum((X_scaled[:, None, :] - centroids[None, :, :]) ** 2, axis=2))

        # Convert distances to probabilities
        inv_distance = 1.0 / (distances + 1e-8)
        return inv_distance / inv_distance.sum(axis=1, keepdims=True)

    def get_feature_importance(self) -> Dict[str, float]:
        return {}  # currently disabled intentionally.

        if self._fit_X is None or self._fit_y is None:
            return {}

        centroid_model = self.model.named_steps["centroid"]
        if not hasattr(centroid_model, "centroids_"):
            return {}

        centroid_matrix = np.asarray(centroid_model.centroids_)
        spread = np.std(centroid_matrix, axis=0)
        total = float(spread.sum()) or 1.0
        normalized = spread / total

        names = self.feature_names or [f"feature_{i}" for i in range(len(normalized))]
        return {name: float(score) for name, score in zip(names, normalized)}

