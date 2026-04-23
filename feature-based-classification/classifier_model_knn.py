"""k-NN model implementation using the shared BaseClassifier API."""

from __future__ import annotations

from typing import Dict, cast

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from base_classifier import BaseClassifier


class KNNClassifierModel(BaseClassifier):
    """k-NN classifier with standardized features and CV configuration scan."""

    PARAM_GRID = {
        "n_neighbors": [1, 2, 5, 7, 8, 9, 10, 15],
        "metric": ["euclidean", "manhattan", "cosine"],
        "weights": ["uniform", "distance"],
    }

    def __init__(self) -> None:
        super().__init__()
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier()),
            ]
        )
        self._fit_X: np.ndarray | None = None
        self._fit_y: np.ndarray | None = None
        self._label_encoder = LabelEncoder()

    def _set_model_params(self, config: Dict[str, object]) -> None:
        n_neighbors = cast(int, config["n_neighbors"])
        metric = cast(str, config["metric"])
        weights = cast(str, config["weights"])
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "knn",
                    KNeighborsClassifier(
                        n_neighbors=n_neighbors,
                        metric=metric,
                        weights=weights,
                    ),
                ),
            ]
        )

    def _train_and_score_fold(
        self, X_fold_train: np.ndarray, y_fold_train: np.ndarray, X_fold_val: np.ndarray, y_fold_val: np.ndarray
    ) -> float:
        # Encode labels to handle string labels
        y_fold_train_encoded = self._label_encoder.fit_transform(y_fold_train)
        y_fold_val_encoded = self._label_encoder.transform(y_fold_val)
        self.model.fit(X_fold_train, y_fold_train_encoded)
        y_pred = self.model.predict(X_fold_val)
        return float(f1_score(y_fold_val_encoded, y_pred, average="macro", zero_division=0))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "KNNClassifierModel":
        y_train_encoded = self._label_encoder.fit_transform(y_train)
        self.model.fit(X_train, y_train_encoded)
        self._fit_X = X_train
        self._fit_y = y_train_encoded
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        y_pred_encoded = self.model.predict(X)
        return self._label_encoder.inverse_transform(y_pred_encoded)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> Dict[str, float]:
        return {}  # currently disabled intentionally. k-NN does not have inherent feature importance, but we could use permutation importance as a proxy
        if self._fit_X is None or self._fit_y is None:
            return {}
        result = permutation_importance(
            self.model,
            self._fit_X,
            self._fit_y,
            n_repeats=5,
            random_state=42,
            scoring="f1_macro",
        )
        scores = np.maximum(result.importances_mean, 0.0)
        total = float(scores.sum()) or 1.0
        normalized = scores / total
        names = self.feature_names or [f"feature_{i}" for i in range(len(normalized))]
        return {name: float(score) for name, score in zip(names, normalized)}

