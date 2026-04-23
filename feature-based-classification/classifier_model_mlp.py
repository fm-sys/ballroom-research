"""MLP model implementation using the shared BaseClassifier API."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score

import shap

from base_classifier import BaseClassifier


class MLPClassifierModel(BaseClassifier):
    """MLP classifier with standardized input features and CV configuration scan."""

    PARAM_GRID = {
        "hidden_layer_sizes": [(256,), (128, 64), (256, 128), (512, 256), (256, 128, 64)],
        "alpha": [0.01, 0.05, 0.1],
        "learning_rate_init": [0.005, 0.01, 0.02],
        "max_iter": [300]
    }

    def __init__(self) -> None:
        super().__init__()
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.model = MLPClassifier(random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10)

    def _set_model_params(self, config: Dict[str, object]) -> None:
        self.model = MLPClassifier(
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            **config,
        )

    @staticmethod
    def _fit_with_optional_sample_weight(model: MLPClassifier, X: np.ndarray, y: np.ndarray) -> None:
        sample_weight = compute_sample_weight(class_weight="balanced", y=y)
        try:
            model.fit(X, y, sample_weight=sample_weight)
        except TypeError:
            model.fit(X, y)

    def _train_and_score_fold(
        self, X_fold_train: np.ndarray, y_fold_train: np.ndarray, X_fold_val: np.ndarray, y_fold_val: np.ndarray
    ) -> float:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_fold_train)
        X_val_scaled = scaler.transform(X_fold_val)

        y_train_enc = self.label_encoder.fit_transform(y_fold_train)
        y_val_enc = self.label_encoder.transform(y_fold_val)

        # Use the configured model (already set via _set_model_params)
        self._fit_with_optional_sample_weight(self.model, X_train_scaled, y_train_enc)
        y_pred = self.model.predict(X_val_scaled)
        return float(f1_score(y_val_enc, y_pred, average="macro", zero_division=0))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "MLPClassifierModel":
        y_encoded = self.label_encoder.fit_transform(y_train)
        X_scaled = self.scaler.fit_transform(X_train)
        self._X_train_scaled = X_scaled  # Für SHAP
        self._fit_with_optional_sample_weight(self.model, X_scaled, y_encoded)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        self._X_test_scaled = X_scaled  # Store test data for SHAP
        y_pred_encoded = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(y_pred_encoded)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def get_feature_importance(self) -> Dict[str, float]:
        """Feature importance using SHAP values on test data (objective for thesis).

        Uses KernelExplainer because MLP is not a tree-based model and cannot benefit from
        TreeExplainer's optimization. KernelExplainer works model-agnostically on the
        predict_proba function.
        """
        if not hasattr(self.model, "coefs_"):
            return {}

        if (not hasattr(self, '_X_train_scaled') or self._X_train_scaled is None
                or not hasattr(self, '_X_test_scaled') or self._X_test_scaled is None):
            return {}


        background = shap.kmeans(self._X_train_scaled, 100)

        # Create SHAP explainer with the model's predict_proba function
        explainer = shap.KernelExplainer(
            lambda x: self.model.predict_proba(x),
            background
        )

        testsamples = shap.sample(self._X_test_scaled, 1000, random_state=42)
        # Calculate SHAP values for test data (objective evaluation)
        shap_values = explainer.shap_values(testsamples)

        global_importance = np.mean(np.abs(shap_values), axis=(0, 2))

        total = float(global_importance.sum()) or 1.0
        normalized = global_importance / total
        names = self.feature_names or [f"feature_{i}" for i in range(len(normalized))]
        return {name: float(score) for name, score in zip(names, normalized)}
