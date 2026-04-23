"""Decision tree model implementation using the shared BaseClassifier API."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

import shap

from base_classifier import BaseClassifier


class DecisionTreeClassifierModel(BaseClassifier):
    """Decision tree classifier with grid-search style CV configuration scan."""

    PARAM_GRID = {
        "max_depth": [9, 10, 11],
        "min_samples_split": [2, 3, 4, 5, 10],
        "min_samples_leaf": [1, 2, 5],
        "criterion": ["gini", "entropy"],
    }

    def __init__(self) -> None:
        super().__init__()
        self.label_encoder = LabelEncoder()
        self.model = DecisionTreeClassifier(random_state=42, criterion="entropy", class_weight="balanced")

    def _set_model_params(self, config: Dict[str, object]) -> None:
        self.model = DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced",
            **config,
        )

    def _train_and_score_fold(
        self, X_fold_train: np.ndarray, y_fold_train: np.ndarray, X_fold_val: np.ndarray, y_fold_val: np.ndarray
    ) -> float:
        y_train_enc = self.label_encoder.fit_transform(y_fold_train)
        y_val_enc = self.label_encoder.transform(y_fold_val)
        self.model.fit(X_fold_train, y_train_enc)
        y_pred = self.model.predict(X_fold_val)
        return float(f1_score(y_val_enc, y_pred, average="macro", zero_division=0))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "DecisionTreeClassifierModel":
        y_encoded = self.label_encoder.fit_transform(y_train)
        self.model.fit(X_train, y_encoded)
        self._X_train = X_train  # Store training data for SHAP
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._X_test = X  # Store test data for SHAP
        y_pred_encoded = self.model.predict(X)
        return self.label_encoder.inverse_transform(y_pred_encoded)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> Dict[str, float]:
        """Feature importance using SHAP values on test data (objective for thesis)."""
        if not hasattr(self, '_X_train') or self._X_train is None:
            return {}

        if not hasattr(self, '_X_test') or self._X_test is None:
            return {}

        # Create background data using kmeans sampling for efficiency
        background = shap.kmeans(self._X_train, 100)

        # Create SHAP explainer with the model's predict_proba function
        explainer = shap.KernelExplainer(
            lambda x: self.model.predict_proba(x),
            background
        )

        # Sample test data for SHAP calculation
        testsamples = shap.sample(self._X_test, 1000, random_state=42)
        
        # Calculate SHAP values for test data (objective evaluation)
        shap_values = explainer.shap_values(testsamples)

        # Aggregate SHAP values across all classes and samples
        global_importance = np.mean(np.abs(shap_values), axis=(0, 2))

        # Normalize to sum to 1
        total = float(global_importance.sum()) or 1.0
        normalized = global_importance / total
        
        names = self.feature_names or [f"feature_{i}" for i in range(len(normalized))]
        return {name: float(score) for name, score in zip(names, normalized)}


