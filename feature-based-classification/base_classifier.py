"""Common classifier interface used by all model implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import product
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm


class BaseClassifier(ABC):
    """Abstract base classifier for consistent model comparison."""

    PARAM_GRID: Dict[str, List[Any]] = {}

    def __init__(self) -> None:
        self.best_config: Dict[str, object] = {}
        self.best_cv_score: float = float("-inf")
        self.feature_names: List[str] = []

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "BaseClassifier":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def _set_model_params(self, config: Dict[str, object]) -> None:
        """Set model hyperparameters from config dict."""
        raise NotImplementedError

    @abstractmethod
    def _train_and_score_fold(
        self, X_fold_train: np.ndarray, y_fold_train: np.ndarray, X_fold_val: np.ndarray, y_fold_val: np.ndarray
    ) -> float:
        """Train on fold and return validation macro F1 score. Called per fold per config."""
        raise NotImplementedError

    def run_configurations(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cv_splits: int = 10,
        max_configs: int | None = None,
    ) -> Dict[str, object]:
        """Generic CV loop: iterate configs, stratified K-fold per config, track best."""
        skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

        keys = list(self.PARAM_GRID.keys())
        combinations = [dict(zip(keys, values)) for values in product(*[self.PARAM_GRID[k] for k in keys])]
        if max_configs is not None:
            combinations = combinations[:max_configs]

        scores: List[Dict[str, object]] = []
        best_score = float("-inf")
        best_config: Dict[str, object] = {}

        for config in tqdm(combinations, desc="Configs", unit="cfg", leave=False):
            fold_scores = []
            for train_idx, val_idx in skf.split(X_train, y_train):
                self._set_model_params(config)
                fold_score = self._train_and_score_fold(
                    X_train[train_idx], y_train[train_idx], X_train[val_idx], y_train[val_idx]
                )
                fold_scores.append(fold_score)

            mean_score = float(np.mean(fold_scores)) if fold_scores else 0.0
            scores.append({"config": config, "mean_cv_score": mean_score})

            if mean_score > best_score:
                best_score = mean_score
                best_config = config

        self.best_config = best_config
        self.best_cv_score = best_score
        self._set_model_params(best_config)

        return {
            "best_config": best_config,
            "best_cv_score": best_score,
            "all_results": scores,
        }

    def get_best_config(self) -> Dict[str, object]:
        return dict(self.best_config)

    def set_feature_names(self, feature_names: List[str]) -> None:
        self.feature_names = list(feature_names)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray, labels: List[str] | None = None) -> Dict[str, object]:
        y_pred = self.predict(X)
        accuracy = float(accuracy_score(y_true, y_pred))
        balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        report = classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True)
        return {
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "y_pred": y_pred,
            "confusion_matrix": cm,
            "classification_report": report,
        }

