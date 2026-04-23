"""Shared preprocessing utilities for feature-based genre classification."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

BASE_FEATURES = [
    "meter",
    "bpm",
    "onset_density",
    "position_variance",
    "beat_strength",
    "downbeat_strength",
    "onbeat_ratio",
]


def _collect_numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    beat_pos_features = sorted([col for col in df.columns if col.startswith("beat_pos_")])
    return [*BASE_FEATURES, *beat_pos_features]


def clean_feature_dataframe(df: pd.DataFrame, label_column: str = "genre") -> pd.DataFrame:
    """Clean and validate feature dataframe for downstream model training."""
    cleaned = df.copy()

    if "meter" not in cleaned.columns:
        raise ValueError("Required column 'meter' not found in dataframe")
    if label_column not in cleaned.columns:
        raise ValueError(f"Required label column '{label_column}' not found in dataframe")

    numeric_cols = [col for col in _collect_numeric_feature_columns(cleaned) if col in cleaned.columns]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=numeric_cols + [label_column])

    if cleaned.empty:
        raise ValueError("No valid rows left after preprocessing")

    return cleaned


def prepare_features(
    df: pd.DataFrame,
    label_column: str = "genre",
    feature_names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], pd.DataFrame]:
    """Return model-ready arrays and metadata.

    Returns:
        X: Feature matrix
        y: Labels
        feature_names: Feature column names
        genres: Sorted unique class labels
        cleaned_df: Cleaned dataframe after filtering invalid rows
    """
    cleaned = clean_feature_dataframe(df, label_column=label_column)

    if feature_names is None:
        available_features = [col for col in _collect_numeric_feature_columns(cleaned) if col in cleaned.columns]
    else:
        missing = [col for col in feature_names if col not in cleaned.columns]
        if missing:
            raise ValueError(f"Missing expected feature columns: {missing}")
        available_features = list(feature_names)

    X = cleaned[available_features].to_numpy(dtype=float)
    y = cleaned[label_column].to_numpy()
    genres = sorted(cleaned[label_column].unique().tolist())

    return X, y, available_features, genres, cleaned


def load_and_prepare_csv(
    csv_file: str,
    label_column: str = "genre",
    feature_names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], pd.DataFrame]:
    """Load CSV and delegate to prepare_features."""
    df = pd.read_csv(csv_file)
    return prepare_features(df, label_column=label_column, feature_names=feature_names)
