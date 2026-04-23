"""Dataset split utilities for train/validation and hold-out test workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DataSplitter:
    """Split feature CSV files into train/val and hold-out test CSV files."""

    test_size: float = 0.1
    random_state: int = 42
    label_column: str = "genre"

    def split_and_save(
        self,
        input_csv: str,
        train_val_output_csv: str,
        test_output_csv: str,
        test_size: float | None = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        df = pd.read_csv(input_csv)
        if self.label_column not in df.columns:
            raise ValueError(f"Label column '{self.label_column}' not found in input CSV")

        effective_test_size = self.test_size if test_size is None else test_size
        train_val_df, test_df = train_test_split(
            df,
            test_size=effective_test_size,
            random_state=self.random_state,
            stratify=df[self.label_column],
        )

        train_val_path = Path(train_val_output_csv)
        test_path = Path(test_output_csv)
        train_val_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.parent.mkdir(parents=True, exist_ok=True)

        train_val_df.to_csv(train_val_path, index=False)
        test_df.to_csv(test_path, index=False)

        return train_val_df, test_df

    @staticmethod
    def load_train_val(csv_file: str) -> pd.DataFrame:
        return pd.read_csv(csv_file)

    @staticmethod
    def load_test(csv_file: str) -> pd.DataFrame:
        return pd.read_csv(csv_file)

