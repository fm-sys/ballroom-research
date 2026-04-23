"""
Create zero-tempo versions of the feature datasets.

This removes all tempo information by setting BPM to 0.
"""

import pandas as pd
from pathlib import Path

def create_zero_tempo_dataset(input_csv_path, output_csv_path):
    """
    Create a version of the dataset with BPM set to 0.

    Args:
        input_csv_path: Path to the input features CSV
        output_csv_path: Path to save the zero-tempo features CSV
    """
    # Read features
    df = pd.read_csv(input_csv_path)

    # Set BPM to 0
    df['bpm'] = 0.0

    # Save
    df.to_csv(output_csv_path, index=False)
    print(f"Saved zero-tempo features to: {output_csv_path}")

    return df


def main():
    # Define paths
    base_path = Path(__file__).parent

    # Feature CSVs to process
    feature_csvs = [
        '2025_dataset_features.csv',
        #'2025_dataset_features_train_val.csv',
        #'2025_dataset_features_holdout_test.csv'
    ]

    for feature_csv_name in feature_csvs:
        feature_csv_path = base_path / feature_csv_name

        if not feature_csv_path.exists():
            print(f"Warning: {feature_csv_path} not found, skipping...")
            continue

        print(f"Processing {feature_csv_name}...")

        # Create output path
        output_name = feature_csv_name.replace('.csv', '_zero_tempo.csv')
        output_path = base_path / output_name

        # Create zero-tempo version
        df = create_zero_tempo_dataset(
            str(feature_csv_path),
            str(output_path)
        )

        print(f"Successfully created {output_name}")
        print(f"  BPM values: all set to {df['bpm'].unique()}\n")


if __name__ == '__main__':
    main()

