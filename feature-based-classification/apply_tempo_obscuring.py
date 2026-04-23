"""
Apply tempo obscuring scaling factors to dataset features.

The scaling factor is calculated as:
    s_i = (40 bars/min / T_i) * r_i
where:
    T_i = annotated tempo of item i
    r_i ~ U(0.25, 2.0) (uniform random)

This effectively scrambles the original tempo information while maintaining
consistency within each sample.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

def calculate_scaling_factors(dataset_csv_path, random_seed=42):
    """
    Calculate individual stochastic scaling factors for each sample.

    Args:
        dataset_csv_path: Path to the original dataset CSV with tempo information
        random_seed: Seed for reproducibility

    Returns:
        DataFrame with columns: id, filename, tempo, scaling_factor, obscured_bpm
    """
    np.random.seed(random_seed)

    # Read the dataset
    df = pd.read_csv(dataset_csv_path)

    # Reference tempo
    reference_tempo = 40  # bars/min

    # Extract id and create filename
    if 'id' in df.columns:
        ids = df['id'].astype(str).values
        filenames = ids + '.mp3'  # Add .mp3 extension to match feature CSVs
    else:
        raise ValueError("id column not found in dataset")

    # Extract BPM (tempo)
    if 'bpm' in df.columns:
        tempos = df['bpm'].values
    else:
        raise ValueError("BPM column not found in dataset")

    # Calculate normalization factor x_i = 40 / T_i
    x_i = reference_tempo / tempos

    # Generate random factors r_i ~ U(0.25, 2.0)
    r_i = np.random.uniform(0.25, 2.0, size=len(tempos))

    # Calculate scaling factor s_i = x_i * r_i
    scaling_factors = x_i * r_i

    # Create result dataframe
    result_df = pd.DataFrame({
        'id': ids,
        'filename': filenames,
        'tempo': tempos,
        'x_i': x_i,
        'r_i': r_i,
        'scaling_factor': scaling_factors
    })

    return result_df


def apply_scaling_to_features(features_csv_path, scaling_factors_df, output_csv_path):
    """
    Apply scaling factors to obscure tempo information in feature CSV.

    The BPM feature is multiplied by the scaling factor to produce obscured BPM.

    Args:
        features_csv_path: Path to the features CSV
        scaling_factors_df: DataFrame with scaling factors
        output_csv_path: Path to save the obscured features CSV
    """
    # Read features
    features_df = pd.read_csv(features_csv_path)

    # Create a copy for obscured version
    obscured_df = features_df.copy()

    # Map scaling factors to features based on filename
    # Create a mapping from filename to scaling factor
    scaling_dict = dict(zip(scaling_factors_df['filename'],
                           scaling_factors_df['scaling_factor']))

    # Apply scaling to BPM column
    if 'bpm' not in obscured_df.columns:
        raise ValueError("BPM column not found in features CSV")

    # Get filenames and apply scaling
    if 'filename' in obscured_df.columns:
        filenames = obscured_df['filename']
    else:
        filenames = obscured_df.iloc[:, 1]  # Usually second column is filename

    scaling_array = filenames.map(scaling_dict)

    # Check for missing mappings
    if scaling_array.isna().any():
        missing_count = scaling_array.isna().sum()
        print(f"Warning: {missing_count} files not found in scaling factors")

    # Apply scaling
    obscured_df['bpm'] = features_df['bpm'] * scaling_array

    # Save obscured dataset
    obscured_df.to_csv(output_csv_path, index=False)
    print(f"Saved obscured features to: {output_csv_path}")

    return obscured_df


def main():
    # Define paths
    base_path = Path(__file__).parent
    dataset_csv = base_path / '2025_dataset.csv'

    # Calculate scaling factors
    print("Calculating scaling factors...")
    scaling_factors_df = calculate_scaling_factors(str(dataset_csv))

    # Save scaling factors
    scaling_csv_path = base_path / '2025_dataset_scaling_factors.csv'
    scaling_factors_df.to_csv(str(scaling_csv_path), index=False)
    print(f"Saved scaling factors to: {scaling_csv_path}")
    print(f"\nScaling factors statistics:")
    print(scaling_factors_df['scaling_factor'].describe())

    # Apply to each feature CSV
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

        print(f"\nProcessing {feature_csv_name}...")

        # Create output path
        output_name = feature_csv_name.replace('.csv', '_obscured.csv')
        output_path = base_path / output_name

        # Apply scaling
        apply_scaling_to_features(
            str(feature_csv_path),
            scaling_factors_df,
            str(output_path)
        )

        print(f"Successfully created {output_name}")


if __name__ == '__main__':
    main()


