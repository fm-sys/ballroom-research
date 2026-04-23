"""
Script to build spectrogram dataset from CSV files with stratified train/val split and holdout test.

Expected input:
    - train_val_csv: CSV file with columns: genre, filename, filepath
    - holdout_test_csv: CSV file with columns: genre, filename, filepath

Output structure:
    <output_dir>/train/<label>/*.png
    <output_dir>/val/<label>/*.png
    <output_dir>/test/<label>/*.png
    <output_dir>/metadata.json
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import hashlib

import spectrogram


def load_train_val_csv(csv_path: str) -> pd.DataFrame:
    """
    Load train/val CSV file.

    Expected columns: genre, filename, filepath

    Args:
        csv_path: Path to CSV file

    Returns:
        DataFrame with train/val data
    """
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} train/val samples from {csv_path}")
    return df


def load_holdout_test_csv(csv_path: str) -> pd.DataFrame:
    """
    Load holdout test CSV file.

    Expected columns: genre, filename, filepath

    Args:
        csv_path: Path to CSV file

    Returns:
        DataFrame with test data
    """
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} holdout test samples from {csv_path}")
    return df


def load_scaling_factors_csv(csv_path: str) -> Dict[str, float]:
    """
    Load scaling factors from CSV file.

    Expected columns: filename, scaling_factor

    Args:
        csv_path: Path to CSV file with scaling factors

    Returns:
        Dictionary mapping filename to scaling factor
    """
    df = pd.read_csv(csv_path)

    # Check if required columns exist
    if 'filename' not in df.columns:
        raise ValueError(f"Required column 'filename' not found in {csv_path}")
    if 'scaling_factor' not in df.columns:
        raise ValueError(f"Required column 'scaling_factor' not found in {csv_path}")

    # Create mapping from filename to scaling factor
    scaling_dict = {}
    for _, row in df.iterrows():
        filename = row['filename']
        scaling_factor = row['scaling_factor']
        scaling_dict[filename] = scaling_factor

    print(f"Loaded {len(scaling_dict)} scaling factors from {csv_path}")
    return scaling_dict


def stratified_split_train_val(df: pd.DataFrame, val_ratio: float = 0.1, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split train/val data into train and validation sets using stratified split.

    Args:
        df: DataFrame with train/val data
        val_ratio: Ratio of validation samples (default: 0.1)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_df, val_df)
    """
    train_df, val_df = train_test_split(
        df,
        test_size=val_ratio,
        random_state=seed,
        stratify=df['genre']
    )

    print(f"Train/Val split:")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Validation samples: {len(val_df)}")

    return train_df, val_df



def compute_file_hash(file_path: Path) -> str:
    """Compute SHA256 hash of file."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for block in iter(lambda: f.read(4096), b''):
            sha256.update(block)
    return sha256.hexdigest()


def process_audio_file(
    audio_path: Path,
    output_dir: Path,
    sr: int,
    duration: float,
    img_size: Tuple[int, int],
    db_min: float,
    fmax: int,
    n_fft: int,
    compute_hash: bool = False
) -> List[Dict]:
    """
    Process a single audio file and save spectrogram (full audio mode only).

    Args:
        audio_path: Path to audio file
        output_dir: Directory to save spectrogram
        sr: Sample rate
        duration: Segment duration in seconds (each segment = img_size[0] pixels wide)
        img_size: Output image size (width, height)
        db_min: Minimum dB for clipping
        fmax: Maximum frequency
        n_fft: FFT window size
        compute_hash: If True, compute SHA256 hash of source files

    Returns:
        List of metadata dicts for generated files
    """
    results = []

    try:
        # Full audio mode: one spectrogram for entire file
        output_file = output_dir / f"{audio_path.stem}.png"
        spectrogram.save_spectrogram(
            audio_file=str(audio_path),
            output_file=str(output_file),
            sr=sr,
            duration=duration,
            img_size=img_size,
            db_min=db_min,
            fmax=fmax,
            n_fft=n_fft,
            offset=0.0,
            full_audio=True
        )

        metadata = {
            'source': str(audio_path),
            'output': str(output_file),
            'offset': 0.0,
            'success': True
        }

        if compute_hash:
            metadata['source_hash'] = compute_file_hash(audio_path)

        results.append(metadata)

        return results

    except Exception as e:
        print(f"ERROR processing {audio_path}: {e}")
        return [{
            'source': str(audio_path),
            'output': str(output_dir / f"{audio_path.stem}.png"),
            'success': False,
            'error': str(e)
        }]


def process_dataset_split(
    df: pd.DataFrame,
    split_name: str,
    output_dir: Path,
    sr: int,
    duration: float,
    img_size: Tuple[int, int],
    db_min: float,
    fmax: int,
    n_fft: int,
    compute_hash: bool,
    scaling_factors: Dict[str, float],
    pbar: tqdm,
    metadata: Dict
) -> None:
    """
    Process a dataset split (train/val/test).

    Args:
        df: DataFrame with split data
        split_name: Name of split ('train', 'val', or 'test')
        output_dir: Base output directory for this split
        sr: Sample rate
        duration: Base duration in seconds
        img_size: Output image size
        db_min: Minimum dB for clipping
        fmax: Maximum frequency
        n_fft: FFT window size
        compute_hash: If True, compute SHA256 hash of source files
        scaling_factors: Dictionary mapping filename to scaling factor
        pbar: Progress bar
        metadata: Metadata dictionary to update
    """
    for _, row in df.iterrows():
        audio_path = Path(row['filepath'])
        label = row['genre']
        filename = row['filename']

        # Calculate scaled duration if scaling factors provided
        if scaling_factors:
            if filename not in scaling_factors:
                raise ValueError(f"Scaling factor requested but no scaling factor found for file: {filename}")
            scaled_duration = duration * scaling_factors[filename]
        else:
            scaled_duration = duration

        file_meta = process_audio_file(
            audio_path, output_dir / label, sr, scaled_duration, img_size,
            db_min, fmax, n_fft, compute_hash
        )
        metadata['files'][split_name][label].extend(file_meta)

        for m in file_meta:
            if m['success']:
                metadata['stats']['success'] += 1
                metadata['stats'][f'{split_name}_spectrograms'] += 1
            else:
                metadata['stats']['errors'] += 1

        pbar.update(1)


def build_dataset(
    train_val_csv: str,
    holdout_test_csv: str,
    output_dir: str,
    val_ratio: float = 0.1,
    sr: int = spectrogram.DEFAULT_SR,
    duration: float = spectrogram.DEFAULT_DURATION,
    img_size: Tuple[int, int] = spectrogram.DEFAULT_IMG_SIZE,
    db_min: float = spectrogram.DEFAULT_DB_MIN,
    fmax: int = spectrogram.DEFAULT_FMAX,
    n_fft: int = spectrogram.DEFAULT_N_FFT,
    seed: int = 42,
    compute_hash: bool = False,
    scaling_factors_csv: str = None,
    test_only: bool = False
):
    """
    Build spectrogram dataset from CSV files with stratified train/val split and holdout test.

    Args:
        train_val_csv: Path to CSV file with train/val data (columns: genre, filename, filepath)
        holdout_test_csv: Path to CSV file with holdout test data (columns: genre, filename, filepath)
        output_dir: Output directory for dataset
        val_ratio: Ratio of validation samples (default: 0.1)
        sr: Sample rate
        duration: Segment duration in seconds (each segment = img_size[0] pixels wide)
        img_size: Output image size (width, height)
        db_min: Minimum dB for clipping
        fmax: Maximum frequency
        n_fft: FFT window size
        seed: Random seed for train/val split
        compute_hash: If True, compute SHA256 hash of source files
        scaling_factors_csv: Optional path to CSV with scaling factors (columns: filename, scaling_factor)
                            If provided, scaling factors will be multiplied with duration per sample
        test_only: If True, only create spectrograms for test split, skip train/val (default: False)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if test_only:
        print("Building TEST-ONLY dataset (skipping train/val)")
    else:
        print("Building dataset from CSV files")
    print(f"Holdout test CSV: {holdout_test_csv}")
    print(f"Output directory: {output_dir}")
    print(f"Segment duration: {duration}s (each segment = {img_size[0]}px wide)")
    print(f"Image size: {img_size}")
    if not test_only:
        print(f"Train/Val CSV: {train_val_csv}")
        print(f"Validation ratio: {val_ratio:.1%}")
    if scaling_factors_csv:
        print(f"Scaling factors CSV: {scaling_factors_csv}")
    print("-" * 60)

    # Load CSV files
    if test_only:
        train_val_df = None
        train_df = None
        val_df = None
    else:
        train_val_df = load_train_val_csv(train_val_csv)
        # Stratified split for train/val
        train_df, val_df = stratified_split_train_val(train_val_df, val_ratio, seed)

    test_df = load_holdout_test_csv(holdout_test_csv)

    # Load scaling factors if provided
    scaling_factors = None
    if scaling_factors_csv:
        scaling_factors = load_scaling_factors_csv(scaling_factors_csv)
        print("-" * 60)

    if not test_only:
        print(f"Holdout test samples: {len(test_df)}")
    else:
        print(f"Test samples: {len(test_df)}")
    print("-" * 60)

    # Create output directory structure
    train_dir = output_path / "train"
    val_dir = output_path / "val"
    test_dir = output_path / "test"

    # Create label subdirectories
    if test_only:
        all_labels = set(test_df['genre'].unique())
    else:
        all_labels = set(train_df['genre'].unique()) | set(val_df['genre'].unique()) | set(test_df['genre'].unique())

    if not test_only:
        for label in all_labels:
            (train_dir / label).mkdir(parents=True, exist_ok=True)
            (val_dir / label).mkdir(parents=True, exist_ok=True)
            (test_dir / label).mkdir(parents=True, exist_ok=True)
    else:
        for label in all_labels:
            (test_dir / label).mkdir(parents=True, exist_ok=True)

    # Initialize metadata
    metadata = {
        'config': {
            'train_val_csv': str(train_val_csv),
            'holdout_test_csv': str(holdout_test_csv),
            'output_dir': str(output_path),
            'val_ratio': val_ratio,
            'seed': seed,
            'sr': sr,
            'duration': duration,
            'img_size': img_size,
            'db_min': db_min,
            'fmax': fmax,
            'n_fft': n_fft,
            'full_audio': True,
            'test_only': test_only,
        },
        'labels': sorted(list(all_labels)),
        'files': {
            'train': {label: [] for label in all_labels},
            'val': {label: [] for label in all_labels},
            'test': {label: [] for label in all_labels}
        },
        'stats': {
            'total_files': len(test_df) if test_only else (len(train_df) + len(val_df) + len(test_df)),
            'train_files': 0 if test_only else len(train_df),
            'val_files': 0 if test_only else len(val_df),
            'test_files': len(test_df),
            'total_spectrograms': 0,
            'train_spectrograms': 0,
            'val_spectrograms': 0,
            'test_spectrograms': 0,
            'success': 0,
            'errors': 0
        }
    }

    total_files = metadata['stats']['total_files']
    print(f"\nProcessing {total_files} audio files...")
    print("-" * 60)

    # Process files
    with tqdm(total=total_files, desc="Processing", unit="files") as pbar:
        if not test_only:
            process_dataset_split(
                train_df, 'train', train_dir, sr, duration, img_size,
                db_min, fmax, n_fft, compute_hash, scaling_factors, pbar, metadata
            )
            process_dataset_split(
                val_df, 'val', val_dir, sr, duration, img_size,
                db_min, fmax, n_fft, compute_hash, scaling_factors, pbar, metadata
            )
        process_dataset_split(
            test_df, 'test', test_dir, sr, duration, img_size,
            db_min, fmax, n_fft, compute_hash, scaling_factors, pbar, metadata
        )

    metadata['stats']['total_spectrograms'] = metadata['stats']['train_spectrograms'] + metadata['stats']['val_spectrograms'] + metadata['stats']['test_spectrograms']

    # Save metadata
    metadata_file = output_path / "metadata.json"
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("-" * 60)
    print("Dataset build complete!")
    print(f"Total audio files processed: {metadata['stats']['total_files']}")
    print(f"  Training files: {metadata['stats']['train_files']}")
    print(f"  Validation files: {metadata['stats']['val_files']}")
    print(f"  Test files: {metadata['stats']['test_files']}")
    print(f"Total spectrograms generated: {metadata['stats']['total_spectrograms']}")
    print(f"  Training spectrograms: {metadata['stats']['train_spectrograms']}")
    print(f"  Validation spectrograms: {metadata['stats']['val_spectrograms']}")
    print(f"  Test spectrograms: {metadata['stats']['test_spectrograms']}")
    print(f"  Success: {metadata['stats']['success']}")
    print(f"  Errors: {metadata['stats']['errors']}")
    print(f"\nMetadata saved to: {metadata_file}")
    print(f"Dataset ready at: {output_path}")


def main():
    # Define default paths
    default_train_val_csv = r"C:\Users\teasc\OneDrive\TU\Bachelorarbeit\src\deeplearning\2025_dataset_features_train_val.csv"
    default_holdout_test_csv = r"C:\Users\teasc\OneDrive\TU\Bachelorarbeit\src\deeplearning\2025_dataset_features_holdout_test.csv"
    default_output_dir = r"C:\Dateien\Informatik\_Bachelorarbeit\Datasets\2025_BallroomEvenMoreExtended\imgs"

    parser = argparse.ArgumentParser(
        description="Build spectrogram dataset from CSV files with stratified train/val split and holdout test"
    )

    parser.add_argument(
        '--train-val-csv',
        type=str,
        default=default_train_val_csv,
        help=f'CSV file with train/val data (columns: genre, filename, filepath) (default: {default_train_val_csv})'
    )

    parser.add_argument(
        '--holdout-test-csv',
        type=str,
        default=default_holdout_test_csv,
        help=f'CSV file with holdout test data (columns: genre, filename, filepath) (default: {default_holdout_test_csv})'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default=default_output_dir,
        help=f'Output directory for the dataset (default: {default_output_dir})'
    )

    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.1,
        help='Ratio of validation samples from train/val set (default: 0.1)'
    )

    parser.add_argument(
        '--sr',
        type=int,
        default=spectrogram.DEFAULT_SR,
        help=f'Sample rate (default: {spectrogram.DEFAULT_SR})'
    )

    parser.add_argument(
        '--duration',
        type=float,
        default=spectrogram.DEFAULT_DURATION,
        help=f'Segment duration in seconds (each segment = img_width pixels) (default: {spectrogram.DEFAULT_DURATION})'
    )

    parser.add_argument(
        '--img-width',
        type=int,
        default=spectrogram.DEFAULT_IMG_SIZE[0],
        help=f'Image width (default: {spectrogram.DEFAULT_IMG_SIZE[0]})'
    )

    parser.add_argument(
        '--img-height',
        type=int,
        default=spectrogram.DEFAULT_IMG_SIZE[1],
        help=f'Image height (default: {spectrogram.DEFAULT_IMG_SIZE[1]})'
    )

    parser.add_argument(
        '--db-min',
        type=float,
        default=spectrogram.DEFAULT_DB_MIN,
        help=f'Minimum dB for clipping (default: {spectrogram.DEFAULT_DB_MIN})'
    )

    parser.add_argument(
        '--fmax',
        type=int,
        default=spectrogram.DEFAULT_FMAX,
        help=f'Maximum frequency (default: {spectrogram.DEFAULT_FMAX})'
    )

    parser.add_argument(
        '--n-fft',
        type=int,
        default=spectrogram.DEFAULT_N_FFT,
        help=f'FFT window size (default: {spectrogram.DEFAULT_N_FFT})'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for train/val split (default: 42)'
    )

    parser.add_argument(
        '--compute-hash',
        action='store_true',
        help='Compute SHA256 hash of source files'
    )

    parser.add_argument(
        '--scaling-factors-csv',
        type=str,
        default=None,
        help='Optional CSV file with scaling factors (columns: filename, scaling_factor). If provided, scaling factors will be multiplied with duration per sample'
    )

    parser.add_argument(
        '--test-only',
        action='store_true',
        help='If set, only create spectrograms for test split, skip train/val'
    )

    args = parser.parse_args()

    build_dataset(
        train_val_csv=args.train_val_csv,
        holdout_test_csv=args.holdout_test_csv,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        sr=args.sr,
        duration=args.duration,
        img_size=(args.img_width, args.img_height),
        db_min=args.db_min,
        fmax=args.fmax,
        n_fft=args.n_fft,
        seed=args.seed,
        compute_hash=args.compute_hash,
        scaling_factors_csv=args.scaling_factors_csv,
        test_only=args.test_only
    )


if __name__ == "__main__":
    main()
