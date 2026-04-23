"""
Compute mean and std values for the spectrogram dataset.

This script calculates the actual normalization parameters (mean and std)
for your spectrogram dataset, which can then be used to replace the
default ImageNet values in the transformation pipeline.

Usage:
    python compute_dataset_statistics.py --dataset_root <path> [--splits split1 split2 ...] [--crop-size 224]

Examples:
    python compute_dataset_statistics.py --dataset_root /path/to/dataset --splits train
    python compute_dataset_statistics.py --dataset_root /path/to/dataset --splits train val
    python compute_dataset_statistics.py --dataset_root /path/to/dataset --splits train val test
    python compute_dataset_statistics.py --dataset_root /path/to/dataset --splits val
"""

import argparse
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms


def compute_dataset_statistics(
    dataset_root: str,
    splits: list = None,
    extensions: tuple = (".png",),
    num_samples: int = None
):
    """
    Compute mean and std values for the dataset.

    Iterates through all images in the specified dataset splits and computes per-channel
    mean and std values across all pixels and all images.

    Args:
        dataset_root: Path to dataset root
        splits: List of dataset splits to analyze (e.g. ['train'], ['train', 'val'], ['test'])
        extensions: Tuple of file extensions to consider
        num_samples: Maximum number of images to process (None = all)

    Returns:
        dict: Contains 'mean', 'std', 'num_images', 'total_pixels'
    """
    if splits is None:
        splits = ["train"]

    dataset_path = Path(dataset_root)

    # Collect all image files from specified split(s)
    image_files = []
    for current_split in splits:
        split_dir = dataset_path / current_split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                for f in class_dir.iterdir():
                    if f.suffix.lower() in extensions and f.is_file():
                        image_files.append(f)

    if not image_files:
        raise ValueError(f"No images found in splits: {splits}")

    # Limit number of samples if specified
    if num_samples is not None:
        image_files = image_files[:num_samples]

    splits_str = "+".join(splits)
    print(f"Processing {len(image_files)} images from '{splits_str}' split(s)...")

    # Collect all pixel values per channel
    # Initialize accumulators for mean and std computation
    channel_sums = np.zeros(3)
    channel_sums_sq = np.zeros(3)
    total_pixels = 0

    # First pass: compute sum and sum of squares
    for img_path in tqdm(image_files, desc="Computing statistics"):
        try:
            img = Image.open(img_path).convert("RGB")

            # Convert to array (shape: H, W, 3) with values in [0, 255]
            img_array = np.array(img).astype(np.float32)  # Shape: (H, W, 3)
            img_array = img_array.transpose(2, 0, 1)  # Shape: (3, H, W)

            h, w = img_array.shape[1], img_array.shape[2]

            # For each channel, compute sum and sum of squares
            for c in range(3):
                channel_sums[c] += np.sum(img_array[c])
                channel_sums_sq[c] += np.sum(img_array[c] ** 2)

            total_pixels += h * w

            img.close()

        except Exception as e:
            print(f"  Error processing {img_path}: {e}")
            continue

    # Compute mean (pixel values are in [0, 255])
    means = channel_sums / (total_pixels * 3)  # Normalize to [0, 255]
    means_normalized = means / 255.0  # Normalize to [0, 1]

    # Compute std
    stds_sq = (channel_sums_sq / (total_pixels * 3)) - (means ** 2)
    stds = np.sqrt(np.maximum(stds_sq, 0))  # Ensure non-negative values
    stds_normalized = stds / 255.0  # Normalize to [0, 1]

    results = {
        'mean': means_normalized.tolist(),
        'std': stds_normalized.tolist(),
        'mean_raw': means.tolist(),
        'std_raw': stds.tolist(),
        'num_images': len(image_files),
        'total_pixels': int(total_pixels),
        'splits': splits,
    }

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compute mean and std values for spectrogram dataset"
    )

    parser.add_argument(
        "--dataset_root",
        type=str,
        default=r"C:\Dateien\Informatik\_Bachelorarbeit\Datasets\2025_BallroomEvenMoreExtended\imgs",
        help="Path to dataset root (containing train/, val/, test/ subdirectories)"
    )

    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val"],
        help="Dataset splits to analyze (default: train). Example: --splits train val, or --splits train val test"
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Maximum number of images to process (default: all)"
    )

    args = parser.parse_args()

    print("="*70)
    print("DATASET STATISTICS COMPUTATION")
    print("="*70)

    results = compute_dataset_statistics(
        dataset_root=args.dataset_root,
        splits=args.splits,
        num_samples=args.num_samples
    )

    print("\n" + "="*70)
    splits_str = "+".join(args.splits)
    print(f"Results for '{splits_str}' split(s):")
    print("="*70)
    print(f"Number of images processed: {results['num_images']}")
    print(f"Total pixels processed: {results['total_pixels']}")
    print()

    print("NORMALIZED to [0, 1] (use these in transforms.Normalize):")
    print("-" * 70)
    print(f"Mean: {results['mean']}")
    print(f"Std:  {results['std']}")
    print()

    print("Python code for transforms.Compose:")
    print("-" * 70)
    mean_str = ", ".join([f"{x:.4f}" for x in results['mean']])
    std_str = ", ".join([f"{x:.4f}" for x in results['std']])
    print(f"transforms.Normalize(mean=[{mean_str}], std=[{std_str}])")
    print()

    print("RAW values [0, 255] (for reference):")
    print("-" * 70)
    print(f"Mean (raw): {results['mean_raw']}")
    print(f"Std (raw):  {results['std_raw']}")
    print()

    print("Comparison with ImageNet defaults:")
    print("-" * 70)
    imagenet_mean = [0.485, 0.486, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    print(f"ImageNet Mean: {imagenet_mean}")
    print(f"ImageNet Std:  {imagenet_std}")
    print()
    print("Your dataset Mean: " + str(results['mean']))
    print("Your dataset Std:  " + str(results['std']))
    print()

    # Calculate differences
    mean_diff = [abs(results['mean'][i] - imagenet_mean[i]) for i in range(3)]
    std_diff = [abs(results['std'][i] - imagenet_std[i]) for i in range(3)]
    print("Absolute differences:")
    print(f"  Mean differences: {[f'{x:.4f}' for x in mean_diff]}")
    print(f"  Std differences:  {[f'{x:.4f}' for x in std_diff]}")

    return results


if __name__ == "__main__":
    main()

