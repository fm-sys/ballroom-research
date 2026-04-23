import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
# Import grad-cam library
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import shared components from train_model
from train_model import SpectrogramWindowDataset


def analyze_gradcam(
    model_path: str,
    dataset_root: str,
    output_dir: str,
    num_classes: int = 10,
    batch_size: int = 64,
    crop_size: int = 224,
    device: str = None,
    split: str = "test",
    max_samples_per_class: int = None
):
    """
    Perform GradCAM analysis on evaluation dataset using pytorch-grad-cam.

    Generates:
    1. Individual GradCAM heatmaps for each sample
    2. Averaged heatmaps per class

    Args:
        model_path: Path to saved model weights
        dataset_root: Path to dataset root
        output_dir: Directory to save results
        num_classes: Number of classes
        batch_size: Batch size
        crop_size: Crop size
        device: Device to use
        split: Dataset split ('test' or 'val')
        max_samples_per_class: Limit samples per class for faster analysis (None = all)
    """
    # Setup
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from: {model_path}")
    print(f"Using device: {device}")
    print(f"Output directory: {output_path}")

    # Load model
    model = models.densenet121()
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Initialize GradCAM with target layer (features layer for DenseNet)
    target_layers = [model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers, use_cuda=(device.type == "cuda"))

    # Load dataset
    dataset = SpectrogramWindowDataset(
        root=dataset_root,
        split=split,
        crop_width=crop_size,
        crop_height=crop_size,
        eval_mode=True,
        return_path=True
    )

    print(f"\nDataset loaded: {len(dataset)} samples from {split} split")
    print(f"Classes: {list(dataset.class_to_idx.keys())}")

    dataloader = DataLoader(
        dataset,
        batch_size=1,  # Process one sample at a time for detailed tracking
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == "cuda" else False
    )

    # Create directories for individual heatmaps
    individual_dir = output_path / "individual_heatmaps"
    individual_dir.mkdir(exist_ok=True)

    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    # Storage for aggregation
    class_heatmaps = defaultdict(list)  # class -> list of heatmaps
    class_correct = defaultdict(int)  # class -> count of correct predictions
    class_total = defaultdict(int)  # class -> total predictions per class

    results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "model_path": str(model_path),
            "dataset_root": str(dataset_root),
            "split": split,
            "num_samples": len(dataset),
            "method": "pytorch-grad-cam"
        },
        "individual_samples": []
    }

    samples_per_class = defaultdict(int)

    print(f"\nGenerating GradCAM heatmaps...")

    for batch_idx, (images, labels, file_paths) in enumerate(tqdm(dataloader, total=len(dataloader))):
        # Skip if we've reached max samples per class
        label_item = labels.item()
        class_name = idx_to_class[label_item]

        if max_samples_per_class is not None:
            if samples_per_class[class_name] >= max_samples_per_class:
                continue
            samples_per_class[class_name] += 1

        images = images.to(device)

        # Generate GradCAM heatmap
        targets = [ClassifierOutputTarget(label_item)]
        grayscale_cam = cam(input_tensor=images, targets=targets)
        # grayscale_cam is (batch_size, height, width) in range [0, 1]
        heatmap = grayscale_cam[0]  # Get first (and only) batch item

        # Get model prediction
        with torch.no_grad():
            output = model(images)
            predicted_class = output.argmax(dim=1).item()

        # Track per-class heatmaps
        class_heatmaps[class_name].append(heatmap)
        class_total[class_name] += 1
        if predicted_class == label_item:
            class_correct[class_name] += 1

        # Save individual heatmap
        file_path = Path(file_paths[0])
        relative_path = file_path.relative_to(Path(dataset_root) / split)
        sample_output_dir = individual_dir / relative_path.parent
        sample_output_dir.mkdir(parents=True, exist_ok=True)

        heatmap_file = sample_output_dir / f"{relative_path.stem}_gradcam.png"
        heatmap_overlay_file = sample_output_dir / f"{relative_path.stem}_gradcam_overlay.png"

        # Save raw heatmap (grayscale)
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        cv2.imwrite(str(heatmap_file), heatmap_uint8)

        # Save overlay with original image (using center crop)
        img_cv = cv2.imread(str(file_path))
        if img_cv is None:
            raise ValueError(f"Could not read image: {file_path}")
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        h_img, w_img, _ = img_cv.shape
        if h_img != crop_size:
            raise ValueError(f"Image height {h_img} does not match {crop_size}")

        # Pad width if necessary
        if w_img < crop_size:
            pad_right = crop_size - w_img
            img_cv = cv2.copyMakeBorder(img_cv, 0, 0, 0, pad_right, cv2.BORDER_CONSTANT, value=0)
            w_img = crop_size

        # Center crop
        x = (w_img - crop_size) // 2
        crop_cv = img_cv[0:crop_size, x:x + crop_size]
        crop_cv = cv2.cvtColor(crop_cv, cv2.COLOR_RGB2BGR)

        # Create overlay: blend heatmap with image
        heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlaid = cv2.addWeighted(crop_cv, 0.6, heatmap_color, 0.4, 0)
        cv2.imwrite(str(heatmap_overlay_file), overlaid)

        # Record sample result
        results["individual_samples"].append({
            "file_path": str(file_path),
            "class": class_name,
            "predicted_class": idx_to_class[predicted_class],
            "correct": predicted_class == label_item,
            "heatmap_file": str(heatmap_file),
            "overlay_file": str(heatmap_overlay_file)
        })

    print(f"\nProcessed {len(results['individual_samples'])} samples")

    # Generate averaged heatmaps per class
    print(f"\nGenerating averaged heatmaps per class...")

    averaged_dir = output_path / "averaged_heatmaps"
    averaged_dir.mkdir(exist_ok=True)

    results["per_class_summary"] = {}

    for class_name in sorted(class_heatmaps.keys()):
        heatmaps_list = class_heatmaps[class_name]

        if len(heatmaps_list) == 0:
            continue

        # Average heatmaps
        stacked = np.stack(heatmaps_list, axis=0)
        avg_heatmap = stacked.mean(axis=0)

        # Normalize to [0, 1]
        hm_min = avg_heatmap.min()
        hm_max = avg_heatmap.max()
        if hm_max > hm_min:
            avg_heatmap = (avg_heatmap - hm_min) / (hm_max - hm_min)

        # Save averaged heatmap
        avg_heatmap_file = averaged_dir / f"{class_name}_averaged_heatmap.png"
        avg_heatmap_uint8 = (avg_heatmap * 255).astype(np.uint8)
        cv2.imwrite(str(avg_heatmap_file), avg_heatmap_uint8)

        # Save colormap version
        avg_heatmap_color_file = averaged_dir / f"{class_name}_averaged_heatmap_colormap.png"
        heatmap_color = cv2.applyColorMap(avg_heatmap_uint8, cv2.COLORMAP_JET)
        cv2.imwrite(str(avg_heatmap_color_file), heatmap_color)

        # Record summary
        accuracy = 100 * class_correct[class_name] / class_total[class_name] if class_total[class_name] > 0 else 0
        results["per_class_summary"][class_name] = {
            "num_samples": len(heatmaps_list),
            "correct_predictions": class_correct[class_name],
            "total_predictions": class_total[class_name],
            "accuracy_percent": round(accuracy, 2),
            "averaged_heatmap_file": str(avg_heatmap_file),
            "averaged_heatmap_colormap_file": str(avg_heatmap_color_file)
        }

        print(f"  {class_name}: {len(heatmaps_list)} samples, Accuracy: {accuracy:.2f}%")

    # Save results JSON
    results_file = output_path / "gradcam_analysis_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"GradCAM analysis complete!")
    print(f"Individual heatmaps saved to: {individual_dir}")
    print(f"Averaged heatmaps saved to: {averaged_dir}")
    print(f"Results saved to: {results_file}")
    print(f"{'='*70}")

    return results


def main():
    parser = argparse.ArgumentParser(description="GradCAM analysis of DenseNet-121 model")

    parser.add_argument(
        "model_path",
        type=str,
        help="Path to saved model weights (.pth file)"
    )

    parser.add_argument(
        "dataset_root",
        type=str,
        help="Path to dataset root (containing test/ or val/ subdirectories)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for GradCAM visualizations (default: ./gradcam-<timestamp>)"
    )

    parser.add_argument(
        "--num-classes",
        type=int,
        default=10,
        help="Number of classes (default: 10)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size (default: 64)"
    )

    parser.add_argument(
        "--crop-size",
        type=int,
        default=224,
        help="Crop size (default: 224)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (default: auto-detect)"
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val"],
        help="Dataset split to analyze (default: test)"
    )

    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=None,
        help="Maximum samples per class to analyze (None = all)"
    )

    args = parser.parse_args()

    # Default output directory: timestamp subfolder in model's parent directory
    if args.output_dir is None:
        model_path_obj = Path(args.model_path)
        model_parent = model_path_obj.parent
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M')
        args.output_dir = str(model_parent / f"gradcam-{timestamp}")

    analyze_gradcam(
        model_path=args.model_path,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        device=args.device,
        split=args.split,
        max_samples_per_class=args.max_samples_per_class
    )


if __name__ == "__main__":
    main()

