import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image, ImageOps
from torch import optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from rtpt import RTPT
from sklearn.metrics import f1_score, confusion_matrix, balanced_accuracy_score

# ===== GLOBAL NORMALIZATION CONSTANTS =====
# Dataset-specific normalization parameters (computed from training data, train+val split)
NORMALIZE_MEAN = [0.155, 0.155, 0.155]
NORMALIZE_STD = [0.192, 0.192, 0.192]

# Default transform for spectrogram images
DEFAULT_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
])

class SpectrogramWindowDataset(Dataset):
    """
    Dataset for loading pre-computed spectrogram images with random/deterministic horizontal crops.

    Expected structure:
        dataset_root/train/<class>/*.png
        dataset_root/val/<class>/*.png

    For training: Creates random crops on-the-fly for each access (implicit augmentation)
    For validation: Pre-computes all sliding windows with 50% overlap for complete coverage
    """
    def __init__(
        self,
        root: str,
        split: str = "train",
        crop_width: int = 224,
        crop_height: int = 224,
        eval_mode: bool = False,
        extensions: tuple = (".png",),
        return_path: bool = False
    ):
        self.root = Path(root)
        self.split = split
        self.crop_w = crop_width
        self.crop_h = crop_height
        self.eval_mode = eval_mode
        self.extensions = extensions
        self.return_path = return_path

        # Use global default transform
        self.transform = DEFAULT_TRANSFORM

        self.items = []  # For training: (file_path, label), For validation: (file_path, label, x_offset)
        self.class_to_idx = {}
        self._build_index()

    def _build_index(self):
        """Scan directory and build file index with class labels."""
        split_dir = self.root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        classes = sorted([p.name for p in split_dir.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        if self.eval_mode:
            # Validation: pre-compute all sliding window positions (50% overlap)
            total_windows = 0
            for cls in classes:
                cls_dir = split_dir / cls
                for f in cls_dir.iterdir():
                    if f.suffix.lower() in self.extensions and f.is_file():
                        # Load image to get width
                        img = Image.open(f)
                        w, h = img.size
                        img.close()

                        if h != self.crop_h:
                            raise ValueError(
                                f"Image {f.name} height {h} does not match expected crop height {self.crop_h}. "
                                f"Please regenerate spectrograms with correct height."
                            )

                        # Calculate sliding windows with 50% overlap
                        stride = self.crop_w // 2  # 50% overlap
                        x = 0
                        while x + self.crop_w <= w:
                            self.items.append((f, self.class_to_idx[cls], x))
                            x += stride
                            total_windows += 1

            print(f"Found {total_windows} validation windows (50% overlap) from {len(classes)} classes")
        else:
            # Training: just store file paths, create random crops on-the-fly
            for cls in classes:
                cls_dir = split_dir / cls
                for f in cls_dir.iterdir():
                    if f.suffix.lower() in self.extensions and f.is_file():
                        self.items.append((f, self.class_to_idx[cls]))

            print(f"Found {len(self.items)} training images in {len(classes)} classes (random crops per epoch)")

        if not self.items:
            raise ValueError(f"No images found in {split_dir}")

    def _ensure_height_and_pad(self, img: Image.Image) -> Image.Image:
        """Ensure correct height and pad width if necessary."""
        w, h = img.size
        if h != self.crop_h:
            raise ValueError(
                f"Image height {h} does not match expected crop height {self.crop_h}. "
                f"Please regenerate spectrograms with correct height."
            )
        if w < self.crop_w:
            pad_right = self.crop_w - w
            img = ImageOps.expand(img, border=(0, 0, pad_right, 0), fill=0)
        return img

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        if self.eval_mode:
            # Validation: use pre-computed sliding window position
            path, label, x = self.items[idx]
            img = Image.open(path).convert("RGB")
            img = self._ensure_height_and_pad(img)
            crop = img.crop((x, 0, x + self.crop_w, self.crop_h))
        else:
            # Training: create random crop on-the-fly
            path, label = self.items[idx]
            img = Image.open(path).convert("RGB")
            img = self._ensure_height_and_pad(img)
            w, h = img.size

            # Random horizontal position
            x = random.randint(0, max(0, w - self.crop_w))
            crop = img.crop((x, 0, x + self.crop_w, self.crop_h))

        crop = self.transform(crop)

        if self.return_path:
            return crop, label, str(path)
        else:
            return crop, label


def predict_single_image(
    model_path: str,
    image_path: str,
    num_classes: int = 10,
    crop_size: int = 224,
    device: str = None,
    class_names: list = None
):
    """
    Predict the class of a single spectrogram image.

    Args:
        model_path: Path to saved model weights
        image_path: Path to spectrogram image file
        num_classes: Number of classes
        crop_size: Crop size (height and width)
        device: Device to use ('cuda' or 'cpu'), auto-detected if None
        class_names: List of class names in order, or None to use indices

    Returns:
        dict: Prediction results with 'class_idx', 'class_name', 'confidence', and 'probabilities'
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # Load model
    model = models.densenet121()
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Define transform (same as training)
    transform = DEFAULT_TRANSFORM

    # Load and preprocess image
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    # Ensure correct height
    if h != crop_size:
        raise ValueError(
            f"Image height {h} does not match expected crop height {crop_size}. "
            f"Please regenerate spectrogram with correct height."
        )

    # Pad width if necessary
    if w < crop_size:
        pad_right = crop_size - w
        img = ImageOps.expand(img, border=(0, 0, pad_right, 0), fill=0)
        w = crop_size

    # Use center crop for prediction
    x = (w - crop_size) // 2
    crop = img.crop((x, 0, x + crop_size, crop_size))

    # Transform and add batch dimension
    img_tensor = transform(crop).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    # Prepare results
    class_idx = predicted.item()
    confidence_val = confidence.item()
    probs = probabilities.cpu().numpy()[0]

    result = {
        'class_idx': class_idx,
        'class_name': class_names[class_idx] if class_names else str(class_idx),
        'confidence': confidence_val,
        'probabilities': {
            (class_names[i] if class_names else str(i)): float(probs[i])
            for i in range(num_classes)
        }
    }

    return result


def predict_single_image_average(
    model_path: str,
    image_path: str,
    num_classes: int = 10,
    crop_size: int = 224,
    device: str = None,
    class_names: list = None,
    overlap: float = 0.5
):
    """
    Predict the class of a single spectrogram image using sliding window averaging.

    This method creates multiple crops with overlap and averages their predictions,
    similar to the validation approach.

    Args:
        model_path: Path to saved model weights
        image_path: Path to spectrogram image file
        num_classes: Number of classes
        crop_size: Crop size (height and width)
        device: Device to use ('cuda' or 'cpu'), auto-detected if None
        class_names: List of class names in order, or None to use indices
        overlap: Overlap ratio for sliding window (default: 0.5)

    Returns:
        dict: Prediction results with 'class_idx', 'class_name', 'confidence', and 'probabilities'
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # Load model
    model = models.densenet121()
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Define transform (same as training)
    transform = DEFAULT_TRANSFORM

    # Load and preprocess image
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    # Ensure correct height
    if h != crop_size:
        raise ValueError(
            f"Image height {h} does not match expected crop height {crop_size}. "
            f"Please regenerate spectrogram with correct height."
        )

    # Pad width if necessary
    if w < crop_size:
        pad_right = crop_size - w
        img = ImageOps.expand(img, border=(0, 0, pad_right, 0), fill=0)
        w = crop_size

    # Create sliding windows
    stride = int(crop_size * (1 - overlap))
    crops = []
    x = 0
    while x + crop_size <= w:
        crop = img.crop((x, 0, x + crop_size, crop_size))
        crops.append(transform(crop))
        x += stride

    # If no crops were created (edge case), use single center crop
    if not crops:
        x = (w - crop_size) // 2
        crop = img.crop((x, 0, x + crop_size, crop_size))
        crops.append(transform(crop))

    # Stack all crops into a batch
    batch = torch.stack(crops).to(device)

    # Predict on all crops
    with torch.no_grad():
        outputs = model(batch)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)

    # Average probabilities across all windows
    avg_probs = probabilities.mean(dim=0)
    confidence, predicted = torch.max(avg_probs, 0)

    # Prepare results
    class_idx = predicted.item()
    confidence_val = confidence.item()
    probs = avg_probs.cpu().numpy()

    result = {
        'class_idx': class_idx,
        'class_name': class_names[class_idx] if class_names else str(class_idx),
        'confidence': confidence_val,
        'probabilities': {
            (class_names[i] if class_names else str(i)): float(probs[i])
            for i in range(num_classes)
        },
        'num_windows': len(crops)
    }

    return result


def compute_class_weights(dataset: SpectrogramWindowDataset, num_classes: int, device = None) -> torch.Tensor:
    """
    Compute balanced class weights based on class frequency.

    Uses the formula: weight[c] = 1 / (frequency[c] * num_classes)
    This gives more weight to underrepresented classes.

    Args:
        dataset: Training dataset
        num_classes: Number of classes
        device: Device to move tensor to

    Returns:
        Tensor of shape (num_classes,) with class weights
    """

    # Count samples per class
    class_counts = torch.zeros(num_classes)
    for _, label in dataset.items:
        class_counts[label] += 1

    # Compute weights: inverse of class frequency
    total_samples = class_counts.sum()
    class_weights = total_samples / (num_classes * class_counts)

    # Normalize weights to have mean of 1
    class_weights = class_weights / class_weights.mean()

    return class_weights.to(device)


def train_model(
    dataset_root: str,
    num_classes: int = 10,
    batch_size: int = 64,
    num_epochs: int = 10,
    learning_rate: float = 0.001,
    crop_size: int = 224,
    model_save_path: str = "finetuned_densenet121_ballroom.pth",
    device: str = None,
    use_class_weights: bool = False,
    seed: int = 42,
    early_stopping_patience: int = 10,
    pretrained: bool = True
):
    """
    Train DenseNet-121 on spectrogram dataset.

    Args:
        dataset_root: Path to dataset root containing train/ and val/ subdirectories
        num_classes: Number of dance style classes
        batch_size: Batch size for training
        num_epochs: Number of training epochs
        learning_rate: Initial learning rate
        crop_size: Size for square crop (width and height)
        model_save_path: Path to save trained model
        device: Device to use ('cuda' or 'cpu'), auto-detected if None
        use_class_weights: If True, use class weights to balance loss (useful for imbalanced datasets)
        seed: Random seed for reproducibility (default: 42)
        early_stopping_patience: Stop training if no improvement for N epochs (default: 10)
        pretrained: If True, use ImageNet pre-trained weights (default: True). Set to False to train from scratch.
    """
    # Set all random seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    print(f"Using random seed: {seed}")

    # Setup device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    print(f"Using device: {device}")
    print(f"Dataset root: {dataset_root}")
    print(f"Number of classes: {num_classes}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Crop size: {crop_size}x{crop_size}")
    print(f"Pretrained weights: {'ImageNet (IMAGENET1K_V1)' if pretrained else 'No (training from scratch)'}")
    print("-" * 60)

    # Create output directory
    output_dir = Path(model_save_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset with random crops for training, center crops for validation
    trainset = SpectrogramWindowDataset(
        root=dataset_root,
        split="train",
        crop_width=crop_size,
        crop_height=crop_size,
        eval_mode=False  # Random crops
    )

    valset = SpectrogramWindowDataset(
        root=dataset_root,
        split="val",
        crop_width=crop_size,
        crop_height=crop_size,
        eval_mode=True  # Deterministic center crops
    )

    trainloader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if device.type == "cuda" else False
    )

    valloader = DataLoader(
        valset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if device.type == "cuda" else False
    )

    print(f"Training samples: {len(trainset)}")
    print(f"Validation samples: {len(valset)}")
    print(f"Classes: {[c for c, _ in sorted(trainset.class_to_idx.items(), key=lambda x: x[1])]}")
    print("-" * 60)

    # Load pre-trained DenseNet-121 and modify classifier
    if pretrained:
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    else:
        model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model = model.to(device)

    # Define loss function with optional class weights
    if use_class_weights:
        class_weights = compute_class_weights(trainset, num_classes, device)
        print(f"Using class weights: {class_weights}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # setup RTPT
    rtpt = RTPT(name_initials='FM', experiment_name='TrainingBallroomClassification', max_iterations=num_epochs)
    rtpt.start()
    rtpt.step()

    # Initialize training statistics
    training_stats = {
        'config': {
            'dataset_root': dataset_root,
            'num_classes': num_classes,
            'batch_size': batch_size,
            'num_epochs': num_epochs,
            'learning_rate': learning_rate,
            'crop_size': crop_size,
            'use_class_weights': use_class_weights,
            'seed': seed,
            'early_stopping_patience': early_stopping_patience,
            'pretrained': pretrained,
            'device': str(device)
        },
        'epochs': []
    }

    # Training loop
    best_val_f1 = 0.0  # Now tracks best F1 score instead of accuracy
    epochs_without_improvement = 0  # Counter for early stopping

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        # tqdm progress bar for training
        with tqdm(total=len(trainloader), desc=f"Epoch [{epoch+1}/{num_epochs}] - Training", unit="batch") as pbar:
            for images, labels in trainloader:
                images, labels = images.to(device), labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                # Update progress bar
                pbar.set_postfix(loss=running_loss / (pbar.n + 1), acc=100 * correct / total)
                pbar.update()

        train_loss = running_loss / len(trainloader)
        train_acc = 100 * correct / total

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_all_labels = []
        val_all_preds = []

        # tqdm progress bar for validation
        with tqdm(total=len(valloader), desc=f"Epoch [{epoch+1}/{num_epochs}] - Validation", unit="batch") as pbar:
            with torch.no_grad():
                for images, labels in valloader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

                    # Collect labels and predictions for F1 calculation
                    val_all_labels.extend(labels.cpu().numpy())
                    val_all_preds.extend(predicted.cpu().numpy())

                    # Update progress bar
                    pbar.set_postfix(loss=val_loss / (pbar.n + 1), acc=100 * val_correct / val_total)
                    pbar.update()

        val_loss = val_loss / len(valloader)
        val_acc = 100 * val_correct / val_total
        val_f1 = f1_score(val_all_labels, val_all_preds, average='macro', zero_division=0)

        # Step scheduler
        scheduler.step()

        rtpt.step(subtitle=f"val_f1={val_f1:.4f}")

        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val F1 (macro): {val_f1:.4f}")

        # Save best model based on macro F1 score
        is_new_best = val_f1 > best_val_f1
        if is_new_best:
            best_val_f1 = val_f1
            epochs_without_improvement = 0
            # Extract base name and extension
            model_filename = f"model_epoch_{epoch+1}.pth"
            model_path = output_dir / model_filename
            torch.save(model.state_dict(), str(model_path))
            print(f"  → Best model saved! (Val F1: {val_f1:.4f}) → {model_filename}")
        else:
            epochs_without_improvement += 1
            print(f"  → No improvement. Epochs without improvement: {epochs_without_improvement}/{early_stopping_patience}")

        # Record epoch statistics
        epoch_stats = {
            'epoch': epoch + 1,
            'train_loss': float(train_loss),
            'train_acc': float(train_acc),
            'val_loss': float(val_loss),
            'val_acc': float(val_acc),
            'val_f1_macro': float(val_f1),
            'is_new_best': is_new_best,
            'epochs_without_improvement': epochs_without_improvement
        }
        training_stats['epochs'].append(epoch_stats)
        training_stats['best_val_f1'] = float(best_val_f1)

        # Save training statistics to JSON after each epoch (allows tracking progress during early interruption)
        stats_file = output_dir / "training_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(training_stats, f, indent=2, ensure_ascii=False)

        # Early stopping check
        if epochs_without_improvement >= early_stopping_patience:
            print("-" * 60)
            print(f'Early stopping triggered! No improvement for {early_stopping_patience} epochs.')
            print(f'Training stopped at epoch {epoch+1}/{num_epochs}')
            break

    print("-" * 60)
    print('Training complete!')
    print(f'Best validation F1 (macro): {best_val_f1:.4f}')
    print(f'Models saved to: {output_dir}')
    print(f'Training statistics saved to: {stats_file}')


def evaluate_model(
    model_path: str,
    dataset_root: str,
    num_classes: int = 10,
    batch_size: int = 64,
    crop_size: int = 224,
    device: str = None,
    split: str = "test",
    output_json: str = None
):
    """
    Comprehensive evaluation: Segment-level and Track-level analysis in one pass.

    Performs both segment-level and track-level evaluation with majority vote aggregation,
    and logs results to JSON file with general and per-class metrics.

    Args:
        model_path: Path to saved model weights
        dataset_root: Path to dataset root
        num_classes: Number of classes
        batch_size: Batch size for evaluation
        crop_size: Crop size
        device: Device to use
        split: Dataset split to evaluate ('test' or 'val'), default: 'test'
        output_json: Path to save JSON results (default: model_path directory)
    """
    from collections import Counter

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    print(f"Loading model from: {model_path}")
    print(f"Using device: {device}")
    print(f"Performing COMPREHENSIVE evaluation on: {split} split (Segment-Level + Track-Level)")

    # Load model
    model = models.densenet121()
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Load evaluation dataset
    evalset = SpectrogramWindowDataset(
        root=dataset_root,
        split=split,
        crop_width=crop_size,
        crop_height=crop_size,
        eval_mode=True
    )

    evalloader = DataLoader(
        evalset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if device.type == "cuda" else False
    )

    # Initialize tracking variables
    idx_to_class = {v: k for k, v in evalset.class_to_idx.items()}
    segment_to_track = {}  # Map from segment index to track file path

    # Build segment to track mapping
    for idx, item in enumerate(evalset.items):
        file_path = item[0]  # file_path is the first element
        segment_to_track[idx] = file_path

    # SEGMENT-LEVEL metrics
    segment_correct = 0
    segment_total = 0
    segment_class_correct = {cls: 0 for cls in evalset.class_to_idx.keys()}
    segment_class_total = {cls: 0 for cls in evalset.class_to_idx.keys()}
    all_segment_labels = []
    all_segment_preds = []

    # TRACK-LEVEL metrics
    track_predictions = {}  # Key: (file_path, true_label), Value: list of predictions

    segment_idx = 0
    with torch.no_grad():
        for images, labels in evalloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = torch.max(probabilities, 1)

            for label, pred in zip(labels, predicted):
                label_item = label.item()
                pred_item = pred.item()

                # ===== SEGMENT-LEVEL METRICS =====
                segment_total += 1
                if pred_item == label_item:
                    segment_correct += 1

                class_name = idx_to_class[label_item]
                segment_class_total[class_name] += 1
                if pred_item == label_item:
                    segment_class_correct[class_name] += 1

                all_segment_labels.append(label_item)
                all_segment_preds.append(pred_item)

                # ===== TRACK-LEVEL METRICS =====
                file_path = segment_to_track[segment_idx]
                track_key = (str(file_path), label_item)

                if track_key not in track_predictions:
                    track_predictions[track_key] = []
                track_predictions[track_key].append(pred_item)

                segment_idx += 1

    # ===== AGGREGATE TRACK-LEVEL RESULTS =====
    track_correct = 0
    track_total = 0
    track_class_correct = {cls: 0 for cls in evalset.class_to_idx.keys()}
    track_class_total = {cls: 0 for cls in evalset.class_to_idx.keys()}
    all_track_labels = []
    all_track_preds = []

    for (file_path, true_label), predictions in track_predictions.items():
        # Majority vote
        vote_counts = Counter(predictions)
        majority_pred = vote_counts.most_common(1)[0][0]

        track_total += 1
        if majority_pred == true_label:
            track_correct += 1

        class_name = idx_to_class[true_label]
        track_class_total[class_name] += 1
        if majority_pred == true_label:
            track_class_correct[class_name] += 1

        all_track_labels.append(true_label)
        all_track_preds.append(majority_pred)

    # ===== CALCULATE F1 SCORES =====
    segment_macro_f1 = f1_score(all_segment_labels, all_segment_preds, average='macro', zero_division=0)
    segment_per_class_f1 = f1_score(all_segment_labels, all_segment_preds, average=None, zero_division=0)

    track_macro_f1 = f1_score(all_track_labels, all_track_preds, average='macro', zero_division=0)
    track_per_class_f1 = f1_score(all_track_labels, all_track_preds, average=None, zero_division=0)

    # ===== CALCULATE BALANCED ACCURACY =====
    segment_balanced_acc = balanced_accuracy_score(all_segment_labels, all_segment_preds)
    track_balanced_acc = balanced_accuracy_score(all_track_labels, all_track_preds)

    # ===== COMPUTE CONFUSION MATRICES =====
    class_names_list = sorted(evalset.class_to_idx.keys())
    segment_cm = confusion_matrix(all_segment_labels, all_segment_preds, labels=list(range(num_classes)))
    track_cm = confusion_matrix(all_track_labels, all_track_preds, labels=list(range(num_classes)))

    # ===== PRINT CONSOLE OUTPUT =====
    print("\n" + "="*70)
    print(f"SEGMENT-LEVEL RESULTS ({split} split)")
    print("="*70)
    print(f'Overall Accuracy: {100 * segment_correct / segment_total:.2f}%')
    print(f'Balanced Accuracy: {100 * segment_balanced_acc:.2f}%')
    print(f'Macro F1 Score: {segment_macro_f1:.6f}')
    print(f'Total segments: {segment_total}')
    print("\nPer-class Accuracy and F1:")
    for cls_idx, cls in enumerate(sorted(segment_class_correct.keys())):
        acc = 100 * segment_class_correct[cls] / segment_class_total[cls] if segment_class_total[cls] > 0 else 0
        f1 = segment_per_class_f1[list(evalset.class_to_idx.keys()).index(cls)]
        print(f"  {cls}: Acc={acc:.2f}% ({segment_class_correct[cls]}/{segment_class_total[cls]}), F1={f1:.6f}")

    print("\n" + "="*70)
    print(f"TRACK-LEVEL RESULTS ({split} split, Majority Vote)")
    print("="*70)
    print(f'Overall Accuracy: {100 * track_correct / track_total:.2f}%')
    print(f'Balanced Accuracy: {100 * track_balanced_acc:.2f}%')
    print(f'Macro F1 Score: {track_macro_f1:.6f}')
    print(f'Total tracks: {track_total}')
    print("\nPer-class Accuracy and F1:")
    for cls_idx, cls in enumerate(sorted(track_class_correct.keys())):
        acc = 100 * track_class_correct[cls] / track_class_total[cls] if track_class_total[cls] > 0 else 0
        f1 = track_per_class_f1[list(evalset.class_to_idx.keys()).index(cls)]
        print(f"  {cls}: Acc={acc:.2f}% ({track_class_correct[cls]}/{track_class_total[cls]}), F1={f1:.6f}")

    print("\n" + "="*70)

    # ===== BUILD JSON RESULTS =====
    results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "model_path": str(model_path),
            "dataset_root": str(dataset_root),
            "split": split
        },
        "segment_level": {
            "overall": {
                "total_segments": segment_total,
                "correct": segment_correct,
                "accuracy_percent": round(100 * segment_correct / segment_total, 4),
                "balanced_accuracy_percent": round(100 * segment_balanced_acc, 4),
                "macro_f1": round(float(segment_macro_f1), 6)
            },
            "per_class": {}
        },
        "track_level": {
            "overall": {
                "total_tracks": track_total,
                "correct": track_correct,
                "accuracy_percent": round(100 * track_correct / track_total, 4),
                "balanced_accuracy_percent": round(100 * track_balanced_acc, 4),
                "macro_f1": round(float(track_macro_f1), 6)
            },
            "per_class": {}
        }
    }

    # Add per-class metrics for segment-level
    for cls_idx, cls in enumerate(sorted(segment_class_correct.keys())):
        acc = round(100 * segment_class_correct[cls] / segment_class_total[cls], 2) if segment_class_total[cls] > 0 else 0
        f1 = round(float(segment_per_class_f1[list(evalset.class_to_idx.keys()).index(cls)]), 6)
        results["segment_level"]["per_class"][cls] = {
            "total": segment_class_total[cls],
            "correct": segment_class_correct[cls],
            "accuracy_percent": acc,
            "f1_score": f1
        }

    # Add per-class metrics for track-level
    for cls_idx, cls in enumerate(sorted(track_class_correct.keys())):
        acc = round(100 * track_class_correct[cls] / track_class_total[cls], 2) if track_class_total[cls] > 0 else 0
        f1 = round(float(track_per_class_f1[list(evalset.class_to_idx.keys()).index(cls)]), 6)
        results["track_level"]["per_class"][cls] = {
            "total": track_class_total[cls],
            "correct": track_class_correct[cls],
            "accuracy_percent": acc,
            "f1_score": f1
        }

    # ===== SAVE JSON RESULTS =====
    if output_json is None:
        model_dir = Path(model_path).parent
        output_json = model_dir / f"evaluation_results_{split}_{Path(model_path).stem}.json"
    else:
        output_json = Path(output_json)

    output_json.parent.mkdir(parents=True, exist_ok=True)

    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_json}")

    # ===== SAVE CONFUSION MATRICES AS CSV =====
    # Prepare confusion matrices with class names as headers and indices
    import pandas as pd

    # Segment-level confusion matrix
    segment_cm_df = pd.DataFrame(
        segment_cm,
        index=[f"True: {cls}" for cls in class_names_list],
        columns=[f"Pred: {cls}" for cls in class_names_list]
    )
    segment_cm_csv = output_json.parent / f"confusion_matrix_segment_{split}_{Path(model_path).stem}.csv"
    segment_cm_df.to_csv(segment_cm_csv)
    print(f"Segment-level confusion matrix saved to: {segment_cm_csv}")

    # Track-level confusion matrix
    track_cm_df = pd.DataFrame(
        track_cm,
        index=[f"True: {cls}" for cls in class_names_list],
        columns=[f"Pred: {cls}" for cls in class_names_list]
    )
    track_cm_csv = output_json.parent / f"confusion_matrix_track_{split}_{Path(model_path).stem}.csv"
    track_cm_df.to_csv(track_cm_csv)
    print(f"Track-level confusion matrix saved to: {track_cm_csv}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train DenseNet-121 on spectrogram dataset")

    timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M')
    default_dir = f"models-{timestamp}"

    parser.add_argument(
        "dataset_root",
        type=str,
        help="Path to dataset root (containing train/ and val/ subdirectories)"
    )

    parser.add_argument(
        "--num-classes",
        type=int,
        default=10,
        help="Number of dance style classes (default: 10)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size (default: 64)"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate (default: 0.001)"
    )

    parser.add_argument(
        "--crop-size",
        type=int,
        default=224,
        help="Crop size for training/validation (default: 224)"
    )

    parser.add_argument(
        "--model-save-path",
        type=str,
        default=default_dir,
        help=f"Directory to save trained model and logs (default: {default_dir})"
    )

    parser.add_argument(
        "--evaluate",
        type=str,
        default=None,
        help="Path to model weights for evaluation only (skips training)"
    )

    parser.add_argument(
        "--eval-split",
        type=str,
        default="test",
        choices=["test", "val"],
        help="Dataset split for evaluation (default: test)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (default: auto-detect)"
    )

    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Use class weights to balance loss (useful for imbalanced datasets)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )

    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=10,
        help="Stop training if no improvement for N epochs (default: 10)"
    )

    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from scratch without ImageNet pre-trained weights (default: use pretrained)"
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to save evaluation results as JSON (default: model directory with timestamp)"
    )

    args = parser.parse_args()

    if args.evaluate:
        # Evaluation mode - comprehensive (both segment and track level)
        evaluate_model(
            model_path=args.evaluate,
            dataset_root=args.dataset_root,
            num_classes=args.num_classes,
            batch_size=args.batch_size,
            crop_size=args.crop_size,
            device=args.device,
            split=args.eval_split,
            output_json=args.output_json
        )
    else:
        # Training mode
        train_model(
            dataset_root=args.dataset_root,
            num_classes=args.num_classes,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            crop_size=args.crop_size,
            model_save_path=args.model_save_path,
            device=args.device,
            use_class_weights=args.use_class_weights,
            seed=args.seed,
            early_stopping_patience=args.early_stopping_patience,
            pretrained=not args.no_pretrained
        )


if __name__ == "__main__":
    main()
