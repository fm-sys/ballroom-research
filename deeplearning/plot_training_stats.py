"""
Script to plot training statistics from training_stats.json
"""

import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def load_training_stats(json_path: str) -> dict:
    """Load training statistics from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def plot_training_stats(json_path: str, output_dir: str = None):
    """
    Plot training statistics from JSON file.

    Args:
        json_path: Path to training_stats.json
        output_dir: Optional output directory for saving figures (default: same as json_path)
    """
    # Load data
    stats = load_training_stats(json_path)

    # Set output directory
    if output_dir is None:
        output_dir = str(Path(json_path).parent)
    else:
        output_dir = str(output_dir)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Extract epoch data
    epochs = [ep['epoch'] for ep in stats['epochs']]
    train_loss = [ep['train_loss'] for ep in stats['epochs']]
    train_acc = [ep['train_acc'] for ep in stats['epochs']]
    val_loss = [ep['val_loss'] for ep in stats['epochs']]
    val_acc = [ep['val_acc'] for ep in stats['epochs']]
    val_f1 = [ep['val_f1_macro'] for ep in stats['epochs']]

    # Find best F1 score epoch
    best_f1_idx = val_f1.index(max(val_f1))
    best_f1_epoch = epochs[best_f1_idx]
    best_f1_value = val_f1[best_f1_idx]

    # Get config for title
    config = stats['config']

    # Create figure with subplots
    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    # Plot 1: Loss (Train vs Val)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Accuracy (Train vs Val)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(epochs, train_acc, 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, val_acc, 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Validation F1 Score
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(epochs, val_f1, 'g-', linewidth=2)
    # Mark best F1 epoch
    ax3.plot(best_f1_epoch, best_f1_value, '*', markersize=20, label=f'Best F1: Epoch {best_f1_epoch} ({best_f1_value:.4f})')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1 Score (Macro)')
    ax3.set_title('Validation F1 Score')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Add config info as text
    fig.suptitle(
        f'Training Statistics - Early stopping after 10 epochs, '
        f'Learning Rate: {config["learning_rate"]}',
        fontsize=14,
        fontweight='bold'
    )

    # Save figure
    output_path = Path(output_dir) / 'training_stats.svg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {output_path}")

    # Print summary statistics
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Total Epochs: {len(epochs)}")
    print(f"Best Validation F1 Score: {stats['best_val_f1']:.6f}")

    # Find last epoch marked as best
    best_indices = [i for i, ep in enumerate(stats['epochs']) if ep['is_new_best']]
    best_epoch_idx = best_indices[-1] if best_indices else -1  # Get the last one
    print(f"\nBest Epoch: {best_epoch_idx + 1}")

    best_ep = stats['epochs'][best_epoch_idx]
    print(f"  Train Loss: {best_ep['train_loss']:.6f}")
    print(f"  Train Acc: {best_ep['train_acc']:.4f}%")
    print(f"  Val Loss: {best_ep['val_loss']:.6f}")
    print(f"  Val Acc: {best_ep['val_acc']:.4f}%")
    print(f"  Val F1 (Macro): {best_ep['val_f1_macro']:.6f}")

    print(f"\nFinal Epoch ({epochs[-1]}):")
    last_ep = stats['epochs'][-1]
    print(f"  Train Loss: {last_ep['train_loss']:.6f}")
    print(f"  Train Acc: {last_ep['train_acc']:.4f}%")
    print(f"  Val Loss: {last_ep['val_loss']:.6f}")
    print(f"  Val Acc: {last_ep['val_acc']:.4f}%")
    print(f"  Val F1 (Macro): {last_ep['val_f1_macro']:.6f}")

    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")

    print("\n" + "="*60)

    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Plot training statistics from training_stats.json"
    )

    parser.add_argument(
        'json_path',
        type=str,
        help='Path to training_stats.json file'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for saving plots (default: same as json file location)'
    )

    args = parser.parse_args()

    plot_training_stats(args.json_path, args.output_dir)


if __name__ == "__main__":
    main()

