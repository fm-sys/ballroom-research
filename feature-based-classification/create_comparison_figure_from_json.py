"""Create model comparison figure from JSON summary files."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def create_comparison_figure(comparison_dir: str | Path = "comparison_outputs") -> None:
    """
    Create a comparison figure showing best_macro_f1 and test_macro_f1 from JSON summaries.

    Args:
        comparison_dir: Directory containing *_summary.json files
    """
    comparison_dir = Path(comparison_dir)

    # Get all JSON summary files
    json_files = sorted(comparison_dir.glob("*_summary.json"))

    if not json_files:
        print(f"No JSON summary files found in {comparison_dir}")
        return

    # Extract data from JSON files
    data = {}
    for json_file in json_files:
        with open(json_file, 'r') as f:
            summary = json.load(f)

        model_name = summary.get("model", json_file.stem.replace("_summary", ""))
        data[model_name] = {
            "best_macro_f1": summary.get("best_macro_f1"),
            "test_macro_f1": summary.get("test_macro_f1"),
        }

    if not data:
        print("No model data found in JSON files")
        return

    # Sort by test_macro_f1 (ascending - lowest to highest)
    sorted_models = sorted(data.items(), key=lambda x: x[1]["test_macro_f1"])
    model_names = [name for name, _ in sorted_models]

    best_macro_f1 = [float(data[name]["best_macro_f1"]) for name in model_names]
    test_macro_f1 = [float(data[name]["test_macro_f1"]) for name in model_names]

    # Create figure
    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, best_macro_f1, width, label="Best CV Macro F1", color="#1f77b4")
    ax.bar(x + width / 2, test_macro_f1, width, label="Hold-out Test Macro F1", color="#ff7f0e")

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Macro F1 Score")
    #ax.set_title("Model Comparison: CV vs Hold-out Test (Macro F1)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for idx, score in enumerate(best_macro_f1):
        ax.text(idx - width / 2, float(score) + 0.01, f"{score:.2%}", ha="center", va="bottom", fontsize=9)
    for idx, score in enumerate(test_macro_f1):
        ax.text(idx + width / 2, float(score) + 0.01, f"{score:.2%}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()

    # Save as PNG
    png_path = comparison_dir / "model_comparison_macro_f1.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {png_path}")

    # Save as SVG
    svg_path = comparison_dir / "model_comparison_macro_f1.svg"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    print(f"Figure saved to: {svg_path}")

    plt.close(fig)


def calculate_per_class_f1(confusion_matrix):
    """
    Calculate per-class F1 scores from a confusion matrix.

    Args:
        confusion_matrix: DataFrame with confusion matrix

    Returns:
        Dictionary mapping class names to F1 scores
    """
    classes = confusion_matrix.index.tolist()
    f1_scores = {}

    for i, class_name in enumerate(classes):
        # True positives
        tp = confusion_matrix.iloc[i, i]
        # False positives
        fp = confusion_matrix.iloc[:, i].sum() - tp
        # False negatives
        fn = confusion_matrix.iloc[i, :].sum() - tp

        # Calculate precision and recall
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        # Calculate F1 score
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0

        f1_scores[class_name] = f1

    return f1_scores

def create_per_class_f1_figure(comparison_dir: str | Path = "comparison_outputs") -> None:
    """
    Create radar charts showing per-class F1 scores for all models.

    Args:
        comparison_dir: Directory containing *_confusion_matrix.csv files
    """
    comparison_dir = Path(comparison_dir)

    # Get all confusion matrix CSV files
    cm_files = sorted(comparison_dir.glob("*_confusion_matrix.csv"))

    if not cm_files:
        print(f"No confusion matrix files found in {comparison_dir}")
        return

    # Extract data from confusion matrix files
    all_f1_scores = {}
    all_classes = None

    for cm_file in cm_files:
        model_name = cm_file.stem.replace("_confusion_matrix", "")
        cm_df = pd.read_csv(cm_file, index_col=0)

        if all_classes is None:
            all_classes = cm_df.index.tolist()

        f1_scores = calculate_per_class_f1(cm_df)
        all_f1_scores[model_name] = f1_scores

    if not all_f1_scores or not all_classes:
        print("No F1 score data found")
        return

    # Prepare data for plotting - maintain specific model order
    desired_order = ['centroid', 'knn', 'decision_tree', 'mlp']
    model_names = [m for m in desired_order if m in all_f1_scores.keys()]
    class_names = all_classes

    # Create radar chart
    num_classes = len(class_names)
    angles = np.linspace(0, 2 * np.pi, num_classes, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for idx, model_name in enumerate(model_names):
        f1_values = [all_f1_scores[model_name][cls] for cls in class_names]
        f1_values += f1_values[:1]  # Complete the circle
        ax.plot(angles, f1_values, 'o-', linewidth=2, label=model_name, color=colors[idx % len(colors)])

    ax.set_ylim(0, 1.0)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(class_names, size=10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=8)
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.1, 1.1))

    fig.tight_layout()

    # Save as PNG
    png_path = comparison_dir / "per_class_f1_comparison.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {png_path}")

    # Save as SVG
    svg_path = comparison_dir / "per_class_f1_comparison.svg"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    print(f"Figure saved to: {svg_path}")

    plt.close(fig)


def create_per_class_f1_hbar(comparison_dir: str | Path = "comparison_outputs") -> None:
    """
    Create a horizontal bar chart showing per-class F1 scores for all models.
    Similar style to tempo_heuristic_classifier's plot_per_class_accuracy.

    Args:
        comparison_dir: Directory containing *_confusion_matrix.csv files
    """
    comparison_dir = Path(comparison_dir)

    # Get all confusion matrix CSV files
    cm_files = sorted(comparison_dir.glob("*_confusion_matrix.csv"))

    if not cm_files:
        print(f"No confusion matrix files found in {comparison_dir}")
        return

    # Extract data from confusion matrix files
    all_f1_scores = {}
    all_classes = None

    for cm_file in cm_files:
        model_name = cm_file.stem.replace("_confusion_matrix", "")
        cm_df = pd.read_csv(cm_file, index_col=0)

        if all_classes is None:
            all_classes = cm_df.index.tolist()

        f1_scores = calculate_per_class_f1(cm_df)
        all_f1_scores[model_name] = f1_scores

    if not all_f1_scores or not all_classes:
        print("No F1 score data found")
        return

    # Maintain specific model order
    desired_order = ['centroid', 'knn', 'decision_tree', 'mlp']
    model_names = [m for m in desired_order if m in all_f1_scores.keys()]
    class_names = all_classes

    # Create figure with subplots - one per model
    num_models = len(model_names)
    fig, axes = plt.subplots(num_models, 1, figsize=(12, 3 * num_models))

    if num_models == 1:
        axes = [axes]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for model_idx, model_name in enumerate(model_names):
        ax = axes[model_idx]

        f1_values = [all_f1_scores[model_name][cls] for cls in class_names]

        # Create a list of (class_name, f1_value) pairs and sort by f1_value
        class_f1_pairs = list(zip(class_names, f1_values))
        class_f1_pairs.sort(key=lambda x: x[1])  # Sort by F1 score (ascending)

        sorted_classes = [pair[0] for pair in class_f1_pairs]
        sorted_f1_values = [pair[1] for pair in class_f1_pairs]

        # Create color mapping based on F1 score
        bar_colors = []
        for f1 in sorted_f1_values:
            if f1 >= 0.9:
                bar_colors.append('#2ecc71')  # Green (excellent)
            elif f1 >= 0.7:
                bar_colors.append('#f39c12')  # Orange (good)
            else:
                bar_colors.append('#e74c3c')  # Red (poor)

        # Create horizontal bar chart
        y_pos = np.arange(len(sorted_classes))
        bars = ax.barh(y_pos, sorted_f1_values, color=bar_colors, alpha=0.8, edgecolor='black', linewidth=1.5)

        # Set labels
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_classes, fontsize=11)
        ax.set_xlabel('F1 Score', fontsize=11, fontweight='bold')
        ax.set_title(f'{model_name.upper()} - Per-Class F1 Score',
                     fontsize=12, fontweight='bold', pad=15)

        # Add value labels on bars
        for i, (bar, f1_val) in enumerate(zip(bars, sorted_f1_values)):
            width = bar.get_width()
            label_x = width + 0.02
            ax.text(label_x, i, f'{f1_val:.3f}',
                    va='center', fontsize=10, fontweight='bold')

        # Add reference lines
        ax.axvline(x=0.9, color='green', linestyle='--', linewidth=1.5, alpha=0.5)
        ax.axvline(x=0.7, color='orange', linestyle='--', linewidth=1.5, alpha=0.5)
        ax.axvline(x=0.5, color='red', linestyle='--', linewidth=1.5, alpha=0.5)

        # Set x-axis limits
        ax.set_xlim(0, 1.05)

        # Add grid
        ax.grid(axis='x', alpha=0.3, linestyle='-', linewidth=0.5)

    fig.tight_layout()

    # Save as PNG
    png_path = comparison_dir / "per_class_f1_hbar.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {png_path}")

    # Save as SVG
    svg_path = comparison_dir / "per_class_f1_hbar.svg"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    print(f"Figure saved to: {svg_path}")

    plt.close(fig)


def create_confusion_matrices_from_csv(comparison_dir: str | Path = "comparison_outputs") -> None:
    """
    Create and plot confusion matrices from CSV files.

    Visualizes confusion matrices from *_confusion_matrix.csv files in the comparison directory,
    maintaining consistent appearance across all models.

    Args:
        comparison_dir: Directory containing *_confusion_matrix.csv files
    """
    comparison_dir = Path(comparison_dir)

    # Get all confusion matrix CSV files
    cm_files = sorted(comparison_dir.glob("*_confusion_matrix.csv"))

    if not cm_files:
        print(f"No confusion matrix files found in {comparison_dir}")
        return

    for cm_file in cm_files:
        model_name = cm_file.stem.replace("_confusion_matrix", "")

        # Read confusion matrix from CSV
        cm_df = pd.read_csv(cm_file, index_col=0)

        # Get dance styles (class names) - sorted
        dance_styles = sorted(cm_df.index.tolist())

        # Reorder confusion matrix to match sorted order
        cm_sorted = cm_df.loc[dance_styles, dance_styles]

        # Create figure
        plt.figure(figsize=(6, 6))
        sns.heatmap(cm_sorted, annot=True, fmt='d', cmap='Blues',
                    xticklabels=dance_styles, yticklabels=dance_styles,
                    cbar_kws={'label': 'Number of tracks'})
        plt.xlabel('Predicted Dance Style', fontsize=12, fontweight='bold')
        plt.ylabel('True Dance Style', fontsize=12, fontweight='bold')
        plt.title(f'Confusion Matrix - {model_name.upper()}',
                  fontsize=14, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        # Save as PNG
        png_path = comparison_dir / f"{model_name}_confusion_matrix.png"
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"Confusion matrix figure saved to: {png_path}")

        # Save as SVG
        svg_path = comparison_dir / f"{model_name}_confusion_matrix.svg"
        plt.savefig(svg_path, format="svg", bbox_inches="tight")
        print(f"Confusion matrix figure saved to: {svg_path}")

        plt.close()


if __name__ == "__main__":
    create_comparison_figure()
    create_per_class_f1_figure()
    create_per_class_f1_hbar()
    create_confusion_matrices_from_csv()
