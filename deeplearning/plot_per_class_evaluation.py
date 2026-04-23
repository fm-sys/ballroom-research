"""
Plot per-class evaluation metrics from evaluation results JSON.
Generates comprehensive figures showing accuracy and F1 scores for each dance class.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_evaluation_results(json_path: str) -> dict:
    """Load evaluation results from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def plot_per_class_f1_comparison(results: dict, output_dir: str = None):
    """
    Create F1 score comparison figure for per-class evaluation with broken axis.

    Args:
        results: Dictionary containing evaluation results
        output_dir: Directory to save figure (default: same dir as JSON)
    """

    segment_data = results['segment_level']['per_class']
    track_data = results['track_level']['per_class']

    classes = sorted(segment_data.keys())

    # Extract F1 metrics
    segment_f1 = [segment_data[cls]['f1_score'] for cls in classes]
    track_f1 = [track_data[cls]['f1_score'] for cls in classes]

    # Create figure with broken axis (two subplots with unequal heights)
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                             gridspec_kw={'height_ratios': [20, 1]})

    x = np.arange(len(classes))
    width = 0.35

    # Plot on top axis
    bars1_top = ax_top.bar(x - width/2, segment_f1, width, label='Segment Level', alpha=0.85)
    bars2_top = ax_top.bar(x + width/2, track_f1, width, label='Track Level (Majority Vote)', alpha=0.85)

    # Set axis limits - top shows values near 1.0, bottom is just for the break indicator
    ax_top.set_ylim([0.92, 1.0])
    ax_bottom.set_ylim([0.88, 0.92])

    # Hide everything in the bottom axis except the break lines
    ax_bottom.set_xticks([])
    ax_bottom.set_yticks([])

    # Labels only on top axis
    ax_top.set_ylabel('F1 Score', fontsize=13, fontweight='bold')
    ax_top.set_title('Per-Class F1 Score: Segment vs Track Level', fontsize=14, fontweight='bold')

    # X-axis labels only on bottom
    ax_bottom.set_xlabel('Dance Class', fontsize=13, fontweight='bold')
    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(classes, rotation=45, ha='right', fontsize=11)

    # Legend only on top
    ax_top.legend(fontsize=10, loc='upper right')

    # Grid only on top
    ax_top.grid(axis='y', alpha=0.3)

    # Hide spines between axes
    ax_top.spines['bottom'].set_visible(False)
    ax_bottom.spines['top'].set_visible(False)

    # Add diagonal break indicators
    # Scale d only for y-axis based on height ratios to make diagonals proportional
    d = 0.015
    d_y_bottom = 0.015 * 20  # Scale y-component by height ratio (20:1)

    kwargs = dict(transform=ax_top.transAxes, color='k', clip_on=False)
    ax_top.plot((-d, +d), (-d, +d), **kwargs)        # top-left diagonal (\)
    ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)  # top-right diagonal (\)

    kwargs.update(transform=ax_bottom.transAxes)
    ax_bottom.plot((-d, +d), (1 - d_y_bottom, 1 + d_y_bottom), **kwargs)      # bottom-left diagonal (\)
    ax_bottom.plot((1 - d, 1 + d), (1 - d_y_bottom, 1 + d_y_bottom), **kwargs)  # bottom-right diagonal (\)

    # Add value labels on bars
    for bars in [bars1_top, bars2_top]:
        for bar in bars:
            height = bar.get_height()
            ax_top.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}',
                       ha='center', va='bottom', fontsize=8)

    plt.subplots_adjust(hspace=0.05)

    if output_dir is None:
        output_dir = Path.cwd()
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as PNG
    png_path = output_dir / 'deep_learning_per_class_f1_comparison.png'
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {png_path}")

    # Save as SVG
    svg_path = output_dir / 'deep_learning_per_class_f1_comparison.svg'
    plt.savefig(svg_path, format='svg', bbox_inches='tight')
    print(f"Figure saved to: {svg_path}")

    return fig


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Plot per-class evaluation metrics from JSON")
    parser.add_argument(
        "json_path",
        type=str,
        help="Path to evaluation results JSON file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for figures (default: same as JSON file)"
    )

    args = parser.parse_args()

    # Load results
    results = load_evaluation_results(args.json_path)

    # Determine output directory
    if args.output_dir is None:
        output_dir = Path(args.json_path).parent
    else:
        output_dir = Path(args.output_dir)

    print(f"Loading evaluation results from: {args.json_path}")
    print(f"Saving figures to: {output_dir}")
    print()

    # Create F1 comparison figure
    plot_per_class_f1_comparison(results, output_dir)

    print("\nFigure generated successfully!")


if __name__ == "__main__":
    main()

