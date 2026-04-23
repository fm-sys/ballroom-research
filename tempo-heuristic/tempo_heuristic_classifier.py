"""
Tempo-based Heuristic Classifier

This script implements a simple heuristic classifier that predicts dance styles
based solely on tempo (bars per minute). For each tempo value, the most frequent
dance style is selected as the predicted class (majority vote).

The goal is to illustrate how well the dataset can be separated based on tempo
alone and where ambiguities between dance styles occur.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import f1_score, balanced_accuracy_score

# Configuration
OUTPUT_DIR = 'results'

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def save_figure(filename_base):
    """Save the current figure as both PNG and SVG."""
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save as PNG
    png_filename = os.path.join(OUTPUT_DIR, f'{filename_base}.png')
    plt.savefig(png_filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {png_filename}")

    # Save as SVG
    svg_filename = os.path.join(OUTPUT_DIR, f'{filename_base}.svg')
    plt.savefig(svg_filename, format='svg', bbox_inches='tight')
    print(f"Saved: {svg_filename}")

    plt.close()
    plt.close()


def load_dataset(csv_path, bpm_column=None):
    """
    Load the dataset from CSV file.

    Args:
        csv_path: Path to CSV file
        bpm_column: Specific BPM column to use. If None, auto-detect from available columns.
                   Options: 'bpm', 'annotated_bpm', 'predicted_bpm'

    Returns:
        df: DataFrame with 'dance' and 'bpm' columns standardized
    """
    df = pd.read_csv(csv_path)

    # Standardize dance column name
    if 'dance' not in df.columns and 'genre' in df.columns:
        df['dance'] = df['genre']

    if 'dance' not in df.columns:
        raise ValueError("DataFrame must contain either 'dance' or 'genre' column")

    # Auto-detect or use specified BPM column
    available_bpm_columns = [col for col in df.columns if 'bpm' in col.lower()]

    if bpm_column is None:
        # Auto-detect: prefer 'bpm', then 'annotated_bpm', then 'predicted_bpm'
        if 'bpm' in available_bpm_columns:
            bpm_column = 'bpm'
        elif 'annotated_bpm' in available_bpm_columns:
            bpm_column = 'annotated_bpm'
        elif 'predicted_bpm' in available_bpm_columns:
            bpm_column = 'predicted_bpm'
        else:
            raise ValueError(f"No BPM column found. Available columns: {available_bpm_columns}")

    if bpm_column not in df.columns:
        raise ValueError(f"BPM column '{bpm_column}' not found. Available: {available_bpm_columns}")

    df['bpm'] = df[bpm_column]

    # Determine BPM label based on column name
    if 'annotated' in bpm_column.lower():
        bpm_label = "Tempo (bars/min)"
    elif 'predicted' in bpm_column.lower():
        bpm_label = "Tempo (beats/min)"
    else:
        bpm_label = "Tempo (BPM)"

    # Remove tracks with missing BPM values
    initial_count = len(df)
    df = df[df['bpm'].notna()].copy()
    removed_count = initial_count - len(df)

    if removed_count > 0:
        print(f"  Removed {removed_count} tracks with missing BPM")

    print(f"  Loaded: {len(df)} tracks, {df['dance'].nunique()} styles")

    # Store bpm_label as attribute for later use
    df.attrs['bpm_label'] = bpm_label
    df.attrs['bpm_column'] = bpm_column

    return df


def create_tempo_groups(df, use_balanced_weights=False, return_stats=True):
    """
    Group tracks by tempo value and determine the majority dance style
    for each tempo group. This trains the tempo-based classifier.

    Args:
        df: DataFrame with tracks (must have 'dance' and 'bpm' columns)
        use_balanced_weights: If True, use balanced class weights in the voting process
        return_stats: If True, also return tempo_stats DataFrame with detailed statistics

    Returns:
        tempo_mapping: dict mapping tempo -> predicted dance style
        tempo_stats: DataFrame with statistics for each tempo group (only if return_stats=True)
    """
    tempo_mapping = {}
    tempo_stats_list = []

    # Group by tempo (rounded to integers)
    df_copy = df.copy()
    df_copy['tempo_rounded'] = df_copy['bpm'].round(0).astype(int)

    # Calculate total class counts for balanced weighting
    total_class_counts = df_copy['dance'].value_counts().to_dict() if use_balanced_weights else None

    for tempo, group in df_copy.groupby('tempo_rounded'):
        # Count dance styles for this tempo
        dance_counts = group['dance'].value_counts()

        if use_balanced_weights and total_class_counts is not None:
            # Calculate weighted scores for each class
            weighted_scores = {}
            for dance_style, count_in_tempo_group in dance_counts.items():
                # Weight = (count in tempo group) / (total count of this class in dataset)
                weight = count_in_tempo_group / total_class_counts[dance_style]
                weighted_scores[dance_style] = weight

            # Select dance style with highest weighted score
            predicted_dance = max(weighted_scores.items(), key=lambda x: x[1])[0]
        else:
            # Select most frequent dance style (majority vote)
            predicted_dance = dance_counts.index[0]

        tempo_mapping[tempo] = predicted_dance

        # Calculate statistics for this tempo group
        total_tracks = len(group)
        majority_count = dance_counts.iloc[0]
        majority_percentage = (majority_count / total_tracks) * 100

        # Get all dance styles in this group
        dance_distribution = dance_counts.to_dict()

        tempo_stats_list.append({
            'tempo': tempo,
            'predicted_dance': predicted_dance,
            'total_tracks': total_tracks,
            'majority_count': majority_count,
            'majority_percentage': majority_percentage,
            'num_different_styles': len(dance_counts),
            'dance_distribution': dance_distribution
        })

    if return_stats:
        tempo_stats = pd.DataFrame(tempo_stats_list)
        tempo_stats = tempo_stats.sort_values('tempo')
        return tempo_mapping, tempo_stats
    else:
        return tempo_mapping


def classify_tracks(df, tempo_mapping):
    """
    Classify all tracks using the tempo-based heuristic.

    For tempos not found in the mapping, use the nearest tempo from the mapping.

    Returns:
        df with predictions added
    """
    df = df.copy()
    df['tempo_rounded'] = df['bpm'].round(0).astype(int)

    # Get sorted tempo values from mapping for nearest neighbor lookup
    sorted_tempos = sorted(tempo_mapping.keys())

    def map_tempo(tempo):
        """Map a tempo to a predicted dance, using nearest tempo if exact match not found."""
        if tempo in tempo_mapping:
            return tempo_mapping[tempo]
        else:
            # Find nearest tempo
            if len(sorted_tempos) == 0:
                return np.nan

            # Find closest tempo
            nearest_idx = np.searchsorted(sorted_tempos, tempo)

            if nearest_idx == 0:
                nearest_tempo = sorted_tempos[0]
            elif nearest_idx == len(sorted_tempos):
                nearest_tempo = sorted_tempos[-1]
            else:
                # Check both neighbors and pick the closer one
                before = sorted_tempos[nearest_idx - 1]
                after = sorted_tempos[nearest_idx]
                nearest_tempo = before if (tempo - before) <= (after - tempo) else after

            return tempo_mapping[nearest_tempo]

    df['predicted_dance'] = df['tempo_rounded'].apply(map_tempo)
    df['correct'] = df['dance'] == df['predicted_dance']

    return df


def calculate_metrics(df):
    """Calculate classification metrics."""

    total_tracks = len(df)
    correct_predictions = df['correct'].sum()
    accuracy = (correct_predictions / total_tracks) * 100
    balanced_accuracy = balanced_accuracy_score(df['dance'], df['predicted_dance']) * 100
    macro_f1 = f1_score(df['dance'], df['predicted_dance'], average='macro', zero_division=0)

    # Per-class metrics
    class_stats = []
    for dance in sorted(df['dance'].unique()):
        dance_df = df[df['dance'] == dance]
        dance_correct = dance_df['correct'].sum()
        dance_total = len(dance_df)

        # Calculate F1 score for this class
        y_true = (df['dance'] == dance).astype(int)
        y_pred = (df['predicted_dance'] == dance).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        class_stats.append({
            'dance': dance,
            'total': dance_total,
            'correct': dance_correct,
            'accuracy': (dance_correct / dance_total * 100) if dance_total > 0 else 0,
            'f1': f1
        })

    class_stats_df = pd.DataFrame(class_stats)

    print(f"  Overall Accuracy: {accuracy:.2f}%")
    print(f"  Balanced Accuracy: {balanced_accuracy:.2f}%")
    print(f"  Macro F1: {macro_f1:.4f}")

    return accuracy, balanced_accuracy, macro_f1, class_stats_df



def create_confusion_matrix(df, suffix=''):
    """Create and plot confusion matrix."""
    from sklearn.metrics import confusion_matrix

    # Get sorted list of dance styles
    dance_styles = sorted(df['dance'].unique())

    # Create confusion matrix
    cm = confusion_matrix(df['dance'], df['predicted_dance'], labels=dance_styles)

    # Plot
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=dance_styles, yticklabels=dance_styles,
                cbar_kws={'label': 'Number of tracks'})
    plt.xlabel('Predicted Dance Style', fontsize=12, fontweight='bold')
    plt.ylabel('True Dance Style', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix - Tempo-Based Heuristic Classifier',
              fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    filename_base = f'{suffix}tempo_heuristic_confusion_matrix'
    save_figure(filename_base)


def plot_tempo_distribution(tempo_stats, df, suffix=''):
    """Plot tempo distribution with stacked bars showing class composition and ambiguity."""
    # Get the BPM label from dataframe attributes
    bpm_label = df.attrs.get('bpm_label', 'Tempo (BPM)')

    # Create figure with two subplots: main stacked bar chart and color bar below
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 1, height_ratios=[20, 1], hspace=0.05)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Define color map for dance styles
    all_dance_styles = sorted(df['dance'].unique())
    color_palette = plt.cm.tab10(np.linspace(0, 1, len(all_dance_styles)))
    dance_colors = {dance: color_palette[i] for i, dance in enumerate(all_dance_styles)}

    # Prepare data for stacked bar chart
    tempos = tempo_stats['tempo'].values

    # For each tempo bin, sort dance styles by count (largest first for bottom placement)
    for tempo_idx, (_, row) in enumerate(tempo_stats.iterrows()):
        dist = row['dance_distribution']

        # Sort dance styles by count (descending) for this tempo bin
        sorted_dances = sorted(dist.items(), key=lambda x: x[1], reverse=True)

        bottom = 0
        for dance, count in sorted_dances:
            ax1.bar(tempos[tempo_idx], count, bottom=bottom,
                   color=dance_colors[dance], alpha=0.8, edgecolor='black', linewidth=0.5)
            bottom += count

    ax1.set_ylabel('Number of Tracks', fontsize=12, fontweight='bold')
    ax1.set_title('Track Distribution and Class Composition per Tempo Group\n(sorted by number of tracks within each bin)',
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    # Create legend for dance styles (sorted alphabetically for consistency)
    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=dance_colors[dance],
                                    edgecolor='black', label=dance)
                      for dance in sorted(all_dance_styles)]
    ax1.legend(handles=legend_elements, loc='upper right', ncol=2, fontsize=9)

    # Add horizontal color bar below showing predicted class at each tempo
    # Use the predicted_dance from tempo_stats, which was determined by create_tempo_groups
    # (either using balanced weights or majority vote, depending on how it was called)
    predicted_dances = tempo_stats['predicted_dance'].values

    # Draw colored segments for each tempo's predicted class on ax2
    bar_width = tempos[1] - tempos[0] if len(tempos) > 1 else 1  # Width of each bar
    for tempo, dance in zip(tempos, predicted_dances):
        ax2.barh(0, bar_width, left=tempo - bar_width/2, height=1,
                color=dance_colors[dance], edgecolor='black', linewidth=0.5)

    # Match the x-axis scaling between both plots
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_ylim(-0.5, 0.5)
    ax2.set_yticks([])
    ax2.set_xlabel(bpm_label, fontsize=12, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_visible(False)

    # Remove x-label from main plot since it's now on the bottom one
    ax1.set_xlabel('')
    ax1.set_xticklabels([])

    plt.tight_layout()

    filename_base = f'{suffix}tempo_distribution'
    save_figure(filename_base)


def plot_tempo_ranges_by_dance(df, suffix=''):
    """Plot tempo ranges for each dance style."""
    # Get the BPM label from dataframe attributes
    bpm_label = df.attrs.get('bpm_label', 'Tempo (BPM)')

    dance_styles = sorted(df['dance'].unique())

    fig, ax = plt.subplots(figsize=(10, 7))

    # Create violin plot
    positions = []
    data_to_plot = []
    labels = []

    for i, dance in enumerate(dance_styles):
        dance_tempos = df[df['dance'] == dance]['bpm'].values
        if len(dance_tempos) > 0:
            data_to_plot.append(dance_tempos)
            positions.append(i)
            labels.append(f"{dance}\n(n={len(dance_tempos)})")

    parts = ax.violinplot(data_to_plot, positions=positions, widths=0.9,
                          showmeans=False, showmedians=True)

    # Color the violins
    for pc in parts['bodies']:
        pc.set_facecolor('steelblue')
        pc.set_alpha(0.6)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel(bpm_label, fontsize=12, fontweight='bold')
    ax.set_xlabel('Dance Style', fontsize=12, fontweight='bold')
    ax.set_title('Tempo Distribution by Dance Style', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    filename_base = f'{suffix}tempo_ranges_by_dance'
    save_figure(filename_base)


def plot_per_class_f1(class_stats_df, suffix=''):
    """Create bar plot of per-class F1 scores."""
    # Sort by F1 for better visualization
    class_stats_sorted = class_stats_df.sort_values('f1', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Create color mapping based on F1
    colors = class_stats_sorted['f1'].apply(
        lambda x: '#2ecc71' if x >= 0.8 else '#f39c12' if x >= 0.6 else '#e74c3c'
    )

    # Create horizontal bar chart
    bars = ax.barh(range(len(class_stats_sorted)), class_stats_sorted['f1'],
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # Set labels
    ax.set_yticks(range(len(class_stats_sorted)))
    ax.set_yticklabels(class_stats_sorted['dance'], fontsize=11)
    ax.set_xlabel('F1 Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Dance Style', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class F1 Scores - Tempo-Based Heuristic Classifier',
                 fontsize=14, fontweight='bold', pad=20)

    # Add value labels on bars
    for i, (bar, f1) in enumerate(zip(bars, class_stats_sorted['f1'])):
        width = bar.get_width()
        label_x = width + 0.02
        ax.text(label_x, i, f'{f1:.3f}',
                va='center', fontsize=10, fontweight='bold')

    # Add reference lines
    ax.axvline(x=0.8, color='green', linestyle='--', linewidth=1.5, alpha=0.5, label='0.80 (Excellent)')
    ax.axvline(x=0.6, color='orange', linestyle='--', linewidth=1.5, alpha=0.5, label='0.60 (Good)')

    # Set x-axis limits to 1.0
    ax.set_xlim(0, 1.0)
    ax.set_xticks(np.arange(0, 1.1, 0.1))

    # Add grid
    ax.grid(axis='x', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.grid(axis='y', visible=False)

    plt.tight_layout()

    filename_base = f'{suffix}tempo_heuristic_f1_scores'
    save_figure(filename_base)




def save_results(class_stats_df, overall_accuracy, balanced_accuracy, macro_f1, prefix=''):
    """Save evaluation results to files."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save class statistics
    filename = os.path.join(OUTPUT_DIR, f'{prefix}tempo_heuristic_class_stats.csv')
    class_stats_df.to_csv(filename, index=False)
    print(f"  Saved: {filename}")

    # Save summary
    filename = os.path.join(OUTPUT_DIR, f'{prefix}tempo_heuristic_summary.txt')
    with open(filename, 'w') as f:
        f.write("TEMPO-BASED HEURISTIC CLASSIFIER - RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Overall Accuracy: {overall_accuracy:.2f}%\n")
        f.write(f"Balanced Accuracy: {balanced_accuracy:.2f}%\n")
        f.write(f"Macro F1 Score: {macro_f1:.4f}\n\n")
        f.write("Per-Class F1 Scores:\n")
        f.write("-"*50 + "\n")
        f.write("-"*50 + "\n")
        for _, row in class_stats_df.iterrows():
            f.write(f"{row['dance']:20s}: {row['f1']:.4f}\n")

    print(f"  Saved: {filename}")


def run_analysis(train_csv, test_csv=None, bpm_column=None, use_balanced_weights=False):
    """
    Run tempo-based heuristic analysis.

    Can operate in two modes:
    1. Single dataset mode (test_csv=None): Creates heuristic from train_csv, generates visualizations
    2. Split mode (test_csv provided): Creates heuristic from train_csv, evaluates on test_csv

    Args:
        train_csv: Path to CSV file for training the heuristic
        test_csv: Path to CSV file for testing. If None, only creates heuristic (no evaluation)
        bpm_column: BPM column to use (auto-detect if None)
        use_balanced_weights: Use balanced class weights

    Returns:
        tuple: (overall_accuracy, balanced_accuracy, macro_f1, class_stats_df) if test_csv provided, else None
    """
    # Load train dataset first to determine BPM column suffix
    print("\n" + "="*70)
    print("LOADING DATASETS")
    print("="*70)
    print("\nTrain dataset:")
    df_train = load_dataset(train_csv, bpm_column=bpm_column)

    # Determine BPM column prefix for filenames
    actual_bpm_column = df_train.attrs.get('bpm_column', 'bpm')
    if 'annotated' in actual_bpm_column.lower():
        bpm_prefix = 'annotated_'
    elif 'predicted' in actual_bpm_column.lower():
        bpm_prefix = 'predicted_'
    else:
        bpm_prefix = ''

    # Build full prefix
    mode = "TRAIN/TEST SPLIT" if test_csv else "SINGLE DATASET"
    if test_csv:
        split_prefix = bpm_prefix + 'train_test_'
    else:
        split_prefix = bpm_prefix

    if use_balanced_weights:
        prefix = split_prefix + 'balanced_'
    else:
        prefix = split_prefix

    print("\n" + "="*70)
    print(f"TEMPO-BASED HEURISTIC - {mode}")
    if use_balanced_weights:
        print("Using BALANCED CLASS WEIGHTS")
    else:
        print("Using STANDARD MAJORITY VOTE")
    print("="*70)

    # Load test dataset if provided
    if test_csv:
        print("\nTest dataset:")
        df_test = load_dataset(test_csv, bpm_column=bpm_column)
        # Use train dataset's BPM label for consistency
        bpm_label = df_train.attrs.get('bpm_label', 'Tempo (BPM)')
        df_test.attrs['bpm_label'] = bpm_label
    else:
        df_test = None

    # Show dataset overview
    print("\n" + "="*60)
    print("DATASET OVERVIEW")
    print("="*60)
    print(f"\nTrain set dance style distribution:")
    print(df_train['dance'].value_counts().sort_index())
    if test_csv:
        print(f"\nTest set dance style distribution:")
        print(df_test['dance'].value_counts().sort_index())

    # Create tempo groups from train set
    print("\n" + "="*60)
    print("CREATING TEMPO-BASED HEURISTIC (from train set)")
    print("="*60)
    tempo_mapping, tempo_stats = create_tempo_groups(df_train, use_balanced_weights=use_balanced_weights)
    print(f"Created {len(tempo_mapping)} tempo groups")
    print(f"Tempo range: {tempo_stats['tempo'].min():.0f} - {tempo_stats['tempo'].max():.0f} BPM")

    # If test dataset provided, classify and evaluate
    if test_csv and df_test is not None:
        print("\n" + "="*60)
        print("CLASSIFYING TEST SET")
        print("="*60)
        df_test = classify_tracks(df_test, tempo_mapping)

        # Calculate metrics on test set
        overall_accuracy, balanced_accuracy, macro_f1, class_stats_df = calculate_metrics(df_test)
    else:
        overall_accuracy = balanced_accuracy = macro_f1 = None
        class_stats_df = None
        df_test = None

    # Create visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    plot_tempo_distribution(tempo_stats, df_train, suffix=prefix)
    # For tempo_ranges_by_dance, don't include balanced prefix
    plot_tempo_ranges_by_dance(df_train, suffix=split_prefix)

    if test_csv and df_test is not None:
        create_confusion_matrix(df_test, suffix=prefix)
        plot_per_class_f1(class_stats_df, suffix=prefix)

    # Save results
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save tempo stats
    tempo_stats_export = tempo_stats.copy()
    tempo_stats_export['dance_distribution'] = tempo_stats_export['dance_distribution'].astype(str)
    filename = os.path.join(OUTPUT_DIR, f'{prefix}tempo_heuristic_tempo_stats.csv')
    tempo_stats_export.to_csv(filename, index=False)
    print(f"  Saved: {filename}")

    # Save evaluation results if available
    if overall_accuracy is not None:
        save_results(class_stats_df, overall_accuracy, balanced_accuracy, macro_f1, prefix=prefix)
        return overall_accuracy, balanced_accuracy, macro_f1, class_stats_df

    return None



def main():
    """Main execution function - unified for both single dataset and train/test split modes."""
    import argparse

    parser = argparse.ArgumentParser(description='Tempo-based heuristic classifier')

    parser.add_argument('--train', type=str, required=True,
                       help='Path to CSV file for training (or only dataset in single-mode)')
    parser.add_argument('--test', type=str, default=None,
                       help='Path to CSV file for testing. If not provided, runs in single-dataset mode')
    parser.add_argument('--bpm-column', type=str, default=None,
                       help='BPM column to use (auto-detect if not specified). Options: bpm, annotated_bpm, predicted_bpm')
    parser.add_argument('--balanced', action='store_true',
                       help='Use balanced class weights instead of majority vote')

    args = parser.parse_args()

    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("="*70)
    print("TEMPO-BASED HEURISTIC CLASSIFIER")
    print("="*70)
    print(f"Mode: {'TRAIN/TEST SPLIT' if args.test else 'SINGLE DATASET'}")
    if args.balanced:
        print("Weighting: Balanced class weights")

    # Run analysis
    result = run_analysis(
        train_csv=args.train,
        test_csv=args.test,
        bpm_column=args.bpm_column,
        use_balanced_weights=args.balanced
    )

    print("\n" + "="*70)
    print("COMPLETED")
    print("="*70)




if __name__ == "__main__":
    main()



