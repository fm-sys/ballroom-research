"""
Feature Barplots für jeden Tanzstil.

Visualisiert die Mittelwerte und Fehlerbalken der folgenden Features für jeden Tanzstil:
- onset_density
- position_variance
- onbeat_ratio
- beat_strength
- downbeat_strength
- bpm
- meter
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_and_prepare_data(csv_file):
    """
    Lädt und bereitet Daten vor.

    Returns:
        df: DataFrame mit allen Daten
    """
    df = pd.read_csv(csv_file)
    df = df[df['meter'] != 'ERROR']
    df['bpm'] = pd.to_numeric(df['bpm'], errors='coerce')
    df = df.dropna(subset=['bpm'])

    # Konvertiere Features zu numerisch
    features_list = ['onset_density', 'position_variance', 'onbeat_ratio', 'beat_strength', 'downbeat_strength']
    for col in features_list:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Entferne Zeilen mit NaN
    df = df.dropna(subset=features_list + ['genre', 'meter'])

    return df


def create_feature_barplots(csv_file, output_dir='./'):
    """
    Erstellt Barplots mit Mittelwerten und Fehlerbalken für alle Features.

    Args:
        csv_file: Path zur CSV-Datei mit Features
        output_dir: Verzeichnis für Output
    """
    # Erstelle Output-Verzeichnis falls nicht vorhanden
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_and_prepare_data(csv_file)

    # Features in gewünschter Reihenfolge
    features_list = ['bpm', 'beat_strength', 'downbeat_strength', 'onbeat_ratio', 'onset_density', 'position_variance']

    # Erstelle 2x3 Grid für 6 Features
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    for idx, feature in enumerate(features_list):
        ax = axes[idx]

        # Erstelle Barplot mit Fehlerbalken (Standardabweichung)
        sns.barplot(
            data=df,
            x='genre',
            y=feature,
            ax=ax,
            hue='genre',
            palette='Set2',
            legend=False,
            errorbar='sd'  # Zeige Standardabweichung als Fehlerbalken
        )

        ax.set_title(f'{feature.replace("_", " ").title()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Dance Style', fontsize=10)
        ax.set_ylabel('Average Value', fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    plt.suptitle('Feature Mean Values with Standard Deviation by Dance Style', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    # Speichere Abbildung
    output_path_png = Path(output_dir) / 'feature_barplots.png'
    output_path_svg = Path(output_dir) / 'feature_barplots.svg'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_svg, format='svg', bbox_inches='tight')
    print(f"Saved barplots to: {output_path_png}")
    print(f"Saved barplots to: {output_path_svg}")

    plt.close()


def create_meter_chart(csv_file, output_dir='./'):
    """
    Erstellt ein normalisiertes Stacking-Chart für die Meter-Verteilung nach Tanzstil.

    Args:
        csv_file: Path zur CSV-Datei mit Features
        output_dir: Verzeichnis für Output
    """
    # Erstelle Output-Verzeichnis falls nicht vorhanden
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Creating meter chart...")
    df = load_and_prepare_data(csv_file)

    # Erstelle Kreuztabelle für Meter vs. Genre
    meter_genre = pd.crosstab(df['genre'], df['meter'])

    # Benenne Spalten um von 3.0 -> 3/4 und 4.0 -> 4/4
    meter_genre.columns = [f'{int(col)}/4' for col in meter_genre.columns]

    # Normalisiere pro Genre (100% gestapelt)
    meter_genre_normalized = meter_genre.div(meter_genre.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(8, 4))

    # Erstelle horizontal gestapeltes Barplot
    meter_genre_normalized.plot(
        kind='barh',
        stacked=True,
        ax=ax,
        color=['#1f77b4', '#ff7f0e', '#2ca02c'],
        width=0.8
    )

    ax.set_title('Meter Distribution by Dance Style', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Dance Style', fontsize=12, fontweight='bold')
    ax.legend(title='Meter', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xlim([0, 100])

    plt.tight_layout()

    # Speichere Abbildung
    output_path_png = Path(output_dir) / 'meter_distribution.png'
    output_path_svg = Path(output_dir) / 'meter_distribution.svg'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_svg, format='svg', bbox_inches='tight')
    print(f"Saved meter chart to: {output_path_png}")
    print(f"Saved meter chart to: {output_path_svg}")

    plt.close()


def create_summary_statistics_table(csv_file, output_dir='./'):
    """
    Erstellt eine Tabelle mit Summary-Statistiken pro Tanzstil.

    Args:
        csv_file: Path zur CSV-Datei mit Features
        output_dir: Verzeichnis für Output
    """
    # Erstelle Output-Verzeichnis falls nicht vorhanden
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Creating summary statistics table...")
    df = load_and_prepare_data(csv_file)

    # Features in gewünschter Reihenfolge
    features_list = ['bpm', 'beat_strength', 'downbeat_strength', 'onbeat_ratio', 'onset_density', 'position_variance']

    # Erstelle Summary-Statistiken pro Genre
    summary_stats = []
    for genre in sorted(df['genre'].unique()):
        genre_data = df[df['genre'] == genre]
        stats = {
            'Genre': genre,
            'N': len(genre_data),
            'Meter': ', '.join(str(m) for m in genre_data['meter'].unique())
        }
        for feature in features_list:
            stats[f'{feature}_mean'] = genre_data[feature].mean()
            stats[f'{feature}_std'] = genre_data[feature].std()
        summary_stats.append(stats)

    summary_df = pd.DataFrame(summary_stats)

    # Speichere als CSV
    output_path_csv = Path(output_dir) / 'feature_summary_statistics.csv'
    summary_df.to_csv(output_path_csv, index=False)
    print(f"Saved summary statistics to: {output_path_csv}")

    # Erstelle auch eine schöne Tabellen-Visualisierung
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.axis('tight')
    ax.axis('off')

    # Erstelle formatierte Tabelle
    table_data = []
    for genre in sorted(df['genre'].unique()):
        genre_data = df[df['genre'] == genre]
        row = [genre]
        for feature in features_list:
            mean = genre_data[feature].mean()
            std = genre_data[feature].std()
            row.append(f'{mean:.3f}±{std:.3f}')
        table_data.append(row)

    columns = ['Genre'] + [f.replace('_', '\n').title() for f in features_list]
    table = ax.table(cellText=table_data, colLabels=columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    # Formatiere Header
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alterniere Zeilenfarben
    for i in range(1, len(table_data) + 1):
        for j in range(len(columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
            else:
                table[(i, j)].set_facecolor('white')

    plt.title('Feature Summary Statistics (Mean ± Std) by Dance Style',
              fontsize=14, fontweight='bold', pad=20)

    # Speichere Abbildung
    output_path_png = Path(output_dir) / 'feature_summary_table.png'
    output_path_svg = Path(output_dir) / 'feature_summary_table.svg'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_svg, format='svg', bbox_inches='tight')
    print(f"Saved summary table to: {output_path_png}")
    print(f"Saved summary table to: {output_path_svg}")

    plt.close()


if __name__ == '__main__':
    # Pfad zur Datei
    csv_file = '2025_dataset_features.csv'
    output_dir = './feature_heatmaps/'

    # Erstelle Output-Verzeichnis
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Erstelle Visualisierungen
    create_feature_barplots(csv_file, output_dir)
    create_meter_chart(csv_file, output_dir)
    create_summary_statistics_table(csv_file, output_dir)

    print("\n✓ All feature plots created successfully!")





