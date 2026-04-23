"""
Bar Positions Heatmap für jeden Tanzstil.

Visualisiert die durchschnittliche Stärke der Beat-Positionen (16 Bars)
für jeden Tanzstil als Heatmap.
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

    # Konvertiere beat_pos_* Features zu numerisch
    beat_pos_features = [c for c in df.columns if c.startswith('beat_pos_')]
    for col in beat_pos_features:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Entferne Zeilen mit NaN
    df = df.dropna(subset=beat_pos_features + ['genre'])

    return df


def create_bar_positions_heatmap(csv_file, output_dir='./'):
    """
    Erstellt eine Heatmap der Bar-Positionen für jeden Tanzstil.

    Args:
        csv_file: Path zur CSV-Datei mit Features
        output_dir: Verzeichnis für Output
    """
    # Erstelle Output-Verzeichnis falls nicht vorhanden
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Lade Daten
    print("Loading data...")
    df = load_and_prepare_data(csv_file)

    # Extrahiere beat_pos Features in ihrer ursprünglichen Reihenfolge aus der CSV
    beat_pos_features = [c for c in df.columns if c.startswith('beat_pos_')]
    print(f"Found {len(beat_pos_features)} beat position features: {beat_pos_features}")

    # Gruppiere nach Genre und berechne Mittelwerte
    genre_means = df.groupby('genre')[beat_pos_features].mean()

    print(f"\nGenres: {sorted(genre_means.index.tolist())}")
    print(f"Bar positions per genre:\n{genre_means}")

    # Erstelle Heatmap
    fig, ax = plt.subplots(figsize=(14, 6))

    # Verwende seaborn für schöne Heatmap
    sns.heatmap(
        genre_means,
        cmap='YlOrRd',
        annot=True,
        fmt='.2f',
        cbar_kws={'label': 'Average Beat Strength'},
        ax=ax,
        linewidths=0.0,
        linecolor='gray'
    )

    ax.set_title('Positions Heatmap - Average Onset Strength by Dance Style',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Onset Position in Bar', fontsize=12, fontweight='bold')
    ax.set_ylabel('Dance Style', fontsize=12, fontweight='bold')

    plt.tight_layout()

    # Speichere Abbildung als PNG und SVG
    output_path_png = Path(output_dir) / 'bar_positions_heatmap.png'
    output_path_svg = Path(output_dir) / 'bar_positions_heatmap.svg'
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_svg, format='svg', bbox_inches='tight')
    print(f"\nSaved heatmap to: {output_path_png}")
    print(f"Saved heatmap to: {output_path_svg}")

    plt.close()


if __name__ == '__main__':
    # Pfad zur Datei
    csv_file = '2025_dataset_features.csv'
    output_dir = './feature_heatmaps/'

    # Erstelle Heatmap
    create_bar_positions_heatmap(csv_file, output_dir)

    print("\n✓ heatmap created successfully!")

