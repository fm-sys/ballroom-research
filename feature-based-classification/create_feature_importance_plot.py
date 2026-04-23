import json
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

# Verzeichnis für Ausgaben erstellen
output_dir = 'feature_heatmaps'
os.makedirs(output_dir, exist_ok=True)

# Alle *_summary.json Dateien im comparison_outputs Verzeichnis finden
summary_files = glob.glob('comparison_outputs/*_summary.json')

print(f"\n{'='*60}")
print("Feature Importance Plots Generator")
print(f"{'='*60}\n")

if not summary_files:
    print("⚠ Keine *_summary.json Dateien gefunden!")
    exit()

# Modelle mit Feature-Importance verarbeiten
processed_models = []

for json_file in sorted(summary_files):
    # Modellname extrahieren
    model_name = os.path.basename(json_file).replace('_summary.json', '')

    # JSON-Daten laden
    with open(json_file, 'r') as f:
        data = json.load(f)

    # Überprüfen, ob feature_importance vorhanden und nicht leer ist
    if 'feature_importance' not in data or not data['feature_importance']:
        print(f"⊘ {model_name}: Keine Feature-Importance Daten vorhanden (übersprungen)")
        continue

    feature_importance = data['feature_importance']

    # Beat-Position-Features extrahieren
    beat_pos_features = {k: v for k, v in feature_importance.items() if k.startswith('beat_pos_')}
    beat_pos_sum = sum(beat_pos_features.values())
    other_features = {k: v for k, v in feature_importance.items() if not k.startswith('beat_pos_')}

    # Alle Features zusammen für Darstellung: Aggregiert + Andere + Individuelle
    all_features_for_display = {**other_features, 'beat_pos (accumulated)': beat_pos_sum, **beat_pos_features}

    # Nach Wichtigkeit sortieren
    sorted_features = dict(sorted(all_features_for_display.items(), key=lambda x: x[1], reverse=True))

    # Plot mit allen Features erstellen
    fig, ax = plt.subplots(figsize=(10, 7))

    # Gesamte Features für Display vorbereiten (mit Farben je nach Typ)
    all_display_features = []
    all_importances = []
    all_colors = []

    for feat, imp in sorted_features.items():
        if feat == 'beat_pos (accumulated)':
            all_display_features.append(feat)
            all_colors.append('#FF6B6B')  # Rot für Beat Position accumulated
        elif feat.startswith('beat_pos_'):
            all_display_features.append(f"  {feat}")
            all_colors.append('#C0C0C0')  # Grau für einzelne Beat-Position Features
        elif feat in ['bpm', 'meter']:
            all_display_features.append(feat)
            all_colors.append('#FFB366')  # Orange für Temporal Features (BPM, Meter)
        else:
            all_display_features.append(feat)
            all_colors.append('#1F77B4')  # Türkis für andere Features
        all_importances.append(imp)

    bars = ax.barh(all_display_features, all_importances, color=all_colors, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    title = f'{model_name.upper()} Model - Feature Importance'#(23 Features + accumulated beat_pos)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.invert_yaxis()

    # Werte auf den Balken anzeigen
    for i, (bar, importance) in enumerate(zip(bars, all_importances)):
        ax.text(importance + 0.003, i, f'{importance:.4f}', va='center', fontsize=8)

    # X-Achse verlängern, damit Textwerte nicht überlappt werden
    max_importance = max(all_importances)
    ax.set_xlim(0, max_importance * 1.1)

    # Legende hinzufügen
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#1F77B4', edgecolor='black', label='Aggregated Features'),
        Patch(facecolor='#FFB366', edgecolor='black', label='Temporal Features (bpm, meter)'),
        Patch(facecolor='#FF6B6B', edgecolor='black', label='Beat Position (accumulated)'),
        Patch(facecolor='#C0C0C0', edgecolor='black', label='Beat Position (individual)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    plt.tight_layout()

    # Speichern als PNG
    png_path = os.path.join(output_dir, f'feature_importance_plot_{model_name}.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')

    # Speichern als SVG
    svg_path = os.path.join(output_dir, f'feature_importance_plot_{model_name}.svg')
    plt.savefig(svg_path, format='svg', bbox_inches='tight')

    plt.close(fig)

    processed_models.append((model_name, beat_pos_sum, sum(sorted_features.values())))
    print(f"✓ {model_name}: PNG & SVG gespeichert")

# Übersicht ausgeben
if processed_models:
    print(f"\n{'='*60}")
    print("Verarbeitete Modelle - Feature Importance Übersicht")
    print(f"{'='*60}")

    for model_name, beat_pos_sum, total in processed_models:
        percentage = (beat_pos_sum / total * 100) if total > 0 else 0
        print(f"\n{model_name}:")
        print(f"  Beat-Position (aggregated): {beat_pos_sum:.6f} ({percentage:.2f}%)")

    print(f"\n{'='*60}")
# Statistiken ausgeben
print(f"\n{'='*60}")
print("Feature Importance Statistiken")
print(f"{'='*60}")
print(f"Beat-Position (aggregated) Importance: {beat_pos_sum:.6f}")
total_importance = sum(sorted_features.values())
print(f"Anteil an Gesamtimportance: {beat_pos_sum / total_importance * 100:.2f}%")
print(f"\nAnzahl Features insgesamt: {len(sorted_features)}")
print(f"  - Einzelne Beat-Position Features: {len(beat_pos_features)}")
print(f"  - Aggregierte Beat-Position Features: 1")
print(f"  - Andere Features: {len(other_features)}")
print(f"\nTop 5 wichtigste Features (ohne individuelle beat_pos):")
for i, (feat, imp) in enumerate(list(sorted_features.items())[:5], 1):
    print(f"  {i}. {feat}: {imp:.6f}")

beat_pos_sorted_for_stats = dict(sorted(beat_pos_features.items(), key=lambda x: x[1], reverse=True))
print(f"\nTop 5 wichtigste individuelle Beat-Position Features:")
for i, (feat, imp) in enumerate(list(beat_pos_sorted_for_stats.items())[:5], 1):
    print(f"  {i}. {feat}: {imp:.6f}")
print(f"\n{'='*60}")





